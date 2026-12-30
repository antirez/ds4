/* Mistral 5 index scores and top-k selection against a CPU reference,
 * without model weights.
 *
 * Short batches and prefill use different launches. Check every score,
 * then select again on the CPU from the scores the GPU wrote: winners in
 * position order, followed by the lowest positions among the ties. */

#include "ds4_gpu.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DIM 128u
#define TOP_K 2048u
#define MAX_KEYS 32800u
#define MAX_ROWS 16u
#define GUARD 1.0e30f

static uint32_t rng_state = 0x1234abcdu;

static float rnd(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return (float)(rng_state >> 8) * (2.0f / 16777216.0f) - 1.0f;
}

static void require_ok(int ok, const char *what) {
    if (ok) return;
    fprintf(stderr, "mistral5 dsa: %s failed\n", what);
    exit(1);
}

static void *xmalloc(size_t n) {
    void *p = malloc(n);
    if (!p) { perror("malloc"); exit(1); }
    return p;
}

static ds4_gpu_tensor *upload(const void *src, size_t bytes) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    require_ok(t && ds4_gpu_tensor_write(t, 0, src, bytes), "tensor upload");
    return t;
}

static int descending(const void *a, const void *b) {
    const float x = *(const float *)a, y = *(const float *)b;
    return (x < y) - (x > y);
}

static void run_case(const float *keys, ds4_gpu_tensor *tkeys, const float *q, const float *w,
                     uint32_t heads, uint32_t rows, uint32_t pos0, float *got) {
    const uint32_t stride = pos0 + rows;
    const size_t n = (size_t)rows * stride;
    int32_t *sel = xmalloc((size_t)rows * TOP_K * sizeof(int32_t));
    float *sorted = xmalloc(stride * sizeof(float));
    for (size_t i = 0; i < n; i++) got[i] = GUARD;
    memset(sel, 0xff, (size_t)rows * TOP_K * sizeof(int32_t));

    ds4_gpu_tensor *tq = upload(q, (size_t)rows * heads * DIM * sizeof(float));
    ds4_gpu_tensor *tw = upload(w, (size_t)rows * heads * sizeof(float));
    ds4_gpu_tensor *ts = upload(got, n * sizeof(float));
    ds4_gpu_tensor *ti = upload(sel, (size_t)rows * TOP_K * sizeof(int32_t));
    require_ok(ds4_gpu_begin_commands(), "begin commands");
    require_ok(ds4_gpu_m5_dsa_select_tensor(ti, ts, tq, tw, tkeys, rows, pos0, heads, DIM, TOP_K),
               "index selection");
    require_ok(ds4_gpu_end_commands(), "end commands");
    require_ok(ds4_gpu_tensor_read(ts, 0, got, n * sizeof(float)) &&
               ds4_gpu_tensor_read(ti, 0, sel, (size_t)rows * TOP_K * sizeof(int32_t)), "tensor download");

    double worst = 0;
    for (uint32_t t = 0; t < rows; t++) {
        const uint32_t len = pos0 + t + 1;
        if (len <= TOP_K) continue;  /* Attention reads the whole prefix. */
        const float *s = got + (size_t)t * stride;
        for (uint32_t j = 0; j < len; j++) {
            double want = 0;
            for (uint32_t h = 0; h < heads; h++) {
                const float *a = q + ((size_t)t * heads + h) * DIM, *b = keys + (size_t)j * DIM;
                double dot = 0;
                for (uint32_t d = 0; d < DIM; d++) dot += (double)a[d] * b[d];
                if (dot > 0) want += w[t * heads + h] * dot;
            }
            const double err = fabs(s[j] - want);
            if (!(err <= 2.0e-5)) {
                fprintf(stderr, "mistral5 dsa heads=%u rows=%u pos=%u: row %u key %u got %.9g, expected %.9g\n",
                        heads, rows, pos0, t, j, s[j], want);
                exit(1);
            }
            if (err > worst) worst = err;
        }
        for (uint32_t j = len; j < stride; j++)
            require_ok(s[j] == GUARD, "score past the end of the row");

        memcpy(sorted, s, len * sizeof(float));
        qsort(sorted, len, sizeof(float), descending);
        const float cut = sorted[TOP_K - 1];
        const int32_t *got_sel = sel + (size_t)t * TOP_K;
        uint32_t k = 0;
        for (uint32_t j = 0; j < len; j++)
            if (s[j] > cut) require_ok(got_sel[k++] == (int32_t)j, "winner order");
        for (uint32_t j = 0; j < len && k < TOP_K; j++)
            if (s[j] == cut) require_ok(got_sel[k++] == (int32_t)j, "tie order");
    }
    printf("mistral5 dsa heads=%u rows=%u pos=%u: max abs error %.3g\n", heads, rows, pos0, worst);

    ds4_gpu_tensor_free(tq); ds4_gpu_tensor_free(tw);
    ds4_gpu_tensor_free(ts); ds4_gpu_tensor_free(ti);
    free(sel); free(sorted);
}

int main(void) {
    /* Decode, an MTP pair, the longest short batch, prefill. */
    const uint32_t rows[] = {1, 2, 7, MAX_ROWS};
    /* The dense cutoff, one key in the last tile, a full last tile, long. */
    const uint32_t positions[] = {TOP_K - 2, TOP_K, 4095, 32771};
    float *keys = xmalloc((size_t)MAX_KEYS * DIM * sizeof(float));
    float *q = xmalloc((size_t)MAX_ROWS * 8 * DIM * sizeof(float));
    float *w = xmalloc((size_t)MAX_ROWS * 8 * sizeof(float));
    float *got = xmalloc((size_t)MAX_ROWS * MAX_KEYS * sizeof(float));
    for (size_t i = 0; i < (size_t)MAX_KEYS * DIM; i++) keys[i] = rnd();
    /* Repeat some keys so that equal scores reach the selection. */
    for (uint32_t j = 64; j < MAX_KEYS; j += 3)
        memcpy(keys + (size_t)j * DIM, keys + (size_t)(j % 61) * DIM, DIM * sizeof(float));
    for (size_t i = 0; i < (size_t)MAX_ROWS * 8 * DIM; i++) q[i] = rnd();
    for (size_t i = 0; i < (size_t)MAX_ROWS * 8; i++) w[i] = 0.5f + 0.5f * rnd();

    require_ok(ds4_gpu_init(), "GPU initialization");
    ds4_gpu_tensor *tkeys = upload(keys, (size_t)MAX_KEYS * DIM * sizeof(float));
    for (uint32_t heads = 4; heads <= 8; heads += 4) {
        for (size_t p = 0; p < sizeof(positions) / sizeof(*positions); p++) {
            for (size_t r = 0; r < sizeof(rows) / sizeof(*rows); r++)
                run_case(keys, tkeys, q, w, heads, rows[r], positions[p], got);
        }
    }
    ds4_gpu_tensor_free(tkeys);
    ds4_gpu_cleanup();
    free(keys); free(q); free(w); free(got);
    printf("mistral5 dsa: PASS\n");
    return 0;
}
