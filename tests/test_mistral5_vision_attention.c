/* Mistral 5 vision attention kernel against an independent CPU reference,
 * without model weights.
 *
 * The backend runs one head per GPU block and groups neighbouring queries in
 * it.  The group size depends on the backend (up to 128), so the row counts
 * below include a single row, full groups, one row past a full group and
 * partial last groups.  A wrong head, row or grid size changes the result. */

#include "ds4_gpu.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define HEAD_DIM 128u

static uint32_t rng_state = 0x1234abcdu;

static float rnd(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return (float)(rng_state >> 8) * (2.0f / 16777216.0f) - 1.0f;
}

static void require_ok(int ok, const char *what) {
    if (ok) return;
    fprintf(stderr, "mistral5 vision attention: %s failed\n", what);
    exit(1);
}

static void *xmalloc(size_t n) {
    void *p = malloc(n);
    if (!p) { perror("malloc"); exit(1); }
    return p;
}

static void rotate(double *dst, const float *src, const float *cs, const float *sn,
                   uint32_t rows, uint32_t heads) {
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t h = 0; h < heads; h++) {
            const size_t base = ((size_t)r * heads + h) * HEAD_DIM;
            for (uint32_t p = 0; p < HEAD_DIM / 2; p++) {
                const double c = cs[(size_t)r * 64 + p], s = sn[(size_t)r * 64 + p];
                const double x = src[base + 2*p], y = src[base + 2*p + 1];
                dst[base + 2*p] = x*c - y*s;
                dst[base + 2*p + 1] = x*s + y*c;
            }
        }
    }
}

static void run_case(uint32_t rows, uint32_t heads) {
    const size_t n = (size_t)rows * heads * HEAD_DIM;
    const size_t rot = (size_t)rows * 64;
    float *q = xmalloc(n * sizeof(float)), *k = xmalloc(n * sizeof(float));
    float *v = xmalloc(n * sizeof(float)), *got = xmalloc(n * sizeof(float));
    float *cs = xmalloc(rot * sizeof(float)), *sn = xmalloc(rot * sizeof(float));
    double *qr = xmalloc(n * sizeof(double)), *kr = xmalloc(n * sizeof(double));
    double *score = xmalloc(rows * sizeof(double));

    /* Scores of a few units make the softmax selective without saturating it. */
    for (size_t i = 0; i < n; i++) { q[i] = rnd() * 2.0f; k[i] = rnd() * 2.0f; v[i] = rnd(); }
    for (size_t i = 0; i < rot; i++) {
        const float angle = rnd() * 3.14159265f;
        cs[i] = cosf(angle);
        sn[i] = sinf(angle);
    }
    /* Guard values: a query that no thread writes shows up as a huge error. */
    for (size_t i = 0; i < n; i++) got[i] = 1.0e30f;

    ds4_gpu_tensor *tq = ds4_gpu_tensor_alloc(n * sizeof(float));
    ds4_gpu_tensor *tk = ds4_gpu_tensor_alloc(n * sizeof(float));
    ds4_gpu_tensor *tv = ds4_gpu_tensor_alloc(n * sizeof(float));
    ds4_gpu_tensor *to = ds4_gpu_tensor_alloc(n * sizeof(float));
    ds4_gpu_tensor *tc = ds4_gpu_tensor_alloc(rot * sizeof(float));
    ds4_gpu_tensor *ts = ds4_gpu_tensor_alloc(rot * sizeof(float));
    require_ok(tq && tk && tv && to && tc && ts, "tensor allocation");
    require_ok(ds4_gpu_tensor_write(tq, 0, q, n * sizeof(float)) &&
               ds4_gpu_tensor_write(tk, 0, k, n * sizeof(float)) &&
               ds4_gpu_tensor_write(tv, 0, v, n * sizeof(float)) &&
               ds4_gpu_tensor_write(to, 0, got, n * sizeof(float)) &&
               ds4_gpu_tensor_write(tc, 0, cs, rot * sizeof(float)) &&
               ds4_gpu_tensor_write(ts, 0, sn, rot * sizeof(float)), "tensor upload");
    require_ok(ds4_gpu_begin_commands(), "begin commands");
    require_ok(ds4_gpu_m5_vision_attention_tensor(to, tq, tk, tv, tc, ts, rows, heads),
               "vision attention");
    require_ok(ds4_gpu_end_commands(), "end commands");
    require_ok(ds4_gpu_tensor_read(to, 0, got, n * sizeof(float)), "tensor download");

    rotate(qr, q, cs, sn, rows, heads);
    rotate(kr, k, cs, sn, rows, heads);
    double worst = 0.0;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t h = 0; h < heads; h++) {
            const double *a = qr + ((size_t)r * heads + h) * HEAD_DIM;
            double mx = -INFINITY, den = 0.0, want[HEAD_DIM] = {0};
            for (uint32_t j = 0; j < rows; j++) {
                const double *b = kr + ((size_t)j * heads + h) * HEAD_DIM;
                double dot = 0.0;
                for (uint32_t d = 0; d < HEAD_DIM; d++) dot += a[d] * b[d];
                score[j] = dot / sqrt((double)HEAD_DIM);
                if (score[j] > mx) mx = score[j];
            }
            for (uint32_t j = 0; j < rows; j++) {
                const float *u = v + ((size_t)j * heads + h) * HEAD_DIM;
                const double p = exp(score[j] - mx);
                den += p;
                for (uint32_t d = 0; d < HEAD_DIM; d++) want[d] += p * u[d];
            }
            const float *g = got + ((size_t)r * heads + h) * HEAD_DIM;
            for (uint32_t d = 0; d < HEAD_DIM; d++) {
                const double err = fabs((double)g[d] - want[d] / den);
                if (!isfinite(err)) {
                    fprintf(stderr, "mistral5 vision attention: nonfinite error at row %u head %u dim %u\n", r, h, d);
                    exit(1);
                }
                if (err > worst) worst = err;
            }
        }
    }
    printf("mistral5 vision attention rows=%u heads=%u: max abs error %.3g\n", rows, heads, worst);
    if (!(worst <= 1.0e-5)) {
        fprintf(stderr, "mistral5 vision attention rows=%u heads=%u: FAIL\n", rows, heads);
        exit(1);
    }

    ds4_gpu_tensor_free(tq); ds4_gpu_tensor_free(tk); ds4_gpu_tensor_free(tv);
    ds4_gpu_tensor_free(to); ds4_gpu_tensor_free(tc); ds4_gpu_tensor_free(ts);
    free(q); free(k); free(v); free(got); free(cs); free(sn); free(qr); free(kr); free(score);
}

int main(void) {
    require_ok(ds4_gpu_init(), "GPU initialization");
    run_case(1, 2);
    run_case(16, 2);
    run_case(27, 2);      /* a single partial group */
    run_case(128, 2);
    run_case(129, 2);
    run_case(300, 16);
    run_case(1531, 4);    /* many groups and a partial last one */
    ds4_gpu_cleanup();
    printf("mistral5 vision attention: PASS\n");
    return 0;
}
