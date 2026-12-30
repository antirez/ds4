/* CUDA network gates: device visibility, bounded staging and failed peers. */
#include "ds4_gpu.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>

static void attention_ranges(unsigned dim) {
    enum { TOKENS = 129, HEADS = 4, RATIO = 4, COMPS = TOKENS / RATIO };
    const unsigned DIM = dim;
    assert(ds4_gpu_init());
    const uint64_t row_bytes = HEADS * DIM * sizeof(float);
    float sinks[HEADS] = {-0.3f, 0.1f, 0.7f, -1.0f};
    char path[] = "/tmp/ds4-tp-attention-XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0 && write(fd, sinks, sizeof(sinks)) == sizeof(sinks));
    const uint64_t offset = 0, size = sizeof(sinks);
    assert(ds4_gpu_set_model_map_spans(sinks, sizeof(sinks), &offset, &size, 1, 0));
    assert(ds4_gpu_set_model_fd_for_map(fd, sinks));
    ds4_gpu_tensor *q = ds4_gpu_tensor_alloc(TOKENS * row_bytes);
    ds4_gpu_tensor *raw = ds4_gpu_tensor_alloc(TOKENS * DIM * sizeof(float));
    ds4_gpu_tensor *comp = ds4_gpu_tensor_alloc(COMPS * DIM * sizeof(float));
    ds4_gpu_tensor *full = ds4_gpu_tensor_alloc(TOKENS * row_bytes);
    ds4_gpu_tensor *partial = ds4_gpu_tensor_alloc(TOKENS * row_bytes);
    float *input = malloc(TOKENS * row_bytes);
    float *expected = malloc(TOKENS * row_bytes);
    float *actual = malloc(TOKENS * row_bytes);
    assert(q && raw && comp && full && partial && input && expected && actual);
    for (unsigned i = 0; i < TOKENS * HEADS * DIM; i++)
        input[i] = ((int)(i * 17u % 43u) - 21) / 32.0f;
    assert(ds4_gpu_tensor_write(q, 0, input, TOKENS * row_bytes));
    assert(ds4_gpu_tensor_write(raw, 0, input, TOKENS * DIM * sizeof(float)));
    assert(ds4_gpu_tensor_write(comp, 0, input + 19, COMPS * DIM * sizeof(float)));
    for (unsigned mixed = 0; mixed < 2; mixed++) {
        if (mixed) assert(ds4_gpu_attention_prefill_static_mixed_heads_tensor(
            full, sinks, sizeof(sinks), 0, q, raw, comp, 0, TOKENS, COMPS,
            16, RATIO, HEADS, DIM));
        else assert(ds4_gpu_attention_prefill_raw_heads_tensor(
            full, sinks, sizeof(sinks), 0, q, raw, TOKENS, 16, HEADS, DIM));
        assert(ds4_gpu_tensor_read(full, 0, expected, TOKENS * row_bytes));
        const unsigned starts[] = {0, 1, 64, 128};
        const unsigned counts[] = {1, 63, 64, 1};
        assert(ds4_gpu_tensor_fill_f32(partial, NAN, TOKENS * HEADS * DIM));
        for (unsigned i = 0; i < 4; i++) {
            const unsigned first = starts[i], count = counts[i];
            ds4_gpu_tensor *qs = ds4_gpu_tensor_view(q, first * row_bytes, count * row_bytes);
            ds4_gpu_tensor *ys = ds4_gpu_tensor_view(partial, first * row_bytes, count * row_bytes);
            assert(qs && ys);
            if (mixed) assert(ds4_gpu_attention_prefill_static_mixed_heads_range_tensor(
                ys, sinks, sizeof(sinks), 0, qs, raw, comp, 0, first, count,
                TOKENS, COMPS, 16, RATIO, HEADS, DIM));
            else assert(ds4_gpu_attention_prefill_raw_heads_range_tensor(
                ys, sinks, sizeof(sinks), 0, qs, raw, first, count, TOKENS,
                16, HEADS, DIM));
            ds4_gpu_tensor_free(ys); ds4_gpu_tensor_free(qs);
        }
        assert(ds4_gpu_tensor_read(partial, 0, actual, TOKENS * row_bytes));
        for (unsigned i = 0; i < TOKENS * HEADS * DIM; i++)
            assert(isfinite(actual[i]) && fabsf(actual[i] - expected[i]) < 0.00002f);
    }
    assert(!ds4_gpu_attention_prefill_raw_heads_range_tensor(
        partial, sinks, sizeof(sinks), 0, q, raw, TOKENS, 1, TOKENS, 16, HEADS, DIM));
    ds4_gpu_tensor_free(partial); ds4_gpu_tensor_free(full);
    ds4_gpu_tensor_free(comp); ds4_gpu_tensor_free(raw); ds4_gpu_tensor_free(q);
    free(actual); free(expected); free(input);
    ds4_gpu_cleanup();
    assert(close(fd) == 0 && unlink(path) == 0);
    printf("CUDA TP attention row slices, causal/raw/compressed masks (dim=%u): PASS\n", dim);
}

enum { WIDTH = 5120, ROWS = 513 };
typedef struct {
    ds4_gpu_tensor *slab;
    float *host;
    uint64_t row_seq, batch_seq;
    unsigned calls;
    int fail;
} gate_test;

static int row(void *ud, uint32_t layer, uint32_t gate, uint64_t seq) {
    gate_test *t = ud;
    assert(layer == 3 && gate == 1 && seq == ++t->row_seq);
    t->calls++;
    if (t->fail) return 0;
    assert(ds4_gpu_tensor_read(t->slab, 0, t->host, WIDTH * sizeof(float)));
    for (unsigned i = 0; i < WIDTH; i++) {
        assert(t->host[i] == (float)i);
        t->host[i] += 1;
    }
    return ds4_gpu_tensor_write(t->slab, WIDTH * sizeof(float), t->host, WIDTH * sizeof(float));
}

static int batch(void *ud, uint32_t layer, uint32_t rows, uint64_t seq) {
    gate_test *t = ud;
    assert(layer == 5 && rows == 3 && seq == ++t->batch_seq);
    t->calls++;
    return !t->fail;
}

static int big(void *ud, uint32_t layer, uint64_t seq, const void *out, void *in, uint64_t bytes) {
    gate_test *t = ud;
    assert(layer == 7 && seq == ++t->batch_seq && bytes % (WIDTH * sizeof(float)) == 0);
    t->calls++;
    if (t->fail) return 0;
    const float *a = out;
    float *b = in;
    for (uint64_t i = 0; i < bytes / sizeof(float); i++) {
        assert(a[i] == (float)(i % WIDTH));
        b[i] = a[i] + 2;
    }
    return 1;
}

static void attention_head_layout(void) {
    enum { GROUPS = 4, GROUP_DIM = 64, RANK = 32, OUTPUT = 32,
           A_BYTES = GROUPS * RANK * (GROUP_DIM / 32) * 34,
           B_BYTES = OUTPUT * (GROUPS * RANK / 32) * 34 };
    unsigned char model[A_BYTES + B_BYTES];
    for (unsigned b = 0; b < sizeof(model) / 34; b++) {
        const uint16_t scale = 0x2000;
        memcpy(model + b * 34, &scale, 2);
        for (unsigned k = 0; k < 32; k++)
            model[b * 34 + 2 + k] = (unsigned char)((b * 7 + k * 3) % 127);
    }
    char path[] = "/tmp/ds4-tp-heads-XXXXXX";
    const int fd = mkstemp(path);
    assert(fd >= 0 && write(fd, model, sizeof(model)) == sizeof(model));
    const uint64_t offset = 0, size = sizeof(model);
    assert(ds4_gpu_init());
    assert(ds4_gpu_set_model_map_spans(model, size, &offset, &size, 1, 0));
    assert(ds4_gpu_set_model_fd_for_map(fd, model));
    float input[GROUPS * GROUP_DIM], expected[OUTPUT], actual[OUTPUT];
    for (unsigned i = 0; i < GROUPS * GROUP_DIM; i++) input[i] = (int)(i % 23) - 11;
    ds4_gpu_tensor *heads = ds4_gpu_tensor_alloc(sizeof(input));
    ds4_gpu_tensor *low = ds4_gpu_tensor_alloc(GROUPS * RANK * sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(sizeof(expected));
    ds4_gpu_tensor *slab = ds4_gpu_tensor_alloc(2 * sizeof(expected));
    assert(heads && low && out && slab);
    assert(ds4_gpu_tensor_write(heads, 0, input, sizeof(input)));
    for (unsigned rank = 0; rank < 2; rank++) {
        assert(ds4_gpu_attention_output_q8_tp_tensor(out, low, model, size,
            0, A_BYTES, GROUP_DIM, RANK, GROUPS, rank * (GROUPS / 2),
            GROUPS / 2, OUTPUT, heads));
        assert(ds4_gpu_tensor_read(out, 0, expected, sizeof(expected)));
        ds4_gpu_tensor *compact = ds4_gpu_tensor_view(heads,
            rank * sizeof(input) / 2, sizeof(input) / 2);
        assert(compact && ds4_gpu_tp_init(rank, slab, sizeof(expected), 0,
            sizeof(expected), row, NULL));
        assert(ds4_gpu_attention_output_q8_tp_tensor(out, low, model, size,
            0, A_BYTES, GROUP_DIM, RANK, GROUPS, rank * (GROUPS / 2),
            GROUPS / 2, OUTPUT, compact));
        assert(ds4_gpu_tensor_read(out, 0, actual, sizeof(actual)));
        assert(memcmp(expected, actual, sizeof(actual)) == 0);
        ds4_gpu_tp_shutdown();
        ds4_gpu_tensor_free(compact);
    }
    ds4_gpu_tensor_free(slab); ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(low); ds4_gpu_tensor_free(heads);
    ds4_gpu_cleanup();
    assert(close(fd) == 0 && unlink(path) == 0);
    puts("CUDA TP compact and intra-host attention head layouts: exact PASS");
}

/* The same expert can occupy different top-k slots in many rows.
 * The grouped verifier must preserve the order of the weighted sum. */
static void grouped_q2_decode(void) {
    enum { T = 16, K = 10, E = 12, D = 1536, H = 512, BYTES = E * H * (D / 256) * 84 };
    const uint64_t offset = 0, size = 2 * BYTES;
    unsigned char *model = malloc(size);
    assert(model);
    for (unsigned i = 0; i < size; i += 84) {
        for (unsigned j = 0; j < 80; ++j) model[i+j] = (i*37 + j*71 + i/84) & 255;
        const uint16_t scales[2] = {0x2400, 0x2800};
        memcpy(model+i+80, scales, sizeof(scales));
    }
    /* Scatter all-zero rows, including a full page, across the
     * up matrix. Their unused codes must also survive unbinding. */
    for (unsigned i = 0; i < E*H; ++i)
        if (i < 32 || (i * 7) % 11 < 5)
            for (unsigned j = 0; j < D/256; ++j)
                memset(model + (i*(D/256)+j)*84 + 80, 0, 4);
    assert(ds4_gpu_init());
    assert(ds4_gpu_set_model_map_spans(model, size, &offset, &size, 1, 0));
    FILE *fd = tmpfile();
    assert(fd && fwrite(model, 1, size, fd) == size && fflush(fd) == 0);
    assert(ds4_gpu_set_model_fd_for_map(fileno(fd), model));
    assert(ds4_gpu_cache_model_range(model, size, 0, size, "grouped Q2_K"));
    int routes[T*K];
    for (int i = 0; i < T*K; ++i)
        routes[i] = i / K == 7 || i % 11 == 0 ? -1 : (i * 5 + i / K) % E;
    float input[T*D], weights[T*K], expected[T*D], actual[T*D];
    for (int i = 0; i < T*D; ++i) input[i] = (i*17 % 43 - 21) / 32.0f;
    for (int i = 0; i < T*K; ++i) weights[i] = (i+1) / 19.0f;
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(sizeof(input));
    ds4_gpu_tensor *ids = ds4_gpu_tensor_alloc(sizeof(routes));
    ds4_gpu_tensor *w = ds4_gpu_tensor_alloc(sizeof(weights));
    ds4_gpu_tensor *groups = ds4_gpu_tensor_alloc(4 * sizeof(routes));
    ds4_gpu_tensor *hidden = ds4_gpu_tensor_alloc(T*K*H*sizeof(float));
    ds4_gpu_tensor *part = ds4_gpu_tensor_alloc(T*K*D*sizeof(float));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(sizeof(actual));
    assert(x && ids && w && groups && hidden && part && out);
    assert(ds4_gpu_tensor_write(x, 0, input, sizeof(input)));
    assert(ds4_gpu_tensor_write(w, 0, weights, sizeof(weights)));
    assert(ds4_gpu_tensor_write(ids, 0, routes, sizeof(routes)));
    const uint64_t offsets[2] = {0, BYTES}, overlap[2] = {0, 0};
    assert(!ds4_gpu_m5_tp_q2_layout(model, size, overlap, 2, E, D, H, true));
    ds4_gpu_tensor *lists = ds4_gpu_tensor_alloc(E*T*sizeof(int));
    ds4_gpu_tensor *counts = ds4_gpu_tensor_alloc(E*sizeof(int));
    assert(lists && counts);
    for (unsigned t = 1; t <= T; ++t) {
        assert(ds4_gpu_m5_moe_experts_up_sqrelu_tensor(
            hidden, x, ids, model, size, 0, 10, t, E, K, D, H, 16));
        assert(ds4_gpu_m5_moe_experts_down_accum_tensor(
            out, hidden, ids, w, model, size, BYTES, 10, t, E, K, H, D));
        assert(ds4_gpu_tensor_read(out, 0, expected, t*D*sizeof(float)));
        assert(ds4_gpu_tensor_fill_f32(hidden, 0, T*K*H));
        assert(ds4_gpu_tensor_fill_f32(part, 17, T*K*D));
        assert(ds4_gpu_m5_tp_q2_decode(out, hidden, part, groups, x, ids, w,
            model, size, 0, BYTES, E, t, K, D, H, 16, false));
        assert(ds4_gpu_tensor_read(out, 0, actual, t*D*sizeof(float)));
        assert(!memcmp(expected, actual, t*D*sizeof(float)));
        assert(ds4_gpu_m5_tp_q2_layout(model, size, offsets, 2, E, D, H, true) == 1);
        assert(ds4_gpu_tensor_fill_f32(part, 17, T*K*D));
        assert(ds4_gpu_m5_tp_q2_decode(out, hidden, part, groups, x, ids, w,
            model, size, 0, BYTES, E, t, K, D, H, 16, true));
        assert(ds4_gpu_tensor_read(out, 0, actual, t*D*sizeof(float)));
        assert(!memcmp(expected, actual, t*D*sizeof(float)));
        assert(ds4_gpu_qwen4_moe_build_lists_tensor(lists, counts, ids, t, K, E, t));
        assert(ds4_gpu_tensor_fill_f32(part, 0, T*K*D));
        assert(ds4_gpu_m5_tp_q2_rows(hidden, x, lists, counts, model, size, 0, E, t, K, D, H, true, 16, true));
        assert(ds4_gpu_m5_tp_q2_rows(part, hidden, lists, counts, model, size, BYTES, E, t, K, H, D, false, 0, true));
        assert(ds4_gpu_qwen4_moe_reduce_tensor(out, part, w, NULL, NULL, NULL, NULL, t, K, K, D, 0));
        assert(ds4_gpu_tensor_read(out, 0, actual, t*D*sizeof(float)));
        assert(!memcmp(expected, actual, t*D*sizeof(float)));
        assert(ds4_gpu_m5_tp_q2_layout(model, size, offsets, 2, E, D, H, false) == 1);
        assert(ds4_gpu_m5_moe_experts_up_sqrelu_tensor(
            hidden, x, ids, model, size, 0, 10, t, E, K, D, H, 16));
        assert(ds4_gpu_m5_moe_experts_down_accum_tensor(
            out, hidden, ids, w, model, size, BYTES, 10, t, E, K, H, D));
        assert(ds4_gpu_tensor_read(out, 0, actual, t*D*sizeof(float)));
        assert(!memcmp(expected, actual, t*D*sizeof(float)));
    }
    /* A one-row F32 embedding is a plain load/store. Check the entire
     * restored device allocation, including unused codes on zero rows. */
    ds4_gpu_tensor *raw = ds4_gpu_tensor_alloc(size);
    unsigned char *restored = malloc(size);
    const int first = 0;
    assert(raw && restored && ds4_gpu_tensor_write(ids, 0, &first, sizeof(first)));
    assert(ds4_gpu_m5_embed_replicate_tensor(raw, ids, model, size, 0, 0, 1, size/4, 1, 1));
    assert(ds4_gpu_tensor_read(raw, 0, restored, size) && !memcmp(model, restored, size));
    ds4_gpu_tensor_free(raw);
    free(restored);
    ds4_gpu_tensor_free(lists); ds4_gpu_tensor_free(counts);
    ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(part); ds4_gpu_tensor_free(hidden);
    ds4_gpu_tensor_free(groups); ds4_gpu_tensor_free(w); ds4_gpu_tensor_free(ids);
    ds4_gpu_tensor_free(x);
    ds4_gpu_cleanup();
    fclose(fd);
    free(model);
    puts("CUDA TP grouped Q2_K decode: PASS");
}

/* Exercise the GDP row boundaries and the router reduction against the
 * individual MMVQ and single-position FP32 paths, before and after TP init. */
static void flash_projections(void) {
    enum { D = 5632, E = 512, T = 16, R = D / 32 * 34, F = E * D * sizeof(float) };
    const uint32_t rows[] = {20, 60, 128};
    const uint64_t offsets[] = {2*F, 2*F + 20*R, 2*F + 80*R};
    const uint64_t offset = 0, size = 2*F + 208*R;
    assert(ds4_gpu_init());
    if (!ds4_gpu_device_is_spark()) { ds4_gpu_cleanup(); return; }
    unsigned char *model = malloc(size);
    assert(model);
    /* One router needs all 32 bits. The other can be cached losslessly
     * as the high 16 bits of each float. */
    for (unsigned i = 0; i < E*D; i++) {
        const int v = (int)(i*13u % 59) - 30;
        ((float *)model)[i] = v / 37.0f;
        ((float *)(model+F))[i] = v / 32.0f;
    }
    for (unsigned i = 2*F; i < size; i += 34) {
        const uint16_t scale = 0x2100 + i % 1024;
        memcpy(model+i, &scale, sizeof(scale));
        for (unsigned j = 0; j < 32; j++) model[i+2+j] = (i*37 + j*71 + i/34) & 255;
    }
    assert(ds4_gpu_set_model_map_spans(model, size, &offset, &size, 1, 0));
    assert(ds4_gpu_cache_model_range(model, size, 0, size, "Flash projections"));
    float input[T*D], expected[T*E], actual[T*E];
    for (int i = 0; i < T*D; i++) input[i] = (i*17 % 43 - 21) / 31.0f;
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(sizeof(input));
    ds4_gpu_tensor *slab = ds4_gpu_tensor_alloc(2 * sizeof(expected));
    ds4_gpu_tensor *ref = ds4_gpu_tensor_alloc(sizeof(expected));
    ds4_gpu_tensor *out[3];
    for (int i = 0; i < 3; i++) out[i] = ds4_gpu_tensor_alloc(sizeof(actual));
    assert(x && ref && slab && out[0] && out[1] && out[2]);
    assert(ds4_gpu_tensor_write(x, 0, input, sizeof(input)));
    for (int tp = 0; tp < 2; tp++) {
        if (tp) assert(ds4_gpu_tp_init(0, slab, sizeof(expected), 0, sizeof(expected), row, NULL));
        for (int t = 1; t <= T; t = t == 8 ? T : t+1) {
            assert(ds4_gpu_m5_project_q8_tensor(out, x, model, size, offsets, rows, 3, t, D) == 1);
            for (int i = 0; i < 3; i++) {
                size_t bytes = t * rows[i] * sizeof(float);
                for (int j = 0; j < t; j++) {
                    ds4_gpu_tensor *src = ds4_gpu_tensor_view(x, j*D*sizeof(float), D*sizeof(float));
                    assert(src && ds4_gpu_matmul_q8_0_tensor(ref, model, size, offsets[i], D, rows[i], src, 1));
                    assert(ds4_gpu_tensor_read(ref, 0, expected+j*rows[i], rows[i]*sizeof(float)));
                    ds4_gpu_tensor_free(src);
                }
                assert(ds4_gpu_tensor_read(out[i], 0, actual, bytes));
                assert(!memcmp(expected, actual, bytes));
            }
        }
        for (uint64_t w = 0; w <= F; w += F) {
            for (int i = 0; i < T; i++) {
                ds4_gpu_tensor *src = ds4_gpu_tensor_view(x, i*D*sizeof(float), D*sizeof(float));
                assert(src && ds4_gpu_matmul_f32_tensor(ref, model, size, w, D, E, src, 1));
                assert(ds4_gpu_tensor_read(ref, 0, expected+i*E, E*sizeof(float)));
                ds4_gpu_tensor_free(src);
            }
            ds4_gpu_m5_tp_verify(1);
            for (int t = 1; t <= T; t = t == 8 ? T : t+1) {
                assert(ds4_gpu_m5_dense_gemv_tensor(out[0], x, model, size, w, 0, t, D, E));
                assert(ds4_gpu_tensor_read(out[0], 0, actual, t*E*sizeof(float)));
                assert(!memcmp(expected, actual, t*E*sizeof(float)));
            }
            ds4_gpu_m5_tp_verify(0);
        }
        if (tp) ds4_gpu_tp_shutdown();
    }
    for (int i = 0; i < 3; i++) ds4_gpu_tensor_free(out[i]);
    ds4_gpu_tensor_free(ref); ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(slab);
    ds4_gpu_cleanup();
    free(model);
    puts("CUDA TP Flash projections and router: exact PASS");
}

static void min_p_candidates(void) {
    enum { W = 131072, T = 7 };
    float *scores = malloc(sizeof(float) * W * T);
    ds4_m5_tp_candidates rows[T];
    assert(scores && ds4_gpu_init());
    ds4_gpu_tensor *in = ds4_gpu_tensor_alloc(W * T * 4);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(sizeof(rows) + 8 * T);
    assert(in && out);
    for (unsigned i = 0; i < W * T; i++) scores[i] = -20.0f;
    scores[0] = 4;
    scores[1] = -0.01f;
    scores[2] = 0;
    scores[W - 1] = 4;
    scores[W + 17] = -5;
    for (unsigned i = 0; i < DS4_M5_TP_CANDIDATES; i++) scores[2*W + i*11] = 1;
    /* Row three is uniform. The remaining rows must also force fallback. */
    scores[4*W + 111] = INFINITY;
    scores[5*W + 99] = NAN;
    scores[6*W] = -INFINITY;
    assert(ds4_gpu_tensor_write(in, 0, scores, W * T * 4));
    assert(!ds4_gpu_m5_tp_candidates(out, in, T+1, W));
    assert(!ds4_gpu_m5_tp_candidates(out, in, 0, W));
    assert(ds4_gpu_m5_tp_candidates(out, in, T, W));
    assert(ds4_gpu_tensor_read(out, 0, rows, sizeof(rows)));
    assert(rows[0].count == 3 && rows[1].count == 1 && rows[2].count == DS4_M5_TP_CANDIDATES);
    for (unsigned t = 0; t < 3; t++) {
        for (unsigned j = 0; j < rows[t].count; j++) {
            const unsigned id = rows[t].id[j];
            assert(id < W);
            if (!t) assert(id == 0 || id == 2 || id == W-1);
            if (t == 1) assert(id == 17);
            if (t == 2) assert(id % 11 == 0);
            assert(scores[t*W+id] == rows[t].logits[j]);
            scores[t*W+id] = NAN; /* Duplicates would fail the next equality. */
        }
    }
    for (unsigned t = 3; t < T; t++) assert(rows[t].count > DS4_M5_TP_CANDIDATES);
    ds4_gpu_tensor_free(in);
    ds4_gpu_tensor_free(out);
    ds4_gpu_cleanup();
    free(scores);
    puts("CUDA TP min-p candidates, ties, threshold and overflow: PASS");
}

/* A row must have exactly one producer even when all selected experts
 * are local to the same rank. Poison the uncomputed rows before joining. */
static void shared_split(void) {
    enum { T = 16, D = 5632, H = 7168, L = 1536, W = D * H / 32 * 34 };
    assert(ds4_gpu_init());
    if (!ds4_gpu_device_is_spark()) { ds4_gpu_cleanup(); return; }
    const uint64_t offset = 0, size = W;
    unsigned char *model = malloc(W);
    float *sample = malloc(T*H*4), *a = malloc(T*H*4), *b = malloc(T*H*4);
    assert(model && sample && a && b);
    for (unsigned i = 0; i < W; i += 34) {
        /* Leave a whole group empty and an odd number of zero rows
         * in other groups. One row has only its last scale set. */
        const unsigned block = i / 34, channel = block / (D/32);
        const int skip = channel < 32 || (channel % 32) % 3 == 0 ||
                         (channel % 32 == 1 && block % (D/32) + 1 != D/32);
        const uint16_t scale = skip ? 0 : 0x2100 + i % 1024;
        memcpy(model+i, &scale, sizeof(scale));
        for (unsigned j = 0; j < 32; j++) model[i+2+j] = (i*37 + j*71 + i/34) & 255;
    }
    assert(ds4_gpu_set_model_map_spans(model, W, &offset, &size, 1, 0));
    assert(ds4_gpu_cache_model_range(model, W, 0, W, "shared Q8"));
    for (int i = 0; i < T*H; ++i) sample[i] = (i*37 % 47 - 23) / 34.0f;
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(T*H*4);
    ds4_gpu_tensor *ref = ds4_gpu_tensor_alloc(T*H*4);
    ds4_gpu_tensor *test = ds4_gpu_tensor_alloc(T*H*4);
    ds4_gpu_tensor *routed = ds4_gpu_tensor_alloc(T*L*4);
    ds4_gpu_tensor *plan[2], *slab[2];
    int routes[T*10];
    ds4_gpu_tensor *ids = ds4_gpu_tensor_alloc(sizeof(routes));
    assert(x && ref && test && routed && ids && ds4_gpu_tensor_write(x, 0, sample, T*H*4));
    for (unsigned r = 0; r < 2; ++r) {
        slab[r] = ds4_gpu_tensor_alloc(T*D*4);
        plan[r] = ds4_gpu_tensor_alloc(64);
        assert(slab[r] && plan[r]);
    }
    const unsigned counts[] = {0, 3, 5, 6, 10, 4};
    for (unsigned z = 0; z < sizeof(counts)/sizeof(*counts); z++) {
        const unsigned n = z == 5 ? T : 2 + z + z/2;
        for (unsigned i = 0; i < n*10; ++i) routes[i] = i%10 + (i%10 < counts[z] ? 0 : 256);
        assert(ds4_gpu_tensor_write(ids, 0, routes, n*10*4));
        for (unsigned down = 0; down < 2; down++) {
            const unsigned width = down ? D : H, cols = down ? H : D, bytes = n*width*4;
            assert(ds4_gpu_m5_project_q8_tensor(&ref, x, model, W, &offset, &width, 1, n, cols) == 1);
            assert(ds4_gpu_tensor_read(ref, 0, a, bytes));
            assert(ds4_gpu_tp_init(0, slab[0], D*4, 0, D*4, row, NULL));
            for (unsigned r = 0; r < 2; r++) {
                assert(ds4_gpu_tensor_fill_f32(slab[r], NAN, n*D));
                assert(ds4_gpu_m5_tp_shared_q8(slab[r], x, plan[r], ids, model, W, offset, n, r, down));
                if (down) assert(ds4_gpu_tensor_write(slab[r], n*(D-L)*4, sample, n*L*4));
            }
            for (unsigned r = 0; r < 2; ++r) {
                assert(ds4_gpu_m5_tp_join(test, routed, slab[0], slab[1], n, width/2, 0, down ? L : 0, plan[r], NULL, NULL, 0));
                assert(ds4_gpu_tensor_read(test, 0, b, bytes) && !memcmp(a, b, bytes));
                if (down) {
                    assert(ds4_gpu_tensor_read(routed, 0, b, n*L*4));
                    for (unsigned i = 0; i < n*L; i++) assert(b[i] == 2*sample[i]);
                }
            }
            ds4_gpu_tp_shutdown();
        }
    }
    for (unsigned r = 0; r < 2; ++r) { ds4_gpu_tensor_free(plan[r]); ds4_gpu_tensor_free(slab[r]); }
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(ref); ds4_gpu_tensor_free(test);
    ds4_gpu_tensor_free(ids); ds4_gpu_tensor_free(routed); ds4_gpu_cleanup();
    free(sample); free(a); free(b); free(model);
    puts("CUDA TP load-balanced shared projections and join: exact PASS");
}

/* The two extra payloads travel in opposite directions. Check the packed
 * offsets as well as the final rows, so complementary layout errors fail. */
static void mixer_exchange(void) {
    enum { T = 16, D = 5632, L = 1536, K = 10, B = T*D*4 };
    assert(ds4_gpu_init());
    unsigned *src = malloc(B), *buf = malloc(B);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(B), *in = ds4_gpu_tensor_alloc(B);
    ds4_gpu_tensor *left = ds4_gpu_tensor_alloc(B), *right = ds4_gpu_tensor_alloc(B);
    ds4_gpu_tensor *first = ds4_gpu_tensor_alloc(T*L*4), *second = ds4_gpu_tensor_alloc(T*K*4);
    assert(src && buf && out && in && left && right && first && second);
    for (unsigned i = 0; i < T*D; ++i) src[i] = 2891336453u*i + 31u;
    assert(ds4_gpu_tensor_write(in, 0, src, B));
    for (unsigned n = 1; n <= T; n *= 2) {
        for (unsigned shift = 0; shift <= 1280; shift += 640) {
            const unsigned p = D/2 + shift, q = D-p;
            assert(ds4_gpu_tensor_write(first, 0, src+13, n*L*4));
            assert(ds4_gpu_tensor_write(second, 0, src+7, n*K*4));
            assert(ds4_gpu_m5_tp_publish(left, in, n, p, first, NULL, L, NULL, 0));
            assert(ds4_gpu_m5_tp_publish(right, in, n, q, first, second, K, NULL, 0));
            assert(ds4_gpu_tensor_read(left, n*p*4, buf, n*L*4) && !memcmp(buf, src+13, n*L*4));
            assert(ds4_gpu_tensor_read(right, n*q*4, buf, 2*n*K*4));
            assert(!memcmp(buf, src+13, n*K*4) && !memcmp(buf+n*K, src+7, n*K*4));
            for (int ids = 0; ids <= 1; ++ids) {
                const unsigned k = ids ? K : L;
                assert(ds4_gpu_tensor_fill_f32(first, 0, T*L));
                assert(ds4_gpu_tensor_fill_f32(second, 0, T*K));
                assert(ds4_gpu_m5_tp_join(out, NULL, left, right, n, D/2, shift, 0, NULL,
                                          first, ids ? second : NULL, k));
                assert(ds4_gpu_tensor_read(out, 0, buf, n*D*4));
                for (unsigned t = 0; t < n; ++t) {
                    assert(!memcmp(buf+t*D, src+t*p, p*4));
                    assert(!memcmp(buf+t*D+p, src+t*q, q*4));
                }
                assert(ds4_gpu_tensor_read(first, 0, buf, n*k*4) && !memcmp(buf, src+13, n*k*4));
                if (ids) assert(ds4_gpu_tensor_read(second, 0, buf, n*K*4) && !memcmp(buf, src+7, n*K*4));
            }
        }
    }
    ds4_gpu_tensor_free(first); ds4_gpu_tensor_free(second);
    ds4_gpu_tensor_free(in); ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(left); ds4_gpu_tensor_free(right);
    free(src); free(buf); ds4_gpu_cleanup();
    puts("CUDA TP mixer rows, latent and route payloads: exact PASS");
}

static void flash_conv_history(void) {
    enum { T = 16, MAX_C = 7680, WEIGHTS = 4*(2560+7680+3840) };
    const unsigned channels[] = {2560, 7680, 3840};
    const uint64_t size = WEIGHTS * sizeof(float), offset = 0;
    const unsigned bytes = 4*T*MAX_C*sizeof(float);
    float *model = malloc(size), *src = malloc(bytes), *ref = malloc(bytes), *got = malloc(bytes);
    assert(model && src && ref && got && ds4_gpu_init());
    for (unsigned i = 0; i < WEIGHTS; ++i) model[i] = ((int)(i*11%41)-20)/53.0f;
    for (unsigned i = 0; i < 4*T*MAX_C; ++i) src[i] = ((int)(i*137%1009)-504)/127.0f;
    assert(ds4_gpu_set_model_map_spans(model, size, &offset, &size, 1, 0));
    assert(ds4_gpu_cache_model_range(model, size, 0, size, "Flash convolution"));
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(bytes);
    assert(x && ds4_gpu_tensor_write(x, 0, src, bytes));
    ds4_m5_tp_conv qkv[3] = {0};
    uint64_t off = 0;
    for (int j = 0; j < 3; ++j) {
        const unsigned row = channels[j]*sizeof(float);
        qkv[j] = (ds4_m5_tp_conv){ds4_gpu_tensor_alloc(T*row), ds4_gpu_tensor_alloc(3*row),
                                  ds4_gpu_tensor_alloc(3*(T-1)*row), x, off};
        assert(qkv[j].out && qkv[j].hist && qkv[j].snap);
        off += 4*row;
    }
    assert(!ds4_gpu_m5_tp_conv4(qkv, model, size, 1));
    assert(!ds4_gpu_m5_tp_conv4(qkv, model, size, T+1));
    for (unsigned n = 2; n <= T; ++n) {
        for (int j = 0; j < 3; ++j)
            assert(ds4_gpu_tensor_write(qkv[j].hist, 0, src+37+j, 3*channels[j]*sizeof(float)));
        assert(ds4_gpu_m5_tp_conv4(qkv, model, size, n));
        for (int j = 0; j < 3; ++j) {
            ds4_m5_tp_conv *p = &qkv[j];
            const unsigned row = channels[j]*sizeof(float);
            const unsigned total = 4*n*row;
            assert(ds4_gpu_tensor_read(p->out, 0, got, n*row));
            assert(ds4_gpu_tensor_read(p->snap, 0, got+n*channels[j], 3*(n-1)*row));
            assert(ds4_gpu_tensor_read(p->hist, 0, got+(4*n-3)*channels[j], 3*row));
            assert(ds4_gpu_tensor_write(p->hist, 0, src+37+j, 3*row));
            assert(ds4_gpu_m5_conv1d_silu_tensor(p->out, p->hist, p->snap, x, model, size,
                                                  p->weight_offset, n, channels[j], 4));
            assert(ds4_gpu_tensor_read(p->out, 0, ref, n*row));
            assert(ds4_gpu_tensor_read(p->snap, 0, ref+n*channels[j], 3*(n-1)*row));
            assert(ds4_gpu_tensor_read(p->hist, 0, ref+(4*n-3)*channels[j], 3*row));
            assert(!memcmp(ref, got, total));
        }
    }
    for (int j = 0; j < 3; ++j) {
        ds4_gpu_tensor_free(qkv[j].out);
        ds4_gpu_tensor_free(qkv[j].hist);
        ds4_gpu_tensor_free(qkv[j].snap);
    }
    ds4_gpu_tensor_free(x); ds4_gpu_cleanup();
    free(model); free(src); free(ref); free(got);
    puts("CUDA TP fused QKV convolution outputs and all prefix histories: exact PASS");
}

int main(void) {
    flash_conv_history();
    mixer_exchange();
    shared_split();
    min_p_candidates();
    flash_projections();
    grouped_q2_decode();
    attention_ranges(32);
    attention_ranges(512);
    attention_head_layout();
    assert(ds4_gpu_init());
    const uint64_t vec = WIDTH * sizeof(float), bytes = ROWS * vec;
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(bytes + vec);
    ds4_gpu_tensor *in = ds4_gpu_tensor_alloc(bytes + vec);
    ds4_gpu_tensor *slab = ds4_gpu_tensor_alloc(2 * vec);
    float *host = malloc((size_t)bytes + vec);
    assert(out && in && slab && host);
    for (uint64_t i = 0; i < bytes / sizeof(float); i++) host[i] = (float)(i % WIDTH);
    assert(ds4_gpu_tensor_write(out, 0, host, bytes));
    assert(ds4_gpu_tensor_write(slab, 0, host, vec));
    assert(!ds4_gpu_tp_gate_encode(0, 0));
    for (unsigned cycle = 0; cycle < 2; cycle++) {
        gate_test t = {.slab = slab, .host = host};
        assert(!ds4_gpu_tp_init(2, slab, vec, 0, vec, row, &t));
        assert(ds4_gpu_tp_init(cycle, slab, vec, 0, vec, row, &t));
        assert(!ds4_gpu_tp_init(cycle, slab, vec, 0, vec, row, &t));
        ds4_gpu_tp_set_batch_exchange(batch);
        ds4_gpu_tp_set_big_exchange(big);
        assert(ds4_gpu_tp_gate_encode(3, 1));
        assert(ds4_gpu_tensor_read(slab, vec, host, vec));
        for (unsigned i = 0; i < WIDTH; i++) assert(host[i] == (float)i + 1);
        assert(ds4_gpu_tp_batch_gate_encode(5, 3));
        const unsigned counts[] = {1, 7, ROWS, 3};
        for (unsigned c = 0; c < sizeof(counts) / sizeof(*counts); c++) {
            const uint64_t used = counts[c] * vec;
            assert(ds4_gpu_tensor_fill_f32(in, -100, (bytes + vec) / sizeof(float)));
            assert(ds4_gpu_tp_big_gate_encode(7, counts[c], out, in, used));
            assert(ds4_gpu_tensor_read(in, 0, host, used + sizeof(float)));
            for (uint64_t i = 0; i < used / sizeof(float); i++)
                assert(host[i] == (float)(i % WIDTH) + 2);
            assert(host[used / sizeof(float)] == -100);
        }
        assert(!ds4_gpu_tp_big_gate_encode(7, 1, out, in, vec - 1));
        assert(!ds4_gpu_tp_big_gate_encode(7, 2, out, in, vec - sizeof(float)));
        t.fail = 1;
        assert(!ds4_gpu_tp_gate_encode(3, 1) && ds4_gpu_tp_failed());
        const unsigned calls = t.calls;
        assert(!ds4_gpu_tp_gate_encode(3, 1));
        assert(!ds4_gpu_tp_batch_gate_encode(5, 3));
        assert(!ds4_gpu_tp_big_gate_encode(7, 1, out, in, vec));
        assert(t.calls == calls);
        ds4_gpu_tp_shutdown();
        assert(!ds4_gpu_tp_failed());
    }
    gate_test final = {.slab = slab, .host = host};
    assert(ds4_gpu_tp_init(0, slab, vec, 0, vec, row, &final));
    ds4_gpu_tp_set_big_exchange(big);
    assert(ds4_gpu_tp_big_gate_encode(7, 1, out, in, vec));
    ds4_gpu_tensor_free(slab); ds4_gpu_tensor_free(in); ds4_gpu_tensor_free(out);
    free(host);
    ds4_gpu_cleanup();
    assert(!ds4_gpu_tp_gate_encode(3, 1));
    puts("CUDA TP row/batch/bulk visibility, canaries, failure and rebind: PASS");
    return 0;
}
