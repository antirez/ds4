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
    const void *bulk;
    uint64_t window;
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
    if (t->bulk) {
        assert((out == t->bulk) == (bytes <= t->window));
        if (out == t->bulk) assert(in == (const char *)out + t->window);
    }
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

/* Check short lists, a long tail, and a token with no local expert.
 * The packed path must ignore the stale partials of nonlocal slots. */
static void grouped_q2_prompt(const void *model, uint64_t size, unsigned H) {
    enum { T = 513, K = 3, E = 21, D = 1536 };
    /* Exercise both sides of the padded 32-token group and the
     * boundary between two groups, including the last sparse down rows. */
    const int lengths[E] = {0, 1, 2, 3, 4, 5, 8, 13, 16, 17, 18,
                            28, 29, 30, 31, 32, 33, 60, 61, 65, T-1};
    int slots[T*E] = {0};
    unsigned slot = 0;
    for (unsigned e = 0; e < E-1; ++e)
        for (int i = 0; i < lengths[e]; ++i) slots[e*T+i] = K * slot++ + 1;
    assert(slot <= T);
    for (int i = 0; i < T-1; ++i) slots[(E-1)*T+i] = K * (T-2-i);
    const uint64_t offsets[] = {0, size/2};
    const uint64_t up = T*K*H*4, down = T*K*D*4;
    float *expected = malloc(up+down), *got = malloc(up+down);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(T*D*4), *h = ds4_gpu_tensor_alloc(up+3*E*H*4);
    ds4_gpu_tensor *part = ds4_gpu_tensor_alloc(down+3*E*D*4);
    ds4_gpu_tensor *lists = ds4_gpu_tensor_alloc(sizeof(slots));
    ds4_gpu_tensor *counts = ds4_gpu_tensor_alloc((3*E + 1 + T*K/16)*sizeof(int));
    assert(expected && got && x && h && part && lists && counts);
    for (unsigned i = 0; i < T*D; ++i) got[i] = ((int)(i*127 % 1859) - 929) / 1234.0f;
    assert(ds4_gpu_tensor_write(x, 0, got, T*D*4));
    assert(ds4_gpu_tensor_write(lists, 0, slots, sizeof(slots)));
    assert(ds4_gpu_tensor_write(counts, 0, lengths, sizeof(lengths)));
    for (int tiled = 0; tiled < 2; ++tiled) {
        if (tiled) assert(ds4_gpu_m5_tp_q2_layout(model, size, offsets, 2, E, D, H, true) == 1);
        assert(ds4_gpu_tensor_fill_f32(h, -17, T*K*H));
        assert(ds4_gpu_tensor_fill_f32(part, -19, T*K*D));
        assert(ds4_gpu_m5_tp_q2_rows(h, x, lists, counts, model, size, 0, E, T, K, D, H, true, 16, tiled));
        assert(ds4_gpu_m5_tp_q2_rows(part, h, lists, counts, model, size, size/2, E, T, K, H, D, false, 0, tiled));
        float *buf = tiled ? got : expected;
        assert(ds4_gpu_tensor_read(h, 0, buf, up));
        assert(ds4_gpu_tensor_read(part, 0, buf+T*K*H, down));
    }
    assert(!memcmp(expected, got, up+down));
    int routes[T*K];
    float weights[T*K];
    for (int i = 0; i < T*K; ++i) routes[i] = -1;
    for (int e = 0; e < E; ++e)
        for (int i = 0; i < lengths[e]; ++i) routes[slots[e*T+i]] = e;
    for (int i = 0; i < T*K; ++i) {
        weights[i] = routes[i] < 0 ? 0.0f : ((i % 23) + 1) / 19.0f;
        if (routes[i] < 0) memset(expected+T*K*H+i*D, 0, D*4);
    }
    ds4_gpu_tensor *ids = ds4_gpu_tensor_alloc(sizeof(routes));
    ds4_gpu_tensor *w = ds4_gpu_tensor_alloc(sizeof(weights));
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(T*D*4);
    assert(ids && w && out);
    assert(ds4_gpu_tensor_write(ids, 0, routes, sizeof(routes)));
    assert(ds4_gpu_tensor_write(w, 0, weights, sizeof(weights)));
    assert(ds4_gpu_tensor_write(part, 0, expected+T*K*H, down));
    assert(ds4_gpu_qwen4_moe_reduce_tensor(out, part, w, NULL, NULL, NULL, NULL, T, K, K, D, 0));
    float *sum = malloc(T*D*4);
    assert(sum && ds4_gpu_tensor_read(out, 0, sum, T*D*4));
    assert(ds4_gpu_tensor_fill_f32(part, NAN, T*K*D));
    assert(ds4_gpu_tensor_fill_f32(out, -17, T*D));
    assert(ds4_gpu_m5_tp_q2_prompt(out, part, h, x, lists, counts, ids, w,
                                   model, size, 0, size/2, E, T, K, D, H, 16));
    assert(ds4_gpu_tensor_read(out, 0, got, T*D*4));
    assert(!memcmp(sum, got, T*D*4));
    assert(ds4_gpu_tensor_read(part, 0, got+T*K*H, down));
    int base = 0;
    for (unsigned e = 0; e < E; ++e) {
        int padded = (lengths[e]+3)&~3;
        if (padded) assert(ds4_gpu_tensor_read(h, base*H*4, got, padded*H*4));
        for (int j = 0; j < lengths[e]; ++j) {
            const int pos = slots[e*T+j];
            assert(!memcmp(expected+T*K*H+pos*D, got+T*K*H+pos*D, D*4));
            for (unsigned r = 0; r < H; ++r)
                assert(!memcmp(got+(j/4*H+r)*4+j%4, expected+pos*H+r, 4));
        }
        for (int j = lengths[e]; j < padded; ++j)
            for (unsigned r = 0; r < H; ++r)
                assert(got[(j/4*H+r)*4+j%4] == 0.0f);
        base += padded;
    }
    if (H == 7168) {
        /* Send two differently sized experts. The last one's input is
         * reversed. Only the original GPU may perform the weighted sum. */
        enum { N = T-1, back = 64 };
        const uint32_t total = lengths[E-2] + lengths[E-1];
        int order[3*N] = {0};
        memcpy(order, slots+(E-1)*T, N*4);
        memcpy(order+N, slots+(E-2)*T, lengths[E-2]*4);
        for (int i = 0; i < N; i++) order[2*N+i] = i;
        ds4_gpu_tensor *idx = ds4_gpu_tensor_alloc(sizeof(order));
        ds4_gpu_tensor *send = ds4_gpu_tensor_alloc(2*DS4_M5_TP_EXPERT_BYTES);
        ds4_gpu_tensor *recv = ds4_gpu_tensor_alloc(back + total*D*4);
        assert(idx && send && recv && ds4_gpu_tensor_write(idx, 0, order, sizeof(order)));
        assert(!ds4_gpu_m5_tp_pack_expert(send, 0, model, size, 0, size/2, E, E));
        for (unsigned j = 0; j < 2; j++) {
            const unsigned e = E-1-j, off = j * DS4_M5_TP_EXPERT_BYTES;
            assert(ds4_gpu_m5_tp_pack_expert(send, off, model, size, 0, size/2, E, e));
            assert(ds4_gpu_m5_tp_guest_expert(recv, back + j*N*D*4, send, off, part, h, x,
                                               idx, counts, N, K, j*N, lengths[e], 16));
        }
        int local[E];
        memcpy(local, lengths, sizeof(local));
        local[E-2] = local[E-1] = 0;
        assert(ds4_gpu_tensor_write(counts, 0, local, sizeof(local)));
        assert(ds4_gpu_tensor_fill_f32(part, NAN, T*K*D));
        assert(ds4_gpu_tensor_fill_f32(out, -17, T*D));
        assert(ds4_gpu_m5_tp_q2_prompt(NULL, part, h, x, lists, counts, ids, w,
                                       model, size, 0, size/2, E, T, K, D, H, 16));
        assert(!ds4_gpu_m5_tp_finish_experts(out, recv, back+16, part, idx, ids, w, T, K, total));
        assert(ds4_gpu_m5_tp_finish_experts(out, recv, back, part, idx, ids, w, T, K, total));
        assert(ds4_gpu_tensor_read(out, 0, got, T*D*4));
        assert(!memcmp(sum, got, T*D*4));
        ds4_gpu_tensor_free(idx); ds4_gpu_tensor_free(send); ds4_gpu_tensor_free(recv);
    }
    free(sum);
    ds4_gpu_tensor_free(ids); ds4_gpu_tensor_free(w); ds4_gpu_tensor_free(out);
    assert(ds4_gpu_m5_tp_q2_layout(model, size, offsets, 2, E, D, H, false) == 1);
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(h); ds4_gpu_tensor_free(part);
    ds4_gpu_tensor_free(lists); ds4_gpu_tensor_free(counts);
    free(expected); free(got);
    puts("CUDA TP Q2_K prompt groups and tails: exact PASS");
}

/* The same expert can occupy different top-k slots in many rows.
 * The grouped verifier must preserve the order of the weighted sum. */
static void grouped_q2_decode(void) {
    enum { T = 16, K = 10, E = 21, D = 1536, H = 7168, BYTES = E * H * (D / 256) * 84 };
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
    for (unsigned i = 0; i < E*H; ++i) {
        /* A few long lists exercise sparse prefill. Keep one dense
         * K lane to force the per-stripe overflow fallback as well. */
        const unsigned e = i/H;
        const bool zero = e == 20 || e == 17 ? i*37 % 101 >= 4 :
                          e == 18 ? i%32 != 3 : i < 128 || (i * 7) % 11 < 5;
        if (zero)
            for (unsigned j = 0; j < D/256; ++j)
                memset(model + (i*(D/256)+j)*84 + 80, 0, 4);
    }
    assert(ds4_gpu_init());
    assert(ds4_gpu_set_model_map_spans(model, size, &offset, &size, 1, 0));
    FILE *fd = tmpfile();
    assert(fd && fwrite(model, 1, size, fd) == size && fflush(fd) == 0);
    assert(ds4_gpu_set_model_fd_for_map(fileno(fd), model));
    assert(ds4_gpu_cache_model_range(model, size, 0, size, "grouped Q2_K"));
    /* Exercise the variable-width kernel and the production Flash shape. */
    grouped_q2_prompt(model, size / H * 512, 512);
    grouped_q2_prompt(model, size, H);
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
    /* A one-row F32 embedding is a plain load/store. Pack a partial
     * batch and check the untouched final down matrix, then every byte
     * of the restored model, including unused codes on zero rows. */
    ds4_gpu_tensor *raw = ds4_gpu_tensor_alloc(size);
    unsigned char *restored = malloc(size);
    const int first = 0;
    const unsigned last = BYTES/E;
    assert(raw && restored && ds4_gpu_tensor_write(ids, 0, &first, sizeof(first)));
    assert(ds4_gpu_m5_tp_q2_layout(model, size, offsets, 2, E-1, D, H, true) == 1);
    assert(ds4_gpu_m5_embed_replicate_tensor(raw, ids, model, size, size-last, 0, 1, last/4, 1, 1));
    assert(ds4_gpu_tensor_read(raw, 0, restored, last) && !memcmp(model+size-last, restored, last));
    assert(ds4_gpu_m5_tp_q2_layout(model, size, offsets, 2, E-1, D, H, false) == 1);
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
    enum { A = 20, B = 398, C = 400, G = 402, N = 4 };
    const uint32_t rows[N] = {A, B, C, G};
    const uint64_t offsets[N] = {2*F, 2*F + A*R, 2*F + (A+B)*R, 2*F + (A+B+C)*R};
    const uint64_t offset = 0, size = 2*F + (A+B+C+G)*R;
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
    /* Small matrix, 1024 distinct scales with one and two blocks
     * in the last word, and 1025 scales requiring the fallback.
     * Include both signed zeros and a subnormal. */
    for (unsigned i = 2*F; i < size; i += 34) {
        const unsigned code = (i - 2*F)/34 % (i < offsets[3] ? 1024 : 1025);
        const uint16_t scale = code < 2 ? code << 15 : code == 2 ? 1 : 0x2100 + code;
        memcpy(model+i, &scale, sizeof(scale));
        for (unsigned j = 0; j < 32; j++) model[i+2+j] = (i*37 + j*71 + i/34) & 255;
    }
    assert(ds4_gpu_set_model_map_spans(model, size, &offset, &size, 1, 0));
    assert(ds4_gpu_cache_model_range(model, size, 0, size, "Flash projections"));
    static float input[T*D], expected[T*E], actual[T*E];
    for (int i = 0; i < T*D; i++) input[i] = (i*17 % 43 - 21) / 31.0f;
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(sizeof(input));
    ds4_gpu_tensor *slab = ds4_gpu_tensor_alloc(2 * sizeof(expected));
    ds4_gpu_tensor *ref = ds4_gpu_tensor_alloc(sizeof(expected));
    ds4_gpu_tensor *out[N];
    for (int i = 0; i < N; i++) out[i] = ds4_gpu_tensor_alloc(sizeof(actual));
    assert(x && ref && slab && out[0] && out[1] && out[2] && out[3]);
    assert(ds4_gpu_tensor_write(x, 0, input, sizeof(input)));
    for (int tp = 0; tp < 2; tp++) {
        if (tp) assert(ds4_gpu_tp_init(0, slab, sizeof(expected), 0, sizeof(expected), row, NULL));
        if (tp) {
            assert(!ds4_gpu_m5_tp_prepare(model, size, 0, 0, D, E-1));
            assert(!ds4_gpu_m5_tp_prepare(model, size, offsets[N-1], 8, D, rows[N-1]+1));
            for (int repeat = 0; repeat < 2; repeat++) {
                assert(ds4_gpu_m5_tp_prepare(model, size, 0, 0, D, E));
                assert(ds4_gpu_m5_tp_prepare(model, size, F, 0, D, E));
                for (int i = 0; i < N; i++)
                    assert(ds4_gpu_m5_tp_prepare(model, size, offsets[i], 8, D, rows[i]));
            }
        }
        ds4_gpu_m5_tp_verify(1, 0);
        for (int t = 1; t <= T; t = t == 8 ? T : t+1) {
            assert(ds4_gpu_m5_project_q8_tensor(out, x, model, size, offsets, rows, N, t, D) == 1);
            for (int i = 0; i < N; i++) {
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
        ds4_gpu_m5_tp_verify(0, 0);
        for (int t = 5; t <= 8; t++) {
            assert(ds4_gpu_m5_project_q8_tensor(out, x, model, size, offsets, rows, N, t, D) == 1);
            for (int i = 0; i < N; i++) {
                const size_t bytes = t * rows[i] * sizeof(float);
                assert(ds4_gpu_matmul_q8_0_tensor(ref, model, size, offsets[i], D, rows[i], x, t));
                assert(ds4_gpu_tensor_read(ref, 0, expected, bytes));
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
            ds4_gpu_m5_tp_verify(1, 0);
            for (int t = 1; t <= T; t = t == 8 ? T : t+1) {
                assert(ds4_gpu_m5_dense_gemv_tensor(out[0], x, model, size, w, 0, t, D, E));
                assert(ds4_gpu_tensor_read(out[0], 0, actual, t*E*sizeof(float)));
                assert(!memcmp(expected, actual, t*E*sizeof(float)));
            }
            ds4_gpu_m5_tp_verify(0, 0);
        }
        if (tp) ds4_gpu_tp_shutdown();
    }
    for (int i = 0; i < N; i++) ds4_gpu_tensor_free(out[i]);
    ds4_gpu_tensor_free(ref); ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(slab);
    ds4_gpu_cleanup();
    free(model);
    puts("CUDA TP Flash projections and router: exact PASS");
}

/* Each eight-code group exercises a different activity mask. The
 * maximum for a Q8 scale can be outside the group, or zero. */
static void flash_dense_down(void) {
    enum { K = 22528, M = 2816, N = 16, W = K/32 * 34*M };
    assert(ds4_gpu_init());
    if (!ds4_gpu_device_is_spark()) { ds4_gpu_cleanup(); return; }
    const uint64_t offset = 0, bytes = W;
    const unsigned rows = M;
    uint8_t *model = malloc(W);
    float *inputs = malloc(N*K*4), *expected = malloc(N*M*4), *got = malloc(N*M*4);
    assert(model && inputs && expected && got);
    for (unsigned i = 0; i < W; i += 34) {
        const uint16_t d = 0x2100 + i % 1024;
        memcpy(model+i, &d, 2);
        for (unsigned j = 0; j < 32; ++j) model[i+2+j] = j%8 ? (i*37 + j*71 + i/34) & 255 : 0;
    }
    for (int t = 0; t < N; ++t) {
        for (int i = 0; i < K; ++i) {
            unsigned mask = (i / 8 + (i % 1024 < 512 ? 0 : t*37)) & 255;
            const float v = ((i*343 + t*143) % 147 - 73) / 17.0f;
            inputs[t*K+i] = (i/32 % 17 && (mask & (1u << (i%8)))) ? v : 0;
        }
    }
    assert(ds4_gpu_set_model_map_spans(model, W, &offset, &bytes, 1, 0));
    assert(ds4_gpu_cache_model_range(model, W, 0, W, "dense Q8"));
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(N*K*4), *y = ds4_gpu_tensor_alloc(N*M*4);
    ds4_gpu_tensor *slab = ds4_gpu_tensor_alloc(2*M*4);
    assert(x && y && slab && ds4_gpu_tensor_write(x, 0, inputs, N*K*4));
    assert(ds4_gpu_m5_project_q8_tensor(&y, x, model, W, &offset, &rows, 1, N, K) == 1);
    assert(ds4_gpu_tensor_read(y, 0, expected, N*M*4));
    assert(ds4_gpu_tp_init(0, slab, M*4, 0, M*4, row, NULL));
    assert(ds4_gpu_m5_tp_prepare(model, W, 0, 8, K, M));
    ds4_gpu_m5_tp_verify(1, 0);
    for (int t = 1; t <= N; t = t == 8 ? N : t+1) {
        assert(ds4_gpu_tensor_fill_f32(y, NAN, t*M));
        assert(ds4_gpu_m5_project_q8_tensor(&y, x, model, W, &offset, &rows, 1, t, K) == 1);
        assert(ds4_gpu_tensor_read(y, 0, got, t*M*4));
        assert(!memcmp(expected, got, t*M*4));
    }
    ds4_gpu_m5_tp_verify(0, 0);
    for (int t = 5; t <= 8; ++t) {
        assert(ds4_gpu_matmul_q8_0_tensor(y, model, W, 0, K, M, x, t));
        assert(ds4_gpu_tensor_read(y, 0, expected, t*M*4));
        assert(ds4_gpu_m5_project_q8_tensor(&y, x, model, W, &offset, &rows, 1, t, K) == 1);
        assert(ds4_gpu_tensor_read(y, 0, got, t*M*4));
        assert(!memcmp(expected, got, t*M*4));
    }
    ds4_gpu_tp_shutdown();
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(y); ds4_gpu_tensor_free(slab);
    ds4_gpu_cleanup();
    free(inputs); free(expected); free(got); free(model);
    puts("CUDA TP dense Q8 down projections: exact PASS");
}

static void flash_prompt_projections(void) {
    assert(ds4_gpu_init());
    if (!ds4_gpu_device_is_spark()) {
        ds4_gpu_cleanup();
        return;
    }
    enum { D = 5632, T = 2048, M = 15360, P = 11, stride = D / 32 * 34, FF = 22528 };
    const uint32_t rows[P] = {2560, 7680, 3840, 40, 120, 1280, 4096, 256, 256, 7168, 5632};
    const uint32_t halves = (1u << 0) | (1u << 1) | (1u << 2) | (1u << 5) | (1u << 6);
    const int tokens[] = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 31, 32, 43, 63, 64, 80, 96, 112,
                          127, 128, 129, 192, 193, 255, 256, 257, 259, 384, 420, 500, 511, 512, 513,
                          1024, 1536, 2048};
    const uint64_t aux = (uint64_t)FF * stride, size = aux + 48 + D*4, offset = 0;
    unsigned char *model = malloc(size);
    float *expected = malloc(T*M*4), *actual = malloc(T*M*2);
    assert(expected && actual && model);
    for (unsigned i = 0; i < D+12; ++i) ((float *)(model+aux))[i] = (int)(i%29)/17.0f - 0.75f;
    for (unsigned i = 0; i < aux; i += 34) {
        const uint16_t scale = 0x2100 + i % 1024;
        memcpy(model+i, &scale, sizeof(scale));
        for (unsigned j = 0; j < 32; ++j) model[i+2+j] = (i*37 + j*71 + i/34) & 255;
    }
    assert(ds4_gpu_set_model_map_spans(model, size, &offset, &size, 1, 0));
    assert(ds4_gpu_cache_model_range(model, size, 0, size, "Flash prompt projections"));
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(T*D*4);
    ds4_gpu_tensor *ref = ds4_gpu_tensor_alloc(T*M*4);
    ds4_gpu_tensor *out[P];
    for (int i = 0; i < P; ++i) {
        out[i] = ds4_gpu_tensor_alloc(T*rows[i]*4);
        assert(out[i]);
    }
    for (int i = 0; i < T*D; ++i) expected[i] = (i*17 % 43 - 21) / 31.0f;
    assert(x && ref && ds4_gpu_tensor_write(x, 0, expected, T*D*4));
    ds4_gpu_tensor *slab = ds4_gpu_tensor_alloc(8192);
    for (int rank = 0; rank < 2; ++rank) {
        assert(slab && ds4_gpu_tp_init(rank, slab, 4096, 0, 4096, row, NULL));
        uint64_t offs[P], base[P];
        for (int i = 0; i < P; ++i) {
            // Different projections need distinct addresses in the pack cache.
            base[i] = i == 1 ? 0 : (uint64_t)(i + 1) * stride;
            offs[i] = base[i] + ((halves & (1u << i)) ? (uint64_t)rank*rows[i]*stride : 0);
        }
        for (unsigned j = 0; j < sizeof(tokens)/sizeof(*tokens); ++j) {
            const int n = tokens[j];
            /* Reuse the activation buffer immediately after the streams
             * rejoin. Both variants must match the original full matrices. */
            const int packed = n == 9 || n == 16 || n == 17 || n == 259 || n == 512;
            if (packed) assert(ds4_gpu_m5_tp_pack_prompt(ref, x, n, D, 0, 0));
            assert(ds4_gpu_m5_prompt_q8(out, packed ? ref : x, model, size, offs, rows,
                                        6, n, D, halves & 63, NULL, packed) == 1);
            assert(ds4_gpu_m5_prompt_q8(out+6, x, model, size, offs+6, rows+6, 3, n, D, halves >> 6, NULL, 0) == 1);
            assert(ds4_gpu_m5_prompt_q8(out+9, x, model, size, offs+9, rows+9, P-9, n, D, 0, NULL, 0) == 1);
            if (n >= 1024) {
                for (int i = 9; i < P; ++i)
                    assert(ds4_gpu_m5_prompt_q8(out+i, x, model, size, offs+i, rows+i, 1, n, D, 0, ref, 0) == 1);
            }
            for (int i = 0; i < P; ++i) {
                const int width = (halves & (1u << i)) ? 2*rows[i] : rows[i];
                const int tile = n % 512 ? n : 512;
                for (int first = 0; first < n; first += tile) {
                    ds4_gpu_tensor *src = ds4_gpu_tensor_view(x, first*D*4, tile*D*4);
                    ds4_gpu_tensor *dst = ds4_gpu_tensor_view(ref, first*width*4, tile*width*4);
                    assert(src && dst && ds4_gpu_matmul_q8_0_tensor(dst, model, size, base[i], D, width, src, tile));
                    ds4_gpu_tensor_free(src);
                    ds4_gpu_tensor_free(dst);
                }
                assert(ds4_gpu_tensor_read(ref, 0, expected, n*width*4));
                assert(ds4_gpu_tensor_read(out[i], 0, actual, n*rows[i]*4));
                for (int t = 0; t < n; ++t)
                    assert(!memcmp(expected + t*width + (offs[i]-base[i])/stride, actual + t*rows[i], rows[i]*4));
            }
        }
        ds4_gpu_tp_shutdown();
    }
    ds4_gpu_tensor_free(slab);

    /* An uneven batch keeps its own MMQ pitch. For a tiled batch also
     * check the worker's input when the first tile stays on the leader. */
    const ds4_m5_tp_mixer mix = {x, aux, aux+16};
    const int counts[] = {17, 129, 259, 511, 512, 513, 2*DS4_M5_TP_PROMPT_ROWS};
    assert(!ds4_gpu_m5_tp_wr_write_read(out[2], ref, x, NULL, model, size,
            aux, aux+16, aux+32, aux+48, 16, 1e-5f, 0.1f, NULL, 0, 0, &mix, 1));
    for (unsigned j = 0; j < sizeof(counts)/sizeof(*counts); j++) {
        const int count = counts[j];
        const int tile = count % DS4_M5_TP_PROMPT_ROWS ? count : (int)DS4_M5_TP_PROMPT_ROWS;
        for (int i = 0; i < 3*count*D; i++) expected[i] = (i*37 % 97 - 48) / 29.0f;
        assert(ds4_gpu_tensor_write(ref, 0, expected, 3*count*D*4));
        for (int q = 0; q < 2; q++)
            assert(ds4_gpu_m5_tp_wr_write_read(out[1+q], ref, x, NULL, model, size,
                    aux, aux+16, aux+32, aux+48, count, 1e-5f, 0.1f, NULL, 0, 0, &mix, q));
        for (int first = 0; first < count; first += tile) {
            const int n = count - first;
            ds4_gpu_tensor *packed = ds4_gpu_tensor_view(out[2], first*DS4_M5_TP_Q8_STRIDE(D), n*D*4);
            assert(packed);
            for (int i = 3; i <= 9; i += 6) {
                assert(ds4_gpu_m5_prompt_q8(&out[i], packed, model, size, &offset, rows+i, 1, n, D, 0, ref, 1) == 1);
                for (int t = first; t < count; t += tile) {
                    ds4_gpu_tensor *src = ds4_gpu_tensor_view(out[1], t*D*4, tile*D*4);
                    assert(src && ds4_gpu_matmul_q8_0_tensor(ref, model, size, 0, D, rows[i], src, tile));
                    ds4_gpu_tensor_free(src);
                    const unsigned length = tile*rows[i]*4;
                    assert(ds4_gpu_tensor_read(ref, 0, expected, length));
                    assert(ds4_gpu_tensor_read(out[i], (t-first)*rows[i]*4, actual, length));
                    assert(!memcmp(expected, actual, length));
                }
            }
            ds4_gpu_tensor_free(packed);
        }
    }
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(ref);
    for (int i = 0; i < P; ++i) ds4_gpu_tensor_free(out[i]);

    /* Mixer, shortcut and FFN products use temporary packed weights. Check
     * both 512-token slices, including the longest reduction at K=22528. */
    const uint32_t shapes[][2] = {{1536, D}, {2560, D}, {D, 1536}, {D, FF}, {7168, D}, {8192, D}, {FF, D}};
    enum { tile = 512, n = 2 * tile };
    x = ds4_gpu_tensor_alloc(n*FF*4);
    ref = ds4_gpu_tensor_alloc(tile*FF*4);
    ds4_gpu_tensor *full = ds4_gpu_tensor_alloc(n*FF*4);
    ds4_gpu_tensor *scratch = ds4_gpu_tensor_alloc(size);
    for (int i = 0; i < n*FF; ++i) expected[i] = (i*23 % 89 - 44) / 37.0f;
    assert(x && ref && full && scratch && ds4_gpu_tensor_write(x, 0, expected, n*FF*4));
    for (unsigned j = 0; j < sizeof(shapes)/sizeof(*shapes); ++j) {
        const uint32_t k = shapes[j][0], m = shapes[j][1];
        assert(ds4_gpu_m5_prompt_q8(&full, x, model, size, &offset, &m, 1, n, k, 0, scratch, 0) == 1);
        for (int first = 0; first < n; first += tile) {
            ds4_gpu_tensor *src = ds4_gpu_tensor_view(x, first*k*4, tile*k*4);
            assert(src && ds4_gpu_matmul_q8_0_tensor(ref, model, size, offset, k, m, src, tile));
            ds4_gpu_tensor_free(src);
            assert(ds4_gpu_tensor_read(ref, 0, expected, tile*m*4));
            assert(ds4_gpu_tensor_read(full, first*m*4, actual, tile*m*4));
            assert(!memcmp(expected, actual, tile*m*4));
        }
    }
    ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(ref);
    ds4_gpu_tensor_free(full); ds4_gpu_tensor_free(scratch);
    ds4_gpu_cleanup();
    free(expected); free(actual); free(model);
    puts("CUDA TP Flash prompt MMQ halves and full shared products: exact PASS");
}

static ds4_gpu_tensor *flash_values(unsigned count, unsigned seed) {
    float *data = malloc(count * sizeof(float));
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(count * sizeof(float));
    assert(data && t);
    for (unsigned i = 0; i < count; ++i) {
        seed = 1664525u * seed + 1013904223u;
        data[i] = ((int)(seed >> 16) - 32768) / 65536.0f;
    }
    assert(ds4_gpu_tensor_write(t, 0, data, count * sizeof(float)));
    free(data);
    return t;
}

/* Each half of a head or FFN exchange must land in the same MMQ block
 * as a projection of the interleaved FP32 rows, including tile two. */
static void flash_packed_rows(unsigned T) {
    const unsigned B = T % DS4_M5_TP_PROMPT_ROWS ? T : DS4_M5_TP_PROMPT_ROWS;
    const unsigned widths[] = {2560, 8192, 7168, 22528};
    for (unsigned i = 0; i < sizeof(widths)/sizeof(*widths); i++) {
        const unsigned D = widths[i], n = T*D, bytes = T*DS4_M5_TP_Q8_STRIDE(D);
        ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(n*4);
        ds4_gpu_tensor *ref = ds4_gpu_tensor_alloc(bytes);
        ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(bytes+4);
        unsigned char *expected = malloc(bytes), *actual = malloc(bytes);
        float guard = 17.0f;
        assert(x && ref && out && expected && actual);
        assert(ds4_gpu_tensor_write(out, bytes, &guard, 4));
        const int sqrelu = i >= 2;
        const float clamp = i == 2 ? 0.25f : 0.0f;
        {
            ds4_gpu_tensor *a = flash_values(n/2, 1), *b = flash_values(n/2, 2);
            ds4_gpu_tensor *pa = ds4_gpu_tensor_alloc(bytes/2), *pb = ds4_gpu_tensor_alloc(bytes/2);
            assert(pa && pb && ds4_gpu_m5_tp_join(x, NULL, a, b, T, D/2, 0, 0, NULL, NULL, NULL, 0));
            assert(ds4_gpu_m5_tp_pack_prompt(pa, a, T, D/2, sqrelu, clamp));
            assert(ds4_gpu_m5_tp_pack_prompt(pb, b, T, D/2, sqrelu, clamp));
            assert(ds4_gpu_m5_tp_join(out, NULL, pa, pb, T/B, B*DS4_M5_TP_Q8_STRIDE(D/2)/4,
                                      0, 0, NULL, NULL, NULL, 0));
            ds4_gpu_tensor_free(a); ds4_gpu_tensor_free(b);
            ds4_gpu_tensor_free(pa); ds4_gpu_tensor_free(pb);
        }
        if (sqrelu) assert(ds4_gpu_m5_sqrelu_tensor(x, n, clamp));
        assert(!ds4_gpu_m5_tp_pack_prompt(x, x, T, D, 0, 0));
        assert(!ds4_gpu_m5_tp_pack_prompt(ref, x, 8, D, 0, 0));
        assert(ds4_gpu_m5_tp_pack_prompt(ref, x, T, D, 0, 0));
        assert(ds4_gpu_tensor_read(ref, 0, expected, bytes));
        assert(ds4_gpu_tensor_read(out, 0, actual, bytes));
        assert(!memcmp(expected, actual, bytes));
        assert(ds4_gpu_tensor_read(out, bytes, &guard, 4) && guard == 17.0f);
        free(expected); free(actual);
        ds4_gpu_tensor_free(x); ds4_gpu_tensor_free(ref); ds4_gpu_tensor_free(out);
    }
}

static void flash_packed_prompt(void) {
    assert(ds4_gpu_init());
    if (!ds4_gpu_device_is_spark()) {
        ds4_gpu_cleanup();
        return;
    }
    const unsigned rows[] = {9, 16, 17, 129, 259, 511, 512, 513, 2*DS4_M5_TP_PROMPT_ROWS};
    for (unsigned i = 0; i < sizeof(rows)/sizeof(*rows); i++) flash_packed_rows(rows[i]);
    ds4_gpu_cleanup();
    puts("CUDA TP Flash packed head exchange and SqReLU: exact PASS");
}

/* Compare all index scores, selected positions and attention outputs to
 * the original CUDA paths. Include the two partition boundaries, sparse
 * tails and a flat distribution with more than 2048 equal scores. */
static void flash_attention(void) {
    assert(ds4_gpu_init());
    if (!ds4_gpu_device_is_spark()) {
        ds4_gpu_cleanup();
        return;
    }
    enum { T = 129, C = 16385, K = 2048, H = 8, D = 256, I = 8, J = 128 };
    const unsigned cases[][2] = {{3, 252}, {7, 253}, {16, 2041}, {1, 2374},
                                  {3, 4093}, {3, 4146}, {16, 8192-16}, {2, 8191},
                                  {3, 4096}, {3, 4097}, {4, 2048}, {5, 2048}, {16, 16384-16},
                                  {17, C-17}, {3, C-3}, {32, K-16}, {32, 2176}, {33, 0}, {33, K},
                                  {128, 128}, {128, K-64}, {128, 2714}, {128, 4111},
                                  {128, C-128}, {129, 2176}, {3, 9123}};
    ds4_gpu_tensor *q = flash_values(T*H*D, 1), *k = flash_values(C*D, 2), *v = flash_values(C*D, 3);
    ds4_gpu_tensor *qi = flash_values(T*I*J, 4), *wi = flash_values(T*I, 5), *ki = flash_values(C*J, 6);
    ds4_gpu_tensor *slab = ds4_gpu_tensor_alloc(8192);
    const unsigned bytes = T * H * 8 * 258 * sizeof(float);
    float *ref = malloc(bytes), *got = malloc(bytes), *index_ref = malloc(bytes);
    ds4_gpu_tensor *sel = ds4_gpu_tensor_alloc(T*K*4), *scores = ds4_gpu_tensor_alloc(bytes);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(T*H*D*4);
    assert(slab && ref && got && index_ref && sel && scores && out);
    for (unsigned c = 0; c < sizeof(cases) / sizeof(*cases); ++c) {
        const unsigned n = cases[c][0], pos = cases[c][1];
        const unsigned heads = n == 32 ? 4 : H;
        /* Exercise a partial batch of selection indices as well. */
        const unsigned top = n == T ? K-11 : K;
        const unsigned active = n * (top + heads*D) * sizeof(float);
        float *results[2] = {ref, got};
        const bool tied = n == T || pos == 9123;
        if (tied) assert(ds4_gpu_tensor_fill_f32(wi, 0, T*I));
        ds4_gpu_m5_tp_verify(n > 4 && n <= 16, 0);
        for (int tp = 0; tp < 2; tp++) {
            if (tp) assert(ds4_gpu_tp_init(0, slab, 4096, 0, 4096, row, NULL));
            assert(ds4_gpu_tensor_fill_f32(scores, 0, bytes / 4));
            assert(ds4_gpu_tensor_fill_f32(sel, 0, n*top));
            assert(ds4_gpu_m5_dsa_select_tensor(sel, scores, qi, wi, ki, n, pos, I, J, top));
            assert(ds4_gpu_tensor_read(scores, 0, tp ? got : index_ref, bytes));
            if (tp) assert(!memcmp(index_ref, got, bytes));
            /* A masked first or last item must not drop its valid neighbour. */
            if ((n == 32 || n == 128) && pos > top) {
                const int mask[] = {-1, C};
                assert(ds4_gpu_tensor_write(sel, 0, mask, sizeof(mask)));
                assert(ds4_gpu_tensor_write(sel, (top-2)*4, mask, sizeof(mask)));
            }
            assert(ds4_gpu_m5_attn_nope_mqa_tensor(out, scores, q, k, v, sel, n, pos, heads, 1, D, top));
            assert(ds4_gpu_tensor_read(sel, 0, results[tp], n*top*4));
            assert(ds4_gpu_tensor_read(out, 0, results[tp] + n*top, n*heads*D*4));
            if (tp) ds4_gpu_tp_shutdown();
        }
        assert(!memcmp(ref, got, active));
        if (tied) for (unsigned j = 0; j < n*top; j++) assert(((int *)got)[j] == (int)(j % top));
    }
    /* Compare the sibling to the same token placed directly after its
     * prefix. Cross the sparse cutoff and each radix selection width. */
    ds4_gpu_tensor_free(wi);
    wi = flash_values(T*I, 7);
    assert(ds4_gpu_tp_init(0, slab, 4096, 0, 4096, row, NULL));
    ds4_gpu_tensor *data[] = {q, qi, wi, k, v, ki};
    const unsigned stride[] = {H*D, I*J, I, D, D, J};
    const unsigned forks[][3] = {{K-3, 4, 1}, {K, 3, 1}, {4093, 5, 2}, {8187, 8, 3}, {C-8, 8, 1}};
    for (unsigned j = 0; j < sizeof(forks)/sizeof(*forks); ++j) {
        const unsigned pos = forks[j][0], n = forks[j][1], cut = forks[j][2];
        for (int linear = 0; linear < 2; ++linear) {
            const unsigned rows = linear ? cut+1 : n;
            if (linear) for (int i = 0; i < 6; ++i) {
                const unsigned base = i >= 3 ? pos : 0, step = stride[i]*sizeof(float);
                assert(ds4_gpu_tensor_copy(data[i], (base+cut)*step, data[i], (base+n-1)*step, step));
            }
            ds4_gpu_m5_tp_verify(rows > 4, linear ? 0 : cut);
            assert(ds4_gpu_tensor_fill_f32(sel, 0, rows*K));
            assert(ds4_gpu_m5_dsa_select_tensor(sel, scores, qi, wi, ki, rows, pos, I, J, K));
            assert(ds4_gpu_m5_attn_nope_mqa_tensor(out, scores, q, k, v, sel, rows, pos, H, 1, D, K));
            float *dst = linear ? ref : got;
            assert(ds4_gpu_tensor_read(sel, (rows-1)*K*4, dst, K*4));
            assert(ds4_gpu_tensor_read(out, (rows-1)*H*D*4, dst+K, H*D*4));
        }
        assert(!memcmp(ref, got, (K+H*D)*4));
    }
    ds4_gpu_m5_tp_verify(0, 0);
    ds4_gpu_tp_shutdown();
    ds4_gpu_tensor_free(q); ds4_gpu_tensor_free(k); ds4_gpu_tensor_free(v);
    ds4_gpu_tensor_free(qi); ds4_gpu_tensor_free(wi); ds4_gpu_tensor_free(ki);
    ds4_gpu_tensor_free(scores); ds4_gpu_tensor_free(sel); ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(slab);
    free(ref); free(got); free(index_ref);
    ds4_gpu_cleanup();
    puts("CUDA TP Flash sparse index and grouped attention: exact PASS");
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
    // Make the first two down rows of both ranks look sparse.
    for (unsigned r = 0; r < 2; r++)
        for (unsigned j = 0; j < H*2; j += 8)
            model[(r*1536*H+j)/32*34+2+j%32] = 0;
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
    const unsigned counts[] = {5, 0, 3, 5, 6, 10, 4, 2, 8};
    for (unsigned z = 0; z < sizeof(counts)/sizeof(*counts); z++) {
        const unsigned n = z == 8 ? T : 1 + z;
        for (unsigned i = 0; i < n*10; ++i) routes[i] = i%10 + (i%10 < counts[z] ? 0 : 256);
        /* An odd number of distinct experts must still leave each
         * 32-row Q8 permutation wholly on one side of the split. */
        if (n == 3) routes[10] = 42;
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
    /* The equal halves used by prefill are slices of the wider,
     * overlapping decode ranges. Check both code and scale offsets. */
    for (unsigned down = 0; down < 2; ++down) {
        const unsigned width = down ? D : H, cols = down ? H : D, half = width / 2;
        assert(ds4_gpu_matmul_q8_0_tensor(ref, model, W, offset, cols, width, x, T));
        assert(ds4_gpu_tensor_read(ref, 0, a, T*width*4));
        for (unsigned r = 0; r < 2; ++r) {
            const uint64_t start = (uint64_t)r*half*(cols/32)*34;
            assert(ds4_gpu_tp_init(r, slab[r], D*4, 0, D*4, row, NULL));
            assert(ds4_gpu_m5_prompt_q8(&test, x, model, W, &start, &half, 1, T, cols, 1, NULL, 0) == 1);
            assert(ds4_gpu_tensor_read(test, 0, b, T*half*4));
            for (unsigned t = 0; t < T; ++t)
                assert(!memcmp(a + t*width + r*half, b + t*half, half*4));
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

/* Verification partitions gates and scan results at different heads.
 * Compare the two packed messages with an ordinary unsplit RMSNorm. */
static void flash_gdp_join(void) {
    enum { T = 16, D = 2560, N = T*D, B = N*4 };
    assert(ds4_gpu_init());
    const uint64_t offset = 0, bytes = D*4;
    float w[D];
    for (unsigned i = 0; i < D; ++i) w[i] = 0.5f + (i % 23) / 17.0f;
    assert(ds4_gpu_set_model_map_spans(w, bytes, &offset, &bytes, 1, 0));
    FILE *fd = tmpfile();
    assert(fd && fwrite(w, 1, bytes, fd) == bytes && fflush(fd) == 0);
    assert(ds4_gpu_set_model_fd_for_map(fileno(fd), w));
    assert(ds4_gpu_cache_model_range(w, bytes, 0, bytes, "GDP norm"));
    float *x = malloc(B), *g = malloc(B), *a = malloc(B), *b = malloc(B);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(B), *o = ds4_gpu_tensor_alloc(B);
    ds4_gpu_tensor *gate = ds4_gpu_tensor_alloc(B);
    ds4_gpu_tensor *left = ds4_gpu_tensor_alloc(2*B), *right = ds4_gpu_tensor_alloc(B);
    assert(x && g && a && b && out && o && gate && left && right);
    for (int i = 0; i < N; ++i) {
        x[i] = (i*11 % 61 - 30) / 29.0f;
        g[i] = (i*23 % 97 - 48) / 17.0f;
    }
    assert(ds4_gpu_tensor_write(o, 0, x, B) && ds4_gpu_tensor_write(gate, 0, g, B));
    assert(ds4_gpu_m5_gdp_gated_rms_tensor(out, o, gate, w, bytes, 0, T, 40, 64, 1e-6f));
    assert(ds4_gpu_tensor_read(out, 0, a, B));
    const unsigned shifts[] = {0, 64, 768, 1216};
    for (unsigned j = 0; j < sizeof(shifts)/sizeof(*shifts); ++j) {
        const unsigned p = D/2 + shifts[j], q = D-p;
        for (unsigned n = 2; n <= T; ++n) {
            for (unsigned t = 0; t < n; ++t) {
                memcpy(b+t*p, g+t*D, p*4);
                memcpy(b+n*p+t*q, g+t*D+p, q*4);
            }
            assert(ds4_gpu_tensor_write(left, 0, b, n*p*4));
            assert(ds4_gpu_tensor_write(right, n*D/2*4, b+n*p, n*q*4));
            for (unsigned t = 0; t < n; ++t) {
                memcpy(b+t*D/2, x+t*D, D/2*4);
                memcpy(b+(n+t)*D/2, x+t*D+D/2, D/2*4);
            }
            assert(ds4_gpu_tensor_write(left, n*p*4, b, n*D/2*4));
            assert(ds4_gpu_tensor_write(right, 0, b+n*D/2, n*D/2*4));
            assert(ds4_gpu_tensor_fill_f32(out, NAN, n*D));
            assert(ds4_gpu_m5_tp_gdp_join(out, left, right, w, bytes, 0, n, shifts[j], 1e-6f));
            assert(ds4_gpu_tensor_read(out, 0, b, n*D*4) && !memcmp(a, b, n*D*4));
        }
    }
    assert(!ds4_gpu_m5_tp_gdp_join(out, right, left, w, bytes, 0, T, 768, 1e-6f));
    assert(!ds4_gpu_m5_tp_gdp_join(out, left, right, w, bytes, 0, T, 65, 1e-6f));
    assert(!ds4_gpu_m5_tp_gdp_join(out, left, right, w, bytes, 0, T, 1280, 1e-6f));
    ds4_gpu_tensor_free(out); ds4_gpu_tensor_free(o); ds4_gpu_tensor_free(gate);
    ds4_gpu_tensor_free(left); ds4_gpu_tensor_free(right);
    free(x); free(g); free(a); free(b); ds4_gpu_cleanup(); fclose(fd);
    puts("CUDA TP split GDP gates and normalized join: exact PASS");
}

static void flash_conv_history(void) {
    enum { T = 16, TILE = DS4_M5_TP_PROMPT_ROWS, P = TILE*2+1, MAX_C = 7680, WEIGHTS = 4*(2560+7680+3840) };
    const unsigned channels[] = {2560, 7680, 3840};
    const uint64_t size = WEIGHTS * sizeof(float), offset = 0;
    const unsigned bytes = P*MAX_C*sizeof(float);
    float *model = malloc(size), *src = malloc(bytes), *ref = malloc(bytes), *got = malloc(bytes);
    assert(model && src && ref && got && ds4_gpu_init());
    for (unsigned i = 0; i < WEIGHTS; ++i) model[i] = ((int)(i*11%41)-20)/53.0f;
    for (unsigned i = 0; i < P*MAX_C; ++i) src[i] = ((int)(i*137%1009)-504)/127.0f;
    assert(ds4_gpu_set_model_map_spans(model, size, &offset, &size, 1, 0));
    assert(ds4_gpu_cache_model_range(model, size, 0, size, "Flash convolution"));
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(bytes);
    assert(x && ds4_gpu_tensor_write(x, 0, src, bytes));
    ds4_m5_tp_conv qkv[3] = {0};
    uint64_t off = 0;
    for (int j = 0; j < 3; ++j) {
        const unsigned row = channels[j]*sizeof(float);
        qkv[j] = (ds4_m5_tp_conv){ds4_gpu_tensor_alloc(P*row), ds4_gpu_tensor_alloc(3*row),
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
    /* Use the multi-tile reference, including its rounding of the first
     * two products. Check every output, the final state and all histories. */
    const unsigned state_bytes = 20*128*64*sizeof(float);
    ds4_gpu_tensor *state = ds4_gpu_tensor_alloc(state_bytes);
    ds4_gpu_tensor *out = ds4_gpu_tensor_alloc(P*1280*sizeof(float));
    ds4_gpu_tensor *dec = ds4_gpu_tensor_alloc(P*20*sizeof(float));
    ds4_gpu_tensor *beta = ds4_gpu_tensor_alloc(P*60*sizeof(float));
    ds4_gpu_tensor *snap = ds4_gpu_tensor_alloc(7*state_bytes);
    char *prefix = malloc(2*state_bytes);
    assert(state && out && dec && beta && snap && prefix);
    if (ds4_gpu_device_is_spark()) {
        /* Verify that the last row can start from each saved prefix.
         * The control puts its inputs directly after the same prefix. */
        ds4_gpu_tensor *slab = ds4_gpu_tensor_alloc(8192), *input[3];
        assert(slab && ds4_gpu_tp_init(0, slab, 4096, 0, 4096, row, NULL));
        for (int j = 0; j < 3; ++j) {
            input[j] = ds4_gpu_tensor_alloc(8*channels[j]*4);
            assert(input[j]);
            qkv[j].x = input[j];
        }
        for (unsigned cut = 1; cut <= 3; ++cut) {
            unsigned total = 0;
            for (int linear = 0; linear < 2; ++linear) {
                unsigned n = linear ? cut+1 : 8;
                ds4_gpu_m5_tp_verify(n > 4, linear ? 0 : cut);
                for (int j = 0; j < 3; ++j) {
                    const unsigned stride = channels[j]*4;
                    assert(ds4_gpu_tensor_write(input[j], 0, src, (n-1)*stride));
                    assert(ds4_gpu_tensor_write(input[j], (n-1)*stride, src+7*channels[j], stride));
                    assert(ds4_gpu_tensor_write(qkv[j].hist, 0, src+37+j, 3*stride));
                }
                assert(ds4_gpu_m5_tp_conv4(qkv, model, size, n));
                assert(ds4_gpu_tensor_write(state, 0, src, state_bytes));
                assert(ds4_gpu_tensor_write(dec, 0, src+3, n*20*4));
                assert(ds4_gpu_tensor_write(beta, 0, src+7, n*60*4));
                if (linear) {
                    assert(ds4_gpu_tensor_write(dec, cut*20*4, src+3+7*20, 20*4));
                    assert(ds4_gpu_tensor_write(beta, cut*60*4, src+7+7*60, 60*4));
                }
                assert(ds4_gpu_m5_gdp_scan_tensor(out, state, snap, qkv[0].out, qkv[1].out,
                               qkv[2].out, dec, beta, model, size, 0, 80, n, 20, 20, 128, 64, 3, -4));
                char *dst = (char *)(linear ? ref : got);
                assert(ds4_gpu_tensor_read(state, 0, dst, state_bytes));
                assert(ds4_gpu_tensor_read(out, (n-1)*1280*4, dst+state_bytes, 1280*4));
                total = state_bytes + 1280*4;
                for (int j = 0; j < 3; ++j) {
                    assert(ds4_gpu_tensor_read(qkv[j].hist, 0, dst+total, 3*channels[j]*4));
                    total += 3*channels[j]*4;
                }
            }
            assert(!memcmp(ref, got, total));
        }
        ds4_gpu_m5_tp_verify(0, 0);
        ds4_gpu_tp_shutdown();
        for (int j = 0; j < 3; ++j) {
            qkv[j].x = x;
            ds4_gpu_tensor_free(input[j]);
        }
        ds4_gpu_tensor_free(slab);
    }
    const unsigned cases[] = {17, 24, 33, 53, TILE-1, TILE, TILE+1, 2*TILE, P};
    for (unsigned i = 0; i < sizeof(cases)/sizeof(*cases); ++i) {
        const unsigned n = cases[i];
        const float lower = n >= TILE || i % 2 ? -4 : 0;
        unsigned total = 0;
        for (int fused = 0; fused < 2; ++fused) {
            assert(ds4_gpu_tensor_write(state, 0, src, state_bytes));
            assert(ds4_gpu_tensor_write(dec, 0, src+3, n*20*sizeof(float)));
            assert(ds4_gpu_tensor_write(beta, 0, src+7, n*60*sizeof(float)));
            for (int j = 0; j < 3; ++j) {
                ds4_m5_tp_conv *p = &qkv[j];
                assert(ds4_gpu_tensor_write(p->hist, 0, src+37+j, 3*channels[j]*sizeof(float)));
                if (!fused) assert(ds4_gpu_m5_conv1d_silu_tensor(p->out, p->hist, NULL, x,
                                   model, size, p->weight_offset, n, channels[j], 4));
            }
            if (fused) {
                if (n == P)
                    assert(!ds4_gpu_m5_tp_prompt_gdp(qkv, out, state, dec, dec, beta, model, size, 0, 80, n, lower));
                assert(ds4_gpu_m5_tp_prompt_gdp(qkv, out, state, n == P ? snap : NULL, dec, beta,
                                                model, size, 0, 80, n, lower));
            } else {
                assert(ds4_gpu_m5_gdp_scan_tensor(out, state, NULL, qkv[0].out, qkv[1].out, qkv[2].out,
                               dec, beta, model, size, 0, 80, n, 20, 20, 128, 64, 3, lower));
            }
            char *dst = (char *)(fused ? got : ref);
            const unsigned data = n*1280*sizeof(float);
            assert(ds4_gpu_tensor_read(out, 0, dst, data));
            assert(ds4_gpu_tensor_read(state, 0, dst+data, state_bytes));
            total = data + state_bytes;
            for (int j = 0; j < 3; ++j) {
                unsigned hist = 3*channels[j]*sizeof(float);
                assert(total + hist <= bytes);
                assert(ds4_gpu_tensor_read(qkv[j].hist, 0, dst+total, hist));
                total += hist;
            }
        }
        assert(!memcmp(ref, got, total));
        if (n == TILE || n == 2*TILE)
            memcpy(prefix + (n/TILE-1)*state_bytes, (char *)ref + n*1280*sizeof(float), state_bytes);
    }
    /* A single scan must retain the exact states of the two shorter
     * reference calls as well as their three preceding raw inputs. */
    assert(ds4_gpu_tensor_read(snap, 0, got, 2*state_bytes));
    assert(!memcmp(prefix, got, 2*state_bytes));
    for (unsigned j = 0; j < 3; j++) {
        const unsigned row = channels[j] * sizeof(float);
        assert(ds4_gpu_tensor_read(qkv[j].snap, 0, got, 6*row));
        for (unsigned t = 0; t < 2; t++)
            assert(!memcmp((char *)got + 3*t*row, (char *)src + ((t+1)*TILE-3)*row, 3*row));
    }
    free(prefix);
    ds4_gpu_tensor_free(snap);
    ds4_gpu_tensor_free(state); ds4_gpu_tensor_free(out);
    ds4_gpu_tensor_free(dec); ds4_gpu_tensor_free(beta);
    for (int j = 0; j < 3; ++j) {
        ds4_gpu_tensor_free(qkv[j].out);
        ds4_gpu_tensor_free(qkv[j].hist);
        ds4_gpu_tensor_free(qkv[j].snap);
    }
    ds4_gpu_tensor_free(x); ds4_gpu_cleanup();
    free(model); free(src); free(ref); free(got);
    puts("CUDA TP fused QKV convolution, prompt GDP state and all prefix histories: exact PASS");
}

static void flash_residual(void) {
    enum { T = 133, D = 5632, S = T*D*sizeof(float) };
    const uint64_t size = (2*D+16)*sizeof(float), offset = 0;
    float *src = malloc(4*S), *ref = malloc(5*S), *got = malloc(5*S);
    assert(src && ref && got && ds4_gpu_init());
    for (unsigned i = 0; i < 4*T*D; ++i) src[i] = ((int)(i*137%1009)-504)/127.0f;
    assert(ds4_gpu_set_model_map_spans(src, size, &offset, &size, 1, 0));
    assert(ds4_gpu_cache_model_range(src, size, 0, size, "Flash WR"));
    ds4_gpu_tensor *R = ds4_gpu_tensor_alloc(3*S), *u = ds4_gpu_tensor_alloc(S);
    ds4_gpu_tensor *v = ds4_gpu_tensor_alloc(S+64), *out = ds4_gpu_tensor_alloc(S);
    ds4_gpu_tensor *tail = ds4_gpu_tensor_alloc(S+64);
    ds4_gpu_tensor *rx = ds4_gpu_tensor_alloc(S);
    ds4_gpu_tensor *delta = ds4_gpu_tensor_alloc(S);
    const ds4_m5_tp_mixer mix = {delta, 16, 0};
    assert(R && u && v && out && rx && tail && delta);
    assert(ds4_gpu_tensor_write(u, 0, src+13, S) && ds4_gpu_tensor_write(delta, 0, src+227, S));
    for (int j = 0; j < 3; ++j) {
        ds4_gpu_tensor *add = j ? v : NULL;
        const ds4_m5_tp_mixer *first = j == 2 ? &mix : NULL;
        assert(ds4_gpu_tensor_write(v, 0, src+159, S));
        assert(ds4_gpu_tensor_write(R, 0, src+77, 3*S));
        if (first) {
            /* The deferred mixer leaves R untouched and produces the
             * same normalized input for the FFN as the eager update. */
            assert(ds4_gpu_m5_tp_wr_write_read(out, R, delta, NULL, src, size,
                    16, 0, 32, 48, T, 1e-5f, 0.1f, NULL, 0, 0, first, 0));
            assert(ds4_gpu_tensor_read(R, 0, got, 3*S) && !memcmp(got, src+77, 3*S));
            assert(ds4_gpu_tensor_read(out, 0, got, S));
            assert(ds4_gpu_m5_wr_write_tensor(R, delta, NULL, src, size, 16, 0, T, D, 3, 0.1f));
            assert(ds4_gpu_m5_wr_read_rms_tensor(out, R, src, size, 32, 48, T, D, 3, 1e-5f));
            assert(ds4_gpu_tensor_read(out, 0, ref, S) && !memcmp(got, ref, S));
        }
        assert(ds4_gpu_m5_wr_write_tensor(R, u, add, src, size, 0, 16, T, D, 3, 0.1f));
        assert(ds4_gpu_m5_wr_read_rms_tensor(out, R, src, size, 32, 48, T, D, 3, 1e-5f));
        assert(ds4_gpu_tensor_read(R, 0, ref, 3*S));
        assert(ds4_gpu_tensor_read(out, 0, ref+3*T*D, S));
        const uint64_t sc_read = 48 + D*4, sc_norm = sc_read + 16;
        assert(ds4_gpu_m5_wr_read_rms_tensor(rx, R, src, size, sc_read, sc_norm, T, D, 3, 1e-5f));
        assert(ds4_gpu_tensor_read(rx, 0, ref+4*T*D, S));
        const uint32_t cuts[] = {T, 0, 31, T-1, T};
        for (unsigned i = 0; i < (add ? sizeof(cuts)/sizeof(*cuts) : 1); ++i) {
            const uint32_t off = i ? 64 : 0, cut = cuts[i], n = cut*D;
            ds4_m5_tp_add rows = {v, cut < T ? tail : NULL, cut, off};
            if (cut) assert(ds4_gpu_tensor_write(v, off, src+159, n * sizeof(float)));
            if (cut < T) assert(ds4_gpu_tensor_write(tail, off, src+159+n, S - n * sizeof(float)));
            for (int both = 0; both < 2; ++both) {
                assert(ds4_gpu_tensor_write(R, 0, src+77, 3*S));
                assert(ds4_gpu_tensor_fill_f32(rx, 0, T*D));
                assert(ds4_gpu_m5_tp_wr_write_read(out, R, u, add ? &rows : NULL, src, size,
                        0, 16, 32, 48, T, 1e-5f, 0.1f, both ? rx : NULL, sc_read, sc_norm, first, 0));
                assert(ds4_gpu_tensor_read(R, 0, got, 3*S));
                assert(ds4_gpu_tensor_read(out, 0, got+3*T*D, S));
                if (both) assert(ds4_gpu_tensor_read(rx, 0, got+4*T*D, S));
                assert(!memcmp(ref, got, (4+both)*S));
            }
        }
        const ds4_m5_tp_add bad[] = {{v, NULL, 1, 0}, {v, tail, T+1, 0},
                                    {v, tail, 1, 4}, {v, tail, 0, 80}, {v, tail, T, 80}};
        for (unsigned i = 0; i < sizeof(bad)/sizeof(*bad); ++i)
            assert(!ds4_gpu_m5_tp_wr_write_read(out, R, u, &bad[i], src, size, 0, 16, 32, 48, T,
                    1e-5f, 0.1f, NULL, 0, 0, first, 0));
    }
    const ds4_m5_tp_add all = {v, NULL, T, 0};
    const ds4_m5_tp_mixer bad_mix[] = {{NULL, 16, 0}, {delta, size, 0}, {delta, 16, size}};
    for (unsigned i = 0; i < sizeof(bad_mix)/sizeof(*bad_mix); ++i)
        assert(!ds4_gpu_m5_tp_wr_write_read(out, R, u, &all, src, size, 0, 16, 32, 48, T,
                1e-5f, 0.1f, NULL, 0, 0, &bad_mix[i], 0));
    assert(!ds4_gpu_m5_tp_wr_write_read(out, R, u, NULL, src, size, 0, 16, 32, 48, T,
            1e-5f, 0.1f, NULL, 0, 0, &mix, 0));
    ds4_gpu_tensor_free(delta);
    ds4_gpu_tensor_free(tail);
    ds4_gpu_tensor_free(rx);
    ds4_gpu_tensor_free(R); ds4_gpu_tensor_free(u); ds4_gpu_tensor_free(v); ds4_gpu_tensor_free(out);
    ds4_gpu_cleanup();
    free(src); free(ref); free(got);
    puts("CUDA TP fused wide residual and normalized read: exact PASS");
}

int main(void) {
    flash_packed_prompt();
    flash_attention();
    flash_residual();
    flash_gdp_join();
    flash_conv_history();
    mixer_exchange();
    shared_split();
    min_p_candidates();
    flash_dense_down();
    flash_projections();
    flash_prompt_projections();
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
        assert(!ds4_gpu_tp_set_bulk_slab(slab, 0, vec));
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
    if (ds4_gpu_device_is_spark() && !getenv("DS4_CUDA_DISABLE_TP_HOST_SLAB")) {
        const uint64_t window = 7 * vec;
        ds4_gpu_tensor *mapped = ds4_gpu_tp_slab_alloc(2*window + vec);
        assert(mapped && ds4_gpu_tensor_contents(mapped));
        gate_test t = {.slab = mapped, .host = host, .window = window,
                       .bulk = (const char *)ds4_gpu_tensor_contents(mapped) + vec};
        assert(ds4_gpu_tp_init(0, mapped, vec, 0, vec, row, &t));
        ds4_gpu_tp_set_big_exchange(big);
        assert(!ds4_gpu_tp_set_bulk_slab(mapped, vec, vec));
        assert(!ds4_gpu_tp_set_bulk_slab(mapped, vec, vec+window+1));
        assert(ds4_gpu_tp_set_bulk_slab(mapped, vec, vec+window));
        const unsigned counts[] = {7, ROWS, 3};
        for (unsigned i = 0; i < 3; ++i) {
            const uint64_t used = counts[i]*vec;
            assert(ds4_gpu_tp_big_gate_encode(7, counts[i], out, in, used));
            assert(ds4_gpu_tensor_read(in, 0, host, used));
            for (unsigned j = 0; j < used/4; ++j) assert(host[j] == (float)(j%WIDTH) + 2);
        }
        ds4_gpu_tensor *send = NULL, *recv = NULL;
        assert(!ds4_gpu_tp_bulk_views(window+1, &send, &recv));
        assert(ds4_gpu_tp_bulk_views(window, &send, &recv));
        assert(ds4_gpu_tensor_copy(send, 0, out, 0, window));
        assert(ds4_gpu_tp_mark_ready() && !ds4_gpu_tp_mark_ready());
        assert(ds4_gpu_tensor_fill_f32(in, -1.0f, window/4));
        assert(ds4_gpu_tp_big_gate_encode(7, 7, send, recv, window));
        assert(ds4_gpu_add_tensor(in, send, recv, window/4));
        assert(ds4_gpu_tensor_read(in, 0, host, window));
        for (unsigned j = 0; j < window/4; ++j) assert(host[j] == 2*(float)(j%WIDTH) + 2);
        ds4_gpu_tp_shutdown();
        assert(!ds4_gpu_tp_bulk_views(vec, &send, &recv));
        ds4_gpu_tensor_free(mapped);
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
