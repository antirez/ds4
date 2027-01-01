#include "../ds4_glm54_metal.m"
#include <assert.h>
#include "test_glm54_cache.inc"

static void check_projections(void) {
    enum { channels = HEADS * 448, width = HEADS * 512 };
    id<MTLBuffer> codes = [g_device newBufferWithLength:channels * 512 options:MTLResourceStorageModeShared];
    id<MTLBuffer> scales = [g_device newBufferWithLength:(channels + 1) * 4 options:MTLResourceStorageModeShared];
    assert(codes && scales);
    shards = @[codes, scales];
    glm54_matrix m = {{0, 0}, {1, 4}};
    float *scale = (float *)scales.contents + 1;
    uint8_t *w = codes.contents;
    memset(w, 0, channels * 512);
    for (int i = 0; i < channels; i++) {
        scale[i] = (i % 31 + 1) / 32.0f;
        w[i * 512 + (i * 17) % 512] = 0x38; // E4M3 one
    }
    scratch[X] = lc_tensor(BATCH * width * sizeof(float));
    scratch[DELTA] = lc_tensor(BATCH * width * sizeof(float));
    float *x = ds4_gpu_tensor_contents(scratch[X]), *out = ds4_gpu_tensor_contents(scratch[DELTA]);
    for (int i = 0; i < BATCH * width; i++) x[i] = i % 251 + 1;
    for (int n = 1; n <= BATCH; n++) {
        for (int mode = 0; mode <= 2; mode++) {
            const int rows = mode == 2 ? 512 : mode == 1 ? 256 : 128;
            const int heads = mode ? HEADS : 1;
            memset(out, 0xff, BATCH * width * sizeof(float));
            assert(ds4_gpu_begin_commands());
            project(DELTA, m, X, rows, mode == 2 ? 192 : 512, mode, n);
            assert(ds4_gpu_end_commands());
            for (int th = 0; th < n * heads; th++) {
                const int base = th % heads * 448;
                float want[512] = {0};
                for (int j = 0; j < (mode == 2 ? 192 : rows); j++) {
                    int i = base + (mode == 1 ? 192 : 0) + j, k = (i * 17) % 512;
                    if (mode == 2) want[k] += scale[i] * x[th * 256 + j];
                    else want[j] = scale[i] * x[th * 512 + k];
                }
                for (int j = 0; j < rows; j++) assert(out[th * rows + j] == want[j]);
            }
            if (n < BATCH) assert(isnan(out[n * heads * rows]));
        }
    }
    shards = nil;
}

static void check_expert_pairs(void) {
    enum { slots = 64, width = 2048, codes = width * HIDDEN / 2, scales = width * HIDDEN / 32 };
    id<MTLBuffer> data = [g_device newBufferWithLength:codes + scales + slots*4 options:MTLResourceStorageModeShared];
    expert_addresses = [g_device newBufferWithLength:slots * 6 * sizeof(uint64_t) options:MTLResourceStorageModeShared];
    assert(data && expert_addresses);
    shards = @[data];
    shard_residency = attach_shards();
    if (!shard_residency) expert_shards[0] = shards;
    uint8_t *bytes = data.contents;
    for (uint32_t j = 0; j < codes + slots*4; j++) bytes[j] = (j * 17 + j / 19) & 255;
    memset(bytes + codes + slots*4, 120, scales);
    uint64_t *table = expert_addresses.contents, base = ds4_gpu_buffer_address(data, 0);
    for (unsigned i = 0; i < slots; i++) {
        table[6*i] = base + i*4;
        table[6*i+2] = base + (slots-1-i)*4;
        table[6*i+4] = base + i*4;
        table[6*i+1] = table[6*i+3] = table[6*i+5] = base + codes + slots*4;
    }
    ds4_gpu_tensor *input = lc_tensor(8 * HIDDEN * sizeof(float));
    lc_input(ds4_gpu_tensor_contents(input), 8 * HIDDEN, 5);
    const size_t size = slots * width * sizeof(float);
    ds4_gpu_tensor *ref = lc_tensor(size), *batched = lc_tensor(size);
    uint32_t *ids = ds4_gpu_tensor_contents(scratch[IDS]);
    scratch[WEIGHTS] = lc_tensor(slots * sizeof(float));
    float *mix = ds4_gpu_tensor_contents(scratch[WEIGHTS]);
    for (int i = 0; i < slots; i++) mix[i] = 0.3f / (1 + (i*3) % 8);
    const size_t output_bytes = 8 * HIDDEN * sizeof(float);
    ds4_gpu_tensor *expected = lc_tensor(output_bytes), *actual = lc_tensor(output_bytes);
    const uint32_t layer = 0;
    const qwen4_bind weights = {expert_addresses, 0};
    // Include singletons, odd counts and pairs across the two halves of the slot array.
    const uint32_t cases[][2] = {{3, 8}, {4, 32}, {5, 27}, {6, 47}, {7, 8},
                                 {8, 64}, {8, 63}, {8, 27}, {8, 8}};
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); k++) {
        const uint32_t n = cases[k][0], live = n * 8;
        for (uint32_t i = 0; i < live; i++) ids[i] = i % cases[k][1];
        for (uint32_t i = live; i < slots; i++) ids[i] = ids[i - live];
        memset(ds4_gpu_tensor_contents(ref), 0xff, size);
        memset(ds4_gpu_tensor_contents(batched), 0xff, size);
        memset(ds4_gpu_tensor_contents(scratch[SCORES]), 0xff, slots * HIDDEN * sizeof(float));
        memcpy(ds4_gpu_tensor_contents(expected), ds4_gpu_tensor_contents(input), output_bytes);
        memcpy(ds4_gpu_tensor_contents(actual), ds4_gpu_tensor_contents(input), output_bytes);
        assert(ds4_gpu_begin_commands());
        RUN(EXPERT_UP, live * width / 8, 128, layer, weights, tmp(IDS), tensor(input), tensor(ref));
        RUN(EXPERT_UP_BATCH, live * width / 8, 128, layer, weights, tmp(IDS), tensor(input), tensor(batched));
        RUN(EXPERT_DOWN, HIDDEN * n / 8, 128, layer, weights, tmp(IDS), tensor(ref), tmp(WEIGHTS), tensor(expected));
        expert_down(layer, n, weights, tensor(batched), tensor(actual));
        assert(ds4_gpu_end_commands());
        assert(!memcmp(ds4_gpu_tensor_contents(ref), ds4_gpu_tensor_contents(batched), size));
        assert(!memcmp(ds4_gpu_tensor_contents(expected), ds4_gpu_tensor_contents(actual), output_bytes));
    }
    ds4_gpu_tensor_free(expected);
    ds4_gpu_tensor_free(actual);
    ds4_gpu_tensor_free(ref);
    ds4_gpu_tensor_free(batched);
    ds4_gpu_tensor_free(input);
    expert_shards[0] = nil;
    expert_addresses = nil;
}

/* First-pass row zero should drop out at 2049. The second bank wraps at 128. */
static void check_attention(void) {
    const uint32_t cap = TOP_K + 1;
    ds4_gpu_tensor *rows = ds4_gpu_tensor_alloc((cap + WINDOW) * 576ul * sizeof(float));
    assert(rows);
    float *kv = ds4_gpu_tensor_contents(rows);
    memset(kv, 0, (cap + WINDOW) * 576ul * sizeof(float));
    for (uint32_t i = 0; i < cap; i++) kv[576*i] = i ? 1 : 4096;
    uint32_t *ids = ds4_gpu_tensor_contents(scratch[IDS]);
    for (uint32_t i = 0; i < TOP_K; i++) ids[i] = i + 1;
    float *x = ds4_gpu_tensor_contents(scratch[KV]);
    float *cs = ds4_gpu_tensor_contents(scratch[ROPE]);
    cs[0] = 0; cs[1] = 1;
    x[512] = 1;
    float *q = ds4_gpu_tensor_contents(scratch[Q]);
    q[192] = 16 * logf(2);
    for (uint32_t i = 0; i < cap; i++) {
        uint32_t slot = cap + i % WINDOW;
        x[0] = i + 2;
        bool check = i == 0 || i == 126 || i == 127 || i == 128 || i >= TOP_K-1;
        if (!check) {
            kv[576*slot] = x[0];
            kv[576*slot+513] = 1;
            continue;
        }
        assert(ds4_gpu_begin_commands());
        RUN(STORE, 3, 256, slot, tmp(KV), tmp(ROPE), tensor(rows));
        attend(false, i, cap, true, 1, tmp(Q), tmp(LOW), tmp(ROPE), tensor(rows), tmp(IDS), tmp(ATTN));
        assert(ds4_gpu_end_commands());
        double sum = i < TOP_K ? 4096 + i : TOP_K;
        double denom = i < TOP_K ? i + 1 : TOP_K;
        for (uint32_t j = 0; j < WINDOW && j <= i; j++) {
            sum += 2 * (i - j + 2);
            denom += 2;
        }
        float got = *(float *)ds4_gpu_tensor_contents(scratch[ATTN]);
        assert(fabs(got - sum / denom) < 2e-5 * (sum / denom));
    }
    ds4_gpu_tensor_free(rows);
}

static void check_indexer(void) {
    float *x = ds4_gpu_tensor_contents(scratch[IDX_Q]);
    float *cs = ds4_gpu_tensor_contents(scratch[ROPE]);
    x[0] = 2; x[1] = 1; x[69] = 3;
    cs[0] = 0; cs[1] = 1;
    uint32_t args[] = {0, 0};
    assert(ds4_gpu_begin_commands());
    RUN(INDEX, 1, 32, args, tmp(IDX_Q), tmp(ROPE), tmp(KV), tmp(KV), tmp(IDX_Q));
    assert(ds4_gpu_end_commands());
    for (uint32_t i = 0; i < 128; i++) {
        int sign = __builtin_parity(i & 69) ? -1 : 1;
        double want = (-1 + ((i & 32) ? -2 : 2) + 3 * sign) / sqrt(128);
        assert(fabs(x[i] - want) < 1e-6);
    }
}

static void check_saved_prompt(void) {
    capacity = 320;
    scratch[PREV] = lc_tensor(HIDDEN * sizeof(float));
    scratch[FINAL] = lc_tensor(BATCH * HIDDEN * sizeof(float));
    float *prev = ds4_gpu_tensor_contents(scratch[PREV]);
    float *hidden = ds4_gpu_tensor_contents(scratch[FINAL]);
    float *cs = ds4_gpu_tensor_contents(scratch[ROPE]);
    float *scores = calloc(GLM54_TEXT_TOKENS, sizeof(float));
    assert(scores);
    for (int mode = 0; mode < 2; mode++) {
        compact = mode;
        const size_t stride = cache_row_bytes();
        for (int i = LOOP_START; i < LOOP_END; i++)
            cache[i] = lc_tensor((capacity + WINDOW) * stride);
        const uint32_t ends[] = {1, 7, WINDOW-1, WINDOW, WINDOW+1, WINDOW+13};
        for (size_t k = 0; k < sizeof(ends)/sizeof(ends[0]); k++) {
            const uint32_t n = ends[k], save = MIN(n, 5u), start = n - save;
            use_mtp = n > 1;
            scores[GLM54_TEXT_TOKENS-1] = n;
            hidden[save*HIDDEN-1] = n;
            cs[save*64+63] = n;
            const size_t offset = capacity * stride;
            for (int i = LOOP_START; i < LOOP_END; i++)
                memset((uint8_t *)ds4_gpu_tensor_contents(cache[i]) + offset, i, WINDOW * stride);
            assert(begin_prompt(start, save));
            for (int i = LOOP_START; i < LOOP_END; i++) {
                uint8_t *ring = (uint8_t *)ds4_gpu_tensor_contents(cache[i]) + offset;
                for (uint32_t t = start; t < start + BATCH; t++)
                    memset(ring + (t % WINDOW) * stride, t < n ? i+1 : 255, stride);
            }
            finish_prompt(start, save, scores);
            position = rope_pos = n + WINDOW;
            prev[HIDDEN-1] = cs[63] = scores[GLM54_TEXT_TOKENS-1] = 0;
            for (int i = LOOP_START; i < LOOP_END; i++)
                memset(ds4_gpu_tensor_contents(cache[i]), 0, (capacity + WINDOW) * stride);
            assert(!glm54_restore_prompt(n + 1, scores));
            assert(glm54_restore_prompt(n, scores));
            assert(position == n && rope_pos == n && scores[GLM54_TEXT_TOKENS-1] == n);
            if (use_mtp) assert(prev[HIDDEN-1] == n && cs[63] == n);
            for (int i = LOOP_START; i < LOOP_END; i++) {
                uint8_t *ring = (uint8_t *)ds4_gpu_tensor_contents(cache[i]) + offset;
                assert(!ring[-1]);
                for (uint32_t t = n > WINDOW ? n-WINDOW : 0; t < n; t++) {
                    uint8_t *slot = ring + (t % WINDOW) * stride;
                    int want = t < start ? i : i+1;
                    assert(slot[0] == want && slot[stride-1] == want);
                }
            }
            glm54_reset();
            position = n + 1;
            assert(!glm54_restore_prompt(n, scores));
        }
        for (int i = LOOP_START; i < LOOP_END; i++) {
            ds4_gpu_tensor_free(cache[i]);
            cache[i] = NULL;
        }
    }
    free(scores);
}

int main(void) {
    @autoreleasepool {
        assert(ds4_gpu_init());
        for (int i = 0; i < KERNELS; i++) {
            pipelines[i] = ds4_gpu_get_pipeline(names[i]);
            assert(pipelines[i]);
        }
        const int used[] = {KV, Q, LOW, IDX_Q, ROPE, IDS, ATTN};
        for (size_t i = 0; i < sizeof(used)/sizeof(used[0]); i++) {
            scratch[used[i]] = ds4_gpu_tensor_alloc(TOP_K * sizeof(float));
            assert(scratch[used[i]]);
            memset(ds4_gpu_tensor_contents(scratch[used[i]]), 0, TOP_K * sizeof(float));
        }
        float *logits = calloc(GLM54_VOCAB, sizeof(float));
        assert(logits);
        logits[GLM54_VOCAB-1] = 10;
        logits[GLM54_TEXT_TOKENS-1] = 1;
        assert(glm54_greedy(logits) == GLM54_TEXT_TOKENS-1);
        free(logits);
        scratch[SCORES] = lc_tensor(BATCH * PARTIAL_FLOATS * sizeof(float));
        check_projections();
        check_expert_pairs();
        check_attention();
        check_prompt_attention();
        check_indexer();
        check_long_cache();
        check_saved_prompt();
        glm54_close();
        puts("GLM-5.4 Metal: dual-bank attention, index rotation and 1M Q8 cache passed");
    }
}
