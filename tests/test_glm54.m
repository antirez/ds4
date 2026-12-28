#include "../ds4_glm54_metal.m"
#include <assert.h>
#include "test_glm54_cache.inc"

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
        scratch[SCORES] = lc_tensor(PARTIAL_FLOATS * sizeof(float));
        check_attention();
        check_indexer();
        check_long_cache();
        glm54_close();
        puts("GLM-5.4 Metal: dual-bank attention, index rotation and 1M Q8 cache passed");
    }
}
