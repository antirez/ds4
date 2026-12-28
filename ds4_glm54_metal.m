#define DS4_GLM54
#include "ds4_metal.m"
#include "ds4_glm54.h"

enum { HIDDEN = 6144, HEADS = 64, TOP_K = 2048, WINDOW = 128, LOOP_START = 26, LOOP_END = 54 };
enum {
    X, START, NORM, QA, Q, LOW, KV, ATTN, HEAD, DELTA, GATE, UP, MID, ROUTER, IDS, WEIGHTS, PROBS,
    ROPE, IDX_K, IDX_Q, IDX_W, SCORES, LOGITS, SCRATCH_COUNT
};
static ds4_gpu_tensor *scratch[SCRATCH_COUNT];
static ds4_gpu_tensor *cache[GLM54_LAYERS], *keys[GLM54_LAYERS], *selected[GLM54_LAYERS];
static glm54_weights model;
static NSArray<id<MTLBuffer>> *shards;
static NSArray<id<MTLBuffer>> *expert_shards[GLM54_LAYERS];
static id<MTLBuffer> expert_addresses;
static uint32_t capacity, position;

enum {
    EMBED, RMS, BF16_MV, PROJECT, STORE, INDEX, ATTENTION, ROUTE, EXPERT_UP, EXPERT_DOWN, BLEND, KERNELS
};
static const char *const names[KERNELS] = {
    "kernel_glm53_embedding_bf16", "kernel_glm53_vision_rms_bf16", "kernel_glm53_mul_mv_bf16_f32",
    "kernel_glm54_project", "kernel_glm54_store", "kernel_glm54_index", "kernel_glm54_attention",
    "kernel_glm_router_select_one", "kernel_glm54_expert_up", "kernel_glm54_expert_down", "kernel_glm54_blend"
};
static id<MTLComputePipelineState> pipelines[KERNELS];

static qwen4_bind weight(glm54_span span) {
    return (qwen4_bind){shards[span.shard], span.offset};
}

static qwen4_bind tensor(ds4_gpu_tensor *t) {
    return (qwen4_bind){ds4_gpu_tensor_buffer(t), ds4_gpu_tensor_offset(t)};
}

static qwen4_bind tmp(int i) { return tensor(scratch[i]); }

static void encode(int op, uint32_t groups, uint32_t threads, const void *args, size_t bytes,
                   const qwen4_bind *binds, size_t count) {
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(g_batch_cb);
    [enc setComputePipelineState:pipelines[op]];
    [enc setBytes:args length:bytes atIndex:0];
    for (size_t i = 0; i < count; i++) [enc setBuffer:binds[i].buf offset:binds[i].off atIndex:i+1];
    if (op == RMS) [enc setThreadgroupMemoryLength:32 atIndex:0];
    if (op == ROUTE) [enc setThreadgroupMemoryLength:GLM54_EXPERTS * 8 atIndex:0];
    if (op == EXPERT_UP || op == EXPERT_DOWN) {
        const uint32_t il = *(const uint32_t *)args;
        for (id<MTLBuffer> b in expert_shards[il]) [enc useResource:b usage:MTLResourceUsageRead];
    }
    [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

#define RUN(op, groups, threads, arg, ...) do { \
    const qwen4_bind binds[] = { __VA_ARGS__ }; \
    encode(op, groups, threads, &(arg), sizeof(arg), binds, sizeof(binds)/sizeof(binds[0])); \
} while (0)

static void norm(int out, int in, glm54_span scale, uint32_t width) {
    struct { uint32_t width, rows; float eps; } args = {width, 1, 1e-5f};
    RUN(RMS, 1, 256, args, tmp(in), weight(scale), tmp(out));
}

static void bf16(int out, glm54_span w, int in, uint32_t rows) {
    uint32_t args[] = {HIDDEN, rows, 1};
    RUN(BF16_MV, rows / 4, 128, args, weight(w), tmp(in), tmp(out));
}

static void project(int out, glm54_matrix m, int in, uint32_t rows, uint32_t cols, uint32_t mode) {
    uint32_t args[] = {rows, cols, mode};
    RUN(PROJECT, rows * (mode ? HEADS : 1), 32, args, weight(m.w), weight(m.scale), tmp(in), tmp(out));
}

static bool index_keys(uint32_t il, const glm54_layer *l) {
    if (capacity <= TOP_K) return true;
    project(IDX_K, l->idx_k, NORM, 128, HIDDEN, 0);
    uint32_t key[] = {position, 1};
    RUN(INDEX, 1, 32, key, tmp(IDX_K), tmp(ROPE), weight(l->idx_norm), weight(l->idx_bias), tensor(keys[il]));
    if (position < TOP_K) return true;
    project(IDX_Q, l->idx_q, QA, 4096, 2048, 0);
    uint32_t query[] = {0, 0};
    RUN(INDEX, 32, 32, query, tmp(IDX_Q), tmp(ROPE), weight(l->idx_norm), weight(l->idx_bias), tmp(IDX_Q));
    bf16(IDX_W, l->idx_weights, NORM, 32);
    return ds4_gpu_glm_indexer_score_one_tensor(scratch[SCORES], scratch[IDX_Q], scratch[IDX_W],
                keys[il], position + 1, 32, 128, 1.0f / 64, false) &&
           ds4_gpu_indexer_topk_tensor(selected[il], scratch[SCORES], position + 1, 1, TOP_K);
}

static bool layer(uint32_t il, bool second) {
    const glm54_layer *l = &model.layer[il];
    norm(NORM, X, l->input_norm, HIDDEN);
    project(QA, l->qa, NORM, 2048, HIDDEN, 0);
    norm(QA, QA, l->q_norm, 2048);
    if (!second && l->owner == il && !index_keys(il, l)) return false;
    project(Q, l->qb, QA, HEADS * 256, 2048, 0);
    project(LOW, l->kvb, Q, 512, 192, 2);
    project(KV, l->kva, NORM, 576, HIDDEN, 0);
    norm(KV, KV, l->kv_norm, 512);
    uint32_t slot = second ? capacity + position % WINDOW : position;
    RUN(STORE, 3, 256, slot, tmp(KV), tmp(ROPE), tensor(cache[il]));
    uint32_t args[] = {position, capacity, second};
    ds4_gpu_tensor *picks = position < TOP_K ? scratch[IDS] : selected[l->owner];
    RUN(ATTENTION, HEADS, 32, args, tmp(Q), tmp(LOW), tmp(ROPE), tensor(cache[il]), tensor(picks), tmp(ATTN));
    project(HEAD, l->kvb, ATTN, 256, 512, 1);
    project(DELTA, l->out, HEAD, HIDDEN, HEADS * 256, 0);
    if (!ds4_gpu_add_tensor(scratch[X], scratch[X], scratch[DELTA], HIDDEN)) return false;

    norm(NORM, X, l->post_norm, HIDDEN);
    const uint32_t inner = il < 3 ? 12288 : 2048;
    project(GATE, l->shared.gate, NORM, inner, HIDDEN, 0);
    project(UP, l->shared.up, NORM, inner, HIDDEN, 0);
    if (!ds4_gpu_swiglu_tensor(scratch[MID], scratch[GATE], scratch[UP], inner, 0, 1)) return false;
    project(DELTA, l->shared.down, MID, HIDDEN, inner, 0);
    if (il >= 3) {
        bf16(ROUTER, l->router, NORM, GLM54_EXPERTS);
        ds4_gpu_glm_router_select_one_args router = {GLM54_EXPERTS, 8, 2.5f, 0};
        RUN(ROUTE, 1, GLM54_EXPERTS, router, tmp(ROUTER), weight(l->correction), tmp(IDS), tmp(WEIGHTS), tmp(PROBS));
        qwen4_bind table = {expert_addresses, 0};
        RUN(EXPERT_UP, 8 * 2048, 32, il, table, tmp(IDS), tmp(NORM), tmp(MID));
        RUN(EXPERT_DOWN, HIDDEN, 32, il, table, tmp(IDS), tmp(MID), tmp(WEIGHTS), tmp(DELTA));
    }
    return ds4_gpu_add_tensor(scratch[X], scratch[X], scratch[DELTA], HIDDEN);
}

static bool forward(bool logits) {
    uint32_t embed[] = {HIDDEN, GLM54_VOCAB, 1};
    RUN(EMBED, HIDDEN / 256, 256, embed, weight(model.embedding), tmp(IDS), tmp(X));
    for (uint32_t i = 0; i < LOOP_START; i++) if (!layer(i, false)) return false;
    for (int pass = 0; pass < 2; pass++) {
        if (!ds4_gpu_tensor_copy(scratch[START], 0, scratch[X], 0, HIDDEN * sizeof(float))) return false;
        for (uint32_t i = LOOP_START; i < LOOP_END; i++) if (!layer(i, pass != 0)) return false;
        // The two scalar BF16 biases can put the next gate at an odd halfword.
        qwen4_bind w = weight(model.gate[pass]), b = weight(model.bias[pass]);
        uint32_t skip[] = {(uint32_t)(w.off % 4) / 2, (uint32_t)(b.off % 4) / 2};
        w.off &= ~3ul; b.off &= ~3ul;
        RUN(BLEND, 1, 32, skip, tmp(START), tmp(X), w, b);
    }
    for (uint32_t i = LOOP_END; i < GLM54_LAYERS; i++) if (!layer(i, false)) return false;
    if (logits) {
        norm(NORM, X, model.norm, HIDDEN);
        bf16(LOGITS, model.output, NORM, GLM54_VOCAB);
    }
    return true;
}

const float *glm54_step(uint32_t token, bool logits) {
    @autoreleasepool {
        if (position >= capacity || token >= GLM54_VOCAB) return NULL;
        float *angles = ds4_gpu_tensor_contents(scratch[ROPE]);
        for (int i = 0; i < 32; i++) {
            double theta = position * pow(8000000.0, -i / 32.0);
            angles[2*i] = cos(theta);
            angles[2*i+1] = sin(theta);
        }
        memcpy(ds4_gpu_tensor_contents(scratch[IDS]), &token, sizeof(token));
        if (!ds4_gpu_begin_commands()) return NULL;
        bool ok = forward(logits);
        if (!ds4_gpu_end_commands() || !ok) return NULL;
        position++;
        return ds4_gpu_tensor_contents(scratch[logits ? LOGITS : X]);
    }
}

static bool prepare_experts(void) {
    expert_addresses = [g_device newBufferWithLength:GLM54_LAYERS * GLM54_EXPERTS * 6 * sizeof(uint64_t)
                                              options:MTLResourceStorageModeShared];
    if (!expert_addresses) return false;
    uint64_t *table = expert_addresses.contents;
    for (uint32_t i = 3; i < GLM54_LAYERS; i++) {
        NSMutableOrderedSet *resources = [NSMutableOrderedSet orderedSet];
        for (int e = 0; e < GLM54_EXPERTS; e++) {
            const glm54_ffn *m = &model.layer[i].expert[e];
            glm54_span spans[] = {m->gate.w, m->gate.scale, m->up.w, m->up.scale, m->down.w, m->down.scale};
            for (int j = 0; j < 6; j++) {
                id<MTLBuffer> b = shards[spans[j].shard];
                uint64_t addr = ds4_gpu_buffer_address(b, 0);
                if (!addr) return false;
                table[(i * GLM54_EXPERTS + e) * 6 + j] = addr + spans[j].offset;
                [resources addObject:b];
            }
        }
        expert_shards[i] = resources.array;
    }
    return true;
}

static bool allocate_state(void) {
    const uint32_t sizes[SCRATCH_COUNT] = {
        [X]=HIDDEN, [START]=HIDDEN, [NORM]=HIDDEN, [QA]=2048, [Q]=HEADS*256, [LOW]=HEADS*512,
        [KV]=576, [ATTN]=HEADS*512, [HEAD]=HEADS*256, [DELTA]=HIDDEN, [GATE]=12288, [UP]=12288,
        [MID]=8*2048, [ROUTER]=256, [IDS]=8, [WEIGHTS]=8, [PROBS]=256, [ROPE]=64,
        [IDX_K]=128, [IDX_Q]=4096, [IDX_W]=32, [SCORES]=capacity, [LOGITS]=GLM54_VOCAB,
    };
    for (int i = 0; i < SCRATCH_COUNT; i++) {
        scratch[i] = ds4_gpu_tensor_alloc(sizes[i] * sizeof(float));
        if (!scratch[i]) return false;
    }
    for (int i = 0; i < GLM54_LAYERS; i++) {
        const uint32_t rows = capacity + (i >= LOOP_START && i < LOOP_END ? WINDOW : 0);
        cache[i] = ds4_gpu_tensor_alloc((uint64_t)rows * 576 * sizeof(float));
        if (!cache[i]) return false;
        if (capacity > TOP_K && model.layer[i].owner == (uint32_t)i) {
            keys[i] = ds4_gpu_tensor_alloc((uint64_t)capacity * 128 * sizeof(float));
            selected[i] = ds4_gpu_tensor_alloc(TOP_K * sizeof(uint32_t));
            if (!keys[i] || !selected[i]) return false;
        }
    }
    return prepare_experts();
}

void glm54_close(void) {
    @autoreleasepool {
        for (int i = 0; i < SCRATCH_COUNT; i++) ds4_gpu_tensor_free(scratch[i]);
        for (int i = 0; i < GLM54_LAYERS; i++) {
            ds4_gpu_tensor_free(cache[i]);
            ds4_gpu_tensor_free(keys[i]);
            ds4_gpu_tensor_free(selected[i]);
            expert_shards[i] = nil;
        }
        memset(scratch, 0, sizeof(scratch));
        memset(cache, 0, sizeof(cache));
        memset(keys, 0, sizeof(keys));
        memset(selected, 0, sizeof(selected));
        capacity = 0;
        for (int i = 0; i < KERNELS; i++) pipelines[i] = nil;
        expert_addresses = nil;
        shards = nil;
        ds4_gpu_cleanup();
    }
}

bool glm54_open(const char *root, uint32_t count) {
    @autoreleasepool {
        if (!ds4_gpu_init()) return false;
        position = 0;
        capacity = count;
        for (int i = 0; i < KERNELS; i++) {
            pipelines[i] = ds4_gpu_get_pipeline(names[i]);
            if (!pipelines[i] || pipelines[i].threadExecutionWidth != 32) goto fail;
        }
        shards = glm54_load(g_device, root, &model);
        if (!shards) goto fail;
        uint64_t bytes = (uint64_t)count * (GLM54_LAYERS * 576 + 21 * 128) * sizeof(float);
        for (id<MTLBuffer> b in shards) bytes += b.length;
        if (bytes > g_device.recommendedMaxWorkingSetSize) {
            fprintf(stderr, "ds4: GLM-5.4 needs %.2f GiB for model and cache, Metal recommends %.2f GiB\n",
                    bytes / 1073741824., g_device.recommendedMaxWorkingSetSize / 1073741824.);
            goto fail;
        }
        if (!allocate_state()) {
            fprintf(stderr, "ds4: cannot allocate GLM-5.4 Metal state or address the expert weights\n");
            goto fail;
        }
        return true;
    fail:
        glm54_close();
        return false;
    }
}
