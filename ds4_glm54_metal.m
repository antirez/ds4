#define DS4_GLM54
#include "ds4_metal.m"
#include "ds4_glm54.h"
#include "ds4_glm54_vocab.h"

enum { HIDDEN = 6144, HEADS = 64, TOP_K = 2048, WINDOW = 128, LOOP_START = 26, LOOP_END = 54,
       DRAFT = GLM54_LAYERS, BATCH = GLM54_BATCH };
enum {
    X, START, NORM, QA, Q, LOW, KV, ATTN, HEAD, DELTA, GATE, UP, MID, ROUTER, IDS, WEIGHTS, PROBS,
    ROPE, IDX_K, IDX_Q, IDX_W, SCORES, LOGITS, TOKENS, EMBEDDINGS, FINAL, PREV, EH, ZERO, SCRATCH_COUNT
};
static ds4_gpu_tensor *scratch[SCRATCH_COUNT];
static ds4_gpu_tensor *cache[DRAFT + 1], *keys[DRAFT + 1], *selected[DRAFT + 1][BATCH];
static glm54_weights model;
static NSArray<id<MTLBuffer>> *shards;
static id shard_residency;
static NSArray<id<MTLBuffer>> *expert_shards[DRAFT + 1];
static id<MTLBuffer> expert_addresses;
static uint32_t capacity, position, rope_pos, layers;
static bool compact, use_mtp;

enum {
    EMBED, RMS, BF16_MV, PROJECT, PAIR, PANEL, ABSORB, ABSORB_PAIR, ABSORB_PANEL,
    STORE, INDEX, ATTENTION, ROUTE, EXPERT_UP, EXPERT_UP_BATCH, EXPERT_DOWN, EXPERT_DOWN_BATCH, COMBINE,
    BLEND, STORE_Q8, ATTENTION_Q8, INDEX_STORE_Q8, SCORES_Q8, MERGE, KERNELS
};
static const char *const names[KERNELS] = {
    "kernel_glm53_embedding_bf16", "kernel_glm53_vision_rms_bf16", "kernel_glm53_mul_mv_bf16_f32",
    "kernel_glm54_project", "kernel_glm54_project_pair", "kernel_glm54_project_batch",
    "kernel_glm54_absorb", "kernel_glm54_absorb_pair", "kernel_glm54_absorb_batch",
    "kernel_glm54_store", "kernel_glm54_index", "kernel_glm54_attention",
    "kernel_glm_router_select_one", "kernel_glm54_expert_up", "kernel_glm54_expert_up_batch",
    "kernel_glm54_expert_down", "kernel_glm54_expert_down_batch", "kernel_glm54_combine", "kernel_glm54_blend",
    "kernel_glm54_store_q8", "kernel_glm54_attention_q8", "kernel_glm54_index_store_q8", "kernel_glm54_scores_q8",
    "kernel_glm54_merge"
};
static id<MTLComputePipelineState> pipelines[KERNELS];

static qwen4_bind weight(glm54_span span) { return (qwen4_bind){shards[span.shard], span.offset}; }
static qwen4_bind tensor(ds4_gpu_tensor *t) {
    return (qwen4_bind){ds4_gpu_tensor_buffer(t), ds4_gpu_tensor_offset(t)};
}
static qwen4_bind tmp(int i) { return tensor(scratch[i]); }
static qwen4_bind row(int i, uint32_t t, uint32_t width) {
    qwen4_bind b = tmp(i);
    b.off += (uint64_t)t * width * sizeof(float);
    return b;
}

static void encode(int op, uint32_t groups, uint32_t threads, const void *args, size_t bytes,
                   const qwen4_bind *binds, size_t count) {
    id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(g_batch_cb);
    [enc setComputePipelineState:pipelines[op]];
    [enc setBytes:args length:bytes atIndex:0];
    for (size_t i = 0; i < count; i++) [enc setBuffer:binds[i].buf offset:binds[i].off atIndex:i+1];
    if (op == RMS) [enc setThreadgroupMemoryLength:32 atIndex:0];
    if (op == ROUTE) [enc setThreadgroupMemoryLength:GLM54_EXPERTS * 8 atIndex:0];
    if (op == EXPERT_UP || op == EXPERT_UP_BATCH || op == EXPERT_DOWN || op == EXPERT_DOWN_BATCH) {
        const uint32_t il = *(const uint32_t *)args;
        for (id<MTLBuffer> b in expert_shards[il]) [enc useResource:b usage:MTLResourceUsageRead];
    }
    uint32_t height = (op == BF16_MV || op == EMBED) ? ((const uint32_t *)args)[2] : 1;
    [enc dispatchThreadgroups:MTLSizeMake(groups, height, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
}

#define RUN(op, groups, threads, arg, ...) do { \
    const qwen4_bind binds[] = { __VA_ARGS__ }; \
    encode(op, groups, threads, &(arg), sizeof(arg), binds, sizeof(binds)/sizeof(binds[0])); \
} while (0)

static void norm(qwen4_bind out, qwen4_bind in, glm54_span scale, uint32_t width, uint32_t n) {
    struct { uint32_t width, rows; float eps; } args = {width, n, 1e-5f};
    RUN(RMS, n, 256, args, in, weight(scale), out);
}

static void bf16(qwen4_bind out, glm54_span w, qwen4_bind in, uint32_t rows, uint32_t cols, uint32_t n) {
    uint32_t args[] = {cols, rows, n};
    RUN(BF16_MV, rows / 4, 128, args, weight(w), in, out);
}

static void project(int out, glm54_matrix m, int in, uint32_t rows, uint32_t cols, uint32_t mode, uint32_t n) {
    uint32_t args[] = {rows, cols, mode, n};
    const int op = mode == 2 ? (n == 1 ? ABSORB : n == 2 ? ABSORB_PAIR : ABSORB_PANEL)
                             : (n == 1 ? PROJECT : n == 2 ? PAIR : PANEL);
    const uint32_t outputs = mode == 2 ? 4 : n == 1 ? 1 : 2;
    RUN(op, rows * (mode ? HEADS : 1) / (4 * outputs), 128, args,
        weight(m.w), weight(m.scale), tmp(in), tmp(out));
}

static bool index_keys(uint32_t il, uint32_t start, uint32_t angle, uint32_t n, bool kv_only) {
    const glm54_layer *l = &model.layer[il];
    if (capacity <= TOP_K || l->owner != il) return true;
    project(IDX_K, l->idx_k, NORM, 128, HIDDEN, 0, n);
    if (!kv_only && start + n > TOP_K) {
        project(IDX_Q, l->idx_q, QA, 4096, 2048, 0, n);
        bf16(tmp(IDX_W), l->idx_weights, tmp(NORM), 32, HIDDEN, n);
    }
    for (uint32_t t = 0; t < n; t++) {
        uint32_t p = start + t, k[] = {compact ? 0 : p, 1};
        qwen4_bind cs = row(ROPE, angle+t, 64), raw = row(IDX_K, t, 128);
        RUN(INDEX, 1, 32, k, raw, cs, weight(l->idx_norm), weight(l->idx_bias), compact ? raw : tensor(keys[il]));
        if (compact) RUN(INDEX_STORE_Q8, 1, 128, p, raw, tensor(keys[il]));
        if (kv_only || p < TOP_K) continue;
        uint32_t query[] = {0, 0}, visible = p + 1;
        qwen4_bind q = row(IDX_Q, t, 4096), w = row(IDX_W, t, 32);
        RUN(INDEX, 32, 32, query, q, cs, weight(l->idx_norm), weight(l->idx_bias), q);
        if (compact) {
            RUN(SCORES_Q8, (visible+15)/16, 128, visible, q, w, tensor(keys[il]), tmp(SCORES));
        } else {
            ds4_gpu_tensor *qt = ds4_gpu_tensor_view(scratch[IDX_Q], q.off, 4096 * sizeof(float));
            ds4_gpu_tensor *wt = ds4_gpu_tensor_view(scratch[IDX_W], w.off, 32 * sizeof(float));
            bool ok = qt && wt && ds4_gpu_glm_indexer_score_one_tensor(scratch[SCORES], qt, wt,
                            keys[il], visible, 32, 128, 1.0f / 64, false);
            ds4_gpu_tensor_free(qt);
            ds4_gpu_tensor_free(wt);
            if (!ok) return false;
        }
        if (!ds4_gpu_indexer_topk_tensor(selected[il][t], scratch[SCORES], visible, 1, TOP_K)) return false;
    }
    return true;
}

enum { PARTS = 32, PARTIAL_FLOATS = HEADS * PARTS * (512 + 4) };

static void attend(bool q8, uint32_t p, uint32_t cap, bool second, uint32_t heads,
                   qwen4_bind q, qwen4_bind low, qwen4_bind cs, qwen4_bind kv, qwen4_bind ids, qwen4_bind out) {
    const uint32_t parts = p < WINDOW ? 1 : PARTS;
    uint32_t args[] = {p, cap, second, parts};
    // Selection has finished for this layer. Reuse its score buffer for partial sums.
    RUN(q8 ? ATTENTION_Q8 : ATTENTION, heads * parts, 32, args, q, low, cs, kv, ids,
        parts == 1 ? out : tmp(SCORES));
    if (parts > 1) RUN(MERGE, heads, 128, parts, tmp(SCORES), out);
}

static void expert_down(uint32_t il, uint32_t n, qwen4_bind table, qwen4_bind mid, qwen4_bind out) {
    // Attention is done. Short contexts have no partial-sum buffer to reuse.
    if (n >= 3 && scratch[SCORES]) {
        _Static_assert(PARTIAL_FLOATS >= 64 * HIDDEN, "expert output slots must fit in attention scratch");
        const uint32_t width = HIDDEN / 4;
        RUN(EXPERT_DOWN_BATCH, HIDDEN * n, 128, il, table, tmp(IDS), mid, tmp(SCORES));
        RUN(COMBINE, width * n / 128, 128, width, tmp(SCORES), tmp(WEIGHTS), out);
    } else {
        RUN(EXPERT_DOWN, HIDDEN * n / 8, 128, il, table, tmp(IDS), mid, tmp(WEIGHTS), out);
    }
}

static bool layer(uint32_t il, bool second, uint32_t start, uint32_t angle, uint32_t n, bool kv_only) {
    const glm54_layer *l = &model.layer[il];
    norm(tmp(NORM), tmp(X), l->input_norm, HIDDEN, n);
    if (!kv_only) {
        project(QA, l->qa, NORM, 2048, HIDDEN, 0, n);
        norm(tmp(QA), tmp(QA), l->q_norm, 2048, n);
        project(Q, l->qb, QA, HEADS * 256, 2048, 0, n);
        project(LOW, l->kvb, Q, 512, 192, 2, n);
    }
    if (!second && !index_keys(il, start, angle, n, kv_only)) return false;
    project(KV, l->kva, NORM, 576, HIDDEN, 0, n);
    // After the first wrap, later writes to the second bank can evict a key
    // an earlier query still needs. Only Q8 has scratch for multiple split rows.
    const bool together = start + n <= WINDOW || (compact && !second && start >= WINDOW && n > 2);
    for (uint32_t t = 0; t < n; t++) {
        qwen4_bind kv = row(KV, t, 576), cs = row(ROPE, angle+t, 64);
        norm(kv, kv, l->kv_norm, 512, 1);
        uint32_t p = start + t, slot = second ? capacity + p % WINDOW : p;
        RUN(compact ? STORE_Q8 : STORE, 3, 256, slot, kv, cs, tensor(cache[il]));
        if (kv_only || together) continue;
        ds4_gpu_tensor *picks = p < TOP_K ? scratch[IDS] : selected[l->owner][t];
        attend(compact, p, capacity, second, HEADS, row(Q, t, HEADS*256), row(LOW, t, HEADS*512),
               cs, tensor(cache[il]), tensor(picks), row(ATTN, t, HEADS*512));
    }
    if (kv_only) return true;
    if (together) {
        ds4_gpu_tensor *picks = start + n <= TOP_K ? scratch[IDS] : selected[l->owner][0];
        attend(compact, start, capacity, second, HEADS*n, tmp(Q), tmp(LOW), row(ROPE, angle, 64),
               tensor(cache[il]), tensor(picks), tmp(ATTN));
    }
    project(HEAD, l->kvb, ATTN, 256, 512, 1, n);
    project(DELTA, l->out, HEAD, HIDDEN, HEADS * 256, 0, n);
    if (!ds4_gpu_add_tensor(scratch[X], scratch[X], scratch[DELTA], HIDDEN*n)) return false;

    norm(tmp(NORM), tmp(X), l->post_norm, HIDDEN, n);
    const bool routed = il >= 3;
    const uint32_t inner = routed ? 2048 : 12288;
    const bool parallel = routed && shard_residency != nil;
    if (parallel) {
        ds4_gpu_close_batch_encoder();
        g_batch_encoder_concurrent = YES;
    }

    if (routed) bf16(tmp(ROUTER), l->router, tmp(NORM), GLM54_EXPERTS, HIDDEN, n);
    project(GATE, l->shared.gate, NORM, inner, HIDDEN, 0, n);
    project(UP, l->shared.up, NORM, inner, HIDDEN, 0, n);
    if (parallel) [g_batch_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    if (routed) {
        ds4_gpu_glm_router_select_one_args router = {GLM54_EXPERTS, 8, 2.5f, 0};
        RUN(ROUTE, n, GLM54_EXPERTS, router, tmp(ROUTER), weight(l->correction), tmp(IDS), tmp(WEIGHTS), tmp(PROBS));
    }
    if (!ds4_gpu_swiglu_tensor(scratch[MID], scratch[GATE], scratch[UP], inner*n, 0, 1)) return false;
    if (parallel) [g_batch_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    // Attention is finished. Its buffer keeps routed outputs separate from the shared expert's input.
    const qwen4_bind table = {expert_addresses, 0};
    if (routed) RUN(n >= 3 ? EXPERT_UP_BATCH : EXPERT_UP, 2048 * n, 128, il, table, tmp(IDS), tmp(NORM), tmp(ATTN));
    project(DELTA, l->shared.down, MID, HIDDEN, inner, 0, n);
    if (parallel) {
        ds4_gpu_close_batch_encoder();
        g_batch_encoder_concurrent = NO;
    }
    if (routed) expert_down(il, n, table, tmp(ATTN), tmp(DELTA));
    return ds4_gpu_add_tensor(scratch[X], scratch[X], scratch[DELTA], HIDDEN*n);
}

static bool forward(uint32_t n, uint32_t heads, uint32_t save) {
    for (uint32_t i = 0; i < LOOP_START; i++) if (!layer(i, false, position, 1, n, false)) return false;
    for (int pass = 0; pass < 2; pass++) {
        if (!ds4_gpu_tensor_copy(scratch[START], 0, scratch[X], 0, n * HIDDEN * sizeof(float))) return false;
        for (uint32_t i = LOOP_START; i < LOOP_END; i++)
            if (!layer(i, pass != 0, position, 1, n, false)) return false;
        qwen4_bind w = weight(model.gate[pass]), b = weight(model.bias[pass]);
        uint32_t skip[] = {(uint32_t)(w.off % 4) / 2, (uint32_t)(b.off % 4) / 2};
        w.off &= ~3ul; b.off &= ~3ul;
        RUN(BLEND, n, 32, skip, tmp(START), tmp(X), w, b);
    }
    for (uint32_t i = LOOP_END; i < GLM54_LAYERS; i++) if (!layer(i, false, position, 1, n, false)) return false;
    if (heads || save || use_mtp) norm(tmp(FINAL), tmp(X), model.norm, HIDDEN, n);
    if (heads) bf16(tmp(LOGITS), model.output, row(FINAL, n-heads, HIDDEN), GLM54_VOCAB, HIDDEN, heads);
    // Prefill leaves the verifier's second logit row free for the prompt boundary.
    if (save) bf16(row(LOGITS, 1, GLM54_VOCAB), model.output, row(FINAL, save-1, HIDDEN), GLM54_VOCAB, HIDDEN, 1);
    return true;
}

// Pair the previous target readout with the next embedding. The first position masks the embedding.
static bool predict(uint32_t t, bool kv_only) {
    uint32_t p = position + t - 1;
    qwen4_bind prev = t ? row(FINAL, t-1, HIDDEN) : tmp(PREV);
    norm(tmp(EH), p ? row(EMBEDDINGS, t, HIDDEN) : tmp(ZERO), model.enorm, HIDDEN, 1);
    norm(row(EH, 1, HIDDEN), prev, model.hnorm, HIDDEN, 1);
    bf16(tmp(X), model.eh, tmp(EH), HIDDEN, 2*HIDDEN, 1);
    if (!layer(DRAFT, false, p, t, 1, kv_only)) return false;
    if (!kv_only) {
        norm(tmp(NORM), tmp(X), model.draft_norm, HIDDEN, 1);
        bf16(tmp(LOGITS), model.output, tmp(NORM), GLM54_VOCAB, HIDDEN, 1);
    }
    return true;
}

static void angles(float *out, uint32_t base, uint32_t y, uint32_t x) {
    // Interleave axes until their 8/12/12 frequency budgets run out.
    static const uint8_t tail[] = {1,1,2,1,1,2,2,2};
    uint32_t pos[] = {base, base+y, base+x};
    for (int i = 0; i < 32; i++) {
        double theta = pos[i < 24 ? i % 3 : tail[i-24]] * pow(8000000.0, -i / 32.0);
        out[2*i] = cos(theta);
        out[2*i+1] = sin(theta);
    }
}

static void embed(uint32_t offset, uint32_t n, int dst) {
    uint32_t args[] = {HIDDEN, GLM54_VOCAB, n};
    RUN(EMBED, HIDDEN / 256, 256, args, weight(model.embedding), row(TOKENS, offset, 1), row(dst, offset, HIDDEN));
}

int glm54_greedy(const float *v) {
    int best = 0;
    for (int i = 0; i < GLM54_TEXT_TOKENS; i++) {
        if (!isfinite(v[i])) {
            fprintf(stderr, "ds4-glm54: nonfinite logit for token %d\n", i);
            return -1;
        }
        if (v[i] > v[best]) best = i;
    }
    return best;
}

static const float *evaluate(const int *ids, uint32_t n, const ds4_vision_span *images,
                             uint32_t n_images, uint32_t heads, int *accepted, uint32_t save) {
    if (!n || n > BATCH || n > capacity-position) return NULL;
    float *cs = ds4_gpu_tensor_contents(scratch[ROPE]);
    uint32_t next[BATCH+1] = {rope_pos};
    uint32_t overlay = 0;
    int dst = use_mtp ? EMBEDDINGS : X;
    for (uint32_t t = 0; t < n; t++) {
        if ((uint32_t)ids[t] >= GLM54_VOCAB) return NULL;
        uint32_t y = 0, x = 0;
        next[t+1] = next[t]+1;
        for (uint32_t j = 0; j < n_images; j++) {
            const ds4_vision_embedding *e = &images[j].embedding;
            uint32_t k = position+t-images[j].token_start;
            if (k >= e->token_count) continue;
            if (!e->data || ids[t] != 154854 || (uint64_t)e->grid_width*e->grid_height != e->token_count) return NULL;
            y = k / e->grid_width; x = k % e->grid_width;
            uint32_t side = e->grid_width > e->grid_height ? e->grid_width : e->grid_height;
            next[t+1] = next[t] + (k+1 == e->token_count ? side : 0);
            float *v = ds4_gpu_tensor_contents(scratch[dst]);
            memcpy(v + t*HIDDEN, e->data + (uint64_t)k*HIDDEN, HIDDEN*sizeof(float));
            overlay |= 1u << t;
            break;
        }
        angles(cs + (t+1)*64, next[t], y, x);
    }
    memcpy(ds4_gpu_tensor_contents(scratch[TOKENS]), ids, n*sizeof(int));
    if (!ds4_gpu_begin_commands()) return NULL;
    if (!overlay) embed(0, n, dst);
    else for (uint32_t t = 0; t < n; t++) if (!(overlay & (1u << t))) embed(t, 1, dst);
    bool ok = !use_mtp || ds4_gpu_tensor_copy(scratch[X], 0, scratch[EMBEDDINGS], 0, n*HIDDEN*sizeof(float));
    ok = ok && forward(n, heads, save);
    if (use_mtp) {
        for (uint32_t t = position && !accepted ? 0 : 1; t < n && ok; t++) ok = predict(t, true);
    }
    if (!ds4_gpu_end_commands() || !ok) return NULL;
    float *logits = ds4_gpu_tensor_contents(scratch[LOGITS]);
    if (accepted) {
        int first = glm54_greedy(logits);
        if (first < 0) return NULL;
        // A rejected tail is outside the live prefix. Its successor overwrites the same ring slot.
        if (first != ids[1]) n = 1;
        *accepted = n;
        if (n == 2) logits += GLM54_VOCAB;
    }
    if (use_mtp) {
        float *hidden = ds4_gpu_tensor_contents(scratch[FINAL]);
        memcpy(ds4_gpu_tensor_contents(scratch[PREV]), hidden + (n-1)*HIDDEN, HIDDEN*sizeof(float));
        memcpy(cs, cs+n*64, 64*sizeof(float));
    }
    position += n;
    rope_pos = next[n];
    return logits;
}

// The first-pass KV and index rows are append-only. Only the loop windows wrap.
static struct {
    uint32_t pos;
    float logits[GLM54_TEXT_TOKENS], prev[HIDDEN], angle[64];
    uint8_t windows[];
} *saved;

void glm54_forget_prompt(void) {
    if (saved) saved->pos = 0;
}

void glm54_reset(void) {
    position = rope_pos = 0;
    glm54_forget_prompt();
}

uint32_t glm54_prompt_position(void) {
    return saved ? saved->pos : 0;
}

static size_t cache_row_bytes(void) {
    return compact ? 648 : 576 * sizeof(float);
}

static void copy_windows(uint32_t from, uint32_t end, bool restore) {
    const size_t stride = cache_row_bytes();
    while (from < end) {
        const uint32_t slot = from % WINDOW, count = MIN(end - from, WINDOW - slot);
        for (int i = LOOP_START; i < LOOP_END; i++) {
            uint8_t *live = (uint8_t *)ds4_gpu_tensor_contents(cache[i]) + (capacity + slot) * stride;
            uint8_t *copy = saved->windows + ((i - LOOP_START) * WINDOW + slot) * stride;
            if (restore) memcpy(live, copy, count * stride);
            else memcpy(copy, live, count * stride);
        }
        from += count;
    }
}

// Later tokens in the batch can evict rows still visible at the prompt boundary.
static bool begin_prompt(uint32_t start, uint32_t save) {
    if (!saved) {
        saved = malloc(sizeof(*saved) + (LOOP_END - LOOP_START) * WINDOW * cache_row_bytes());
        if (!saved) return false;
    }
    saved->pos = 0;
    const uint32_t end = start + save;
    copy_windows(end > WINDOW ? end - WINDOW : 0, start, false);
    return true;
}

static void finish_prompt(uint32_t start, uint32_t save, const float *logits) {
    copy_windows(start, start + save, false);
    memcpy(saved->logits, logits, sizeof(saved->logits));
    if (use_mtp) {
        const float *hidden = ds4_gpu_tensor_contents(scratch[FINAL]);
        const float *cs = ds4_gpu_tensor_contents(scratch[ROPE]);
        memcpy(saved->prev, hidden + (save-1)*HIDDEN, sizeof(saved->prev));
        memcpy(saved->angle, cs + save*64, sizeof(saved->angle));
    }
    saved->pos = start + save;
}

bool glm54_restore_prompt(uint32_t pos, float *logits) {
    if (!pos || pos >= position || pos != glm54_prompt_position()) return false;
    copy_windows(0, MIN(pos, WINDOW), true);
    if (use_mtp) {
        memcpy(ds4_gpu_tensor_contents(scratch[PREV]), saved->prev, sizeof(saved->prev));
        memcpy(ds4_gpu_tensor_contents(scratch[ROPE]), saved->angle, sizeof(saved->angle));
    }
    memcpy(logits, saved->logits, sizeof(saved->logits));
    position = rope_pos = pos;
    return true;
}

bool glm54_prefill(const int *ids, uint32_t n, const ds4_vision_span *images, uint32_t n_images,
                   uint32_t save, const float **logits) {
    @autoreleasepool {
        const uint32_t start = position;
        if (save && (n_images || save > n || n > BATCH)) return false;
        if (save && !begin_prompt(start, save)) save = 0;
        const uint32_t extra = logits && save == n ? 0 : save;
        const float *result = evaluate(ids, n, images, n_images, logits != NULL, NULL, extra);
        if (result && save) finish_prompt(start, save, extra ? result + GLM54_VOCAB : result);
        if (logits) *logits = result;
        return result != NULL;
    }
}

const float *glm54_step(uint32_t token, bool logits) {
    int id = (int)token;
    @autoreleasepool { return evaluate(&id, 1, NULL, 0, logits, NULL, 0); }
}

int glm54_verify(int first, int *second, const float **logits) {
    @autoreleasepool {
        if (!use_mtp || !position || position >= capacity || (uint32_t)first >= GLM54_VOCAB) return -1;
        if (capacity-position < 2) {
            *logits = glm54_step(first, true);
            return *logits ? 1 : -1;
        }
        memcpy(ds4_gpu_tensor_contents(scratch[TOKENS]), &first, sizeof(first));
        if (!ds4_gpu_begin_commands()) return -1;
        embed(0, 1, EMBEDDINGS);
        bool ok = predict(0, false);
        if (!ds4_gpu_end_commands() || !ok) return -1;
        int id = glm54_greedy(ds4_gpu_tensor_contents(scratch[LOGITS]));
        if (id < 0) return -1;
        if (id == 154820 || id == 154827 || id == 154829) {
            *logits = glm54_step(first, true);
            return *logits ? 1 : -1;
        }
        int pair[] = {first, id}, n = 0;
        *logits = evaluate(pair, 2, NULL, 0, 2, &n, 0);
        if (n == 2) *second = id;
        return *logits ? n : -1;
    }
}

// Keep the weight shards resident across the separate expert encoders in a command buffer.
static id attach_shards(void) {
#if TARGET_OS_OSX
    if (@available(macOS 15.0, *)) {
        if (!ds4_gpu_device_name_contains("M5 Ultra") || g_model_residency_skipped ||
            getenv("DS4_METAL_NO_RESIDENCY") || getenv("DS4_METAL_DISABLE_QUEUE_RESIDENCY_SET") ||
            ![g_queue respondsToSelector:@selector(addResidencySet:)]) return nil;

        MTLResidencySetDescriptor *desc = [[MTLResidencySetDescriptor alloc] init];
        desc.label = @"ds4_glm54_weights";
        desc.initialCapacity = shards.count;
        NSError *error = nil;
        id<MTLResidencySet> set = [g_device newResidencySetWithDescriptor:desc error:&error];
        if (!set) {
            fprintf(stderr, "ds4: GLM-5.4 could not create a Metal residency set: %s. Running experts serially.\n",
                    error.localizedDescription.UTF8String);
            return nil;
        }
        for (id<MTLBuffer> b in shards) [set addAllocation:b];
        [set commit];
        [g_queue addResidencySet:set];
        return set;
    }
#endif
    return nil;
}

static bool prepare_experts(void) {
    expert_addresses = [g_device newBufferWithLength:layers * GLM54_EXPERTS * 6 * sizeof(uint64_t)
                                              options:MTLResourceStorageModeShared];
    if (!expert_addresses) return false;
    shard_residency = attach_shards();
    uint64_t *table = expert_addresses.contents;
    for (uint32_t i = 3; i < layers; i++) {
        NSMutableOrderedSet *resources = shard_residency ? nil : [NSMutableOrderedSet orderedSet];
        for (int e = 0; e < GLM54_EXPERTS; e++) {
            const glm54_ffn *m = &model.layer[i].expert[e];
            glm54_span spans[] = {m->gate.w, m->gate.scale, m->up.w, m->up.scale, m->down.w, m->down.scale};
            for (int j = 0; j < 6; j++) {
                id<MTLBuffer> b = shards[spans[j].shard];
                uint64_t addr = ds4_gpu_buffer_address(b, 0);
                if (!addr) return false;
                table[(i * GLM54_EXPERTS + e) * 6 + j] = addr + spans[j].offset;
                if (resources) [resources addObject:b];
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
        [IDX_K]=128, [IDX_Q]=4096, [IDX_W]=32,
        [SCORES]=MAX(capacity, PARTIAL_FLOATS * (compact ? BATCH : 1)), [LOGITS]=GLM54_VOCAB,
        [TOKENS]=1, [EMBEDDINGS]=HIDDEN, [FINAL]=HIDDEN, [PREV]=HIDDEN, [EH]=2*HIDDEN, [ZERO]=HIDDEN,
    };
    for (int i = 0; i < SCRATCH_COUNT; i++) {
        if (!use_mtp && (i == EMBEDDINGS || i == PREV || i == EH || i == ZERO)) continue;
        if (i == SCORES && capacity <= WINDOW) continue;
        uint32_t n = i == ROPE ? BATCH+1 : i == LOGITS ? 2 : i == SCORES || i >= PREV ? 1 : BATCH;
        scratch[i] = ds4_gpu_tensor_alloc((uint64_t)sizes[i] * n * sizeof(float));
        if (!scratch[i]) return false;
    }
    if (use_mtp) memset(ds4_gpu_tensor_contents(scratch[ZERO]), 0, HIDDEN*sizeof(float));
    for (uint32_t i = 0; i < layers; i++) {
        const uint32_t rows = capacity + (i >= LOOP_START && i < LOOP_END ? WINDOW : 0);
        cache[i] = ds4_gpu_tensor_alloc((uint64_t)rows * cache_row_bytes());
        if (!cache[i]) return false;
        if (capacity > TOP_K && model.layer[i].owner == i) {
            keys[i] = ds4_gpu_tensor_alloc((uint64_t)capacity * (compact ? 144 : 128 * sizeof(float)));
            if (!keys[i]) return false;
            // Row zero also supplies the base address for batched sparse attention.
            const size_t stride = TOP_K * sizeof(uint32_t);
            selected[i][0] = ds4_gpu_tensor_alloc(BATCH * stride);
            if (!selected[i][0]) return false;
            for (int t = 1; t < BATCH; t++) {
                selected[i][t] = ds4_gpu_tensor_view(selected[i][0], t * stride, stride);
                if (!selected[i][t]) return false;
            }
        }
    }
    return prepare_experts();
}

void glm54_close(void) {
    @autoreleasepool {
        for (int i = 0; i < SCRATCH_COUNT; i++) ds4_gpu_tensor_free(scratch[i]);
        for (uint32_t i = 0; i < layers; i++) {
            ds4_gpu_tensor_free(cache[i]);
            ds4_gpu_tensor_free(keys[i]);
            for (int t = 0; t < BATCH; t++) ds4_gpu_tensor_free(selected[i][t]);
            expert_shards[i] = nil;
        }
        memset(scratch, 0, sizeof(scratch));
        memset(cache, 0, sizeof(cache));
        memset(keys, 0, sizeof(keys));
        memset(selected, 0, sizeof(selected));
        capacity = 0;
        free(saved);
        saved = NULL;
        for (int i = 0; i < KERNELS; i++) pipelines[i] = nil;
        expert_addresses = nil;
#if TARGET_OS_OSX
        if (@available(macOS 15.0, *)) {
            if (shard_residency) [g_queue removeResidencySet:shard_residency];
        }
#endif
        shard_residency = nil;
        shards = nil;
        ds4_gpu_cleanup();
    }
}

bool glm54_open(const char *root, uint32_t count, bool mtp) {
    @autoreleasepool {
        if (!count || count > 1048576 || !ds4_gpu_init()) return false;
        glm54_reset();
        capacity = count;
        compact = count > 262144;
        use_mtp = mtp;
        layers = GLM54_LAYERS + mtp;
        for (int i = 0; i < KERNELS; i++) {
            pipelines[i] = ds4_gpu_get_pipeline(names[i]);
            if (!pipelines[i] || pipelines[i].threadExecutionWidth != 32) goto fail;
        }
        shards = glm54_load(g_device, root, &model, mtp);
        if (!shards) goto fail;
        uint64_t rows = (uint64_t)count * layers + (LOOP_END - LOOP_START) * WINDOW;
        uint64_t bytes = rows * cache_row_bytes();
        if (count > TOP_K) bytes += (uint64_t)count * (21 + mtp) * (compact ? 144 : 512);
        fprintf(stderr, "ds4: GLM-5.4 context %u, %s cache %.2f GiB\n", count, compact ? "Q8" : "F32", bytes / 1073741824.);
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
