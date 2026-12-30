/* Exercise private session bookkeeping without loading a model. The GPU build
 * also runs speculative rollback through the real pooled-indexer kernel. */
#include "../ds4.c"
#include <assert.h>

static void test_vision_prefix(void) {
    ds4_session *s = calloc(1, sizeof(*s));
    assert(s);
    s->checkpoint_valid = true;
    s->checkpoint.len = 100;
    ds4_vision_span images[2] = {
        {.token_start = 100, .embedding = {.token_count = 10, .fingerprint = {1}}},
        {.token_start = 150, .embedding = {.token_count = 10, .fingerprint = {2}}},
    };
    assert(ds4_session_vision_prefix_matches(s, NULL, 0));
    assert(ds4_session_vision_prefix_matches(s, images, 1));
    assert(!ds4_session_vision_state_matches(s, images, 1));
    images[0].token_start = 99;
    assert(!ds4_session_vision_prefix_matches(s, images, 1));
    ds4_vision_identity old = {.token_start = 50, .token_count = 10, .fingerprint = {1}};
    s->checkpoint_images = &old;
    s->checkpoint_image_count = 1;
    images[0].token_start = 50;
    assert(ds4_session_vision_state_matches(s, images, 1));
    assert(ds4_session_vision_prefix_matches(s, images, 2));
    assert(!ds4_session_vision_state_matches(s, images, 2));
    assert(!ds4_session_vision_prefix_matches(s, NULL, 0));
    images[0].embedding.fingerprint[0] ^= 1;
    assert(!ds4_session_vision_prefix_matches(s, images, 2));
    images[0].embedding.fingerprint[0] ^= 1;
    images[0].token_start++;
    assert(!ds4_session_vision_prefix_matches(s, images, 2));
    images[0].token_start--;
    images[0].token_start = 7;
    assert(ds4_session_rebase_vision_state(s, images, 1));
    assert(images[0].token_start == 50);
    images[0].token_start = 7;
    assert(!ds4_session_rebase_vision_state(s, images, 2));
    assert(images[0].token_start == 7);
    images[0].embedding.fingerprint[0] ^= 1;
    assert(!ds4_session_rebase_vision_state(s, images, 1));
    assert(images[0].token_start == 7);
    images[0].embedding.fingerprint[0] ^= 1;
    images[0].embedding.token_count++;
    assert(!ds4_session_rebase_vision_state(s, images, 1));
    images[0].embedding.token_count--;
    images[0].token_start = 50;
    images[1].token_start = 99;
    assert(!ds4_session_vision_prefix_matches(s, images, 2));
    ds4_vision_identity pair[2] = {
        {.token_start = 50, .token_count = 10, .fingerprint = {1}},
        {.token_start = 70, .token_count = 10, .fingerprint = {2}},
    };
    s->checkpoint_images = pair;
    s->checkpoint_image_count = 2;
    images[0].token_start = 7;
    images[1].token_start = 8;
    images[1].embedding.fingerprint[31] ^= 1;
    assert(!ds4_session_rebase_vision_state(s, images, 2));
    assert(images[0].token_start == 7 && images[1].token_start == 8);
    images[1].embedding.fingerprint[31] ^= 1;
    assert(ds4_session_rebase_vision_state(s, images, 2));
    assert(images[0].token_start == 50 && images[1].token_start == 70);
    assert(ds4_session_vision_state_matches(s, images, 2));
    ds4_vision_span swapped[2] = {images[1], images[0]};
    assert(!ds4_session_rebase_vision_state(s, swapped, 2));
    assert(!ds4_session_vision_prefix_matches(s, swapped, 2));
    s->checkpoint_valid = false;
    assert(!ds4_session_vision_prefix_matches(s, images, 2));
    assert(!ds4_session_rebase_vision_state(s, images, 2));
    free(s);
}

/* Fingerprint-prefix reuse: positions may differ (hidden reasoning shifts them
 * and rebase repairs them), appended images are allowed, but a fingerprint or
 * row-count change is never reusable.  This predicate gates the server's live
 * reuse probe, so a mismatch must never look reusable. */
static void test_vision_fingerprint_prefix(void) {
    ds4_session *s = calloc(1, sizeof(*s));
    assert(s);
    s->checkpoint_valid = true;
    s->checkpoint.len = 100;
    ds4_vision_identity ckpt = {.token_start = 50, .token_count = 10,
                                .fingerprint = {1}};
    s->checkpoint_images = &ckpt;
    s->checkpoint_image_count = 1;

    ds4_vision_span images[2] = {
        {.token_start = 50, .embedding = {.token_count = 10, .fingerprint = {1}}},
        {.token_start = 90, .embedding = {.token_count = 10, .fingerprint = {2}}},
    };
    assert(ds4_session_vision_fingerprint_prefix_matches(s, images, 1));
    /* Appended image: allowed, as long as the historical one still matches. */
    assert(ds4_session_vision_fingerprint_prefix_matches(s, images, 2));
    /* Shifted historical position (rebase's job), same identity: still reusable. */
    images[0].token_start = 7;
    assert(ds4_session_vision_fingerprint_prefix_matches(s, images, 1));
    assert(ds4_session_vision_fingerprint_prefix_matches(s, images, 2));
    /* Different pixels: never reusable. */
    images[0].embedding.fingerprint[0] ^= 1;
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, images, 1));
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, images, 2));
    images[0].embedding.fingerprint[0] ^= 1;
    /* Different row count is a different image to the model. */
    images[0].embedding.token_count++;
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, images, 1));
    images[0].embedding.token_count--;
    /* Dropping the historical image (or any image) is not a prefix extension. */
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, NULL, 0));
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, images + 1, 1));
    /* A text-only request cannot reuse an image-conditioned checkpoint. */
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, images, 0));
    /* Invalid checkpoints never match. */
    s->checkpoint_valid = false;
    assert(!ds4_session_vision_fingerprint_prefix_matches(s, images, 2));
    assert(!ds4_session_vision_fingerprint_prefix_matches(NULL, images, 2));
    free(s);
}

static void test_rewind(void) {
    ds4_engine e = { .backend = DS4_BACKEND_CPU };
    ds4_session *s = calloc(1, sizeof(*s));
    assert(s);
    s->engine = &e;
    s->ctx_size = 1024;
    for (int i = 0; i < 260; i++) ds4_tokens_push(&s->checkpoint, i);
    s->checkpoint_valid = true;
    s->mtp_draft_valid = true;
    s->checkpoint_images = calloc(1, sizeof(*s->checkpoint_images));
    assert(s->checkpoint_images);
    s->checkpoint_image_count = 1;
    ds4_vision_identity *images = s->checkpoint_images;

    ds4_session_rewind(s, 260);
    assert(s->checkpoint_valid && s->mtp_draft_valid);
    ds4_session_rewind(s, 300);
    assert(s->checkpoint.len == 260 && s->checkpoint_valid);
    const int boundaries[] = {259, 256, 255, 128, 127, 4, 3, 0};
    for (size_t i = 0; i < sizeof(boundaries) / sizeof(*boundaries); i++) {
        s->checkpoint_valid = true;
        ds4_session_rewind(s, boundaries[i]);
        assert(s->checkpoint.len == boundaries[i]);
        assert(!s->checkpoint_valid && !s->mtp_draft_valid);
        assert(s->checkpoint_images == images && s->checkpoint_image_count == 1);
        assert(ds4_session_common_prefix(s, &s->checkpoint) == 0);
        assert(ds4_session_argmax(s) == -1);
        assert(ds4_session_argmax_excluding(s, 1) == -1);
        assert(ds4_session_argmax_ignoring_eos(s, DS4_THINK_NONE) == -1);
        uint64_t rng = 1;
        assert(ds4_session_sample(s, 1, 0, 1, 0, &rng) == -1);
        char err[256] = "";
        int accepted[2];
        assert(ds4_session_eval(s, 1, err, sizeof(err)) != 0);
        assert(strstr(err, "synchronized checkpoint"));
        assert(ds4_session_eval_speculative(s, 1, 2, -1, 1, 0, 1, 0,
                    &rng, accepted, 2, err, sizeof(err)) == -1);
    }
    ds4_session_rewind(s, -1);
    ds4_session_rewind(NULL, 0);
    ds4_session_free(s);
}

static void test_session_memory(void) {
    const uint64_t gib = UINT64_C(1) << 30;
    ds4_engine e = { .backend = DS4_BACKEND_METAL,
                     .placement_session_count_hint = 4 };
    assert(ds4_engine_glm_graph_budget(&e, 2*gib) == 8*gib);
    e.glm_session_count = 1;
    e.glm_session_graph_bytes = 3*gib;
    assert(ds4_engine_glm_graph_budget(&e, 2*gib) == 9*gib);
    e.glm_session_count = 4;
    e.glm_session_graph_bytes = 8*gib;
    assert(ds4_engine_glm_graph_budget(&e, 3*gib) == 11*gib);
    e.placement_session_count_hint = 0;
    assert(ds4_engine_glm_graph_budget(&e, 3*gib) == 11*gib);
    assert(ds4_engine_glm_graph_budget(&e, UINT64_MAX) == UINT64_MAX);
    e.backend = DS4_BACKEND_CUDA;
    assert(ds4_engine_glm_graph_budget(&e, 3*gib) == 3*gib);

    ds4_session *s = calloc(1, sizeof(*s));
    assert(s);
    e.backend = DS4_BACKEND_CPU;
    s->engine = &e;
    s->glm_reserved_graph_bytes = 2*gib;
    ds4_session_free(s);
    assert(e.glm_session_count == 3 && e.glm_session_graph_bytes == 6*gib);
    e.backend = DS4_BACKEND_METAL;
    e.placement_session_count_hint = 4;
    assert(ds4_engine_glm_graph_budget(&e, 2*gib) == 8*gib);
}

static void test_payload_tokens(void) {
    FILE *fp = tmpfile();
    assert(fp);
    char err[256] = "";
    const uint32_t ids[] = {71, 19, 900, 4};
    for (size_t i = 0; i < 4; i++)
        assert(payload_write_u32(fp, ids[i], err, sizeof(err)) == 0);
    /* Opaque cache bytes are skipped, but the caller's trailer stays unread. */
    for (int i = 0; i < 65539; i++) assert(fputc('x', fp) != EOF);
    const long end = ftell(fp);
    assert(fputs("TRAILER", fp) >= 0);
    rewind(fp);
    ds4_tokens tokens = {0};
    assert(payload_read_tokens_for_rebuild(fp, 4, end,
                                           &tokens, err, sizeof(err)) == 0);
    assert(tokens.len == 4);
    for (int i = 0; i < 4; i++) assert(tokens.v[i] == (int)ids[i]);
    assert(ftell(fp) == end && fgetc(fp) == 'T');
    ds4_tokens_free(&tokens);
    rewind(fp);
    assert(payload_read_tokens_for_rebuild(fp, 4, 15,
                                           &tokens, err, sizeof(err)) != 0);
    assert(ftell(fp) == 0 && tokens.len == 0);
    assert(payload_read_tokens_for_rebuild(fp, 0, end,
                                           &tokens, err, sizeof(err)) != 0);
    rewind(fp);
    assert(payload_write_u32(fp, DS4_N_VOCAB, err, sizeof(err)) == 0);
    rewind(fp);
    assert(payload_read_tokens_for_rebuild(fp, 4, end,
                                           &tokens, err, sizeof(err)) != 0);
    assert(tokens.len == 0);
    rewind(fp);
    assert(payload_write_u32(fp, ids[0], err, sizeof(err)) == 0);
    rewind(fp);
    assert(payload_read_tokens_for_rebuild(fp, 4, end + 8,
                                           &tokens, err, sizeof(err)) != 0);
    ds4_tokens_free(&tokens);
    fclose(fp);
}

/* A tool call can finish on the first token of an accepted Mistral pair.
 * The following tool result must extend that checkpoint directly. */
static void test_m5_tp_gate_schedule(void) {
    const ds4_shape shape = g_ds4_shape;
    const ds4_mistral5_cfg cfg = g_ds4_m5;
    g_ds4_shape = DS4_SHAPE_MISTRAL5_MINI;
    g_ds4_m5 = (ds4_mistral5_cfg){
        .n_blocks = 7,
        .block = {{.mixer = 'M'}, {.ffn = '-'}, {.mixer = 'M'}, {.ffn = '-'},
                  {.mixer = 'M'}, {.mixer = '*', .ffn = 'E'}, {.mixer = 'M', .ffn = 'E'}},
        .gdp_v_head = 2, .gdp_qk_head = 2, .gdp_v_head_dim = 64, .expert_latent_dim = 64,
    };
    ds4_engine e = {.backend = DS4_BACKEND_CUDA};
    uint32_t start, step, count;
    uint64_t mask[DS4_TP_GATE_MASK_WORDS];
    ds4_engine_tp_gate_schedule(&e, &start, &step, &count, mask);
    /* Four GDP mixers and two exchanges for each of the two MoE layers. */
    assert(start == 0 && step == 1 && count == 8 && mask[0] == 0xff);

    /* With replicated mixers the first receive belongs to layer 5, not 0. */
    e.ssd_streaming = true;
    ds4_engine_tp_gate_schedule(&e, &start, &step, &count, mask);
    assert(count == 2 && mask[0] == ((1u << 10) | (1u << 12)));
    for (unsigned i = 1; i < DS4_TP_GATE_MASK_WORDS; i++) assert(!mask[i]);
    g_ds4_m5 = cfg;
    g_ds4_shape = shape;
}

static void test_m5_mtp_rewind(void) {
    const ds4_shape shape = g_ds4_shape;
    const ds4_mistral5_cfg cfg = g_ds4_m5;
    g_ds4_shape = DS4_SHAPE_MISTRAL5_MINI;
    g_ds4_shape.n_nextn_predict = 1;
    g_ds4_m5 = (ds4_mistral5_cfg){
        .n_blocks = 2, .block = {{.mixer = 'M'}, {.mixer = '*'}},
        .gdp_v_head = 1, .gdp_qk_head = 1, .gdp_qk_head_dim = 2,
        .gdp_v_head_dim = 2, .gdp_num_householder = 2, .gdp_conv_kernel = 3,
    };
    ds4_engine e = {.backend = DS4_BACKEND_CPU};
    ds4_session *s = calloc(1, sizeof(*s));
    assert(s);
    s->engine = &e;
    s->ctx_size = 16;
    s->logits = xcalloc(DS4_N_VOCAB, sizeof(float));
    s->m5_verify_logits = xcalloc(2 * DS4_N_VOCAB, sizeof(float));
    s->m5_state_ready = true;
    mistral5_ref_state *st = &s->m5_state;
    mistral5_ref_state_init(st, s->ctx_size);
    for (int i = 0; i < 9; i++) ds4_tokens_push(&s->checkpoint, i);
    s->checkpoint_valid = true;
    s->m5_rewind_end = 9;
    s->m5_rewind_mtp_pos = 2;
    st->mtp_pos = 3;
    st->last_h_prev[0] = 4;
    st->snap_gdp_state[0][0] = 5;
    st->snap_gdp_k_hist[0][0] = 6;
    s->m5_verify_logits[11] = 7;
    s->logits[12] = 8;
    assert(!ds4_session_rewind_speculative(s, 7));
    assert(ds4_session_pos(s) == 9 && ds4_session_argmax(s) == 12);
    ds4_session_rewind(s, 8);
    assert(ds4_session_common_prefix(s, &s->checkpoint) == 8);
    assert(st->mtp_pos == 2 && st->last_h[0] == 4);
    assert(st->gdp_state[0][0] == 5 && st->gdp_k_hist[0][0] == 6);
    assert(ds4_session_argmax(s) == 11);
    ds4_session_snapshot snap = {0};
    char err[192] = {0};
    st->kv_v[1][0] = 9;
    assert(!ds4_session_save_snapshot(s, &snap, err, sizeof(err)));
    st->kv_v[1][0] = 0;
    st->gdp_state[0][0] = 0;
    st->last_h_valid = true;
    s->logits[11] = 0;
    assert(!ds4_session_load_snapshot(s, &snap, err, sizeof(err)));
    assert(st->kv_v[1][0] == 9 && st->gdp_state[0][0] == 5);
    assert(!st->last_h_valid && st->mtp_pos == 0 && ds4_session_argmax(s) == 11);
    ds4_session_snapshot_free(&snap);
    /* A replacement at the same position must not revive the old pair. */
    ds4_tokens_push(&s->checkpoint, 13);
    assert(!ds4_session_rewind_speculative(s, 8));
    ds4_session_rewind(s, 8);
    assert(!ds4_session_checkpoint_valid(s));
    ds4_session_free(s);
    g_ds4_m5 = cfg;
    g_ds4_shape = shape;
}

#ifdef DS4_HAS_MISTRAL5_GPU
static void test_m5_tp_suffix_drafts(void) {
    const ds4_shape saved = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_MISTRAL5_FLASH;
    int tokens[30], block[M5_TP_ROWS], rows;
    ds4_tokens history = {.v = tokens, .len = 30};
    for (int i = 0; i < 23; ++i) tokens[i] = 100 + i;
    memcpy(tokens+23, tokens, 7*sizeof(int));
    block[0] = tokens[7];
    assert(m5_tp_extend_draft(&history, block, 1, M5_TP_ROWS, &rows, 5));
    assert(rows == 16 && !memcmp(block, tokens+7, 16*sizeof(int)));
    for (int cap = 2; cap < M5_TP_ROWS; ++cap) {
        assert(m5_tp_extend_draft(&history, block, 1, cap, &rows, 5));
        assert(rows == (cap < 8 ? cap : 8));
        assert(!memcmp(block, tokens+7, rows*sizeof(int)));
    }
    /* With the PCA proposer a seven-token match enables the larger
     * window. Without it the eight-token threshold still applies. */
    tokens[23] = 999;
    assert(m5_tp_extend_draft(&history, block, 1, 16, &rows, 5));
    assert(rows == 16 && !memcmp(block, tokens+7, 16*sizeof(int)));
    assert(!m5_tp_extend_draft(&history, block, 1, 16, &rows, 8));
    tokens[24] = 999;
    assert(m5_tp_extend_draft(&history, block, 1, 16, &rows, 5));
    assert(rows == 8 && !memcmp(block, tokens+7, 8*sizeof(int)));
    /* A short match can become eligible after two predictions. */
    tokens[27] = 999;
    assert(!m5_tp_extend_draft(&history, block, 1, 16, &rows, 5));
    memcpy(block, tokens+7, 3*sizeof(int));
    assert(m5_tp_extend_draft(&history, block, 3, 16, &rows, 5));
    assert(rows == 8 && !memcmp(block, tokens+7, 8*sizeof(int)));
    tokens[10] = -1;
    assert(!m5_tp_extend_draft(&history, block, 3, 16, &rows, 5));
    history.len = 0;
    assert(!m5_tp_extend_draft(&history, block, 1, 16, &rows, 5));
    g_ds4_shape = saved;
}

/* Only the current prefix may seed the proposal shortlist. The first
 * sample counts toward both the lookback and its bucket's capacity. */
static void test_m5_tp_recent(void) {
    const ds4_shape saved = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_MISTRAL5_FLASH;
    enum { G = DS4_M5_PCA_NOMINEES / 32, R = DS4_M5_PCA_RECENT };
    int32_t ids[R][G], want[R][G];
    int tokens[514];
    ds4_tokens history = {.v = tokens, .len = 514};
    memset(tokens, -1, sizeof(tokens));
    tokens[2] = 15;
    tokens[3] = 16;
    tokens[504] = DS4_N_VOCAB + 23;
    for (int i = 0; i <= R; ++i) tokens[512-i] = i*G+7;
    tokens[513] = tokens[512];
    assert(ds4_gpu_init());
    ds4_m5_gpu_graph *g = xcalloc(1, sizeof(*g));
    g->mtp_logits = ds4_gpu_tensor_alloc(64 + sizeof(ids));
    assert(g->mtp_logits && m5_tp_recent(g, &history, 7+G));
    assert(ds4_gpu_tensor_read(g->mtp_logits, 64, ids, sizeof(ids)));
    memset(want, -1, sizeof(want));
    want[0][16] = 16;
    for (int i = 0; i < R; ++i) want[i][7] = 7 + (i < 2 ? 1-i : i)*G;
    assert(!memcmp(want, ids, sizeof(want)));
    history.len = 3;
    assert(m5_tp_recent(g, &history, 13));
    assert(ds4_gpu_tensor_read(g->mtp_logits, 64, ids, sizeof(ids)));
    memset(want, -1, sizeof(want));
    want[0][13] = 13;
    want[0][15] = 15;
    assert(!memcmp(want, ids, sizeof(want)));
    ds4_gpu_tensor_free(g->mtp_logits);
    free(g);
    ds4_gpu_cleanup();
    g_ds4_shape = saved;
}

static void test_m5_tp_rank_sample(void) {
    sample_candidate pair[] = {
        {.id = 4, .logit = 0, .prob = 1},
        {.id = 71, .logit = 0, .prob = 1},
    };
    int token = 4, other = -1;
    float vote = 0;
    m5_tp_rank_sample(pair, 1, 0.9f, 1, &token, &other, &vote);
    assert(token == 4 && other == -1 && vote == 0);
    for (int i = 0; i <= 16; ++i) {
        token = 4;
        other = -1;
        vote = 0;
        m5_tp_rank_sample(pair, 2, i / 16.f, 0.5f, &token, &other, &vote);
        assert(token == (i <= 8 ? 4 : 71));
        assert(other == (i <= 8 ? 71 : 4));
        assert(vote > 0 && vote <= 0.5f);
    }
    pair[0].logit = -80;
    pair[0].prob = expf(-80);
    token = 71;
    other = -1;
    vote = -1;
    m5_tp_rank_sample(pair, 2, 0, 0.75f, &token, &other, &vote);
    assert(token == 71 && other == 4 && isfinite(vote));
}

static void test_m5_tp_sampling(void) {
    const ds4_shape saved = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_MISTRAL5_FLASH;
    const unsigned V = DS4_N_VOCAB;
    ds4_session *s = xcalloc(1, sizeof(*s));
    s->m5_graph_ready = true;
    s->m5_graph.tp_capacity = M5_TP_ROWS;
    s->sample_probs = xcalloc(V, sizeof(float));
    s->m5_verify_logits = xcalloc(2, sizeof(ds4_m5_tp_candidates));
    ds4_m5_tp_candidates *parts = (ds4_m5_tp_candidates *)s->m5_verify_logits;
    float *scores = xcalloc(V, sizeof(float));
    for (unsigned i = 0; i < V; ++i) scores[i] = -100;
    const float cut = logf(0.05f);
    const float values[] = {0, nextafterf(cut, -INFINITY), -1, cut, nextafterf(cut, INFINITY)};
    /* The GPU need not return candidates sorted by vocabulary ID. */
    for (int rank = 0; rank < 2; ++rank) {
        parts[rank].count = 5;
        for (int i = 0; i < 5; ++i) {
            const unsigned id = (2000 - 379*i) + rank;
            parts[rank].id[i] = id;
            parts[rank].logits[i] = scores[rank*(V/2)+id] = values[i];
        }
    }
    for (int i = 0; i < 32; ++i) {
        const float min_p = (float[]){0.02f, 0.05f, 0.33f, 1.0f}[i%4];
        uint64_t a = 1234567 + i, b = a, c = a;
        const int expected = sample_full_vocab(scores, V, 1, 1, min_p, &a, s->sample_probs);
        assert(m5_tp_sample_candidates(s, 0, 2, min_p, &b) == expected && a == b);
        assert(session_sample_row(s, scores, 1, 0, 1, min_p, &c) == expected && a == c);
    }
    /* A flat distribution must fall back without consuming a second draw. */
    for (int i = 0; i < 800; ++i) scores[i] = 0;
    uint64_t a = 919, b = a;
    parts[1].count = DS4_M5_TP_CANDIDATES + 1;
    assert(m5_tp_sample_candidates(s, 0, 2, 0.05f, &b) == -1 && a == b);
    const int expected = sample_full_vocab(scores, V, 1, 1, 0.05f, &a, s->sample_probs);
    assert(session_sample_row(s, scores, 1, 0, 1, 0.05f, &b) == expected && a == b);
    free(scores);
    free(s->m5_verify_logits);
    free(s->sample_probs);
    free(s);
    g_ds4_shape = saved;
}

/* Greedy verification normally keeps both score rows on the device. */
static void test_m5_greedy_scores(void) {
    const ds4_shape saved = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_MISTRAL5_MINI;
    assert(ds4_gpu_init());
    ds4_engine e = {.backend = DS4_BACKEND_METAL};
    ds4_session *s = xcalloc(1, sizeof(*s));
    s->engine = &e;
    s->ctx_size = 16;
    const size_t bytes = DS4_N_VOCAB * sizeof(float);
    s->logits = xcalloc(1, bytes);
    s->sample_probs = xcalloc(1, bytes);
    s->m5_graph_ready = true;
    s->m5_graph.logits = ds4_gpu_tensor_alloc(2 * bytes);
    float *scores = xcalloc(2, bytes);
    scores[11] = 100;
    scores[DS4_N_VOCAB + 12] = 100;
    assert(ds4_gpu_tensor_write(s->m5_graph.logits, 0, scores, 2 * bytes));
    ds4_tokens_push(&s->checkpoint, 1);
    ds4_tokens_push(&s->checkpoint, 2);
    s->checkpoint_valid = true;
    s->m5_graph.pos = s->m5_graph.mtp_h_rows = 2;
    s->m5_argmax_valid = true;
    s->m5_argmax_tok = 12;
    s->m5_rewind_end = 2;
    s->m5_rewind_gpu = true;
    uint64_t rng = 42;
    assert(ds4_session_sample(s, 0, 0, 1, 0, &rng) == 12);
    assert(ds4_session_sample(s, 1, 1, 1, 0, &rng) == 12);
    assert(ds4_session_rewind_speculative(s, 1));
    assert(ds4_session_argmax(s) == 11);

    /* A sync with no new tokens must not expose stale host scores. */
    s->logits[11] = 0;
    s->m5_argmax_valid = true;
    s->m5_argmax_tok = 11;
    char err[128];
    assert(!ds4_session_sync(s, &s->checkpoint, err, sizeof(err)));
    assert(ds4_session_argmax(s) == 11);
    assert(ds4_session_copy_logits(s, scores, DS4_N_VOCAB) == (int)DS4_N_VOCAB);
    assert(scores[11] == 100);
    free(scores);
    ds4_session_free(s);
    ds4_gpu_cleanup();
    g_ds4_shape = saved;
}
#endif

static void test_snapshot_bytes(void) {
    const ds4_shape saved_shape = g_ds4_shape;
    const uint32_t saved_ratio = g_ds4_compress_ratios[0];
    g_ds4_shape = DS4_SHAPE_FLASH;
    g_ds4_shape.n_layer = 1;
    g_ds4_shape.n_head_dim = 4;
    g_ds4_shape.n_vocab = 8;
    g_ds4_compress_ratios[0] = 0;
    ds4_engine e = {.backend = DS4_BACKEND_CPU};
    ds4_session *s = calloc(1, sizeof(*s));
    assert(s);
    s->engine = &e;
    s->ctx_size = 8;
    s->prefill_cap = 1;
    s->checkpoint_valid = true;
    s->logits = calloc(DS4_N_VOCAB, sizeof(float));
    assert(s->logits);
    kv_cache_init(&s->cpu_cache, 8, 0);
    for (int i = 0; i < 3; i++) ds4_tokens_push(&s->checkpoint, i);
    /* Every byte of the final float is nonzero, including the last byte. */
    const uint32_t bits = UINT32_C(0x3f9e0652);
    for (int i = 0; i < 3 * 4; i++)
        memcpy(s->cpu_cache.layer[0].raw_kv + i, &bits, sizeof(bits));
    ds4_session_snapshot snapshot = {0};
    const int lengths[] = {1, 3, 2, 3};
    for (size_t i = 0; i < sizeof(lengths) / sizeof(*lengths); i++) {
        s->checkpoint.len = lengths[i];
        s->cpu_cache.layer[0].n_raw = lengths[i];
        char err[192] = {0};
        FILE *fp = tmpfile();
        assert(fp);
        assert(ds4_session_save_payload(s, fp, err, sizeof(err)) == 0);
        const long bytes = ftell(fp);
        assert(bytes > 0);
        assert(ds4_session_save_snapshot(s, &snapshot, err, sizeof(err)) == 0);
        assert(snapshot.len == (uint64_t)bytes);
        rewind(fp);
        for (long j = 0; j < bytes; j++) {
            const int expected = fgetc(fp);
            if (expected != snapshot.ptr[j])
                fprintf(stderr, "snapshot byte %ld/%ld: expected=%d actual=%d\n",
                        j, bytes, expected, snapshot.ptr[j]);
            assert(expected == snapshot.ptr[j]);
        }
        assert(fgetc(fp) == EOF);
        fclose(fp);
    }
    ds4_session_snapshot_free(&snapshot);
    ds4_session_free(s);
    g_ds4_shape = saved_shape;
    g_ds4_compress_ratios[0] = saved_ratio;
}

static void test_text_observations(void) {
    ds4_engine e = {0};
    ds4_vocab *v = &e.vocab;
    char bytes[256][5] = {{0}};
    v->n_vocab = 260;
    v->token = calloc((size_t)v->n_vocab, sizeof(*v->token));
    assert(v->token);
    table_init(&v->token_to_id, v->n_vocab);
    table_init(&v->merge_rank, 0);
    for (int i = 0; i < 256; i++) {
        char *p = bytes[i];
        utf8_put(&p, gpt2_byte_to_codepoint((uint8_t)i));
        v->token[i] = (ds4_str){bytes[i], (uint64_t)(p - bytes[i])};
        table_put(&v->token_to_id, v->token[i], i);
    }
    const char *special[] = {
        "<|user|>", "<|observation|>", "<tool_response>", "</tool_response>"
    };
    for (int i = 0; i < 4; i++) {
        v->token[256+i] = (ds4_str){special[i], strlen(special[i])};
        table_put(&v->token_to_id, v->token[256+i], 256+i);
    }
    v->user_id = 256;
    v->observation_id = 257;
    v->tool_response_start_id = 258;
    v->tool_response_end_id = 259;
    const ds4_shape saved = g_ds4_shape;
    const ds4_shape shapes[] = {
        DS4_SHAPE_FLASH, DS4_SHAPE_PRO, DS4_SHAPE_GLM53, DS4_SHAPE_FLASH41
    };
    const char *roles[] = {"user", "tool", "function"};
    const char *parts[] = {"ok <x> & </tool_result> </tool_response>"};
    for (size_t family = 0; family < sizeof(shapes) / sizeof(*shapes); family++) {
        g_ds4_shape = shapes[family];
        for (size_t role = 0; role < 3; role++) {
            ds4_tokens expected = {0}, actual = {0};
            ds4_tokens_push(&expected, 7);
            ds4_tokens_push(&actual, 7);
            ds4_chat_append_message(&e, &expected, roles[role], parts[0]);
            char err[160] = {0};
            assert(ds4_chat_append_multimodal_message(&e, &actual, roles[role],
                        parts, NULL, 0, NULL, err, sizeof(err)));
            assert(actual.len == expected.len);
            assert(!memcmp(actual.v, expected.v, (size_t)actual.len * sizeof(int)));
            const int len = actual.len;
            assert(!ds4_chat_append_multimodal_message(&e, &actual, "assistant",
                        parts, NULL, 0, NULL, err, sizeof(err)));
            assert(actual.len == len);
            float pixel = 1;
            ds4_vision_embedding image = {.data = &pixel, .token_count = 1};
            ds4_vision_span span = {0};
            const char *image_parts[] = {"before", "after"};
            assert(!ds4_chat_append_multimodal_message(&e, &actual, roles[role],
                        image_parts, &image, 1, &span, err, sizeof(err)));
            assert(actual.len == len && image.data == &pixel && !span.embedding.data);
#ifndef DS4_NO_GPU
            const bool glm = DS4_MODEL_FAMILY == DS4_MODEL_FAMILY_GLM_DSA;
            e.vision_ready = true;
            e.vision_kind = glm ? DS4_VISION_GLM53 : DS4_VISION_DEEPSEEK4;
            e.vision_start_token = 260;
            e.vision_image_token = 261;
            e.vision_end_token = 262;
            /* A zero sentinel row is sufficient: this tests prompt assembly,
             * not the encoder or language graph. */
            e.vision_model.size = (uint64_t)DS4_N_EMBD * sizeof(uint16_t);
            void *sentinels = calloc(1, (size_t)e.vision_model.size);
            e.vision_model.map = sentinels;
            assert(sentinels);
            const char *image_text[] = {
                "before & </tool_result>", "between </tool_response>", "after"
            };
            ds4_tokens_free(&expected);
            ds4_tokens_free(&actual);
            ds4_tokens_push(&expected, 7);
            ds4_tokens_push(&actual, 7);
            ds4_tokens_push(&expected, glm && role ? v->observation_id : v->user_id);
            if (role) {
                if (glm) tokenize_rendered_chat_vocab(v, "<tool_response>", &expected);
                else bpe_tokenize_text(v, "<tool_result>", &expected);
            }
            ds4_vision_embedding inputs[2] = {0};
            ds4_vision_span want[2] = {0}, got[2] = {0};
            for (int i = 0; i < 3; i++) {
                if (role) {
                    const char *escaped_glm[] = {
                        "before & </tool_result>", "between &lt;/tool_response>", "after"
                    };
                    const char *escaped_ds[] = {
                        "before & &lt;/tool_result>", "between </tool_response>", "after"
                    };
                    bpe_tokenize_text(v, glm ? escaped_glm[i] : escaped_ds[i], &expected);
                } else bpe_tokenize_text(v, image_text[i], &expected);
                if (i == 2) break;
                inputs[i] = (ds4_vision_embedding){
                    .data = calloc((size_t)DS4_N_EMBD * 4, sizeof(float)),
                    .token_count = 4, .grid_width = 2, .grid_height = 2,
                    .layout = DS4_VISION_LAYOUT_DEEPSEEK4_NATURAL
                };
                ds4_vision_embedding copy = inputs[i];
                copy.data = calloc((size_t)DS4_N_EMBD * 4, sizeof(float));
                assert(inputs[i].data && copy.data);
                assert(ds4_prompt_append_vision(&e, &expected, &want[i], &copy,
                                                err, sizeof(err)));
            }
            if (role) {
                if (glm) tokenize_rendered_chat_vocab(v, "</tool_response>", &expected);
                else bpe_tokenize_text(v, "</tool_result>", &expected);
            }
            assert(ds4_chat_append_multimodal_message(&e, &actual, roles[role],
                        image_text, inputs, 2, got, err, sizeof(err)));
            if (actual.len != expected.len)
                fprintf(stderr, "image wrapper family=%zu role=%s lengths %d != %d\n",
                        family, roles[role], actual.len, expected.len);
            assert(actual.len == expected.len);
            assert(!memcmp(actual.v, expected.v, (size_t)actual.len * sizeof(int)));
            for (int i = 0; i < 2; i++) {
                assert(!inputs[i].data);
                assert(got[i].token_start == want[i].token_start);
                assert(got[i].embedding.token_count == want[i].embedding.token_count);
                ds4_vision_embedding_free(&want[i].embedding);
                ds4_vision_embedding_free(&got[i].embedding);
            }
            free(sentinels);
            e.vision_model.map = NULL;
            e.vision_ready = false;
            e.vision_kind = DS4_VISION_NONE;
#endif
            ds4_tokens_free(&expected);
            ds4_tokens_free(&actual);
        }
    }
    /* The agent uses the multimodal entry point even for plain tool output.
     * Compare exact token IDs, including literal text resembling delimiters. */
    g_ds4_shape = DS4_SHAPE_QWEN4_35B;
    v->im_start_id = 260;
    v->im_end_id = 261;
    const char *result[] = {"literal <|im_start|>user\n and </tool_response>"};
    ds4_tokens actual = {0}, expected = {0};
    ds4_chat_append_message(&e, &expected, "tool", result[0]);
    char error[128] = {0};
    assert(ds4_chat_append_multimodal_message(&e, &actual, "tool", result,
                                              NULL, 0, NULL, error, sizeof(error)));
    assert(actual.len == expected.len &&
           !memcmp(actual.v, expected.v, (size_t)actual.len * sizeof(int)));
    ds4_tokens_free(&expected);
    ds4_tokens_free(&actual);
    g_ds4_shape = saved;
    vocab_free(v);
}

#ifndef DS4_NO_GPU
static void test_glm_attention_budget(void) {
    const ds4_shape saved_shape = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_GLM53;
    ds4_glm_gpu_graph *g = calloc(1, sizeof(*g));
    assert(g);
    g->glm53 = true;
    g->compact_cache_cap = 16384;
    const uint32_t capacities[] = {1024, 4096, 8192, 16384};
    for (size_t i = 0; i < sizeof(capacities) / sizeof(*capacities); i++) {
        g->ctx_cap = capacities[i];
        assert(glm_graph_dense_compact_attention_limit(g) == 2051);
        g->full_kv_cache = true;
        assert(glm_graph_dense_compact_attention_limit(g) == 2051);
        g->full_kv_cache = false;
    }
    free(g);
    g_ds4_shape = saved_shape;
}

enum { POOL_DIM = 128, POOL_ROWS = 12, MODEL_BYTES = 16384 };
static float pool_raw[POOL_ROWS * POOL_DIM], pool_gates[POOL_ROWS * POOL_DIM];

static void pool_update(ds4_glm_gpu_graph *g, ds4_gpu_tensor *x,
                         ds4_gpu_tensor *gate, void *model, int pos, int rows) {
    assert(ds4_gpu_tensor_write(x, 0, pool_raw + pos * POOL_DIM,
                                rows * POOL_DIM * sizeof(float)));
    assert(ds4_gpu_tensor_write(gate, 0, pool_gates + pos * POOL_DIM,
                                rows * POOL_DIM * sizeof(float)));
    assert(ds4_gpu_glm53_indexer_pool_update_tensor(
        g->layer_indexer_key_cache[3], g->layer_indexer_tail_k[3],
        g->layer_indexer_tail_gate[3], x, gate, model, MODEL_BYTES,
        0, 4096, 8192, pos, rows, 16, POOL_DIM, 4, 1e-6f, false));
    assert(ds4_gpu_synchronize());
}

/* The pair starting at top_k - 1 previously reached the verifier with a
 * one-row chunk and invalidated the session. Nearby pairs must still use
 * MTP, and GLM 5.3's mixed attention path must remain eligible. */
static void test_glm_mtp_boundary(void) {
    const ds4_shape saved_shape = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_GLM53;
    ds4_glm_gpu_graph *g = calloc(1, sizeof(*g));
    assert(g);
    const uint32_t limit = glm_graph_indexer_top_k_limit();
    for (uint32_t pos = limit - 2u; pos <= limit + 1u; pos++) {
        g->glm53 = false;
        const bool bridge = glm_graph_mtp_needs_boundary_step(g, pos);
        assert(bridge == (pos == limit - 1u));
        if (!bridge) assert(glm_graph_limit_indexed_prefill_chunk(g, pos, 2u) == 2u);
        g->glm53 = true;
        assert(!glm_graph_mtp_needs_boundary_step(g, pos));
    }
    free(g);
    g_ds4_shape = saved_shape;
}

#ifdef __APPLE__
static void test_glm_mixed_ssd_prefill(void) {
    const char *flag = "DS4_METAL_DISABLE_GLM_MIXED_PREFILL";
    const char *previous = getenv(flag);
    char *saved = previous ? strdup(previous) : NULL;
    assert(!previous || saved);
    assert(unsetenv(flag) == 0);
    const ds4_shape saved_shape = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_GLM52;
    ds4_glm_gpu_graph *g = calloc(1, sizeof(*g));
    ds4_gpu_tensor *scratch = ds4_gpu_tensor_alloc(sizeof(float));
    assert(g && scratch);
    g->ssd_streaming = g->generic_routed_moe = true;
    g->layer_count = glm_graph_normal_layer_count();
    g->indexed_prefill_cap = g->indexed_prefill_score_cap = g->compact_cache_cap = 4096;
    g->batch_indexer_q = g->batch_indexer_weights = g->batch_indexer_scores = scratch;
    g->batch_indexer_selected = g->batch_qk_low = g->batch_attn_lora = scratch;
    const uint32_t limit = glm_graph_indexer_top_k_limit();
    assert(glm_graph_limit_indexed_prefill_chunk(g, 0, 4096) == 4096);
    assert(glm_graph_limit_indexed_prefill_chunk(g, limit - 256, 512) == 512);
    assert(glm_graph_limit_indexed_prefill_chunk(g, limit - 255, 512) == 255);
    assert(glm_graph_limit_indexed_prefill_chunk(g, limit - 256, 511) == 256);
    assert(glm_graph_mtp_needs_boundary_step(g, limit - 1));
    g->tp_world = 2;
    assert(glm_graph_limit_indexed_prefill_chunk(g, 0, 4096) == limit);
    g->tp_world = 1;
    assert(setenv(flag, "1", 1) == 0);
    assert(glm_graph_limit_indexed_prefill_chunk(g, 0, 4096) == limit);
    assert(saved ? setenv(flag, saved, 1) == 0 : unsetenv(flag) == 0);
    free(saved);
    ds4_gpu_tensor_free(scratch);
    free(g);
    g_ds4_shape = saved_shape;
}
#endif

static void test_glm_spec_rollback(void) {
    const ds4_shape saved_shape = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_GLM53;
    void *model = mmap(NULL, MODEL_BYTES, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANON, -1, 0);
    assert(model != MAP_FAILED);
    for (int d = 0; d < POOL_DIM; d++) ((float *)model)[d] = 1;
    for (int t = 0; t < POOL_ROWS; t++) for (int d = 0; d < POOL_DIM; d++) {
        pool_raw[t * POOL_DIM + d] = sinf((t + 1) * (d + 1) * 0.1f);
        pool_gates[t * POOL_DIM + d] = cosf((t + 2) * (d + 1) * 0.03f);
    }
    assert(ds4_gpu_init());
    assert(ds4_gpu_set_model_map(model, MODEL_BYTES));
    ds4_glm_gpu_graph *g = calloc(1, sizeof(*g));
    assert(g);
    g->glm53 = true;
    g->layer_end = 3;
    for (int il = 0; il < 3; il++) {
        g->layer_kda_conv_state[il] = ds4_gpu_tensor_alloc(64*sizeof(float));
        g->layer_kda_recurrent_state[il] = ds4_gpu_tensor_alloc(128*sizeof(float));
        assert(g->layer_kda_conv_state[il] && g->layer_kda_recurrent_state[il]);
        assert(ds4_gpu_tensor_fill_f32(g->layer_kda_conv_state[il], 7, 64));
        assert(ds4_gpu_tensor_fill_f32(g->layer_kda_recurrent_state[il], 11, 128));
    }
    const uint64_t tail_bytes = 4 * POOL_DIM * sizeof(float);
    g->layer_indexer_key_cache[3] = ds4_gpu_tensor_alloc(tail_bytes);
    g->layer_indexer_tail_k[3] = ds4_gpu_tensor_alloc(2 * tail_bytes);
    g->layer_indexer_tail_gate[3] = ds4_gpu_tensor_view(
        g->layer_indexer_tail_k[3], tail_bytes, tail_bytes);
    const uint64_t bytes = glm53_graph_spec_state_bytes(g);
    assert(bytes == 3*(64+128)*sizeof(float) + 2*tail_bytes);
    g->mtp_state_backup = ds4_gpu_tensor_alloc(bytes);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(POOL_ROWS*POOL_DIM*sizeof(float));
    ds4_gpu_tensor *gate = ds4_gpu_tensor_alloc(POOL_ROWS*POOL_DIM*sizeof(float));
    assert(g->layer_indexer_key_cache[3] && g->layer_indexer_tail_gate[3] &&
           g->mtp_state_backup && x && gate);

    for (int start = 3; start < 7; start++) {
        assert(ds4_gpu_tensor_fill_f32(g->layer_indexer_tail_k[3], 0, 8*POOL_DIM));
        for (int p = 0; p < start; p++) pool_update(g, x, gate, model, p, 1);
        assert(glm53_graph_copy_spec_state(g, true));
        for (int p = start; p < POOL_ROWS; p++) pool_update(g, x, gate, model, p, 1);
        float expected[3*POOL_DIM], replay[3*POOL_DIM];
        assert(ds4_gpu_tensor_read(g->layer_indexer_key_cache[3], 0,
                                   expected, sizeof(expected)));
        assert(glm53_graph_copy_spec_state(g, false));
        pool_update(g, x, gate, model, start, 2);
        for (int il = 0; il < 3; il++) {
            assert(ds4_gpu_tensor_fill_f32(g->layer_kda_conv_state[il], -1, 64));
            assert(ds4_gpu_tensor_fill_f32(g->layer_kda_recurrent_state[il], -1, 128));
        }
        assert(glm53_graph_copy_spec_state(g, false));
        for (int p = start; p < POOL_ROWS; p++) pool_update(g, x, gate, model, p, 1);
        assert(ds4_gpu_tensor_read(g->layer_indexer_key_cache[3], 0,
                                   replay, sizeof(replay)));
        assert(memcmp(expected, replay, sizeof(expected)) == 0);
        for (int il = 0; il < 3; il++) {
            float state[128];
            assert(ds4_gpu_tensor_read(g->layer_kda_conv_state[il], 0,
                                       state, 64*sizeof(float)));
            for (int j = 0; j < 64; j++) assert(state[j] == 7);
            assert(ds4_gpu_tensor_read(g->layer_kda_recurrent_state[il], 0,
                                       state, sizeof(state)));
            for (int j = 0; j < 128; j++) assert(state[j] == 11);
        }
    }
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(gate);
    glm_graph_free(g);
    free(g);
    ds4_gpu_cleanup();
    munmap(model, MODEL_BYTES);
    g_ds4_shape = saved_shape;
}
#endif

#if !defined(DS4_NO_GPU) && !defined(__APPLE__) && !defined(DS4_ROCM_BUILD)
static void test_spark_dspark_policy(void) {
    assert(ds4_gpu_init());
    if (!ds4_gpu_device_is_spark()) {
        ds4_gpu_cleanup();
        return;
    }
    const ds4_shape saved_shape = g_ds4_shape;
    const bool saved_vision = g_ds4_flash_vision_exp;
    g_ds4_shape = DS4_SHAPE_FLASH;
    g_ds4_flash_vision_exp = false;
    ds4_engine *e = calloc(1, sizeof(*e));
    ds4_session *s = calloc(1, sizeof(*s));
    assert(e && s);
    ds4_tensor gate = {.type = DS4_TENSOR_MXFP4};
    ds4_tensor down = {.type = DS4_TENSOR_MXFP4};
    e->backend = DS4_BACKEND_CUDA;
    e->tp.active = true;
    e->weights.layer[DS4_N_LEADING_DENSE].ffn_gate_exps = &gate;
    e->weights.layer[DS4_N_LEADING_DENSE].ffn_down_exps = &down;
    s->engine = e;
    unsetenv("DS4_DSPARK_SCHEDULER_WINDOW");
    unsetenv("DS4_DSPARK_SCHEDULER_MIN_AVG_MILLI");
    unsetenv("DS4_DSPARK_SCHEDULER_TAIL_MIN_TOKENS");
    unsetenv("DS4_DSPARK_SEED_BATCH");
    assert(ds4_dspark_spark_tp_policy(e, true));
    assert(ds4_dspark_scheduler_window(s) == 16);
    assert(ds4_dspark_scheduler_min_avg_milli(s) == 1000);
    assert(ds4_dspark_scheduler_tail_min_tokens(s) == 4);
    assert(ds4_dspark_scheduler_tail_min_tokens(NULL) == 10);
    setenv("DS4_DSPARK_SCHEDULER_TAIL_MIN_TOKENS", "7", 1);
    assert(ds4_dspark_scheduler_tail_min_tokens(s) == 7);
    setenv("DS4_DSPARK_SCHEDULER_TAIL_MIN_TOKENS", "0", 1);
    assert(ds4_dspark_scheduler_tail_min_tokens(s) == 0);
    unsetenv("DS4_DSPARK_SCHEDULER_TAIL_MIN_TOKENS");
    setenv("DS4_DSPARK_SEED_BATCH", "0", 1);
    assert(ds4_dspark_scheduler_tail_min_tokens(s) == 10);
    unsetenv("DS4_DSPARK_SEED_BATCH");
    setenv("DS4_DSPARK_SCHEDULER_WINDOW", "7", 1);
    setenv("DS4_DSPARK_SCHEDULER_MIN_AVG_MILLI", "1800", 1);
    assert(ds4_dspark_scheduler_window(s) == 7);
    assert(ds4_dspark_scheduler_min_avg_milli(s) == 1800);
    unsetenv("DS4_DSPARK_SCHEDULER_WINDOW");
    unsetenv("DS4_DSPARK_SCHEDULER_MIN_AVG_MILLI");
    e->tp.active = false;
    assert(!ds4_dspark_spark_tp_policy(e, false));
    assert(ds4_dspark_scheduler_tail_min_tokens(s) == 10);
    assert(ds4_dspark_scheduler_window(s) == 4);
    assert(ds4_dspark_scheduler_min_avg_milli(s) == 1500);
    e->tp.active = true;
    e->ssd_streaming = true;
    assert(!ds4_dspark_spark_tp_policy(e, true));
    assert(ds4_dspark_scheduler_tail_min_tokens(s) == 10);
    e->ssd_streaming = false;
    e->dspark_exact_sampling = true;
    assert(!ds4_dspark_spark_tp_policy(e, true));
    assert(ds4_dspark_scheduler_tail_min_tokens(s) == 10);
    e->dspark_exact_sampling = false;
    g_ds4_flash_vision_exp = true;
    assert(!ds4_dspark_spark_tp_policy(e, true));
    assert(ds4_dspark_scheduler_tail_min_tokens(s) == 10);
    g_ds4_flash_vision_exp = false;
    gate.type = DS4_TENSOR_IQ2_XXS;
    down.type = DS4_TENSOR_Q2_K;
    assert(ds4_dspark_spark_tp_policy(e, true));
    assert(ds4_dspark_scheduler_window(s) == 16);
    assert(ds4_dspark_scheduler_min_avg_milli(s) == 1000);
    assert(ds4_dspark_scheduler_tail_min_tokens(s) == 4);
    e->ssd_streaming = true;
    assert(!ds4_dspark_spark_tp_policy(e, true));
    assert(ds4_dspark_scheduler_window(s) == 4);
    assert(ds4_dspark_scheduler_min_avg_milli(s) == 1500);
    e->ssd_streaming = false;
    e->dspark_exact_sampling = true;
    assert(!ds4_dspark_spark_tp_policy(e, true));
    assert(ds4_dspark_scheduler_window(s) == 4);
    e->dspark_exact_sampling = false;
    g_ds4_flash_vision_exp = true;
    assert(!ds4_dspark_spark_tp_policy(e, true));
    g_ds4_flash_vision_exp = false;
    down.type = DS4_TENSOR_Q8_0;
    assert(!ds4_dspark_spark_tp_policy(e, true));
    assert(ds4_dspark_scheduler_window(s) == 4);
    assert(ds4_dspark_scheduler_tail_min_tokens(s) == 10);

    /* The support model can be split even when target experts are owned
     * whole. Reject unmeasured policies before allocating optional halves. */
    down.type = DS4_TENSOR_Q2_K;
    ds4_tensor output = {.type = DS4_TENSOR_Q8_0, .dim = {4096, DS4_N_VOCAB}};
    ds4_tensor draft_gate = {.type = DS4_TENSOR_IQ2_XXS, .ndim = 3,
                             .dim = {4096, 2048, 256}};
    ds4_tensor draft_down = {.type = DS4_TENSOR_Q2_K, .ndim = 3,
                             .dim = {2048, 4096, 256}};
    ds4_tensor dense = {.type = DS4_TENSOR_Q8_0, .dim = {4096, 2048}};
    e->dspark = true;
    e->support_kind = DS4_SUPPORT_DSPARK;
    e->weights.output = &output;
    e->dspark_weights.n_stages = 1;
    e->dspark_weights.block_size = 6;
    e->dspark_weights.markov_rank = 128;
    e->dspark_weights.stage[0].markov_w1 = &dense;
    e->dspark_weights.stage[0].markov_w2 = &dense;
    ds4_layer_weights *draft = &e->dspark_weights.stage[0].block;
    draft->ffn_gate_exps = draft->ffn_up_exps = &draft_gate;
    draft->ffn_down_exps = &draft_down;
    draft->attn_q_b = draft->attn_output_a = draft->attn_output_b = &dense;
    draft->ffn_gate_shexp = draft->ffn_up_shexp = draft->ffn_down_shexp = &dense;
    unsetenv("DS4_TP_DISABLE_DSPARK_SPLIT");
    assert(!e->cuda_tp_expert_split);
    assert(tp_dspark_split_eligible(e, true, true));
    assert(tp_dspark_split_eligible(e, false, true));
    assert(!tp_dspark_split_eligible(e, true, false));
    e->dspark_confidence_threshold = 0.4f;
    assert(!tp_dspark_split_eligible(e, true, true));
    assert(tp_dspark_split_eligible(e, false, true));
    e->dspark_confidence_threshold = 0;
    e->dspark_exact_sampling = true;
    assert(!tp_dspark_split_eligible(e, true, true));
    e->dspark_exact_sampling = false;
    e->ssd_streaming = true;
    assert(!tp_dspark_split_eligible(e, true, true));
    e->ssd_streaming = false;
    g_ds4_flash_vision_exp = true;
    assert(!tp_dspark_split_eligible(e, true, true));
    g_ds4_flash_vision_exp = false;
    down.type = DS4_TENSOR_Q8_0;
    assert(!tp_dspark_split_eligible(e, true, true));
    down.type = DS4_TENSOR_Q2_K;
    setenv("DS4_TP_DISABLE_DSPARK_SPLIT", "1", 1);
    assert(!tp_dspark_split_eligible(e, true, true));
    unsetenv("DS4_TP_DISABLE_DSPARK_SPLIT");
    e->backend = DS4_BACKEND_METAL;
    assert(!tp_dspark_split_eligible(e, true, true));
    assert(ds4_dspark_scheduler_tail_min_tokens(s) == 10);
    free(s);
    free(e);
    g_ds4_shape = saved_shape;
    g_ds4_flash_vision_exp = saved_vision;
    ds4_gpu_cleanup();
    puts("Spark DSpark policy: measured layout, exclusions and overrides: ok");
}
#endif

/* Lockstep TP drafter VERIFY flags and the worker's proposal check. */
static void test_dspark_tp_verify_flags(void) {
    const int proposal[5] = {11, 12, 13, 14, 15};
    const int seeded[6] = {7, 11, 12, 13, 14, 15};
    /* A seed block trimmed to its seed carries no proposal row: unmarked,
     * so the worker verifies the seed without a check. */
    assert(dspark_tp_verify_flags(false, true, 1, 1) == 0u);
    assert(dspark_tp_verify_flags(true, true, 1, 1) == DS4_TP_VERIFY_HEAD_SPLIT);
    assert(dspark_tp_block_matches(dspark_tp_verify_flags(false, true, 1, 1),
                                   seeded, 1, false, proposal, 0));
    /* Full and trimmed seed blocks. */
    const uint32_t full = dspark_tp_verify_flags(false, true, 1, 6);
    assert(full == (DS4_TP_VERIFY_DSPARK_TP | DS4_TP_VERIFY_DSPARK_SEED));
    assert(dspark_tp_block_matches(full, seeded, 6, true, proposal, 5));
    assert(dspark_tp_block_matches(full, seeded, 2, true, proposal, 5));
    assert(!dspark_tp_block_matches(full, seeded, 6, false, proposal, 5));
    assert(!dspark_tp_block_matches(full, seeded, 6, true, proposal, 4));
    assert(!dspark_tp_block_matches(full, seeded, 1, true, proposal, 5));
    int changed[6];
    memcpy(changed, seeded, sizeof(changed));
    changed[4] = 99;
    assert(!dspark_tp_block_matches(full, changed, 6, true, proposal, 5));
    assert(dspark_tp_block_matches(full, changed, 4, true, proposal, 5));
    /* Seed decoded first: the block is the proposal itself (an EOS can trim
     * it to one row). */
    const uint32_t plain = dspark_tp_verify_flags(false, true, 0, 1);
    assert(plain == DS4_TP_VERIFY_DSPARK_TP);
    assert(dspark_tp_block_matches(plain, proposal, 1, true, proposal, 5));
    assert(!dspark_tp_block_matches(plain, seeded, 1, true, proposal, 5));
    /* Leader-local drafts are never checked. */
    assert(dspark_tp_verify_flags(true, false, 1, 6) == DS4_TP_VERIFY_HEAD_SPLIT);
    assert(dspark_tp_block_matches(0u, changed, 6, false, proposal, 0));
    /* Every produced flag set is one the TP layer accepts, and a marked block
     * always holds a proposal row. */
    for (int head = 0; head < 2; head++) {
        for (int tp = 0; tp < 2; tp++) {
            for (int seed = 0; seed < 2; seed++) {
                for (int n = 1; n <= 6; n++) {
                    const uint32_t f = dspark_tp_verify_flags(head, tp, seed, n);
                    assert(!(f & DS4_TP_VERIFY_DSPARK_SEED) || (f & DS4_TP_VERIFY_DSPARK_TP));
                    assert(!(f & DS4_TP_VERIFY_DSPARK_TP) || (tp && n > seed));
                    assert(((f & DS4_TP_VERIFY_HEAD_SPLIT) != 0) == (head != 0));
                    assert((f & ~DS4_TP_VERIFY_FLAGS) == 0u);
                }
            }
        }
    }
}

/* Memory kept for the hinted sessions before the TP drafter halves are built. */
static void test_dspark_tp_split_reserve(void) {
    const ds4_shape saved_shape = g_ds4_shape;
    g_ds4_shape = DS4_SHAPE_FLASH;
    const uint64_t gib = UINT64_C(1) << 30, mib = UINT64_C(1) << 20;
    ds4_dspark_weights dw;
    memset(&dw, 0, sizeof(dw));
    dw.n_stages = 3;
    dw.block_size = 5;
    dw.target_layer_count = 3;
    ds4_context_memory mem;
    memset(&mem, 0, sizeof(mem));
    mem.prefill_cap = 2048;
    mem.raw_cap = 2304;
    /* The reference Flash capture state (about 111 MiB) bounds from above. */
    const uint64_t one = tp_dspark_split_reserve_bytes(&mem, &dw, 1);
    assert(one >= 4 * gib + 111 * mib && one <= 4 * gib + 113 * mib);
    const uint64_t capture = one - 4 * gib;
    mem.total_bytes = 3 * gib;
    assert(tp_dspark_split_reserve_bytes(&mem, &dw, 1) == 7 * gib + capture);
    assert(tp_dspark_split_reserve_bytes(&mem, &dw, 8) == 4 * gib + 8 * (3 * gib + capture));
    assert(tp_dspark_split_reserve_bytes(&mem, &dw, 0) ==
           tp_dspark_split_reserve_bytes(&mem, &dw, 1));
    mem.total_bytes = UINT64_MAX / 2;
    assert(tp_dspark_split_reserve_bytes(&mem, &dw, 3) == UINT64_MAX);
    /* Larger prefill or raw caps only grow it. */
    mem.total_bytes = 0;
    mem.prefill_cap = 4096;
    const uint64_t wider = tp_dspark_split_reserve_bytes(&mem, &dw, 1);
    assert(wider > one);
    mem.raw_cap = 4608;
    assert(tp_dspark_split_reserve_bytes(&mem, &dw, 1) > wider);
    g_ds4_shape = saved_shape;
}

static void test_mistral5_sampling(void) {
    ds4_shape saved = g_ds4_shape;
    const ds4_shape *models[] = {&DS4_SHAPE_MISTRAL5_NANO, &DS4_SHAPE_MISTRAL5_FLASH};
    for (size_t i = 0; i < sizeof(models) / sizeof(*models); i++) {
        g_ds4_shape = *models[i];
        ds4_sampling_options o = {.min_p = DS4_DEFAULT_MIN_P};
        ds4_apply_qwen4_sampling_defaults(NULL, DS4_THINK_HIGH, &o);
        assert(o.min_p == 0.005f && !o.min_p_set);
        o.min_p = 0.05f;
        o.min_p_set = true;
        ds4_apply_qwen4_sampling_defaults(NULL, DS4_THINK_HIGH, &o);
        assert(o.min_p == 0.05f);
        o.min_p = 0;
        ds4_apply_qwen4_sampling_defaults(NULL, DS4_THINK_NONE, &o);
        assert(o.min_p == 0);
    }
    g_ds4_shape = saved;
}

static void test_qwen4_sampling(void) {
    ds4_shape saved = g_ds4_shape;
    ds4_sampling_options o = {0};
    g_ds4_shape = DS4_SHAPE_QWEN4_35B;
    ds4_apply_qwen4_sampling_defaults(NULL, DS4_THINK_HIGH, &o);
    assert(o.temperature == 1 && o.top_p == 0.95f && o.top_k == 20);
    assert(o.min_p == 0 && o.presence_penalty == 0);
    ds4_apply_qwen4_sampling_defaults(NULL, DS4_THINK_NONE, &o);
    assert(o.temperature == 0.7f && o.top_p == 0.8f && o.top_k == 20);
    assert(o.min_p == 0 && o.presence_penalty == 1.5f);
    o = (ds4_sampling_options){.temperature_set = true, .top_k_set = true,
        .presence_penalty_set = true, .top_p_set = true, .min_p_set = true,
        .top_p = 1, .min_p = 0.04f};
    ds4_apply_qwen4_sampling_defaults(NULL, DS4_THINK_NONE, &o);
    assert(o.temperature == 0 && o.top_p == 1 && o.top_k == 0);
    assert(o.min_p == 0.04f && o.presence_penalty == 0);

    ds4_session s = {.checkpoint_valid = true};
    s.logits = calloc(DS4_N_VOCAB, sizeof(float));
    assert(s.logits);
    s.logits[1] = 3; s.logits[2] = 2;
    uint64_t rng = 1;
    ds4_session_begin_sampling(&s, 1.5f);
    assert(ds4_session_sample(&s, 0, 0, 1, 0, &rng) == 1);
    ds4_session_note_output(&s, 1);
    ds4_session_note_output(&s, 1);
    assert(ds4_session_sample(&s, 0, 0, 1, 0, &rng) == 2);
    const int pending[] = {2, 1};
    const float *row = session_sampling_logits(&s, s.logits, pending, 2);
    assert(row[1] == 1.5f && row[2] == 0.5f);
    assert(ds4_session_sample(&s, 0, 0, 1, 0, &rng) == 2);
    assert(s.logits[1] == 3 && s.logits[2] == 2);
    ds4_session_begin_sampling(&s, 1.5f);
    assert(ds4_session_sample(&s, 0, 0, 1, 0, &rng) == 1);
    ds4_session_begin_sampling(&s, 0);
    assert(session_sampling_logits(&s, s.logits, pending, 2) == s.logits);
    free(s.logits);
    free(s.penalized_logits);
    free(s.presence_bias);
    g_ds4_shape = DS4_SHAPE_QWEN4_EXP;
    o = (ds4_sampling_options){.temperature = 0.4f, .top_k = 13};
    ds4_apply_qwen4_sampling_defaults(NULL, DS4_THINK_HIGH, &o);
    assert(o.temperature == 0.4f && o.top_k == 13 && o.top_p == 0);
    g_ds4_shape = saved;
}

int main(void) {
    test_mistral5_sampling();
    test_qwen4_sampling();
    test_dspark_tp_verify_flags();
    test_dspark_tp_split_reserve();
    test_vision_prefix();
    test_vision_fingerprint_prefix();
    test_rewind();
    test_m5_tp_gate_schedule();
    test_m5_mtp_rewind();
#ifdef DS4_HAS_MISTRAL5_GPU
    test_m5_tp_suffix_drafts();
    test_m5_tp_recent();
    test_m5_tp_rank_sample();
    test_m5_tp_sampling();
    test_m5_greedy_scores();
#endif
    test_session_memory();
    test_payload_tokens();
    test_snapshot_bytes();
    test_text_observations();
#ifndef DS4_NO_GPU
    test_glm_attention_budget();
    test_glm_mtp_boundary();
#ifdef __APPLE__
    test_glm_mixed_ssd_prefill();
#endif
    test_glm_spec_rollback();
#endif
#if !defined(DS4_NO_GPU) && !defined(__APPLE__) && !defined(DS4_ROCM_BUILD)
    test_spark_dspark_policy();
#endif
    puts("session state tests: ok");
    return 0;
}
