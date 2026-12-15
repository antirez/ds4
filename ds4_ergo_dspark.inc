/* Native Amazon Ergo DSpark speculative decoding engine.
 * Included from ds4_ergo_graph.inc (structs declared there). */

static float ergo_dspark_bf16_to_f32(uint16_t h) {
    uint32_t w = (uint32_t)h << 16;
    float f;
    memcpy(&f, &w, sizeof(f));
    return f;
}

static bool ergo_dspark_rows(const ergo_dspark_model *dm, uint32_t op, uint32_t rows, uint32_t dim,
                               ds4_gpu_tensor *out, ds4_gpu_tensor *aux, const ds4_gpu_tensor *x,
                               const ds4_gpu_tensor *w, const ds4_gpu_tensor *v, const ds4_gpu_tensor *map,
                               unsigned expert, unsigned used) {
    const ds4_ergo_args p = {
        .op = op, .dim = dim, .rows = rows, .used = used, .expert = expert, .eps = dm->rms_eps};
    return ds4_gpu_ergo_rows(&p, out, aux, x, w, v, map) != 0;
}

static void ergo_dspark_model_free(ergo_dspark_model *dm) {
    if (!dm)
        return;
    for (uint32_t i = 0; i < 16; i++)
        ds4_gpu_tensor_free(dm->fc_part[i]);
    ds4_gpu_tensor_free(dm->hidden_norm);
    ds4_gpu_tensor_free(dm->norm);
    ds4_gpu_tensor_free(dm->markov_w2);
    if (dm->layers) {
        for (uint32_t l = 0; l < dm->n_layers; l++) {
            ergo_dspark_layer *dl = &dm->layers[l];
            ds4_gpu_tensor_free(dl->attn_norm);
            ds4_gpu_tensor_free(dl->ffn_norm);
            ds4_gpu_tensor_free(dl->attn_q_norm);
            ds4_gpu_tensor_free(dl->attn_k_norm);
            ds4_gpu_tensor_free(dl->attn_kv_view);
            ds4_gpu_tensor_free(dl->attn_qkv);
            ds4_gpu_tensor_free(dl->attn_output);
            ds4_gpu_tensor_free(dl->ffn_gate);
            ds4_gpu_tensor_free(dl->ffn_up);
            ds4_gpu_tensor_free(dl->ffn_down);
        }
        free(dm->layers);
    }
    free(dm->markov_w1_host);
    free(dm->conf_weight_host);
    free(dm);
}

static ds4_gpu_tensor *ergo_dspark_load_tensor(const ds4_model *model, const ds4_tensor *t) {
    if (!model || !t)
        return NULL;
    ds4_gpu_tensor *buf = ds4_gpu_tensor_alloc(t->bytes);
    if (!buf)
        return NULL;
    if (t->bytes == 0)
        return buf;
    const uint64_t max_chunk = 16u << 20;
    const uint64_t chunk_cap = t->bytes < max_chunk ? t->bytes : max_chunk;
    void *staging = malloc((size_t)chunk_cap);
    if (!staging) {
        ds4_gpu_tensor_free(buf);
        return NULL;
    }
    bool ok = true;
    for (uint64_t off = 0; off < t->bytes;) {
        uint64_t n = t->bytes - off;
        if (n > chunk_cap)
            n = chunk_cap;
        if (!ergo_read_weights(model->fd, t->abs_offset + off, n, staging, NULL) ||
            !ds4_gpu_tensor_write(buf, off, staging, n)) {
            ok = false;
            break;
        }
        off += n;
    }
    free(staging);
    if (!ok) {
        ds4_gpu_tensor_free(buf);
        return NULL;
    }
    return buf;
}

static bool ergo_dspark_load_fc_split(const ds4_model *mtp, const ds4_tensor *fc_t, ergo_dspark_model *dm) {
    const uint32_t d = dm->dim;
    const uint32_t nt = dm->n_targets;
    const uint64_t part_bytes = (uint64_t)d * d * sizeof(uint16_t);
    for (uint32_t k = 0; k < nt; k++) {
        dm->fc_part[k] = ds4_gpu_tensor_alloc(part_bytes);
        if (!dm->fc_part[k])
            return false;
    }
    const uint32_t chunk_rows = 64;
    const size_t row_elems = (size_t)nt * d;
    uint16_t *buf = malloc((size_t)chunk_rows * row_elems * sizeof(uint16_t));
    uint16_t *part_buf = malloc((size_t)chunk_rows * d * sizeof(uint16_t));
    if (!buf || !part_buf) {
        free(buf);
        free(part_buf);
        return false;
    }
    bool ok = true;
    for (uint32_t r0 = 0; r0 < d; r0 += chunk_rows) {
        uint32_t nr = d - r0;
        if (nr > chunk_rows)
            nr = chunk_rows;
        uint64_t off = fc_t->abs_offset + (uint64_t)r0 * row_elems * sizeof(uint16_t);
        uint64_t bytes = (uint64_t)nr * row_elems * sizeof(uint16_t);
        if (!ergo_read_weights(mtp->fd, off, bytes, buf, NULL)) {
            ok = false;
            break;
        }
        for (uint32_t k = 0; k < nt; k++) {
            for (uint32_t rr = 0; rr < nr; rr++) {
                const uint16_t *src_row = buf + (size_t)rr * row_elems;
                memcpy(part_buf + (size_t)rr * d, src_row + (size_t)k * d,
                       (size_t)d * sizeof(uint16_t));
            }
            if (!ds4_gpu_tensor_write(dm->fc_part[k], (uint64_t)r0 * d * sizeof(uint16_t), part_buf,
                                      (uint64_t)nr * d * sizeof(uint16_t))) {
                ok = false;
                break;
            }
        }
        if (!ok)
            break;
    }
    free(buf);
    free(part_buf);
    return ok;
}

static bool ergo_dspark_model_load(ds4_engine *e, bool inspect) {
    const ds4_model *mtp = &e->mtp_model;
    ergo_model *m = e->ergo;
    ds4_str arch = {0}, target_arch = {0};
    if (!model_get_string(mtp, "general.architecture", &arch) ||
        arch.len != 11 || memcmp(arch.ptr, "ergo-dspark", 11) != 0 ||
        !model_get_string(mtp, "dspark.target_architecture", &target_arch) ||
        target_arch.len != 4 || memcmp(target_arch.ptr, "ergo", 4) != 0) {
        fprintf(stderr, "ds4: invalid Ergo DSpark GGUF architecture metadata\n");
        return false;
    }

    ergo_dspark_model *dm = calloc(1, sizeof(*dm));
    if (!dm)
        return false;
    m->dspark = dm;

    uint32_t tmp_u32 = 0;
    if (!model_get_u32(mtp, "dspark.block_size", &dm->block_size) ||
        dm->block_size < 1 || dm->block_size > DS4_DSPARK_MAX_BLOCK_SIZE ||
        !model_get_u32(mtp, "dspark.markov_rank", &dm->markov_rank) || !dm->markov_rank ||
        !model_get_u32(mtp, "dspark.mask_token_id", &dm->mask_token_id) ||
        dm->mask_token_id >= DS4_N_VOCAB ||
        !model_get_u32(mtp, "dspark.block_count", &dm->n_layers) ||
        dm->n_layers < 1 || dm->n_layers > 32 ||
        !model_get_u32(mtp, "dspark.embedding_length", &dm->dim) || dm->dim != DS4_N_EMBD ||
        !model_get_u32(mtp, "dspark.feed_forward_length", &dm->inter) || !dm->inter ||
        !model_get_u32(mtp, "dspark.vocab_size", &dm->vocab_size) || dm->vocab_size != DS4_N_VOCAB ||
        !model_get_u32(mtp, "dspark.attention.head_count", &dm->nq) || !dm->nq ||
        !model_get_u32(mtp, "dspark.attention.head_count_kv", &dm->nkv) || !dm->nkv ||
        (dm->nq % dm->nkv) != 0 ||
        !model_get_u32(mtp, "dspark.attention.key_length", &dm->hd) ||
        !dm->hd || dm->hd > 128 || (dm->hd & 1u) != 0) {
        fprintf(stderr, "ds4: invalid Ergo DSpark hyperparameters in GGUF\n");
        return false;
    }
    if (model_get_u32(mtp, "dspark.attention.sliding_window", &tmp_u32))
        dm->sliding_window = tmp_u32;
    dm->is_causal = true;
    (void)model_get_bool(mtp, "dspark.attention.is_causal", &dm->is_causal);
    dm->rope_theta = 1000000.0f;
    (void)model_get_f32_compat(mtp, "dspark.rope.freq_base", &dm->rope_theta);
    dm->rms_eps = 1e-12f;
    (void)model_get_f32_compat(mtp, "dspark.attention.layer_norm_rms_epsilon", &dm->rms_eps);
    (void)model_get_bool(mtp, "dspark.enable_confidence_head", &dm->enable_confidence_head);
    (void)model_get_bool(mtp, "dspark.confidence_head_with_markov", &dm->confidence_head_with_markov);

    ds4_array_ref tl_arr = {0};
    if (!model_get_array(mtp, "dspark.target_layer_ids", &tl_arr) ||
        tl_arr.type != GGUF_VALUE_UINT32 || tl_arr.len < 1 || tl_arr.len > 16) {
        fprintf(stderr, "ds4: missing or invalid dspark.target_layer_ids\n");
        return false;
    }
    dm->n_targets = (uint32_t)tl_arr.len;
    ds4_cursor c = cursor_at(mtp, tl_arr.data_pos);
    for (uint32_t i = 0; i < dm->n_targets; i++) {
        uint32_t lid = 0;
        if (!cursor_u32(&c, &lid) || lid >= DS4_N_LAYER ||
            (i > 0 && lid <= dm->target_layer_ids[i - 1])) {
            fprintf(stderr, "ds4: invalid dspark.target_layer_ids ordering/range\n");
            return false;
        }
        dm->target_layer_ids[i] = lid;
    }

    const uint32_t d = dm->dim, hd = dm->hd, nq = dm->nq, nkv = dm->nkv;
    const uint32_t inter = dm->inter, rank = dm->markov_rank, vocab = dm->vocab_size;

    const ds4_tensor *fc_t = ergo_weight_desc(mtp, "dspark.fc.weight", 30, dm->n_targets * d, d, 0);
    const ds4_tensor *hn_t = ergo_weight_desc(mtp, "dspark.hidden_norm.weight", 0, d, 0, 0);
    const ds4_tensor *nm_t = ergo_weight_desc(mtp, "dspark.norm.weight", 0, d, 0, 0);
    const ds4_tensor *w1_t = ergo_weight_desc(mtp, "dspark.markov_w1.weight", 30, rank, vocab, 0);
    const ds4_tensor *w2_t = ergo_weight_desc(mtp, "dspark.markov_w2.weight", 30, rank, vocab, 0);
    if (!fc_t || !hn_t || !nm_t || !w1_t || !w2_t)
        return false;

    const ds4_tensor *cw_t = NULL, *cb_t = NULL;
    if (dm->enable_confidence_head) {
        uint32_t conf_in = d + (dm->confidence_head_with_markov ? rank : 0);
        cw_t = ergo_weight_desc(mtp, "dspark.confidence_head.weight", 0, conf_in, 0, 0);
        cb_t = ergo_weight_desc(mtp, "dspark.confidence_head.bias", 0, 1, 0, 0);
        if (!cw_t || !cb_t)
            return false;
    }

    dm->layers = calloc(dm->n_layers, sizeof(*dm->layers));
    if (!dm->layers)
        return false;

    uint64_t gpu_bytes = fc_t->bytes + hn_t->bytes + nm_t->bytes + w2_t->bytes;
    for (uint32_t l = 0; l < dm->n_layers; l++) {
        char name[96];
        const ds4_tensor *t;
        snprintf(name, sizeof(name), "dspark.blk.%u.attn_norm.weight", l);
        if (!(t = ergo_weight_desc(mtp, name, 0, d, 0, 0))) return false;
        gpu_bytes += t->bytes;
        snprintf(name, sizeof(name), "dspark.blk.%u.ffn_norm.weight", l);
        if (!(t = ergo_weight_desc(mtp, name, 0, d, 0, 0))) return false;
        gpu_bytes += t->bytes;
        snprintf(name, sizeof(name), "dspark.blk.%u.attn_q_norm.weight", l);
        if (!(t = ergo_weight_desc(mtp, name, 0, hd, 0, 0))) return false;
        gpu_bytes += t->bytes;
        snprintf(name, sizeof(name), "dspark.blk.%u.attn_k_norm.weight", l);
        if (!(t = ergo_weight_desc(mtp, name, 0, hd, 0, 0))) return false;
        gpu_bytes += t->bytes;
        snprintf(name, sizeof(name), "dspark.blk.%u.attn_qkv.weight", l);
        if (!(t = ergo_weight_desc(mtp, name, 30, d, (nq + 2 * nkv) * hd, 0))) return false;
        gpu_bytes += t->bytes;
        snprintf(name, sizeof(name), "dspark.blk.%u.attn_output.weight", l);
        if (!(t = ergo_weight_desc(mtp, name, 30, nq * hd, d, 0))) return false;
        gpu_bytes += t->bytes;
        snprintf(name, sizeof(name), "dspark.blk.%u.ffn_gate.weight", l);
        if (!(t = ergo_weight_desc(mtp, name, 30, d, inter, 0))) return false;
        gpu_bytes += t->bytes;
        snprintf(name, sizeof(name), "dspark.blk.%u.ffn_up.weight", l);
        if (!(t = ergo_weight_desc(mtp, name, 30, d, inter, 0))) return false;
        gpu_bytes += t->bytes;
        snprintf(name, sizeof(name), "dspark.blk.%u.ffn_down.weight", l);
        if (!(t = ergo_weight_desc(mtp, name, 30, inter, d, 0))) return false;
        gpu_bytes += t->bytes;
    }

    m->resident += gpu_bytes;
    if (!inspect && m->resident > m->budget) {
        fprintf(stderr, "ds4: Ergo + DSpark resident weights (%.2f GiB) exceed GPU budget (%.2f GiB)\n",
                ds4_bytes_to_gib(m->resident), ds4_bytes_to_gib(m->budget));
        return false;
    }
    if (inspect)
        return true;

    if (!ergo_dspark_load_fc_split(mtp, fc_t, dm) ||
        !(dm->hidden_norm = ergo_dspark_load_tensor(mtp, hn_t)) ||
        !(dm->norm = ergo_dspark_load_tensor(mtp, nm_t)) ||
        !(dm->markov_w2 = ergo_dspark_load_tensor(mtp, w2_t)))
        return false;

    for (uint32_t l = 0; l < dm->n_layers; l++) {
        ergo_dspark_layer *dl = &dm->layers[l];
        char name[96];
        snprintf(name, sizeof(name), "dspark.blk.%u.attn_norm.weight", l);
        if (!(dl->attn_norm = ergo_dspark_load_tensor(mtp, model_find_tensor(mtp, name)))) return false;
        snprintf(name, sizeof(name), "dspark.blk.%u.ffn_norm.weight", l);
        if (!(dl->ffn_norm = ergo_dspark_load_tensor(mtp, model_find_tensor(mtp, name)))) return false;
        snprintf(name, sizeof(name), "dspark.blk.%u.attn_q_norm.weight", l);
        if (!(dl->attn_q_norm = ergo_dspark_load_tensor(mtp, model_find_tensor(mtp, name)))) return false;
        snprintf(name, sizeof(name), "dspark.blk.%u.attn_k_norm.weight", l);
        if (!(dl->attn_k_norm = ergo_dspark_load_tensor(mtp, model_find_tensor(mtp, name)))) return false;
        snprintf(name, sizeof(name), "dspark.blk.%u.attn_qkv.weight", l);
        if (!(dl->attn_qkv = ergo_dspark_load_tensor(mtp, model_find_tensor(mtp, name)))) return false;
        dl->attn_kv_view = ds4_gpu_tensor_view(dl->attn_qkv,
                                               (uint64_t)nq * hd * d * sizeof(uint16_t),
                                               (uint64_t)2 * nkv * hd * d * sizeof(uint16_t));
        if (!dl->attn_kv_view) return false;
        snprintf(name, sizeof(name), "dspark.blk.%u.attn_output.weight", l);
        if (!(dl->attn_output = ergo_dspark_load_tensor(mtp, model_find_tensor(mtp, name)))) return false;
        snprintf(name, sizeof(name), "dspark.blk.%u.ffn_gate.weight", l);
        if (!(dl->ffn_gate = ergo_dspark_load_tensor(mtp, model_find_tensor(mtp, name)))) return false;
        snprintf(name, sizeof(name), "dspark.blk.%u.ffn_up.weight", l);
        if (!(dl->ffn_up = ergo_dspark_load_tensor(mtp, model_find_tensor(mtp, name)))) return false;
        snprintf(name, sizeof(name), "dspark.blk.%u.ffn_down.weight", l);
        if (!(dl->ffn_down = ergo_dspark_load_tensor(mtp, model_find_tensor(mtp, name)))) return false;
    }

    dm->markov_w1_host = malloc((size_t)w1_t->bytes);
    if (!dm->markov_w1_host || !ergo_read(mtp->fd, w1_t->abs_offset, w1_t->bytes, dm->markov_w1_host))
        return false;

    if (dm->enable_confidence_head) {
        dm->conf_weight_host = malloc((size_t)cw_t->bytes);
        if (!dm->conf_weight_host ||
            !ergo_read(mtp->fd, cw_t->abs_offset, cw_t->bytes, dm->conf_weight_host) ||
            !ergo_read(mtp->fd, cb_t->abs_offset, sizeof(float), &dm->conf_bias))
            return false;
    }

    return true;
}

static uint32_t ergo_dspark_kv_capacity(const ergo_dspark_model *dm, uint32_t ctx) {
    uint64_t limit = (uint64_t)dm->sliding_window + dm->block_size + 1u;
    return dm->sliding_window && limit < ctx ? (uint32_t)limit : ctx;
}

static uint64_t ergo_dspark_session_bytes(const ergo_dspark_model *dm, uint32_t ctx, uint32_t batch) {
    if (!dm)
        return 0;
    uint64_t kv_cap = ergo_dspark_kv_capacity(dm, ctx);
    uint64_t B = dm->block_size;
    uint64_t d = dm->dim;
    uint64_t nq = dm->nq, nkv = dm->nkv, hd = dm->hd, inter = dm->inter;
    uint64_t ctx_slice = batch < 64u ? batch : 64u;
    uint64_t rope_rows = B > ctx_slice ? B : ctx_slice;
    uint64_t kv_elems = (uint64_t)dm->n_layers * 2 * nkv * hd * kv_cap;
    uint64_t scratch_elems =
        (uint64_t)batch * d +
        ctx_slice * d +
        ctx_slice * 2 * nkv * hd +
        B * (3 * d + (nq + 2 * nkv) * hd + 2 * nq * hd + 2 * inter) +
        rope_rows * hd +
        B * dm->vocab_size +
        (B + 1) * dm->vocab_size +
        dm->markov_rank +
        dm->vocab_size;
    return (kv_elems + scratch_elems) * sizeof(float);
}

static void ergo_dspark_session_free(ergo_dspark_session *d) {
    if (!d)
        return;
    if (d->kv) {
        for (uint32_t l = 0; l < d->m->n_layers; l++)
            ds4_gpu_tensor_free(d->kv[l]);
        free(d->kv);
    }
    ds4_gpu_tensor *bufs[] = {
        d->ctx_acc, d->ctx_norm_slice, d->kv_buf, d->state, d->norm, d->qkv, d->q, d->attn,
        d->branch, d->gate, d->up, d->rope, d->base_logits, d->verify_logits_gpu,
        d->markov_emb, d->markov_bias};
    for (size_t i = 0; i < sizeof(bufs) / sizeof(*bufs); i++)
        ds4_gpu_tensor_free(bufs[i]);
    free(d->emb_host);
    free(d->rope_host);
    free(d->hidden_host);
    free(d->logits_host);
    free(d->verify_logits_host);
    free(d->draft_probs_host);
    free(d->markov_emb_host);
    free(d->pre_verify_logits_host);
    free(d->mask_emb_host);
    free(d);
}

static bool ergo_dspark_session_create(ergo_session *s, ds4_engine *e, uint32_t ctx) {
    ergo_dspark_model *dm = e->ergo->dspark;
    if (!dm)
        return true;
    ergo_dspark_session *d = calloc(1, sizeof(*d));
    if (!d)
        return false;
    s->dspark = d;
    d->m = dm;
    d->kv_cap = ergo_dspark_kv_capacity(dm, ctx);
    d->ctx_slice = s->batch < 64u ? s->batch : 64u;
    const uint64_t B = dm->block_size;
    const uint64_t dim = dm->dim, nq = dm->nq, nkv = dm->nkv, hd = dm->hd, inter = dm->inter;
    const uint64_t rope_rows = B > d->ctx_slice ? B : d->ctx_slice;

    d->kv = calloc(dm->n_layers, sizeof(*d->kv));
    if (!d->kv)
        return false;
    for (uint32_t l = 0; l < dm->n_layers; l++) {
        if (!(d->kv[l] = ergo_alloc(2 * nkv * hd * d->kv_cap)))
            return false;
    }

    d->ctx_acc = ergo_alloc((uint64_t)s->batch * dim);
    d->ctx_norm_slice = ergo_alloc((uint64_t)d->ctx_slice * dim);
    d->kv_buf = ergo_alloc((uint64_t)d->ctx_slice * 2 * nkv * hd);
    d->state = ergo_alloc(B * dim);
    d->norm = ergo_alloc(B * dim);
    d->qkv = ergo_alloc(B * (nq + 2 * nkv) * hd);
    d->q = ergo_alloc(B * nq * hd);
    d->attn = ergo_alloc(B * nq * hd);
    d->branch = ergo_alloc(B * dim);
    d->gate = ergo_alloc(B * inter);
    d->up = ergo_alloc(B * inter);
    d->rope = ergo_alloc(rope_rows * hd);
    d->base_logits = ergo_alloc(B * dm->vocab_size);
    d->verify_logits_gpu = ergo_alloc((B + 1) * dm->vocab_size);
    d->markov_emb = ergo_alloc(dm->markov_rank);
    d->markov_bias = ergo_alloc(dm->vocab_size);

    d->emb_host = malloc(B * dim * sizeof(float));
    d->rope_host = malloc(rope_rows * hd * sizeof(float));
    d->hidden_host = malloc(B * dim * sizeof(float));
    d->logits_host = malloc(dm->vocab_size * sizeof(float));
    d->verify_logits_host = malloc((B + 1) * dm->vocab_size * sizeof(float));
    d->markov_emb_host = malloc(dm->markov_rank * sizeof(float));
    d->pre_verify_logits_host = malloc(dm->vocab_size * sizeof(float));
    d->mask_emb_host = malloc(dim * sizeof(float));

    if (!d->ctx_acc || !d->ctx_norm_slice || !d->kv_buf || !d->state || !d->norm || !d->qkv ||
        !d->q || !d->attn || !d->branch || !d->gate || !d->up || !d->rope || !d->base_logits ||
        !d->verify_logits_gpu || !d->markov_emb || !d->markov_bias || !d->emb_host ||
        !d->rope_host || !d->hidden_host || !d->logits_host || !d->verify_logits_host ||
        !d->markov_emb_host || !d->pre_verify_logits_host || !d->mask_emb_host)
        return false;

    if (!ergo_read(s->io.fd, s->m->embedding->abs_offset + (uint64_t)dm->mask_token_id * dim * sizeof(float),
                   (uint64_t)dim * sizeof(float), d->mask_emb_host))
        return false;
    d->mask_emb_loaded = true;
    return true;
}

static void ergo_dspark_fill_rope(float *dst, uint32_t hd, float theta, uint32_t pos, uint32_t count) {
    for (uint32_t j = 0; j < hd; j += 2) {
        float inv = 1.0f / powf(theta, (float)j / (float)hd);
        for (uint32_t t = 0; t < count; t++) {
            double phase = (double)(pos + t) * inv;
            dst[(size_t)t * hd + j] = (float)cos(phase);
            dst[(size_t)t * hd + j + 1] = (float)sin(phase);
        }
    }
}

static bool ergo_dspark_ingest_kv(ergo_session *s, uint32_t pos, uint32_t count) {
    ergo_dspark_session *d = s->dspark;
    if (!d || !count || pos != d->kv_pos)
        return true;
    const ergo_dspark_model *dm = d->m;
    const uint32_t dim = dm->dim, nq = dm->nq, nkv = dm->nkv, hd = dm->hd;

    for (uint32_t off = 0; off < count; off += d->ctx_slice) {
        uint32_t n = count - off;
        if (n > d->ctx_slice)
            n = d->ctx_slice;
        ds4_gpu_tensor *acc_view = ds4_gpu_tensor_view(
            d->ctx_acc, (uint64_t)off * dim * sizeof(float), (uint64_t)n * dim * sizeof(float));
        if (!acc_view)
            return false;
        ergo_dspark_fill_rope(d->rope_host, hd, dm->rope_theta, pos + off, n);
        bool ok = ds4_gpu_tensor_write(d->rope, 0, d->rope_host, (uint64_t)n * hd * sizeof(float)) &&
                  ds4_gpu_begin_commands() &&
                  ergo_dspark_rows(dm, ERGO_NORM, n, dim, d->ctx_norm_slice, NULL, acc_view,
                                   dm->hidden_norm, NULL, NULL, 0, 1);
        ds4_gpu_tensor_free(acc_view);
        if (!ok)
            return false;
        for (uint32_t l = 0; l < dm->n_layers; l++) {
            const ergo_dspark_layer *dl = &dm->layers[l];
            ds4_ergo_args p = {
                .op = ERGO_DSPARK_PREP,
                .dim = hd,
                .rows = n * 2 * nkv,
                .heads = nq,
                .kv_heads = nkv,
                .head_dim = hd,
                .pos = pos + off,
                .cap = d->kv_cap,
                .used = 1,
                .eps = dm->rms_eps,
                .theta = dm->rope_theta,
            };
            if (!ds4_gpu_ergo_project(d->kv_buf, dl->attn_kv_view, d->ctx_norm_slice, 30, dim,
                                      2 * nkv * hd, n) ||
                !ds4_gpu_ergo_rows(&p, d->q, d->kv[l], d->kv_buf, dl->attn_q_norm, dl->attn_k_norm,
                                   d->rope))
                return false;
        }
        if (!ergo_fence())
            return false;
    }
    d->kv_pos = pos + count;
    return true;
}

static bool ergo_dspark_draft(ds4_session *session, int first_token, uint32_t pos, uint32_t n_logits) {
    ergo_session *s = session->ergo;
    ergo_dspark_session *d = s->dspark;
    const ergo_dspark_model *dm = d->m;
    const uint32_t B = dm->block_size;
    if (n_logits == 0 || n_logits > B)
        n_logits = B;
    const uint32_t dim = dm->dim, nq = dm->nq, nkv = dm->nkv, hd = dm->hd, inter = dm->inter;

    if ((uint32_t)first_token >= dm->vocab_size)
        return false;
    if (!ergo_read(s->io.fd,
                   s->m->embedding->abs_offset + (uint64_t)(uint32_t)first_token * dim * sizeof(float),
                   (uint64_t)dim * sizeof(float), d->emb_host))
        return false;
    for (uint32_t t = 1; t < B; t++)
        memcpy(d->emb_host + (size_t)t * dim, d->mask_emb_host, (size_t)dim * sizeof(float));

    ergo_dspark_fill_rope(d->rope_host, hd, dm->rope_theta, pos, B);
    if (!ds4_gpu_tensor_write(d->state, 0, d->emb_host, (uint64_t)B * dim * sizeof(float)) ||
        !ds4_gpu_tensor_write(d->rope, 0, d->rope_host, (uint64_t)B * hd * sizeof(float)) ||
        !ds4_gpu_begin_commands())
        return false;

    for (uint32_t l = 0; l < dm->n_layers; l++) {
        const ergo_dspark_layer *dl = &dm->layers[l];
        const uint32_t qkv_rows = (nq + 2 * nkv) * hd;
        ds4_ergo_args p = {
            .op = ERGO_DSPARK_PREP,
            .dim = hd,
            .rows = B * (nq + 2 * nkv),
            .heads = nq,
            .kv_heads = nkv,
            .head_dim = hd,
            .pos = pos,
            .cap = d->kv_cap,
            .window = dm->sliding_window,
            .used = 0,
            .eps = dm->rms_eps,
            .theta = dm->rope_theta,
        };
        if (!ergo_dspark_rows(dm, ERGO_NORM, B, dim, d->norm, NULL, d->state, dl->attn_norm, NULL, NULL,
                              0, 1) ||
            !ds4_gpu_ergo_project(d->qkv, dl->attn_qkv, d->norm, 30, dim, qkv_rows, B) ||
            !ds4_gpu_ergo_rows(&p, d->q, d->kv[l], d->qkv, dl->attn_q_norm, dl->attn_k_norm, d->rope))
            return false;

        p.op = ERGO_ATTN;
        p.rows = B * nq;
        p.used = dm->is_causal ? 0 : B;
        if (!ds4_gpu_ergo_rows(&p, d->attn, d->kv[l], d->q, NULL, NULL, NULL) ||
            !ds4_gpu_ergo_project(d->branch, dl->attn_output, d->attn, 30, nq * hd, dim, B) ||
            !ergo_dspark_rows(dm, ERGO_ADD, B, dim, d->state, d->state, d->branch, NULL, NULL, NULL, 0, 0) ||
            !ergo_dspark_rows(dm, ERGO_NORM, B, dim, d->norm, NULL, d->state, dl->ffn_norm, NULL, NULL, 0,
                              1) ||
            !ds4_gpu_ergo_project(d->gate, dl->ffn_gate, d->norm, 30, dim, inter, B) ||
            !ds4_gpu_ergo_project(d->up, dl->ffn_up, d->norm, 30, dim, inter, B) ||
            !ergo_dspark_rows(dm, ERGO_SILU_MUL, B, inter, d->gate, NULL, d->gate, NULL, d->up, NULL, 0,
                              0) ||
            !ds4_gpu_ergo_project(d->branch, dl->ffn_down, d->gate, 30, inter, dim, B) ||
            !ergo_dspark_rows(dm, ERGO_ADD, B, dim, d->state, d->state, d->branch, NULL, NULL, NULL, 0, 0))
            return false;
    }

    if (!ergo_dspark_rows(dm, ERGO_NORM, n_logits, dim, d->norm, NULL, d->state, dm->norm, NULL, NULL, 0, 1) ||
        !ds4_gpu_ergo_project(d->base_logits, s->m->output, d->norm, 30, dim, dm->vocab_size, n_logits) ||
        !ergo_fence() ||
        !ds4_gpu_tensor_read(d->norm, 0, d->hidden_host, (uint64_t)n_logits * dim * sizeof(float)))
        return false;

    return true;
}

static bool ergo_dspark_markov_step(ds4_session *session, uint32_t row, int prev_token,
                                    float *conf_prob_out) {
    ergo_dspark_session *d = session->ergo->dspark;
    const ergo_dspark_model *dm = d->m;
    const uint32_t rank = dm->markov_rank;
    const uint32_t dim = dm->dim;
    const uint32_t vocab = dm->vocab_size;

    if ((uint32_t)prev_token >= vocab)
        return false;

    const uint16_t *w1_row = dm->markov_w1_host + (size_t)(uint32_t)prev_token * rank;
    for (uint32_t i = 0; i < rank; i++)
        d->markov_emb_host[i] = ergo_dspark_bf16_to_f32(w1_row[i]);

    float conf_prob = 1.0f;
    if (dm->enable_confidence_head) {
        const float *h_row = d->hidden_host + (size_t)row * dim;
        double acc = (double)dm->conf_bias;
        for (uint32_t i = 0; i < dim; i++)
            acc += (double)dm->conf_weight_host[i] * (double)h_row[i];
        if (dm->confidence_head_with_markov) {
            const float *cw_m = dm->conf_weight_host + dim;
            for (uint32_t i = 0; i < rank; i++)
                acc += (double)cw_m[i] * (double)d->markov_emb_host[i];
        }
        conf_prob = sigmoid_stable((float)acc);
    }
    if (conf_prob_out)
        *conf_prob_out = conf_prob;
    if (session->engine->dspark_confidence_threshold > 0.0f &&
        conf_prob < session->engine->dspark_confidence_threshold) {
        return true;
    }

    ds4_gpu_tensor *base_row = ds4_gpu_tensor_view(
        d->base_logits, (uint64_t)row * vocab * sizeof(float), (uint64_t)vocab * sizeof(float));
    if (!base_row)
        return false;
    bool ok = ds4_gpu_tensor_write(d->markov_emb, 0, d->markov_emb_host, (uint64_t)rank * sizeof(float)) &&
              ds4_gpu_begin_commands() &&
              ds4_gpu_ergo_project(d->markov_bias, dm->markov_w2, d->markov_emb, 30, rank, vocab, 1) &&
              ergo_dspark_rows(dm, ERGO_ADD, 1, vocab, base_row, base_row, d->markov_bias, NULL, NULL, NULL,
                               0, 0) &&
              ergo_fence() &&
              ds4_gpu_tensor_read(base_row, 0, d->logits_host, (uint64_t)vocab * sizeof(float));
    ds4_gpu_tensor_free(base_row);
    return ok;
}

static int ergo_session_speculate(ds4_session *s, int first_token, int cap, int eos, bool ignore_eos,
                                  ds4_think_mode think_mode, float temperature, int top_k, float top_p,
                                  float min_p, uint64_t *rng, int *accepted, char *err, size_t errlen) {
    ds4_engine *e = s->engine;
    ergo_session *g = s->ergo;
    ergo_dspark_session *d = g->dspark;
    if (!accepted || cap < 1 || !s->checkpoint_valid || g->failed)
        return -1;
    const uint32_t pos = (uint32_t)s->checkpoint.len;
    if (cap > (int)(g->ctx - pos))
        cap = (int)(g->ctx - pos);
    if (cap < 1)
        return 0;
    if (d && cap > (int)(d->m->block_size + 1u))
        cap = (int)(d->m->block_size + 1u);
    if (cap > (int)g->batch)
        cap = (int)g->batch;
    const uint32_t draft_cap = ds4_dspark_env_u32("DS4_DSPARK_VERIFY_CAP", 0);
    if (draft_cap && draft_cap < (uint32_t)cap - 1u)
        cap = (int)draft_cap + 1;

    const bool stats = ds4_dspark_stats_enabled();
    s->dspark_stats.cycles++;
    s->dspark_stats.first_tokens++;

    bool ready = d && !e->quality && !e->dspark_strict && cap > 1 && first_token != eos &&
                 pos > 0 && d->kv_pos == pos;
    if (ready && ds4_session_cancelled(s)) {
        snprintf(err, errlen, "interrupted");
        return -1;
    }
    ready = ready && !ds4_session_dspark_scheduler_should_skip(s);
    if (!ready) {
        s->dspark_stats.no_draft++;
        if (ds4_session_eval(s, first_token, err, errlen))
            return -1;
        accepted[0] = first_token;
        return 1;
    }

    if (!ds4_gpu_ergo_bind_device(e->gpu_cfg.device_indices[0])) {
        snprintf(err, errlen, "cannot select Ergo GPU for DSpark");
        return -1;
    }

    const bool exact = temperature > 0.0f && e->dspark_exact_sampling;
    if (exact && !d->draft_probs_host) {
        d->draft_probs_host = malloc((size_t)d->m->block_size * DS4_N_VOCAB * sizeof(float));
        if (!d->draft_probs_host) {
            snprintf(err, errlen, "out of memory for Ergo DSpark draft_probs");
            return -1;
        }
    }

    const double started = now_sec();
    if (!ergo_dspark_draft(s, first_token, pos, (uint32_t)(cap - 1)))
        goto fail;

    int tokens[DS4_DSPARK_MAX_BLOCK_SIZE + 1];
    tokens[0] = first_token;
    uint32_t count = 1;
    for (; count < (uint32_t)cap; count++) {
        const uint32_t row = count - 1u;
        float conf_prob = 1.0f;
        if (!ergo_dspark_markov_step(s, row, tokens[row], &conf_prob))
            goto fail;
        if (e->dspark_confidence_threshold > 0.0f && conf_prob < e->dspark_confidence_threshold)
            break;
        if (exact) {
            float *q = d->draft_probs_host + (size_t)row * DS4_N_VOCAB;
            if (!rng || !sample_build_probabilities(d->logits_host, DS4_N_VOCAB, temperature, top_k,
                                                    top_p, min_p, q))
                goto fail;
            tokens[count] = sample_probabilities(q, DS4_N_VOCAB, rng);
        } else {
            tokens[count] = sample_argmax(d->logits_host, DS4_N_VOCAB);
        }
        if (ignore_eos && ds4_token_is_stop_for_think_mode(e, tokens[count], think_mode))
            break;
        if (tokens[count] == eos) {
            count++;
            break;
        }
    }

    if (count == 1) {
        s->dspark_stats.no_draft++;
        if (stats)
            s->dspark_stats.propose_ms += (now_sec() - started) * 1000.0;
        ds4_session_dspark_scheduler_note(s, 0, true, 0.0);
        if (ds4_session_eval(s, first_token, err, errlen))
            return -1;
        accepted[0] = first_token;
        return 1;
    }

    if (ds4_session_cancelled(s)) {
        snprintf(err, errlen, "interrupted");
        return -1;
    }

    const double proposed = now_sec();
    s->dspark_stats.proposed_tokens += count - 1u;
    if (stats) {
        s->dspark_stats.propose_ms += (proposed - started) * 1000.0;
        ds4_dspark_stats_note_len(s->dspark_stats.draft_len_hist, count - 1u);
    }

    memcpy(d->pre_verify_logits_host, s->logits, (size_t)DS4_N_VOCAB * sizeof(float));

    bool interrupted = false;
    if (!ergo_forward_ex(s, tokens, count, pos, pos + count, false, d->verify_logits_host, false,
                         &interrupted)) {
        if (interrupted) {
            snprintf(err, errlen, "interrupted");
            return -1;
        }
        goto fail;
    }

    uint32_t keep = 1;
    int correction = -1;
    for (; keep < count; keep++) {
        const float *p_logits = d->verify_logits_host + (size_t)(keep - 1u) * DS4_N_VOCAB;
        if (!exact) {
            if (sample_argmax(p_logits, DS4_N_VOCAB) != tokens[keep])
                break;
        } else {
            float *q = d->draft_probs_host + (size_t)(keep - 1u) * DS4_N_VOCAB;
            if (!sample_build_probabilities(p_logits, DS4_N_VOCAB, temperature, top_k, top_p, min_p,
                                            s->sample_probs))
                goto fail;
            const int token = tokens[keep];
            if (sample_rng_f32(rng) * q[token] > s->sample_probs[token]) {
                correction = sample_residual_probabilities(s->sample_probs, q, DS4_N_VOCAB, rng);
                break;
            }
        }
    }

    for (uint32_t i = 0; i < keep; i++)
        token_vec_push(&s->checkpoint, tokens[i]);
    s->checkpoint_valid = true;
    memcpy(s->logits, d->verify_logits_host + (size_t)(keep - 1u) * DS4_N_VOCAB,
           (size_t)DS4_N_VOCAB * sizeof(float));

    if (!ergo_dspark_ingest_kv(g, pos, keep))
        goto fail;

    d->verify_start = pos;
    d->verify_count = count;
    d->rewind_end = pos + keep;

    for (uint32_t i = 0; i < keep; i++)
        accepted[i] = tokens[i];

    const uint32_t accepted_drafts = keep - 1u;
    ds4_session_dspark_scheduler_note(s, accepted_drafts, false, 0.0);
    s->dspark_stats.accepted_draft_tokens += accepted_drafts;
    if (keep == count)
        s->dspark_stats.full_accepts++;
    else
        s->dspark_stats.partial_accepts++;
    if (stats) {
        s->dspark_stats.verify_ms += (now_sec() - proposed) * 1000.0;
        ds4_dspark_stats_note_len(s->dspark_stats.accepted_len_hist, accepted_drafts);
        if (keep == count) {
            s->dspark_stats.direct_full_commits++;
        } else {
            s->dspark_stats.direct_partial_commits++;
        }
    }

    if (correction >= 0) {
        if (ds4_session_eval(s, correction, err, errlen))
            return -1;
        accepted[keep++] = correction;
        d->rewind_end = (uint32_t)s->checkpoint.len;
    }

    if (getenv("DS4_DSPARK_SPEC_LOG"))
        fprintf(stderr, "ds4: Ergo DSpark proposed=%u accepted=%u draft=%.3f ms verify=%.3f ms\n",
                count - 1u, accepted_drafts, (proposed - started) * 1000.0,
                (now_sec() - proposed) * 1000.0);
    if (stats)
        s->dspark_stats.total_ms += (now_sec() - started) * 1000.0;
    return (int)keep;

fail:
    if (ds4_gpu_commands_active())
        (void)ds4_gpu_end_commands();
    g->failed = true;
    s->checkpoint_valid = false;
    if (stats)
        s->dspark_stats.verifier_errors++;
    snprintf(err, errlen, "Ergo DSpark draft/verification failed at position %u", pos);
    return -1;
}

static bool ergo_session_rewind_speculative(ds4_session *s, int pos) {
    if (!s || !s->ergo || !s->ergo->dspark || !s->checkpoint_valid || pos < 0)
        return false;
    ergo_dspark_session *d = s->ergo->dspark;
    if (d->rewind_end != (uint32_t)s->checkpoint.len ||
        (uint32_t)pos < d->verify_start || (uint32_t)pos >= d->rewind_end)
        return false;
    if ((uint32_t)pos == d->verify_start) {
        memcpy(s->logits, d->pre_verify_logits_host, (size_t)DS4_N_VOCAB * sizeof(float));
    } else {
        memcpy(s->logits, d->verify_logits_host + (size_t)((uint32_t)pos - d->verify_start - 1u) * DS4_N_VOCAB,
               (size_t)DS4_N_VOCAB * sizeof(float));
    }
    s->checkpoint.len = pos;
    d->kv_pos = (uint32_t)pos;
    d->rewind_end = (uint32_t)pos;
    return true;
}

int ds4_session_ergo_dspark_probe(ds4_session *s, int first_token, int *out_tokens,
                                  float *out_step_logits, float *out_conf_probs, int max_steps) {
    if (!s || !s->ergo || !s->ergo->dspark || !s->checkpoint_valid || max_steps <= 0)
        return -1;
    ergo_dspark_session *d = s->ergo->dspark;
    const uint32_t pos = (uint32_t)s->checkpoint.len;
    if (!pos || d->kv_pos != pos)
        return -1;
    if (!ds4_gpu_ergo_bind_device(s->engine->gpu_cfg.device_indices[0]))
        return -1;
    uint32_t steps = d->m->block_size;
    if ((uint32_t)max_steps < steps)
        steps = (uint32_t)max_steps;
    if (!ergo_dspark_draft(s, first_token, pos, steps))
        return -1;
    int prev = first_token;
    const float saved_thresh = s->engine->dspark_confidence_threshold;
    s->engine->dspark_confidence_threshold = 0.0f;
    for (uint32_t row = 0; row < steps; row++) {
        float conf = 1.0f;
        if (!ergo_dspark_markov_step(s, row, prev, &conf)) {
            s->engine->dspark_confidence_threshold = saved_thresh;
            return -1;
        }
        int tok = sample_argmax(d->logits_host, DS4_N_VOCAB);
        if (out_tokens)
            out_tokens[row] = tok;
        if (out_conf_probs)
            out_conf_probs[row] = conf;
        if (out_step_logits)
            memcpy(out_step_logits + (size_t)row * DS4_N_VOCAB, d->logits_host,
                   (size_t)DS4_N_VOCAB * sizeof(float));
        prev = tok;
    }
    s->engine->dspark_confidence_threshold = saved_thresh;
    return (int)steps;
}

void ds4_session_ergo_dspark_get_stats(const ds4_session *s, uint64_t *proposed_out,
                                       uint64_t *accepted_out, uint64_t *cycles_out) {
    if (proposed_out)
        *proposed_out = s ? s->dspark_stats.proposed_tokens : 0;
    if (accepted_out)
        *accepted_out = s ? s->dspark_stats.accepted_draft_tokens : 0;
    if (cycles_out)
        *cycles_out = s ? s->dspark_stats.cycles : 0;
}
