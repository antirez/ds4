/* Mistral 5 (Nano / Flash / Mini) Metal compute kernels.
 *
 * Implements wide residual reader/writer, clamped Squared ReLU, Gated
 * DeltaProduct (causal depthwise conv1d + n_h=3 Householder recurrence +
 * Mamba2 grouped gated RMSNorm), NoPE MQA + optional DSA indexer, and
 * Latent Shortcut MoE (router + multi-quant experts via qwen4_row_dot).
 * Math mirrors the mistral5_ref_* scalar reference in ds4.c.
 */

static inline float m5_sigmoid(float x) {
    if (x >= 0.0f) {
        const float e = exp(-x);
        return 1.0f / (1.0f + e);
    }
    const float e = exp(x);
    return e / (1.0f + e);
}

static inline float m5_silu(float x) {
    return x * m5_sigmoid(x);
}

static inline float m5_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return exp(x);
    return log(1.0f + exp(x));
}

static inline float m5_logsigmoid(float x) {
    if (x >= 0.0f) return -log(1.0f + exp(-x));
    return x - log(1.0f + exp(x));
}

static inline float m5_sqrelu_val(float v, float clamp_scale) {
    if (clamp_scale > 0.0f) v = clamp_scale * tanh(v / clamp_scale);
    return v > 0.0f ? v * v : 0.0f;
}

static inline float m5_dequant_elem(device const char *row, uint weight_type, uint idx) {
    if (weight_type == 0) {
        return ((device const float *)row)[idx];
    } else if (weight_type == 1) {
        return (float)((device const half *)row)[idx];
    } else if (weight_type == 30) {
        return as_type<float>(uint(((device const ushort *)row)[idx]) << 16);
    } else if (weight_type == 8) {
        device const char *b = row + (idx >> 5) * 34;
        return (float)(*(device const half *)b) * (float)b[2 + (idx & 31u)];
    } else if (weight_type == 39) {
        device const uchar *b = (device const uchar *)(row + (idx >> 5) * 17);
        const float d = ds4_metal_e8m0_to_f32(b[0]);
        const uint j = idx & 31u;
        const uchar q = b[1 + (j & 15u)];
        return d * ds4_metal_mxfp4_values[j < 16u ? (q & 0xfu) : (q >> 4)];
    } else if (weight_type == 2) {
        device const uchar *b = (device const uchar *)(row + (idx >> 5) * 18);
        const float d = (float)(*(device const half *)b);
        const uint j = idx & 31u;
        const uchar q = b[2 + (j & 15u)];
        return d * ((float)(j < 16u ? (q & 0xfu) : (q >> 4)) - 8.0f);
    } else if (weight_type == 12) {
        device const uchar *blk = (device const uchar *)(row + (idx >> 8) * 144);
        const float d = (float)(*(device const half *)blk);
        const float dmin = (float)(*(device const half *)(blk + 2));
        const uint k = idx & 255u;
        const uint g = k >> 5;
        device const uchar *sc = blk + 4;
        uint s, mn;
        if (g < 4u) { s = sc[g] & 63u; mn = sc[g + 4u] & 63u; }
        else { s = (sc[g + 4u] & 0xFu) | ((sc[g - 4u] & 0xC0u) >> 2); mn = (sc[g + 4u] >> 4) | ((sc[g] & 0xC0u) >> 2); }
        const uchar q = blk[16 + (g >> 1) * 32 + (k & 31u)];
        return (d * (float)s) * (float)((q >> ((g & 1u) * 4u)) & 0xFu) - (dmin * (float)mn);
    }
    return 0.0f;
}

/* --- 1. Embedding lookup + wide-residual replication -------------------- */

struct ds4_metal_args_m5_embed {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_wr;
    uint32_t weight_type;
    uint64_t row_bytes;
};

kernel void kernel_m5_embed_replicate(
        constant ds4_metal_args_m5_embed & args,
        device const int32_t *token_ids,
        device const char    *embd_table,
        device float         *R_out,    /* [T][n_wr][E] */
        uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= args.n_embd || t >= args.n_tokens) return;
    const uint tok = (uint)token_ids[t];
    device const char *row = embd_table + (uint64_t)tok * args.row_bytes;
    const float v = m5_dequant_elem(row, args.weight_type, d);
    const uint64_t base = (uint64_t)t * args.n_wr * args.n_embd;
    for (uint k = 0; k < args.n_wr; k++) {
        R_out[base + (uint64_t)k * args.n_embd + d] = v;
    }
}

/* --- 2. Fused Wide Residual Reader + RMSNorm ---------------------------- */

struct ds4_metal_args_m5_wr_read_rms {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_wr;
    float    eps;
};

kernel void kernel_m5_wr_read_rms(
        constant ds4_metal_args_m5_wr_read_rms & args,
        device const float *R,           /* [T][n_wr][E] */
        device const float *read_logits, /* [n_wr] */
        device const float *norm_w,      /* [E] */
        device float       *out,         /* [T][E] */
        uint tgpig [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tg_sz [[threads_per_threadgroup]]) {
    const uint t = tgpig;
    if (t >= args.n_tokens) return;

    const uint E = args.n_embd;
    const uint WR = args.n_wr;
    device const float *Rt = R + (uint64_t)t * WR * E;
    device float *ot = out + (uint64_t)t * E;

    float w[8];
    for (uint k = 0; k < WR; k++) w[k] = m5_sigmoid(read_logits[k]);

    float partial = 0.0f;
    for (uint d = tid; d < E; d += tg_sz) {
        float acc = 0.0f;
        for (uint k = 0; k < WR; k++) acc += w[k] * Rt[(uint64_t)k * E + d];
        ot[d] = acc;
        partial += acc * acc;
    }

    threadgroup float smem[256];
    smem[tid] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tg_sz >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv = rsqrt(smem[0] / (float)E + args.eps);
    for (uint d = tid; d < E; d += tg_sz) {
        ot[d] = ot[d] * inv * norm_w[d];
    }
}

/* --- 3. Wide Residual Writer (with optional fused u0 + u1 add) ---------- */

struct ds4_metal_args_m5_wr_write {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_wr;
    uint32_t has_add;
    float    max_forget;
};

kernel void kernel_m5_wr_write(
        constant ds4_metal_args_m5_wr_write & args,
        device float       *R,            /* [T][n_wr][E] */
        device const float *u,            /* [T][E] */
        device const float *u_add,        /* [T][E] (optional) */
        device const float *write_logits, /* [n_wr] */
        device const float *retain_logits,/* [n_wr] */
        uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= args.n_embd || t >= args.n_tokens) return;

    const uint E = args.n_embd;
    const uint WR = args.n_wr;
    float uv = u[(uint64_t)t * E + d];
    if (args.has_add) uv += u_add[(uint64_t)t * E + d];

    device float *Rt = R + (uint64_t)t * WR * E;
    for (uint k = 0; k < WR; k++) {
        const float gamma = 1.0f - args.max_forget * m5_sigmoid(-retain_logits[k]);
        const float wr = 2.0f * m5_sigmoid(write_logits[k]);
        const uint64_t idx = (uint64_t)k * E + d;
        Rt[idx] = gamma * Rt[idx] + wr * uv;
    }
}

/* --- 4. RMSNorm & LayerNorm & Clamped Squared ReLU ---------------------- */

struct ds4_metal_args_m5_norm {
    uint32_t n_tokens;
    uint32_t dim;
    uint32_t dst_row_offset;
    float    eps;
};

kernel void kernel_m5_rmsnorm(
        constant ds4_metal_args_m5_norm & args,
        device const float *x,
        device const float *g,
        device float       *out,
        uint tgpig [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tg_sz [[threads_per_threadgroup]]) {
    const uint t = tgpig;
    if (t >= args.n_tokens) return;
    const uint D = args.dim;
    device const float *xt = x + (uint64_t)t * D;
    device float *ot = out + (uint64_t)(args.dst_row_offset + t) * D;

    float ss = 0.0f;
    for (uint d = tid; d < D; d += tg_sz) ss += xt[d] * xt[d];
    threadgroup float smem[256];
    smem[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_sz >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = rsqrt(smem[0] / (float)D + args.eps);
    for (uint d = tid; d < D; d += tg_sz) ot[d] = xt[d] * inv * g[d];
}

kernel void kernel_m5_layernorm(
        constant ds4_metal_args_m5_norm & args,
        device const float *x,
        device const float *g,
        device const float *b,
        device float       *out,
        uint tgpig [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tg_sz [[threads_per_threadgroup]]) {
    const uint t = tgpig;
    if (t >= args.n_tokens) return;
    const uint D = args.dim;
    device const float *xt = x + (uint64_t)t * D;
    device float *ot = out + (uint64_t)(args.dst_row_offset + t) * D;

    threadgroup float smem[256];
    float sum = 0.0f;
    for (uint d = tid; d < D; d += tg_sz) sum += xt[d];
    smem[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_sz >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float mean = smem[0] / (float)D;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float var = 0.0f;
    for (uint d = tid; d < D; d += tg_sz) {
        const float diff = xt[d] - mean;
        var += diff * diff;
    }
    smem[tid] = var;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_sz >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = rsqrt(smem[0] / (float)D + args.eps);
    for (uint d = tid; d < D; d += tg_sz) ot[d] = (xt[d] - mean) * inv * g[d] + b[d];
}

struct ds4_metal_args_m5_sqrelu {
    uint32_t count;
    float    clamp_scale;
};

kernel void kernel_m5_sqrelu(
        constant ds4_metal_args_m5_sqrelu & args,
        device float *x,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.count) return;
    x[gid] = m5_sqrelu_val(x[gid], args.clamp_scale);
}

/* --- 5. Gated DeltaProduct: Causal Depthwise Conv1d + SiLU -------------- */

struct ds4_metal_args_m5_conv {
    uint32_t n_tokens;
    uint32_t channels;
    uint32_t conv_k;
    uint32_t save_t0;
};

kernel void kernel_m5_conv1d_silu(
        constant ds4_metal_args_m5_conv & args,
        device const float *x,            /* [T][C] */
        device const float *cw,           /* [C][conv_k] */
        device float       *hist,         /* [conv_k - 1][C] (updated in-place) */
        device float       *out,          /* [T][C] */
        device float       *hist_snap_t0, /* [conv_k - 1][C] (written after t==0 when save_t0!=0) */
        uint gid [[thread_position_in_grid]]) {
    const uint c = gid;
    if (c >= args.channels) return;
    const uint C = args.channels;
    const uint CK = args.conv_k;
    const uint HT = CK > 1u ? CK - 1u : 0u;
    const uint T = args.n_tokens;

    float hbuf[8];
    for (uint k = 0; k < HT; k++) hbuf[k] = hist[(uint64_t)k * C + c];

    device const float *wc = cw + (uint64_t)c * CK;
    for (uint t = 0; t < T; t++) {
        const float xv = x[(uint64_t)t * C + c];
        float s = 0.0f;
        for (uint k = 0; k < HT; k++) s += wc[k] * hbuf[k];
        s += wc[HT] * xv;
        out[(uint64_t)t * C + c] = m5_silu(s);
        for (uint k = 0; k + 1u < HT; k++) hbuf[k] = hbuf[k + 1u];
        if (HT > 0u) hbuf[HT - 1u] = xv;
        if (t == 0u && args.save_t0 != 0u) {
            for (uint k = 0; k < HT; k++) hist_snap_t0[(uint64_t)k * C + c] = hbuf[k];
        }
    }

    for (uint k = 0; k < HT; k++) hist[(uint64_t)k * C + c] = hbuf[k];
}

/* --- 6. Gated DeltaProduct: Householder Recurrence Scan ----------------- */

struct ds4_metal_args_m5_gdp_scan {
    uint32_t n_tokens;
    uint32_t qk_heads;
    uint32_t v_heads;
    uint32_t qk_head_dim;
    uint32_t v_head_dim;
    uint32_t num_householder;
    float    decay_lower_bound;
    uint32_t save_t0;
};

/* One threadgroup per V head h; threads_per_threadgroup = v_head_dim (32 or 64).
 * Thread j owns column j of S[h, 0..qk_d-1, j] in registers across all T tokens! */
kernel void kernel_m5_gdp_scan(
        constant ds4_metal_args_m5_gdp_scan & args,
        device const float *q,         /* [T][qk_h * qk_d] */
        device const float *k,         /* [T][qk_h * nh * qk_d] */
        device const float *v,         /* [T][v_h * nh * v_d] */
        device const float *dec_raw,   /* [T][v_h] */
        device const float *beta_raw,  /* [T][v_h * nh] */
        device const float *a_log,     /* [v_h] */
        device const float *dt_bias,   /* [v_h] */
        device float       *S_buf,     /* [v_h][qk_d][v_d] (updated in-place) */
        device float       *o_out,     /* [T][v_h * v_d] */
        device float       *S_snap_t0, /* [v_h][qk_d][v_d] (written after t==0 when save_t0!=0) */
        uint tgpig [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]]) {
    const uint h = tgpig;
    const uint j = tid;
    const uint qk_d = args.qk_head_dim;
    const uint v_d = args.v_head_dim;
    if (h >= args.v_heads || j >= v_d) return;

    const uint group_rep = args.v_heads / args.qk_heads;
    const uint qkh = h / group_rep;
    const uint nh = args.num_householder;
    const uint qk_dim = args.qk_heads * qk_d;
    const uint v_dim = args.v_heads * v_d;
    const float q_scale = rsqrt((float)qk_d);
    const float a_exp = exp(a_log[h]);
    const float dt_b = dt_bias[h];
    const float lb = args.decay_lower_bound;

    /* Load column j of S[h] into thread-local storage (qk_d <= 128). */
    device float *Sh = S_buf + (uint64_t)h * qk_d * v_d;
    float s_col[128];
    for (uint i = 0; i < qk_d; i++) s_col[i] = Sh[i * v_d + j];

    /* Shared q/k normalized vectors for current step (qk_d <= 128). */
    threadgroup float q_norm[128];
    threadgroup float k_norm[128];
    threadgroup float red[64];

    for (uint t = 0; t < args.n_tokens; t++) {
        float ld = -a_exp * m5_softplus(dec_raw[(uint64_t)t * args.v_heads + h] + dt_b);
        if (lb < 0.0f && ld < lb) ld = lb;
        const float g_decay = exp(ld);

        /* Decay applied ONLY before u = 0 */
        for (uint i = 0; i < qk_d; i++) s_col[i] *= g_decay;

        for (uint u = 0; u < nh; u++) {
            device const float *ku = k + (uint64_t)t * nh * qk_dim + (uint64_t)(qkh * nh + u) * qk_d;
            float kss = 0.0f;
            for (uint i = j; i < qk_d; i += v_d) {
                const float kv = ku[i];
                k_norm[i] = kv;
                kss += kv * kv;
            }
            red[j] = kss;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = v_d >> 1; s > 0; s >>= 1) {
                if (j < s) red[j] += red[j + s];
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            const float kinv = rsqrt(red[0] + 1e-6f);
            for (uint i = j; i < qk_d; i += v_d) k_norm[i] *= kinv;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float beta = m5_sigmoid(beta_raw[(uint64_t)t * nh * args.v_heads + h * nh + u]);
            const float vu_j = v[(uint64_t)t * nh * v_dim + (uint64_t)(h * nh + u) * v_d + j];

            float v_pred = 0.0f;
            for (uint i = 0; i < qk_d; i++) v_pred += s_col[i] * k_norm[i];
            const float diff = (vu_j - v_pred) * beta;
            for (uint i = 0; i < qk_d; i++) s_col[i] += k_norm[i] * diff;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        /* L2-normalize q[t, qkh] and scale by 1/sqrt(qk_d), then readout */
        device const float *qt = q + (uint64_t)t * qk_dim + (uint64_t)qkh * qk_d;
        float qss = 0.0f;
        for (uint i = j; i < qk_d; i += v_d) {
            const float qv = qt[i];
            q_norm[i] = qv;
            qss += qv * qv;
        }
        red[j] = qss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = v_d >> 1; s > 0; s >>= 1) {
            if (j < s) red[j] += red[j + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float qinv = rsqrt(red[0] + 1e-6f) * q_scale;
        for (uint i = j; i < qk_d; i += v_d) q_norm[i] *= qinv;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float acc = 0.0f;
        for (uint i = 0; i < qk_d; i++) acc += s_col[i] * q_norm[i];
        o_out[(uint64_t)t * v_dim + (uint64_t)h * v_d + j] = acc;
        if (t == 0u && args.save_t0 != 0u) {
            device float *Ssnap = S_snap_t0 + (uint64_t)h * qk_d * v_d;
            for (uint i = 0; i < qk_d; i++) Ssnap[i * v_d + j] = s_col[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0; i < qk_d; i++) Sh[i * v_d + j] = s_col[i];
}

/* --- 7. Gated DeltaProduct: Mamba2 Grouped Gated RMSNorm ---------------- */

struct ds4_metal_args_m5_gdp_gnorm {
    uint32_t n_tokens;
    uint32_t n_groups;
    uint32_t group_size;
    float    eps;
};

kernel void kernel_m5_gdp_gated_rms(
        constant ds4_metal_args_m5_gdp_gnorm & args,
        device const float *o,      /* [T][v_dim] */
        device const float *gate,   /* [T][v_dim] */
        device const float *norm_w, /* [v_dim] */
        device float       *out,    /* [T][v_dim] */
        uint2 tgpig  [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint2 tg_sz2 [[threads_per_threadgroup]]) {
    const uint tg_sz = tg_sz2.x;
    const uint g = tgpig.x;
    const uint t = tgpig.y;
    if (g >= args.n_groups || t >= args.n_tokens) return;

    const uint GS = args.group_size;
    const uint v_dim = args.n_groups * GS;
    const uint64_t base = (uint64_t)t * v_dim + (uint64_t)g * GS;

    float ss = 0.0f;
    for (uint i = tid; i < GS; i += tg_sz) {
        const float gv = o[base + i] * m5_silu(gate[base + i]);
        out[base + i] = gv;
        ss += gv * gv;
    }

    threadgroup float smem[128];
    smem[tid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_sz >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv = rsqrt(smem[0] / (float)GS + args.eps);
    const uint wbase = g * GS;
    for (uint i = tid; i < GS; i += tg_sz) {
        out[base + i] = out[base + i] * inv * norm_w[wbase + i];
    }
}

/* --- 8. NoPE MQA KV Store, DSA Indexer Top-K, and Attention ------------- */

struct ds4_metal_args_m5_kv_store {
    uint32_t n_tokens;
    uint32_t kv_dim;
    uint32_t pos0;
};

kernel void kernel_m5_kv_store(
        constant ds4_metal_args_m5_kv_store & args,
        device const float *k_in,
        device const float *v_in,
        device float       *kv_k,
        device float       *kv_v,
        uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= args.kv_dim || t >= args.n_tokens) return;
    const uint64_t src = (uint64_t)t * args.kv_dim + d;
    const uint64_t dst = (uint64_t)(args.pos0 + t) * args.kv_dim + d;
    kv_k[dst] = k_in[src];
    kv_v[dst] = v_in[src];
}

struct ds4_metal_args_m5_dsa_select {
    uint32_t n_tokens;
    uint32_t pos0;
    uint32_t idx_heads;
    uint32_t idx_head_dim;
    uint32_t top_k;
};

/* One threadgroup per token t: score all causal keys 0..pos0+t, then pick top_k. */
kernel void kernel_m5_dsa_select(
        constant ds4_metal_args_m5_dsa_select & args,
        device const float *qi,    /* [T][ih * id] */
        device const float *wi,    /* [T][ih] */
        device const float *idx_k, /* [cap][id] */
        device float       *scores,/* [T][pos0 + T] scratch */
        device int32_t     *sel,   /* [T][top_k] */
        uint tgpig [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tg_sz [[threads_per_threadgroup]]) {
    const uint t = tgpig;
    if (t >= args.n_tokens) return;
    const uint n_keys = args.pos0 + t + 1u;
    const uint ih = args.idx_heads;
    const uint id = args.idx_head_dim;
    const uint K = args.top_k;
    const uint stride_sc = args.pos0 + args.n_tokens;
    device int32_t *selt = sel + (uint64_t)t * K;

    if (n_keys <= K) {
        for (uint j = tid; j < n_keys; j += tg_sz) selt[j] = (int32_t)j;
        return;
    }

    const float w_scale = rsqrt((float)(ih * id));
    device const float *qit = qi + (uint64_t)t * ih * id;
    device const float *wit = wi + (uint64_t)t * ih;
    device float *sct = scores + (uint64_t)t * stride_sc;

    for (uint j = tid; j < n_keys; j += tg_sz) {
        device const float *kj = idx_k + (uint64_t)j * id;
        float sc = 0.0f;
        for (uint h = 0; h < ih; h++) {
            device const float *qih = qit + (uint64_t)h * id;
            float dot = 0.0f;
            for (uint d = 0; d < id; d++) dot += qih[d] * kj[d];
            if (dot > 0.0f) sc += (wit[h] * w_scale) * dot;
        }
        sct[j] = sc;
    }
    threadgroup_barrier(mem_flags::mem_device);

    /* Iterative parallel argmax extraction for K elements (exact tie-break on smaller j). */
    threadgroup float best_v[256];
    threadgroup uint  best_j[256];
    for (uint k = 0; k < K; k++) {
        float lv = -3.402823466e+38f;
        uint  lj = 0xffffffffu;
        for (uint j = tid; j < n_keys; j += tg_sz) {
            const float v = sct[j];
            if (v > lv || (v == lv && j < lj)) { lv = v; lj = j; }
        }
        best_v[tid] = lv;
        best_j[tid] = lj;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_sz >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                const float rv = best_v[tid + s];
                const uint  rj = best_j[tid + s];
                if (rv > best_v[tid] || (rv == best_v[tid] && rj < best_j[tid])) {
                    best_v[tid] = rv;
                    best_j[tid] = rj;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0) {
            selt[k] = (int32_t)best_j[0];
            sct[best_j[0]] = -3.402823466e+38f;
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

struct ds4_metal_args_m5_attn {
    uint32_t n_tokens;
    uint32_t pos0;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t dsa_top_k; /* 0 = dense causal, >0 = sparse sel */
};

/* One threadgroup per (head h, token t); tg_sz = 128 (or head_dim if <= 256).
 * Online softmax over causal (or DSA-selected) keys. */
kernel void kernel_m5_attn_nope_mqa(
        constant ds4_metal_args_m5_attn & args,
        device const float   *q,    /* [T][H * HD] */
        device const float   *kv_k, /* [cap][KV_H * HD] */
        device const float   *kv_v, /* [cap][KV_H * HD] */
        device const int32_t *sel,  /* [T][dsa_top_k] (when dsa_top_k > 0) */
        device float         *out,  /* [T][H * HD] */
        uint2 tgpig  [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint2 tg_sz2 [[threads_per_threadgroup]]) {
    const uint tg_sz = tg_sz2.x;
    const uint h = tgpig.x;
    const uint t = tgpig.y;
    if (h >= args.n_heads || t >= args.n_tokens) return;

    const uint HD = args.head_dim;
    const uint KV_H = args.n_kv_heads;
    const uint KV_DIM = KV_H * HD;
    const uint kvh = h / (args.n_heads / KV_H);
    const float scale = rsqrt((float)HD);
    const uint n_causal = args.pos0 + t + 1u;
    const bool use_sel = (args.dsa_top_k > 0u) && (n_causal > args.dsa_top_k);
    const uint n_keys = use_sel ? args.dsa_top_k : n_causal;

    device const float *qh = q + (uint64_t)t * args.n_heads * HD + (uint64_t)h * HD;
    device const int32_t *selt = use_sel ? (sel + (uint64_t)t * args.dsa_top_k) : nullptr;

    /* Load qh into threadgroup memory (HD <= 256) */
    threadgroup float q_sh[256];
    for (uint d = tid; d < HD; d += tg_sz) q_sh[d] = qh[d] * scale;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Each thread accumulates up to 4 dims of output (HD <= 256, tg_sz >= 64) */
    float o_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_run = -3.402823466e+38f;
    float l_run = 0.0f;

    threadgroup float red[256];
    for (uint s = 0; s < n_keys; s++) {
        const uint j = use_sel ? (uint)selt[s] : s;
        device const float *kj = kv_k + (uint64_t)j * KV_DIM + (uint64_t)kvh * HD;
        device const float *vj = kv_v + (uint64_t)j * KV_DIM + (uint64_t)kvh * HD;

        float dot = 0.0f;
        for (uint d = tid; d < HD; d += tg_sz) dot += q_sh[d] * kj[d];
        red[tid] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint st = tg_sz >> 1; st > 0; st >>= 1) {
            if (tid < st) red[tid] += red[tid + st];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float score = red[0];
        const float m_new = max(m_run, score);
        const float alpha = m_run > -1.0e30f ? exp(m_run - m_new) : 0.0f;
        const float p = exp(score - m_new);
        l_run = l_run * alpha + p;
        m_run = m_new;

        uint slot = 0;
        for (uint d = tid; d < HD; d += tg_sz, slot++) {
            o_acc[slot] = o_acc[slot] * alpha + p * vj[d];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *oh = out + (uint64_t)t * args.n_heads * HD + (uint64_t)h * HD;
    const float inv_l = l_run > 0.0f ? (1.0f / l_run) : 0.0f;
    uint slot = 0;
    for (uint d = tid; d < HD; d += tg_sz, slot++) {
        oh[d] = o_acc[slot] * inv_l;
    }
}

/* --- 9. Latent Shortcut MoE Router -------------------------------------- */

struct ds4_metal_args_m5_router {
    uint32_t n_tokens;
    uint32_t n_experts;
    uint32_t top_k;
    uint32_t bias_logit;
    float    routed_scale;
};

kernel void kernel_m5_moe_router(
        constant ds4_metal_args_m5_router & args,
        device const float *logits,  /* [T][NE] */
        device const float *biases,  /* [NE] */
        device int32_t     *top_idx, /* [T][K] */
        device float       *top_w,   /* [T][K] */
        uint gid [[thread_position_in_grid]]) {
    const uint t = gid;
    if (t >= args.n_tokens) return;
    const uint NE = args.n_experts;
    const uint K = args.top_k;
    device const float *lt = logits + (uint64_t)t * NE;

    uint  idx[16];
    float sc[16];
    for (uint k = 0; k < K; k++) { idx[k] = 0xffffffffu; sc[k] = -3.402823466e+38f; }

    for (uint e = 0; e < NE; e++) {
        const float lv = lt[e];
        const float s = (args.bias_logit ? lv : m5_sigmoid(lv)) + biases[e];
        uint ins = K;
        while (ins > 0u && (s > sc[ins - 1u] || (s == sc[ins - 1u] && e < idx[ins - 1u]))) {
            ins--;
        }
        if (ins < K) {
            for (uint k = K - 1u; k > ins; k--) { sc[k] = sc[k - 1u]; idx[k] = idx[k - 1u]; }
            sc[ins] = s;
            idx[ins] = e;
        }
    }

    float ls[16];
    float mx = -3.402823466e+38f;
    for (uint k = 0; k < K; k++) {
        ls[k] = m5_logsigmoid(lt[idx[k]]);
        if (ls[k] > mx) mx = ls[k];
    }
    float denom = 0.0f;
    for (uint k = 0; k < K; k++) {
        ls[k] = exp(ls[k] - mx);
        denom += ls[k];
    }

    device int32_t *it = top_idx + (uint64_t)t * K;
    device float   *wt = top_w   + (uint64_t)t * K;
    const float mult = args.routed_scale / denom;
    for (uint k = 0; k < K; k++) {
        it[k] = (int32_t)idx[k];
        wt[k] = ls[k] * mult;
    }
}

/* --- 10. MoE Routed Experts (multi-quant via qwen4_row_dot) ------------- */

struct ds4_metal_args_m5_moe_up {
    uint32_t n_tokens;
    uint32_t top_k;
    uint32_t latent_dim;
    uint32_t ff_exp;
    uint32_t weight_type;
    uint32_t pad0;
    uint64_t row_bytes;
    uint64_t exp_bytes;
    float    clamp_scale;
    uint32_t pad1;
};

/* Grid: (ceil(ff_exp / 4), top_k, n_tokens); threadsPerThreadgroup = (32, 4, 1) */
kernel void kernel_m5_moe_experts_up_sqrelu(
        constant ds4_metal_args_m5_moe_up & args,
        device const float   *latent,   /* [T][LD] */
        device const int32_t *top_idx,  /* [T][K] */
        device const char    *w_up,     /* [NE][FE][LD] */
        device float         *h_out,    /* [T][K][FE] */
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgpig.x * 4u + (uint)sgitg;
    const uint k = tgpig.y;
    const uint t = tgpig.z;
    if (row >= args.ff_exp || k >= args.top_k || t >= args.n_tokens) return;

    const int32_t ei = top_idx[(uint64_t)t * args.top_k + k];
    if (ei < 0) return;
    const uint e = (uint)ei;
    device const char  *wrow = w_up + (uint64_t)e * args.exp_bytes + (uint64_t)row * args.row_bytes;
    device const float *xt   = latent + (uint64_t)t * args.latent_dim;
    const float v = qwen4_row_dot(wrow, xt, args.weight_type, args.latent_dim, tiisg);
    if (tiisg == 0) {
        h_out[((uint64_t)t * args.top_k + k) * args.ff_exp + row] = m5_sqrelu_val(v, args.clamp_scale);
    }
}

struct ds4_metal_args_m5_moe_down {
    uint32_t n_tokens;
    uint32_t top_k;
    uint32_t ff_exp;
    uint32_t latent_dim;
    uint32_t weight_type;
    uint32_t pad0;
    uint64_t row_bytes;
    uint64_t exp_bytes;
};

/* Grid: (ceil(latent_dim / 4), n_tokens, 1); threadsPerThreadgroup = (32, 4, 1) */
kernel void kernel_m5_moe_experts_down_accum(
        constant ds4_metal_args_m5_moe_down & args,
        device const float   *h_in,    /* [T][K][FE] */
        device const int32_t *top_idx, /* [T][K] */
        device const float   *top_w,   /* [T][K] */
        device const char    *w_dn,    /* [NE][LD][FE] */
        device float         *out,     /* [T][LD] */
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgpig.x * 4u + (uint)sgitg;
    const uint t = tgpig.y;
    if (row >= args.latent_dim || t >= args.n_tokens) return;

    float acc = 0.0f;
    for (uint k = 0; k < args.top_k; k++) {
        const int32_t ei = top_idx[(uint64_t)t * args.top_k + k];
        if (ei < 0) continue;
        const uint e = (uint)ei;
        const float wk = top_w[(uint64_t)t * args.top_k + k];
        device const char  *wrow = w_dn + (uint64_t)e * args.exp_bytes + (uint64_t)row * args.row_bytes;
        device const float *ht   = h_in + ((uint64_t)t * args.top_k + k) * args.ff_exp;
        const float y = qwen4_row_dot(wrow, ht, args.weight_type, args.ff_exp, tiisg);
        acc += wk * y;
    }
    if (tiisg == 0) {
        out[(uint64_t)t * args.latent_dim + row] = acc;
    }
}

/* Vectorized MXFP4 (type 39) 2-row-per-simdgroup dot product.
 * Each 17-byte block encodes 32 weights: b[0] = E8M0 scale, b[1..16] = 16 nibble bytes
 * (low nibbles -> elements 0..15, high nibbles -> elements 16..31).
 * 4 lanes per block (8 blocks/iter/simdgroup); each lane loads 4 bytes = 8 weights and
 * 2 aligned float4 activation vectors ONCE for both rows! */
static inline float2 m5_mxfp4_dot2(device const char *row0, device const char *row1,
                                   bool has_row1, device const float *x,
                                   uint in_dim, ushort tiisg) {
    const uint nb = in_dim >> 5;
    const uint ix = (uint)(tiisg >> 2); /* 0..7: block stride = 8 */
    const uint it = (uint)(tiisg & 3u); /* 0..3: 4 bytes = 8 weights per block */
    float a0 = 0.0f;
    float a1 = 0.0f;

    for (uint ib = ix; ib < nb; ib += 8u) {
        device const float *xb = x + (ib << 5) + (it << 2);
        const float4 xlo = *(device const float4 *)(xb);
        const float4 xhi = *(device const float4 *)(xb + 16u);

        {
            device const uchar *b = (device const uchar *)(row0 + (uint64_t)ib * 17u);
            const float d = ds4_metal_e8m0_to_f32(b[0]);
            device const uchar *qp = b + 1u + (it << 2);
            const uint q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
            const float s =
                xlo.x * ds4_metal_mxfp4_values[q0 & 0xfu] +
                xlo.y * ds4_metal_mxfp4_values[q1 & 0xfu] +
                xlo.z * ds4_metal_mxfp4_values[q2 & 0xfu] +
                xlo.w * ds4_metal_mxfp4_values[q3 & 0xfu] +
                xhi.x * ds4_metal_mxfp4_values[q0 >> 4] +
                xhi.y * ds4_metal_mxfp4_values[q1 >> 4] +
                xhi.z * ds4_metal_mxfp4_values[q2 >> 4] +
                xhi.w * ds4_metal_mxfp4_values[q3 >> 4];
            a0 = fma(d, s, a0);
        }

        if (has_row1) {
            device const uchar *b = (device const uchar *)(row1 + (uint64_t)ib * 17u);
            const float d = ds4_metal_e8m0_to_f32(b[0]);
            device const uchar *qp = b + 1u + (it << 2);
            const uint q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
            const float s =
                xlo.x * ds4_metal_mxfp4_values[q0 & 0xfu] +
                xlo.y * ds4_metal_mxfp4_values[q1 & 0xfu] +
                xlo.z * ds4_metal_mxfp4_values[q2 & 0xfu] +
                xlo.w * ds4_metal_mxfp4_values[q3 & 0xfu] +
                xhi.x * ds4_metal_mxfp4_values[q0 >> 4] +
                xhi.y * ds4_metal_mxfp4_values[q1 >> 4] +
                xhi.z * ds4_metal_mxfp4_values[q2 >> 4] +
                xhi.w * ds4_metal_mxfp4_values[q3 >> 4];
            a1 = fma(d, s, a1);
        }
    }
    return float2(simd_sum(a0), has_row1 ? simd_sum(a1) : 0.0f);
}

/* Grid: (ceil(ff_exp / 8), top_k, n_tokens); threadsPerThreadgroup = (32, 4, 1) */
kernel void kernel_m5_moe_up_sqrelu_mxfp4(
        constant ds4_metal_args_m5_moe_up & args,
        device const float   *latent,   /* [T][LD] */
        device const int32_t *top_idx,  /* [T][K] */
        device const char    *w_up,     /* [NE][FE][LD] */
        device float         *h_out,    /* [T][K][FE] */
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * 4u + (uint)sgitg) * 2u;
    const uint k = tgpig.y;
    const uint t = tgpig.z;
    if (row0 >= args.ff_exp || k >= args.top_k || t >= args.n_tokens) return;
    const bool has1 = (row0 + 1u) < args.ff_exp;

    const int32_t ei = top_idx[(uint64_t)t * args.top_k + k];
    if (ei < 0) return;
    const uint e = (uint)ei;
    device const char  *wbase = w_up + (uint64_t)e * args.exp_bytes + (uint64_t)row0 * args.row_bytes;
    device const float *xt    = latent + (uint64_t)t * args.latent_dim;
    const float2 v = m5_mxfp4_dot2(wbase, wbase + args.row_bytes, has1, xt, args.latent_dim, tiisg);
    if (tiisg == 0) {
        const uint64_t out_off = ((uint64_t)t * args.top_k + k) * args.ff_exp + row0;
        h_out[out_off] = m5_sqrelu_val(v.x, args.clamp_scale);
        if (has1) h_out[out_off + 1u] = m5_sqrelu_val(v.y, args.clamp_scale);
    }
}

/* Grid: (ceil(latent_dim / 8), n_tokens, 1); threadsPerThreadgroup = (32, 4, 1) */
kernel void kernel_m5_moe_down_accum_mxfp4(
        constant ds4_metal_args_m5_moe_down & args,
        device const float   *h_in,    /* [T][K][FE] */
        device const int32_t *top_idx, /* [T][K] */
        device const float   *top_w,   /* [T][K] */
        device const char    *w_dn,    /* [NE][LD][FE] */
        device float         *out,     /* [T][LD] */
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * 4u + (uint)sgitg) * 2u;
    const uint t = tgpig.y;
    if (row0 >= args.latent_dim || t >= args.n_tokens) return;
    const bool has1 = (row0 + 1u) < args.latent_dim;

    float2 acc = float2(0.0f);
    for (uint k = 0; k < args.top_k; k++) {
        const int32_t ei = top_idx[(uint64_t)t * args.top_k + k];
        if (ei < 0) continue;
        const uint e = (uint)ei;
        const float wk = top_w[(uint64_t)t * args.top_k + k];
        device const char  *wbase = w_dn + (uint64_t)e * args.exp_bytes + (uint64_t)row0 * args.row_bytes;
        device const float *ht    = h_in + ((uint64_t)t * args.top_k + k) * args.ff_exp;
        const float2 y = m5_mxfp4_dot2(wbase, wbase + args.row_bytes, has1, ht, args.ff_exp, tiisg);
        acc = fma(float2(wk), y, acc);
    }
    if (tiisg == 0) {
        const uint64_t out_off = (uint64_t)t * args.latent_dim + row0;
        out[out_off] = acc.x;
        if (has1) out[out_off + 1u] = acc.y;
    }
}

/* --- 11. Generic Multi-Quant Dense GEMV (for BF16/MXFP4/Q2_K/IQ2_XXS) --- */

struct ds4_metal_args_m5_gemv {
    uint32_t n_tokens;
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t weight_type;
    uint64_t row_bytes;
};

kernel void kernel_m5_dense_gemv(
        constant ds4_metal_args_m5_gemv & args,
        device const float *x,   /* [T][in_dim] */
        device const char  *w,   /* [out_dim][in_dim] */
        device float       *out, /* [T][out_dim] */
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tgpig.x * 4u + (uint)sgitg;
    const uint t = tgpig.y;
    if (row >= args.out_dim || t >= args.n_tokens) return;
    device const char  *wrow = w + (uint64_t)row * args.row_bytes;
    device const float *xt   = x + (uint64_t)t * args.in_dim;
    const float v = qwen4_row_dot(wrow, xt, args.weight_type, args.in_dim, tiisg);
    if (tiisg == 0) out[(uint64_t)t * args.out_dim + row] = v;
}

/* --- 12. TP Expert Shard Filter --- */

struct ds4_metal_args_m5_tp_filter {
    uint32_t count;
    uint32_t exp_first;
    uint32_t exp_count;
};

kernel void kernel_m5_tp_filter_experts(
        constant ds4_metal_args_m5_tp_filter & args,
        device const int32_t *idx_in,
        device const float   *w_in,
        device int32_t       *idx_out,
        device float         *w_out,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.count) return;
    const int32_t e = idx_in[gid];
    if (e >= (int32_t)args.exp_first && e < (int32_t)(args.exp_first + args.exp_count)) {
        idx_out[gid] = e - (int32_t)args.exp_first;
        w_out[gid]   = w_in[gid];
    } else {
        idx_out[gid] = -1;
        w_out[gid]   = 0.0f;
    }
}

/* Pixtral uses adjacent real/imaginary pairs. All heads share the same
 * precomputed row/column angles for a patch. */
struct m5_vis_args { uint rows, heads; };

kernel void kernel_m5_vis_rope(
        constant m5_vis_args &args,
        device float2 *q, device float2 *k,
        device const float *rc, device const float *rs,
        uint i [[thread_position_in_grid]]) {
    if (i >= args.rows * args.heads * 64u) return;
    const uint j = (i / (64u * args.heads)) * 64u + i % 64u;
    const float c = rc[j], s = rs[j];
    const float2 a = q[i], b = k[i];
    q[i] = a * c + float2(-a.y, a.x) * s;
    k[i] = b * c + float2(-b.y, b.x) * s;
}

/* Four 128-wide queries share each K/V load. The 2x2 merge guarantees
 * a multiple of four patches. Online softmax avoids a quadratic score buffer. */
kernel void kernel_m5_vis_attention(
        constant m5_vis_args &args,
        device const float4 *q, device const float4 *k, device const float4 *v,
        device float4 *out,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint stride = args.heads * 32u;
    const uint start = group.y * 32u + lane;
    const uint row = group.x * 4u * stride + start;
    const float4 q0 = q[row], q1 = q[row + stride];
    const float4 q2 = q[row + 2u * stride], q3 = q[row + 3u * stride];
    float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float4 m = -INFINITY, denom = 0.0f;
    for (uint j = 0; j < args.rows; j++) {
        const uint i = j * stride + start;
        const float4 key = k[i], value = v[i];
        const float4 score = simd_sum(float4(dot(q0, key), dot(q1, key),
                                             dot(q2, key), dot(q3, key))) * rsqrt(128.0f);
        const float4 next = max(score, m);
        const float4 old = exp(m - next), p = exp(score - next);
        denom = denom * old + p;
        a0 = a0 * old.x + p.x * value;
        a1 = a1 * old.y + p.y * value;
        a2 = a2 * old.z + p.z * value;
        a3 = a3 * old.w + p.w * value;
        m = next;
    }
    out[row]               = a0 / denom.x;
    out[row + stride]      = a1 / denom.y;
    out[row + 2u * stride] = a2 / denom.z;
    out[row + 3u * stride] = a3 / denom.w;
}

/* PatchMerger flattens [channel, dy, dx], unlike Qwen's patch-major order. */
kernel void kernel_m5_vis_merge(
        constant uint2 &shape, device const float *x, device float4 *out,
        uint2 gid [[thread_position_in_grid]]) {
    const uint width = shape.x, dim = shape.y;
    if (gid.x >= dim) return;
    const uint patch = (gid.y / (width / 2u)) * 2u * width + (gid.y % (width / 2u)) * 2u;
    device const float *p = x + patch * dim + gid.x;
    out[gid.y * dim + gid.x] = float4(p[0], p[dim], p[width * dim], p[(width + 1u) * dim]);
}

kernel void kernel_m5_vis_gelu(
        constant uint2 &args, device float *x, uint i [[thread_position_in_grid]]) {
    if (i >= args.x) return;
    const float a = x[i];
    const float t = args.y ? tanh(0.7978845608028654f * (a + 0.044715f * a * a * a))
                           : qwen4_vis_erf(a * 0.7071067811865475f);
    x[i] = 0.5f * a * (1.0f + t);
}
