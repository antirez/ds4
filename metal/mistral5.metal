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
        uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    if (c >= args.channels) return;
    const uint C = args.channels;
    const uint CK = args.conv_k;
    const uint HT = CK > 1u ? CK - 1u : 0u;
    const uint T = args.n_tokens;

    // Only the first tile reads the incoming history. Each later tile
    // gets its three preceding values directly from the input.
    if (CK == 4 && T >= 16 && !args.save_t0) {
        const uint32_t first = gid.y * 8u;
        device const float *prev = first ? x + (first - 3) * C : hist;
        float a = prev[c], b = prev[C + c], d = prev[2 * C + c];
        device const float *w = cw + c * 4;
        for (uint32_t t = first; t < T && t < first + 8; t++) {
            const float v = x[t * C + c];
            const float y = a * w[0] + b * w[1] + d * w[2] + v * w[3];
            out[t * C + c] = m5_silu(y);
            a = b; b = d; d = v;
        }
        if (!first) {
            for (uint32_t j = 0; j < 3; j++) hist[j * C + c] = x[(T - 3 + j) * C + c];
        }
        return;
    }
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

/* Each column evolves independently. Give two columns to one SIMD
 * group and split their 128 rows across its lanes. This keeps the state
 * in registers and replaces the barriers inside every Householder step
 * with SIMD reductions. The two released models have the same layout. */
kernel void kernel_m5_gdp_scan_simd(
        constant ds4_metal_args_m5_gdp_scan & args,
        device const float4 *q, device const float4 *k, device const float2 *v,
        device const float *dec, device const float *beta,
        device const float *a_log, device const float *dt_bias,
        device float2 *state, device float2 *out, device float2 *snap,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint h = group.y, col = 4u * group.x + sg;
    const uint H = args.v_heads;
    device float2 *base = state + (h * 128u + 4u * lane) * 32u + col;
    float2 s[4];
    for (uint i = 0; i < 4; i++) s[i] = base[i * 32u];
    const float a = -exp(a_log[h]), b = dt_bias[h];
    const float lb = args.decay_lower_bound;
    for (uint t = 0; t < args.n_tokens; t++) {
        const uint row = t * H + h;
        const float ld = a * m5_softplus(dec[row] + b);
        const float decay = exp(lb < 0.0f ? max(ld, lb) : ld);
        for (uint i = 0; i < 4; i++) s[i] *= decay;
        for (uint u = 0; u < 3; u++) {
            const uint step = 3u * row + u;
            float4 key = k[step * 32u + lane];
            key *= rsqrt(simd_sum(dot(key, key)) + 1e-6f);
            float2 pred = 0;
            for (uint i = 0; i < 4; i++) pred += key[i] * s[i];
            const float2 delta = m5_sigmoid(beta[step]) * (v[step * 32u + col] - simd_sum(pred));
            for (uint i = 0; i < 4; i++) s[i] += key[i] * delta;
        }
        // Preserve the first token for a possible MTP rejection.
        if (args.save_t0 && t == 0) {
            device float2 *saved = snap + (base - state);
            for (uint i = 0; i < 4; i++) saved[i * 32u] = s[i];
        }
        float4 query = q[row * 32u + lane];
        query *= rsqrt(simd_sum(dot(query, query)) + 1e-6f) * rsqrt(128.0f);
        float2 sum = 0;
        for (uint i = 0; i < 4; i++) sum += query[i] * s[i];
        sum = simd_sum(sum);
        if (lane == 0) out[row * 32u + col] = sum;
    }
    for (uint i = 0; i < 4; i++) base[i * 32u] = s[i];
}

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

/* Multiply 32 keys by 32 query heads. A tile spans eight queries
 * on Nano and four on Flash. Slide the final tile inward so every matrix
 * load stays in bounds, and store only this tile's own causal scores. */
kernel void kernel_m5_dsa_scores_mm(
        constant ds4_metal_args_m5_dsa_select &a,
        device const float *qi, device const float *wi,
        device const float *keys, device float *scores,
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint stride = a.pos0 + a.n_tokens;
    const uint nq = 32u / a.idx_heads;
    const uint t0 = min(group.y * nq, a.n_tokens - nq);
    const uint j0 = min(group.x * 32u, stride - 32u);
    if (group.x * 32u >= a.pos0 + t0 + nq || a.pos0 + t0 + nq <= a.top_k) return;

    simdgroup_float8x8 acc[4];
    for (uint i = 0; i < 4; i++) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (uint k = 0; k < 128; k += 8) {
        simdgroup_float8x8 key;
        simdgroup_load(key, keys + (j0 + sg * 8) * 128 + k, 128, 0, true);
        for (uint i = 0; i < 4; i++) {
            simdgroup_float8x8 q;
            simdgroup_load(q, qi + (t0 * a.idx_heads + i * 8) * 128 + k, 128, 0, false);
            simdgroup_multiply_accumulate(acc[i], q, key, acc[i]);
        }
    }
    threadgroup float partial[32 * 32];
    for (uint i = 0; i < 4; i++)
        simdgroup_store(acc[i], partial + i * 256 + sg * 8, 32, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint j = j0 + tid % 32;
    if (j < group.x * 32u) return;
    for (uint r = tid / 32; r < nq; r += 4) {
        const uint t = t0 + r;
        if (t < group.y * nq || j > a.pos0 + t || a.pos0 + t < a.top_k) continue;
        float score = 0;
        for (uint h = 0; h < a.idx_heads; h++)
            score += wi[t * a.idx_heads + h] * max(0.0f, partial[(r * a.idx_heads + h) * 32 + tid % 32]);
        scores[t * stride + j] = score * rsqrt((float)(a.idx_heads * 128));
    }
}

/* One SIMD group scores one key. Selection sees only the causal prefix. */
kernel void kernel_m5_dsa_scores(
        constant ds4_metal_args_m5_dsa_select & args,
        device const float *qi, device const float *wi,
        device const float *idx_k, device float *scores,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint t = group.y, j = group.x * 8u + sg;
    const uint stride = args.pos0 + args.n_tokens;
    if (j > args.pos0 + t || args.pos0 + t < args.top_k) return;
    device float *row = scores + (uint64_t)t * stride;
    const uint ih = args.idx_heads, id = args.idx_head_dim;
    device const float *key = idx_k + (uint64_t)j * id;
    float score = 0.0f;
    for (uint h = 0; h < ih; h++) {
        const uint64_t qh = (uint64_t)t * ih + h;
        float sum = 0.0f;
        for (uint d = lane; d < id; d += 32u) sum += qi[qh * id + d] * key[d];
        score += wi[qh] * max(0.0f, simd_sum(sum));
    }
    if (lane == 0) row[j] = score * rsqrt((float)(ih * id));
}

/* ReLU produces many exactly equal zero scores. Preserve the CPU router's
 * lower-position tie break, including +/-0. Determine the Kth score by
 * four radix passes, then collect winners in position order. */
static inline uint m5_score_key(float x) {
    const uint bits = as_type<uint>(x == 0.0f ? 0.0f : x);
    return bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
}

kernel void kernel_m5_dsa_select(
        constant ds4_metal_args_m5_dsa_select & args,
        device const float *scores, device int32_t *sel,
        uint t [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint n = args.pos0 + t + 1, k = args.top_k;
    if (n <= k) return;
    device const float *row = scores + (uint64_t)t * (args.pos0 + args.n_tokens);
    device int32_t *dst = sel + (uint64_t)t * k;
    threadgroup atomic_uint bins[256];
    threadgroup uint threshold, need;
    if (tid == 0) { threshold = 0; need = k; }
    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&bins[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint mask = shift == 24 ? 0u : (~0u << (shift + 8));
        for (uint j = tid; j < n; j += 256) {
            uint key = m5_score_key(row[j]);
            if ((key & mask) == threshold)
                atomic_fetch_add_explicit(&bins[(key >> shift) & 255], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // A single SIMD group scans the 256 bins from high to low.
        if (sg == 0) {
            uint left = need;
            for (int b = 255; b >= 0; b -= 32) {
                const uint value = atomic_load_explicit(&bins[b - lane], memory_order_relaxed);
                const uint prior = simd_prefix_exclusive_sum(value);
                if (prior < left && prior + value >= left) {
                    threshold |= uint(b - lane) << shift;
                    need = left - prior;
                }
                const uint step = simd_sum(value);
                if (step >= left) break;
                left -= step;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Reserve the last 'need' slots for ties. Each SIMD group computes
    // local ranks. The eight group counts make the ranks global.
    threadgroup uint2 counts[8];
    uint2 base = uint2(0, k - need);
    for (uint start = 0; start < n; start += 256) {
        const uint j = start + tid;
        const uint key = j < n ? m5_score_key(row[j]) : 0;
        const uint2 take = uint2(key > threshold, key == threshold && j < n);
        const uint2 rank = simd_prefix_exclusive_sum(take);
        const uint2 count = simd_sum(take);
        if (lane == 0) counts[sg] = count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint2 pos = base + rank;
        for (uint i = 0; i < 8; i++) {
            if (i < sg) pos += counts[i];
            base += counts[i];
        }
        if (take.x) dst[pos.x] = (int)j;
        if (take.y && pos.y < k) dst[pos.y] = (int)j;
        threadgroup_barrier(mem_flags::mem_threadgroup);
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

/* Both models share one key and value head. Two adjacent query heads
 * use the same positions and softmax schedule, so load each K/V just once. */
kernel void kernel_m5_attn_pair(
        constant ds4_metal_args_m5_attn &a,
        device const float *q, device const float *kv_k, device const float *kv_v,
        device const int *sel, device float *out,
        uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint t = group.y, h = 2 * group.x;
    const uint count = a.pos0 + t + 1, lane = tid % 32, sg = tid / 32;
    const bool sparse = a.dsa_top_k && count > a.dsa_top_k;
    const uint n = sparse ? a.dsa_top_k : count;
    const uint row = (t * a.n_heads + h) * 256;
    float2 query[8], acc[8] = {};
    for (uint i = 0; i < 8; i++) {
        const uint p = row + 32 * i + lane;
        query[i] = float2(q[p], q[p+256]) * (1.0f / 16);
    }
    float2 peak = -INFINITY, den = 0;
    for (uint s = sg; s < n; s += 8) {
        const uint j = sparse ? (uint)sel[t * a.dsa_top_k + s] : s;
        const uint base = j * 256 + lane;
        float2 prod = 0;
        for (uint i = 0; i < 8; i++) prod += query[i] * kv_k[base + 32*i];
        const float2 score = simd_sum(prod);
        const float2 next = max(peak, score);
        const float2 alpha = exp(peak - next), beta = exp(score - next);
        for (uint i = 0; i < 8; i++) acc[i] = acc[i] * alpha + beta * kv_v[base + 32*i];
        den = den * alpha + beta;
        peak = next;
    }
    threadgroup float2 part[8][256], high[8], weight[8];
    if (!lane) { high[sg] = peak; weight[sg] = den; }
    for (uint i = 0; i < 8; i++) part[sg][32*i + lane] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 m = high[0];
    for (uint i = 1; i < 8; i++) m = max(m, high[i]);
    float2 total = 0, val = 0;
    for (uint i = 0; i < 8; i++) {
        const float2 f = exp(high[i] - m);
        total += f * weight[i];
        val += f * part[i][tid];
    }
    out[row + tid] = val.x / total.x;
    out[row + 256 + tid] = val.y / total.y;
}

/* kernel_m5_attn_pair for four adjacent query heads: each K/V row is read
 * once for four heads. Every head runs the same operations in the same order
 * as in kernel_m5_attn_pair (float4 lanes instead of float2), so results are
 * identical. The partials are merged in two 16 KiB passes (heads 0-1, 2-3). */
kernel void kernel_m5_attn_quad(
        constant ds4_metal_args_m5_attn &a,
        device const float *q, device const float *kv_k, device const float *kv_v,
        device const int *sel, device float *out,
        uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint t = group.y, h = 4 * group.x;
    const uint count = a.pos0 + t + 1, lane = tid % 32, sg = tid / 32;
    const bool sparse = a.dsa_top_k && count > a.dsa_top_k;
    const uint n = sparse ? a.dsa_top_k : count;
    const uint row = (t * a.n_heads + h) * 256;
    float4 query[8], acc[8] = {};
    for (uint i = 0; i < 8; i++) {
        const uint p = row + 32 * i + lane;
        query[i] = float4(q[p], q[p+256], q[p+512], q[p+768]) * (1.0f / 16);
    }
    float4 peak = -INFINITY, den = 0;
    for (uint s = sg; s < n; s += 8) {
        const uint j = sparse ? (uint)sel[t * a.dsa_top_k + s] : s;
        const uint base = j * 256 + lane;
        float4 prod = 0;
        for (uint i = 0; i < 8; i++) prod += query[i] * kv_k[base + 32*i];
        const float4 score = simd_sum(prod);
        const float4 next = max(peak, score);
        const float4 alpha = exp(peak - next), beta = exp(score - next);
        for (uint i = 0; i < 8; i++) acc[i] = acc[i] * alpha + beta * kv_v[base + 32*i];
        den = den * alpha + beta;
        peak = next;
    }
    threadgroup float2 part[8][256], high[8], weight[8];
    for (uint half_ = 0; half_ < 2; half_++) {
        if (!lane) {
            high[sg] = half_ ? peak.zw : peak.xy;
            weight[sg] = half_ ? den.zw : den.xy;
        }
        for (uint i = 0; i < 8; i++) part[sg][32*i + lane] = half_ ? acc[i].zw : acc[i].xy;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float2 m = high[0];
        for (uint i = 1; i < 8; i++) m = max(m, high[i]);
        float2 total = 0, val = 0;
        for (uint i = 0; i < 8; i++) {
            const float2 f = exp(high[i] - m);
            total += f * weight[i];
            val += f * part[i][tid];
        }
        const uint orow = row + half_ * 512;
        out[orow + tid] = val.x / total.x;
        out[orow + 256 + tid] = val.y / total.y;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* One threadgroup per (head h, token t).
 * Online softmax over causal (or DSA-selected) keys. */
// Merge the unnormalized partials from independent walks over the keys.
kernel void kernel_m5_attn_merge(
        constant uint &count, device const float *parts, device float *out,
        uint row [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
    device const float *p = parts + row * count * 258;
    float peak = -FLT_MAX;
    for (uint i = 0; i < count; i++) peak = max(peak, p[i*258 + 256]);
    float den = 0, val = 0;
    for (uint i = 0; i < count; i++, p += 258) {
        const float a = exp(p[256] - peak);
        val += a * p[d];
        den += a * p[257];
    }
    out[row * 256 + d] = val / den;
}

kernel void kernel_m5_attn_nope_mqa(
        constant ds4_metal_args_m5_attn & args,
        device const float   *q,    /* [T][H * HD] */
        device const float   *kv_k, /* [cap][KV_H * HD] */
        device const float   *kv_v, /* [cap][KV_H * HD] */
        device const int32_t *sel,  /* [T][dsa_top_k] (when dsa_top_k > 0) */
        device float         *out,  /* [T][H * HD] */
        uint3 tgpig  [[threadgroup_position_in_grid]],
        uint3 grid   [[threadgroups_per_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint3 tg_sz2 [[threads_per_threadgroup]]) {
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

    /* Both released models use 256-wide heads. Eight SIMD groups process
     * independent key subsequences and merge their softmaxes just once.
     * Each lane owns the same eight dimensions throughout the inner loop. */
    if (HD == 256u) {
        const uint lane = tid % 32u, sg = tid / 32u;
        float query[8], acc[8] = {};
        for (uint i = 0; i < 8; i++) query[i] = qh[32u * i + lane] * scale;
        float peak = -FLT_MAX, den = 0;
        const uint parts = n_keys <= 256 ? 1 : grid.z;
        const uint first = tgpig.z < parts ? tgpig.z * 8u + sg : n_keys;
        for (uint s = first; s < n_keys; s += parts * 8u) {
            const uint j = use_sel ? (uint)selt[s] : s;
            const uint64_t base = (uint64_t)j * KV_DIM + kvh * 256u + lane;
            float prod = 0;
            for (uint i = 0; i < 8; i++) prod += query[i] * kv_k[base + 32u * i];
            const float score = simd_sum(prod);
            const float next = max(peak, score);
            const float a = exp(peak - next), b = exp(score - next);
            for (uint i = 0; i < 8; i++)
                acc[i] = acc[i] * a + b * kv_v[base + 32u * i];
            den = den * a + b;
            peak = next;
        }
        threadgroup float part[8][256];
        threadgroup float2 stats[8];
        if (lane == 0u) stats[sg] = float2(peak, den);
        for (uint i = 0; i < 8; i++) part[sg][32u * i + lane] = acc[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float m = stats[0].x;
        for (uint i = 1; i < 8; i++) m = max(m, stats[i].x);
        float total = 0, sum = 0;
        for (uint i = 0; i < 8; i++) {
            const float scale_i = exp(stats[i].x - m);
            total += scale_i * stats[i].y;
            sum += scale_i * part[i][tid];
        }
        const uint row = t * args.n_heads + h;
        if (grid.z == 1) {
            out[row * 256u + tid] = sum / total;
        } else {
            device float *p = out + (row * grid.z + tgpig.z) * 258u;
            p[tid] = sum;
            if (tid == 0) { p[256] = m; p[257] = total; }
        }
        return;
    }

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

/* F32 matrix-vector product for several activation rows at once. For each
 * row it repeats kernel_mul_mv_t_t_4 (NR0 = 2) exactly: the same lane walk
 * over 32-value blocks, the same partial sums, simd_sum and cross-group
 * reduction, so results are bit-identical. The weights of a block are read
 * once for M5_MVT rows instead of once per row.
 * Grid: (ceil(ne01 / 2), ceil(n_tok / M5_MVT)); threads (32, nsg). */
#define M5_MVT 8u
struct ds4_metal_args_m5_mvt {
    uint32_t ne00;
    uint32_t ne01;
    uint32_t n_tok;
    uint32_t nsg;
    uint64_t nb01;
};

kernel void kernel_m5_mul_mv_f32_4_tok(
        constant ds4_metal_args_m5_mvt & args,
        device const char  *src0,
        device const float *src1,
        device float       *dst,
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float shmem[2 * 32];
    const short NSG = (short)args.nsg;
    constexpr short NW = 32, NB = 32, NF = 16, NF4 = 4;
    const int nb = (int)args.ne00 / NB;
    const int r0 = (int)tgpig.x * 2;
    const uint t0 = tgpig.y * M5_MVT;
    const uint nt = t0 < args.n_tok ? min(M5_MVT, args.n_tok - t0) : 0u;

    device const float  *ax [2];
    device const float4 *ax4[2];
    for (short row = 0; row < 2; ++row) {
        ax [row] = (device const float  *)(src0 + (uint64_t)(r0 + row) * args.nb01);
        ax4[row] = (device const float4 *)(src0 + (uint64_t)(r0 + row) * args.nb01);
    }
    float sumf[M5_MVT][2];
    for (uint t = 0; t < M5_MVT; ++t) { sumf[t][0] = 0.f; sumf[t][1] = 0.f; }

    const short ix = tiisg / (NW / NF);
    const short il = tiisg % (NW / NF);
    const int ib0 = sgitg * NF + ix;

    for (int ib = ib0; ib < nb; ib += NSG * NF) {
        /* Load this block of both weight rows once for all activation rows. */
        float4 xw[2][NF4];
        for (short row = 0; row < 2; ++row) {
            device const float4 *xb4 = ax4[row] + (ib * NB + il * NF) / 4;
            for (short i = 0; i < NF4; ++i) xw[row][i] = xb4[i];
        }
        for (uint t = 0; t < nt; ++t) {
            device const float4 *yb4 = (device const float4 *)(src1 + (uint64_t)(t0 + t) * args.ne00)
                                       + (ib * NB + il * NF) / 4;
            float4 yl4[NF4];
            for (short i = 0; i < NF4; ++i) yl4[i] = yb4[i];
            for (short row = 0; row < 2; ++row) {
                float sumq = 0.f;
                for (short i = 0; i < NF4; ++i) sumq += dot(float4(xw[row][i]), float4(yl4[i]));
                sumf[t][row] += sumq;
            }
        }
    }
    for (int i = nb * NB + sgitg * NW + tiisg; i < (int)args.ne00; i += NW * NSG) {
        for (uint t = 0; t < nt; ++t) {
            device const float *y = src1 + (uint64_t)(t0 + t) * args.ne00;
            for (short row = 0; row < 2; ++row) sumf[t][row] += ax[row][i] * y[i];
        }
    }

    /* helper_mv_reduce_and_write<2>, once per activation row. */
    for (uint t = 0; t < nt; ++t) {
        float s[2];
        for (short row = 0; row < 2; ++row) {
            if (sgitg == 0) shmem[NW * row + tiisg] = 0.0f;
            s[row] = simd_sum(sumf[t][row]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short row = 0; row < 2; ++row) {
            if (tiisg == 0) shmem[NW * row + sgitg] = s[row];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device float *dst_t = dst + (uint64_t)(t0 + t) * args.ne01;
        for (short row = 0; row < 2 && r0 + row < (int)args.ne01; ++row) {
            const float tot = simd_sum(shmem[NW * row + tiisg]);
            if (tiisg == 0 && sgitg == 0) dst_t[r0 + row] = tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* The same product for widths that are a multiple of 512, four weight rows by
 * eight activation rows per threadgroup. Each lane owns one half of one 32-value
 * block, as above. It walks that half four values at a time, so it holds only
 * the operands of one step and reads them once for all 32 products. One SIMD
 * group per 512 columns; the last simd_sum adds them in the original order.
 * Grid: (ne01 / 4, ceil(n_tok / 8)); threads (32, ne00 / 512). */
kernel void kernel_m5_mul_mv_f32_4_tok_r4(
        constant ds4_metal_args_m5_mvt & args,
        device const float *src0,
        device const float *src1,
        device float       *dst,
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint R = 4, P = M5_MVT;
    threadgroup float part[8][P * R];
    const uint r0 = tgpig.x * R, t0 = tgpig.y * P;
    if (t0 >= args.n_tok || r0 >= args.ne01) return;
    const uint nt = min(P, args.n_tok - t0);
    const uint col = (sgitg * 16u + tiisg / 2u) * 32u + (tiisg % 2u) * 16u;
    device const float4 *w[R], *y[P];
    FOR_UNROLL (uint r = 0; r < R; r++)
        w[r] = (device const float4 *)(src0 + (uint64_t)(r0 + r) * args.ne00 + col);
    /* A short last tile repeats its last row and drops the copies below. */
    FOR_UNROLL (uint t = 0; t < P; t++)
        y[t] = (device const float4 *)(src1 + (uint64_t)(t0 + min(t, nt - 1u)) * args.ne00 + col);

    float sum[P][R];
    FOR_UNROLL (uint t = 0; t < P; t++) FOR_UNROLL (uint r = 0; r < R; r++) sum[t][r] = 0.0f;
    FOR_UNROLL (uint i = 0; i < 4; i++) {
        float4 wi[R], yi[P];
        FOR_UNROLL (uint r = 0; r < R; r++) wi[r] = w[r][i];
        FOR_UNROLL (uint t = 0; t < P; t++) yi[t] = y[t][i];
        FOR_UNROLL (uint t = 0; t < P; t++) FOR_UNROLL (uint r = 0; r < R; r++) sum[t][r] += dot(wi[r], yi[t]);
    }
    FOR_UNROLL (uint t = 0; t < P; t++) {
        FOR_UNROLL (uint r = 0; r < R; r++) {
            const float v = simd_sum(sum[t][r]);
            if (tiisg == 0) part[sgitg][t * R + r] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = sgitg; k < nt * R; k += args.nsg) {
        const float v = simd_sum(tiisg < args.nsg ? part[tiisg][k] : 0.0f);
        if (tiisg == 0) dst[(uint64_t)(t0 + k / R) * args.ne01 + r0 + k % R] = v;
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
        uint t [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint NE = args.n_experts;
    const uint K = args.top_k;
    device const float *lt = logits + (uint64_t)t * NE;

    // One SIMD group per token. Keep at most 16 candidates per lane
    // and break ties with the smaller expert index, as on CPU.
    float score[16];
    for (uint i = 0; i < 16; i++) {
        const uint e = i * 32u + lane;
        if (e < NE) {
            const float v = lt[e];
            score[i] = (args.bias_logit ? v : m5_sigmoid(v)) + biases[e];
        } else score[i] = -INFINITY;
    }
    uint idx[16];
    for (uint k = 0; k < K; k++) {
        float best = -INFINITY;
        uint id = UINT_MAX;
        for (uint i = 0; i < 16; i++) {
            if (score[i] > best) { best = score[i]; id = i * 32u + lane; }
        }
        const float peak = simd_max(best);
        const uint winner = simd_min(best == peak ? id : UINT_MAX);
        idx[k] = winner;
        for (uint i = 0; i < 16; i++) {
            if (i * 32u + lane == winner) score[i] = -INFINITY;
        }
    }
    if (lane != 0) return;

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

static inline float m5_expert_dot(device const char *row, device const float *x,
                                  uint type, uint cols, ushort lane) {
#ifdef DS4_TRELLIS_H
    float sum = 0;
    if (type == 128) {
        ds4_tq_mv<block_iq2_xxs,dequantize_iq2_xxs>((device const block_iq2_xxs *)row,
            nullptr, x, lane, cols/256, 1, &sum, nullptr);
        return simd_sum(sum)*0.25f;
    }
    if (type == 129) {
        ds4_tq_mv<block_q2_K,dequantize_q2_K>((device const block_q2_K *)row,
            nullptr, x, lane, cols/256, 1, &sum, nullptr);
        return simd_sum(sum);
    }
#endif
    return qwen4_row_dot(row, x, type, cols, lane);
}

struct m5_mm_args {
    uint tokens, top_k, cols, rows, type, stride, up, streamed, tiles;
    float clamp_scale;
};

#ifdef DS4_TRELLIS_H
// The two lanes handling one code take opposite halves of its lookups.
// Align the window to include the preceding symbols, with zero padding
// for the first group. No exchange of history between lanes is necessary.
static inline void m5_stage8(device const char *row, uint b, uint q, uint type, threadgroup float *dst) {
    const uint tile = 2*(b%8) + q/2, first = (q%2)*8;
    if (type == 128) {
        device const block_iq2_xxs *w = (device const block_iq2_xxs *)row+b/8;
        if (w->d < 0) {
            uint bits = uint(w->qs[2*tile]) | (uint(w->qs[2*tile+1])<<16);
            uint window = first ? bits>>12 : bits<<4;
            #pragma unroll
            for (uint j=0; j<8; ++j)
                dst[j]=-float(w->d)*ds4_tq2[(first+j ? 4u : 0u) +
                    (first+j ? ((window>>(2*j))&63u) : bits&3u)];
            return;
        }
        type = 16;
    } else if (type == 129) {
        device const block_q2_K *w = (device const block_q2_K *)row+b/8;
        if (w->d < 0) {
            device const uint *p = (device const uint *)w+(tile*5)/4;
            uint shift = (tile&3)*8;
            uint lo = p[0]>>shift;
            if (shift) lo |= p[1]<<(32-shift);
            uint bits = first ? (lo>>17) | ((p[1]>>shift)<<15) : lo<<3;
            float d = -float(tile<8 ? w->d : w->dmin);
            #pragma unroll
            for (uint j=0; j<8; j+=2) {
                uint pair = bits>>(5*(j/2));
                dst[j]=d*ds4_tq25[first+j ? 36u+(pair&31u) : lo&3u];
                dst[j+1]=d*ds4_tq25[4u+((pair>>3)&31u)];
            }
            return;
        }
        type = 10;
    }
    qwen4_mm_stage8(row,b,q,type,dst);
}
#endif

/* Multiply 32 expert rows by N routes in float. Scatter by the
 * original token and route so the reduction retains router order. */
template<uint N>
static inline void m5_expert_tile(
        constant m5_mm_args &a, device const float *x, device const char *w,
        device const int *list, device float *out, uint n, uint row,
        uint3 group, ushort tid, ushort sg, threadgroup float *A,
        threadgroup float *B, threadgroup float *C) {
    constexpr uint elements = N / 4;  // 128 threads load N rows of 32 floats
    constexpr uint threads = 128 / N;
    for (uint first = group.z * N; first < n; first += N * a.tiles) {
        const uint item = first + tid / threads;
        const uint pair = item < n ? uint(list[item]) : 0;
        const uint src = a.up ? pair / a.top_k : pair;
        simdgroup_float8x8 acc[N / 8];
        for (uint j = 0; j < N / 8; j++) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
        for (uint b = 0; b < a.cols / 32u; b++) {
#ifdef DS4_TRELLIS_H
            m5_stage8(w, b, tid % 4, a.type, A + tid * 8);
#else
            qwen4_mm_stage8(w, b, tid % 4, a.type, A + tid * 8);
#endif
            for (uint j = 0; j < elements; j += 2)
                *(threadgroup float2 *)(B + elements * tid + j) = *(device const float2 *)
                    (x + (uint64_t)src * a.cols + 32u * b + elements * (tid % threads) + j);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 0; k < 32; k += 8) {
                simdgroup_float8x8 l, r;
                simdgroup_load(l, A + sg * 256u + k, 32, 0, false);
                for (uint j = 0; j < N / 8; j++) {
                    simdgroup_load(r, B + 256 * j + k, 32, 0, true);
                    simdgroup_multiply_accumulate(acc[j], l, r, acc[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint j = 0; j < N / 8; j++) simdgroup_store(acc[j], C + 256 * j + sg * 8, 32, 0, true);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (item < n) {
            for (uint i = 0; i < elements; i++) {
                float y = C[elements * tid + i];
                out[(uint64_t)pair * a.rows + row + elements * (tid % threads) + i] =
                    a.up ? m5_sqrelu_val(y, a.clamp_scale) : y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void kernel_m5_expert_mm(
        constant m5_mm_args &a,
        device const float *x, device const int *lists, device const int *counts,
        device const int *slots, device const char *weights, device float *out,
        uint3 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint e = group.y, row = group.x * 32u;
    const uint n = counts[e];
    if (!n) return;
    device const int *list = lists + e * a.tokens;
    const uint slot = a.streamed ? uint(slots[list[0]]) : e;
    device const char *w = weights + ((uint64_t)slot * a.rows + row + tid / 4) * a.stride;
    // The output transpose (C) reuses B: the K loop ends with a barrier and
    // B is reloaded only after the next tile's barrier. 8 KiB per group.
    threadgroup float A[32 * 32], B[32 * 32];
    threadgroup float *C = B;
    // Small groups would waste most of a 32-route product. Use the
    // narrower variants for lightly used experts even in large batches.
    if (n <= 8) m5_expert_tile<8>(a, x, w, list, out, n, row, group, tid, sg, A, B, C);
    else if (n <= 16) m5_expert_tile<16>(a, x, w, list, out, n, row, group, tid, sg, A, B, C);
    else m5_expert_tile<32>(a, x, w, list, out, n, row, group, tid, sg, A, B, C);
}

/* m5_expert_tile for R expert rows per threadgroup (4 * R threads), so R
 * rows share each staged block of routes. Each output gets the same 8x8
 * multiply-accumulate sequence over K as m5_expert_tile, so results are
 * identical. The output transpose reuses A after the K loop. */
template<uint N, uint R>
static inline void m5_expert_tile_r(
        constant m5_mm_args &a, device const float *x, device const char *w,
        device const int *list, device float *out, uint n, uint row,
        uint3 group, ushort tid, ushort sg, threadgroup float *A,
        threadgroup float *B) {
    constexpr uint TPG = 4 * R;
    constexpr uint eb = N * 32 / TPG;   // route floats each thread stages per K block
    constexpr uint tb = 32 / eb;        // threads per staged route
    constexpr uint ec = N / 4;          // outputs per thread
    constexpr uint tc = R / ec;         // threads per output route
    threadgroup float *C = A;
    for (uint first = group.z * N; first < n; first += N * a.tiles) {
        const uint item_b = first + tid / tb;
        const uint pair_b = item_b < n ? uint(list[item_b]) : 0;
        const uint src_b = a.up ? pair_b / a.top_k : pair_b;
        simdgroup_float8x8 acc[N / 8];
        for (uint j = 0; j < N / 8; j++) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
        for (uint b = 0; b < a.cols / 32u; b++) {
            qwen4_mm_stage8(w, b, tid % 4, a.type, A + tid * 8);
            if (eb == 1) {
                B[tid] = x[(uint64_t)src_b * a.cols + 32u * b + (tid % tb)];
            } else {
                for (uint j = 0; j < eb; j += 2)
                    *(threadgroup float2 *)(B + eb * tid + j) = *(device const float2 *)
                        (x + (uint64_t)src_b * a.cols + 32u * b + eb * (tid % tb) + j);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 0; k < 32; k += 8) {
                simdgroup_float8x8 l, r;
                simdgroup_load(l, A + sg * 256u + k, 32, 0, false);
                for (uint j = 0; j < N / 8; j++) {
                    simdgroup_load(r, B + 256 * j + k, 32, 0, true);
                    simdgroup_multiply_accumulate(acc[j], l, r, acc[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint j = 0; j < N / 8; j++) simdgroup_store(acc[j], C + 8 * R * j + sg * 8, R, 0, true);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint item_c = first + tid / tc;
        if (item_c < n) {
            const uint pair_c = uint(list[item_c]);
            for (uint i = 0; i < ec; i++) {
                float y = C[ec * tid + i];
                out[(uint64_t)pair_c * a.rows + row + ec * (tid % tc) + i] =
                    a.up ? m5_sqrelu_val(y, a.clamp_scale) : y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#ifndef M5_EXPERT_N64_MIN
#define M5_EXPERT_N64_MIN 32u
#endif

/* kernel_m5_expert_mm with 64 rows per threadgroup: 256 threads. */
kernel void kernel_m5_expert_mm64(
        constant m5_mm_args &a,
        device const float *x, device const int *lists, device const int *counts,
        device const int *slots, device const char *weights, device float *out,
        uint3 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint e = group.y, row = group.x * 64u;
    const uint n = counts[e];
    if (!n) return;
    device const int *list = lists + e * a.tokens;
    const uint slot = a.streamed ? uint(slots[list[0]]) : e;
    device const char *w = weights + ((uint64_t)slot * a.rows + row + tid / 4) * a.stride;
    /* A (64 rows x 32), then up to 64 routes x 32; the output transpose
     * (routes x 64 rows) reuses the whole buffer after the K loop. */
    threadgroup float AB[64 * 32 + 64 * 32];
    threadgroup float *A = AB, *B = AB + 64 * 32;
    if (n <= 8) m5_expert_tile_r<8, 64>(a, x, w, list, out, n, row, group, tid, sg, A, B);
    else if (n <= 16) m5_expert_tile_r<16, 64>(a, x, w, list, out, n, row, group, tid, sg, A, B);
    else if (n <= M5_EXPERT_N64_MIN) m5_expert_tile_r<32, 64>(a, x, w, list, out, n, row, group, tid, sg, A, B);
    else m5_expert_tile_r<64, 64>(a, x, w, list, out, n, row, group, tid, sg, A, B);
}

/* The nibble values of ds4_metal_mxfp4_values are exact in half. */
static constant half m5_mxfp4_mm_values[16] = {
     0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h,
};

/* Two adjacent weights of a row, for each 8-column step k of a 32-column
 * block. Same values and product order as qwen4_mm_stage8. */
template<uint Q> struct m5_block_pairs;

template<> struct m5_block_pairs<39> {
    float scale;
    uint4 q;
    void load(device const char *row, uint b, uint col) {
        device const uchar *p = (device const uchar *)row + 17u * b;
        scale = ds4_metal_e8m0_to_f32(p[0]);
        p += 1u + col;
        q = uint4(p[0], p[1], p[8], p[9]);
    }
    float2 get(uint k) const {
        const uint2 c = ((k & 1u) ? q.zw : q.xy) >> ((k >> 1) * 4u);
        return scale * float2(half2(m5_mxfp4_mm_values[c.x & 15u], m5_mxfp4_mm_values[c.y & 15u]));
    }
};

template<> struct m5_block_pairs<10> {
    float2 ds, dm;
    uint4 q[2];
    uint shift;
    void load(device const char *row, uint b, uint col) {
        device const uchar *p = (device const uchar *)row + 84u * (b >> 3);
        const float2 d = float2(*(device const half *)(p + 80), *(device const half *)(p + 82));
        const uint2 sc = uint2(p[2u * (b & 7u)], p[2u * (b & 7u) + 1u]);
        ds = d.x * float2(sc & 15u);
        dm = d.y * float2(sc >> 4);
        shift = (b & 3u) * 2u;
        p += 16u + 32u * ((b >> 2) & 1u) + col;
        q[0] = uint4(p[0], p[1], p[8], p[9]);
        q[1] = uint4(p[16], p[17], p[24], p[25]);
    }
    float2 get(uint k) const {
        const uint4 c = q[k >> 1];
        return ds[k >> 1] * float2((((k & 1u) ? c.zw : c.xy) >> shift) & 3u) - dm[k >> 1];
    }
};

/* Multiply 32 expert rows by N * 8 routes inside one SIMD group. Every operand
 * is built in registers from device memory, so there is no threadgroup memory
 * and no barrier. The 8x8 multiply-accumulates over K are those of
 * m5_expert_tile. After GiorgioOppo's m5_mxfp4_reg16_tile (antirez/ds4#1465). */
template<uint N, uint Q>
static inline void m5_expert_reg_tile(
        constant m5_mm_args &a, device const float *x, device const char *w,
        device const int *list, device float *out, uint n, uint row,
        uint first, short2 xy) {
    constexpr uint M = 4;
    simdgroup_float8x8 acc[M][N];
    device const float *src[N][2];
    uint pair[N][2];
    bool live[N][2];
    FOR_UNROLL (uint j = 0; j < N; j++) {
        FOR_UNROLL (uint c = 0; c < 2; c++) {
            const uint route = first + j * 8u + uint(xy.x) + c;
            live[j][c] = route < n;
            pair[j][c] = live[j][c] ? uint(list[route]) : 0u;
            src[j][c] = x + (uint64_t)(a.up ? pair[j][c] / a.top_k : pair[j][c]) * a.cols + uint(xy.y);
        }
        FOR_UNROLL (uint i = 0; i < M; i++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    }
    for (uint b = 0; b < a.cols / 32u; b++) {
        m5_block_pairs<Q> block[M];
        FOR_UNROLL (uint i = 0; i < M; i++) block[i].load(w + i * 8u * a.stride, b, uint(xy.x));
        FOR_UNROLL (uint k = 0; k < 4; k++) {
            simdgroup_float8x8 r[N];
            FOR_UNROLL (uint j = 0; j < N; j++) {
                r[j].thread_elements()[0] = src[j][0][b * 32u + k * 8u];
                r[j].thread_elements()[1] = src[j][1][b * 32u + k * 8u];
            }
            FOR_UNROLL (uint i = 0; i < M; i++) {
                simdgroup_float8x8 l;
                const float2 v = block[i].get(k);
                l.thread_elements()[0] = v.x;
                l.thread_elements()[1] = v.y;
                FOR_UNROLL (uint j = 0; j < N; j++) simdgroup_multiply_accumulate(acc[i][j], l, r[j], acc[i][j]);
            }
        }
    }
    FOR_UNROLL (uint j = 0; j < N; j++) {
        FOR_UNROLL (uint c = 0; c < 2; c++) {
            if (!live[j][c]) continue;
            device float *dst = out + (uint64_t)pair[j][c] * a.rows + row + uint(xy.y);
            FOR_UNROLL (uint i = 0; i < M; i++) {
                const float y = acc[i][j].thread_elements()[c];
                dst[8u * i] = a.up ? m5_sqrelu_val(y, a.clamp_scale) : y;
            }
        }
    }
}

/* Rows are a multiple of 32.
 * Grid: (ceil(rows / 128), n_experts, tiles); threadsPerThreadgroup = (128, 1, 1) */
template<uint Q>
kernel void kernel_m5_expert_mm_reg(
        constant m5_mm_args &a,
        device const float *x, device const int *lists, device const int *counts,
        device const int *slots, device const char *weights, device float *out,
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint e = group.y, row = (group.x * 4u + sg) * 32u;
    const uint n = counts[e];
    if (group.z * 16u >= n || row >= a.rows) return;
    device const int *list = lists + e * a.tokens;
    const uint slot = a.streamed ? uint(slots[list[0]]) : e;
    const short2 xy = dsv41_mma_coord(lane);
    device const char *w = weights + ((uint64_t)slot * a.rows + row + uint(xy.y)) * a.stride;
    for (uint first = group.z * 16u; first < n; first += 16u * a.tiles) {
        if (n - first <= 8) m5_expert_reg_tile<1, Q>(a, x, w, list, out, n, row, first, xy);
        else m5_expert_reg_tile<2, Q>(a, x, w, list, out, n, row, first, xy);
    }
}

typedef decltype(kernel_m5_expert_mm_reg<39>) m5_expert_mm_reg_fn;
template [[host_name("kernel_m5_expert_mm_reg_mxfp4")]] kernel m5_expert_mm_reg_fn kernel_m5_expert_mm_reg<39>;
template [[host_name("kernel_m5_expert_mm_reg_q2k")]] kernel m5_expert_mm_reg_fn kernel_m5_expert_mm_reg<10>;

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
    const float v = m5_expert_dot(wrow, xt, args.weight_type, args.latent_dim, tiisg);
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
        const float y = m5_expert_dot(wrow, ht, args.weight_type, args.ff_exp, tiisg);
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
    const uint row0 = tgpig.x * 2u, t = tgpig.y;
    if (row0 >= args.latent_dim || t >= args.n_tokens) return;
    const bool has1 = row0 + 1u < args.latent_dim;

    /* Assign a SIMD group to each selected expert. Keep the final weighted
     * sum in router order, including for SSD slots and skipped TP experts. */
    threadgroup float2 values[16];
    const uint tk = t * args.top_k + sgitg;
    const int ei = top_idx[tk];
    float2 y = 0;
    if (ei >= 0) {
        device const char *w = w_dn + (uint64_t)ei * args.exp_bytes + (uint64_t)row0 * args.row_bytes;
        device const float *h = h_in + (uint64_t)tk * args.ff_exp;
        y = m5_mxfp4_dot2(w, w + args.row_bytes, has1, h, args.ff_exp, tiisg);
    }
    if (tiisg == 0) values[sgitg] = y;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0 && tiisg == 0) {
        float2 acc = 0;
        for (uint k = 0; k < args.top_k; k++) {
            if (top_idx[tk+k] >= 0) acc = fma(float2(top_w[tk+k]), values[k], acc);
        }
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

/* Pixtral has 64 complex pairs per head. The image grid shares a single
 * rotary table across all heads and transformer layers. */
kernel void kernel_m5_vis_rotate(
        constant uint2 &shape, device float2 *q, device float2 *k,
        device const float *cs, device const float *sn,
        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
    const uint p = tg.x * 64 + lane;
    const uint i = (tg.x * shape.y + tg.y) * 64 + lane;
    const float c = cs[p], s = sn[p];
    const float2 a = q[i], b = k[i];
    q[i] = float2(a.x*c - a.y*s, a.x*s + a.y*c);
    k[i] = float2(b.x*c - b.y*s, b.x*s + b.y*c);
}

kernel void kernel_m5_vis_attend(
        constant uint2 &shape, device const float4 *q, device const float4 *k,
        device const float4 *v, device float4 *out,
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint i = (tg.x * shape.y + tg.y) * 32 + lane;
    const float4 a = q[i];
    float4 acc = 0.0f;
    float mx = -INFINITY, den = 0;
    for (uint j = 0; j < shape.x; j++) {
        const uint b = (j * shape.y + tg.y) * 32 + lane;
        const float score = simd_sum(dot(a, k[b])) * rsqrt(128.0f);
        const float next = max(mx, score), old = exp(mx-next), prob = exp(score-next);
        acc = acc*old + prob*v[b];
        den = den*old + prob;
        mx = next;
    }
    out[i] = acc / den;
}
