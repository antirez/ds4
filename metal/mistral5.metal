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

/* The writer above followed by the next reader, in one launch per token. Each
 * thread writes the elements that it reads afterwards. The new residual goes
 * through memory, so both halves round as the separate kernels do. */
struct ds4_metal_args_m5_wr_write_read {
    uint32_t n_tokens;
    uint32_t n_embd;
    uint32_t n_wr;
    float    max_forget;
    float    eps;
};

kernel void kernel_m5_wr_write_read_rms(
        constant ds4_metal_args_m5_wr_write_read & args,
        device float       *R,            /* [T][n_wr][E] */
        device const float *u,            /* [T][E] */
        device const float *write_logits, /* [n_wr] */
        device const float *retain_logits,/* [n_wr] */
        device const float *read_logits,  /* [n_wr] */
        device const float *norm_w,       /* [E] */
        device float       *out,          /* [T][E] */
        uint t     [[threadgroup_position_in_grid]],
        uint tid   [[thread_index_in_threadgroup]],
        uint tg_sz [[threads_per_threadgroup]]) {
    if (t >= args.n_tokens) return;
    const uint E = args.n_embd;
    const uint WR = args.n_wr;
    device float *Rt = R + (uint64_t)t * WR * E;
    device float *ot = out + (uint64_t)t * E;

    for (uint d = tid; d < E; d += tg_sz) {
        const float uv = u[(uint64_t)t * E + d];
        for (uint k = 0; k < WR; k++) {
            const float gamma = 1.0f - args.max_forget * m5_sigmoid(-retain_logits[k]);
            const float wr = 2.0f * m5_sigmoid(write_logits[k]);
            const uint64_t idx = (uint64_t)k * E + d;
            Rt[idx] = gamma * Rt[idx] + wr * uv;
        }
    }
    threadgroup_barrier(mem_flags::mem_device);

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
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint stride = tg_sz >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv = rsqrt(smem[0] / (float)E + args.eps);
    for (uint d = tid; d < E; d += tg_sz) {
        ot[d] = ot[d] * inv * norm_w[d];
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

/* One token: the convolutions, the scan above and its gated RMSNorm in one
 * launch. A threadgroup holds the 32 column pairs of a head, one per SIMD group. The reductions are
 * those of the separate kernels. */
struct ds4_metal_args_m5_gdp_scan_norm {
    struct ds4_metal_args_m5_gdp_scan scan;
    float eps;
    uint32_t conv_k;
};

/* One channel of kernel_m5_conv1d_silu for a single token. */
static inline float m5_conv_step(float xv, device const float *wc, device float *hist, uint c, uint C, uint CK) {
    const uint HT = CK > 1u ? CK - 1u : 0u;
    float hbuf[8];
    for (uint k = 0; k < HT; k++) hbuf[k] = hist[(uint64_t)k * C + c];
    float s = 0.0f;
    for (uint k = 0; k < HT; k++) s += wc[k] * hbuf[k];
    s += wc[HT] * xv;
    for (uint k = 0; k + 1u < HT; k++) hbuf[k] = hbuf[k + 1u];
    if (HT > 0u) hbuf[HT - 1u] = xv;
    for (uint k = 0; k < HT; k++) hist[(uint64_t)k * C + c] = hbuf[k];
    return m5_silu(s);
}

kernel void kernel_m5_gdp_conv_scan_norm(
        constant ds4_metal_args_m5_gdp_scan_norm & fused,
        device const float *q_in, device const float *k_in, device const float *v_in,
        device const float *q_cw, device const float *k_cw, device const float *v_cw,
        device float *q_hist, device float *k_hist, device float *v_hist,
        device const float *dec, device const float *beta,
        device const float *a_log, device const float *dt_bias,
        device float2 *state, device const float *gate, device const float *norm_w, device float *out,
        uint h [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constant ds4_metal_args_m5_gdp_scan & args = fused.scan;
    /* The head's 128 query, 384 key and 192 value channels, one per thread. */
    threadgroup float4 mixed[176];
    threadgroup float *channel = (threadgroup float *)mixed;
    if (tid < 128) {
        const uint c = h * 128u + tid;
        channel[tid] = m5_conv_step(q_in[c], q_cw + c * fused.conv_k, q_hist, c, args.v_heads * 128u, fused.conv_k);
    } else if (tid < 512) {
        const uint c = h * 384u + tid - 128u;
        channel[tid] = m5_conv_step(k_in[c], k_cw + c * fused.conv_k, k_hist, c, args.v_heads * 384u, fused.conv_k);
    } else if (tid < 704) {
        const uint c = h * 192u + tid - 512u;
        channel[tid] = m5_conv_step(v_in[c], v_cw + c * fused.conv_k, v_hist, c, args.v_heads * 192u, fused.conv_k);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const float4 *q = mixed, *k = mixed + 32;
    threadgroup const float2 *v = (threadgroup const float2 *)(mixed + 128);
    const uint col = sg;
    device float2 *base = state + (h * 128u + 4u * lane) * 32u + col;
    float2 s[4];
    for (uint i = 0; i < 4; i++) s[i] = base[i * 32u];
    const float a = -exp(a_log[h]), b = dt_bias[h];
    const float lb = args.decay_lower_bound;
    const float ld = a * m5_softplus(dec[h] + b);
    const float decay = exp(lb < 0.0f ? max(ld, lb) : ld);
    for (uint i = 0; i < 4; i++) s[i] *= decay;
    for (uint u = 0; u < 3; u++) {
        const uint step = 3u * h + u;
        float4 key = k[u * 32u + lane];
        key *= rsqrt(simd_sum(dot(key, key)) + 1e-6f);
        float2 pred = 0;
        for (uint i = 0; i < 4; i++) pred += key[i] * s[i];
        const float2 delta = m5_sigmoid(beta[step]) * (v[u * 32u + col] - simd_sum(pred));
        for (uint i = 0; i < 4; i++) s[i] += key[i] * delta;
    }
    float4 query = q[lane];
    query *= rsqrt(simd_sum(dot(query, query)) + 1e-6f) * rsqrt(128.0f);
    float2 sum = 0;
    for (uint i = 0; i < 4; i++) sum += query[i] * s[i];
    sum = simd_sum(sum);
    for (uint i = 0; i < 4; i++) base[i * 32u] = s[i];

    /* The gated value goes through memory, as in the separate kernel: kept in a
     * register, fast math merges its products and rounds differently. */
    const uint GS = args.v_head_dim;
    threadgroup float o[64], gated[64], smem[64];
    if (lane == 0) { o[2u * col] = sum.x; o[2u * col + 1u] = sum.y; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) {
        const float gv = o[tid] * m5_silu(gate[h * 64u + tid]);
        gated[tid] = gv;
        smem[tid] = gv * gv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort r = 32; r > 0; r >>= 1) {
        if (tid < r) smem[tid] += smem[tid + r];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 64) {
        const float inv = rsqrt(smem[0] / (float)GS + fused.eps);
        out[h * 64u + tid] = gated[tid] * inv * norm_w[h * 64u + tid];
    }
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

// 2x2 SIMD groups, each evaluating 32 query heads x 32 keys.
template<uint H>
kernel void kernel_m5_dsa_scores_tiled(
        constant ds4_metal_args_m5_dsa_select &a,
        device const float *qi, device const float *wi,
        device const float *keys, device float *scores,
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint M = 4, N = 4, width = N * 16;
    constexpr uint nq = M * 16 / H;
    const uint stride = a.pos0 + a.n_tokens;
    const uint t0 = min(group.y * nq, a.n_tokens - nq);
    const uint j0 = min(group.x * width, stride - width);
    if (group.x * width >= a.pos0 + t0 + nq || a.pos0 + t0 + nq <= a.top_k) return;

    const uint col = (sg % 2) * N * 8, row = (sg / 2) * M * 8;
    simdgroup_float8x8 acc[M * N];
    FOR_UNROLL (uint i = 0; i < M * N; i++) acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (uint k = 0; k < 128; k += 8) {
        simdgroup_float8x8 key[N];
        FOR_UNROLL (uint j = 0; j < N; j++)
            simdgroup_load(key[j], keys + (j0 + col + j * 8) * 128 + k, 128, 0, true);
        FOR_UNROLL (uint i = 0; i < M; i++) {
            simdgroup_float8x8 q;
            simdgroup_load(q, qi + (t0 * H + row + i * 8) * 128 + k, 128, 0, false);
            FOR_UNROLL (uint j = 0; j < N; j++)
                simdgroup_multiply_accumulate(acc[i*N+j], q, key[j], acc[i*N+j]);
        }
    }
    threadgroup float partial[M * 16 * width];
    FOR_UNROLL (uint i = 0; i < M; i++)
        FOR_UNROLL (uint j = 0; j < N; j++)
            simdgroup_store(acc[i*N+j], partial + (row+i*8)*width + col+j*8, width, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint j = j0 + tid % width;
    if (j < group.x * width) return;
    for (uint r = tid / width; r < nq; r += 128 / width) {
        const uint t = t0 + r;
        if (t < group.y * nq || j > a.pos0 + t || a.pos0 + t < a.top_k) continue;
        float score = 0;
        for (uint h = 0; h < a.idx_heads; h++)
            score += wi[t * a.idx_heads + h] * max(0.0f, partial[(r * a.idx_heads + h) * width + tid % width]);
        scores[t * stride + j] = score * rsqrt((float)(a.idx_heads * 128));
    }
}

typedef decltype(kernel_m5_dsa_scores_tiled<4>) m5_dsa_tiled_fn;
template [[host_name("kernel_m5_dsa_scores_mm_4x4")]] kernel m5_dsa_tiled_fn kernel_m5_dsa_scores_tiled<4>;
template [[host_name("kernel_m5_dsa_scores_mm_flash")]] kernel m5_dsa_tiled_fn kernel_m5_dsa_scores_tiled<8>;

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
    // Fast math may elide a floating-point signed zero test.
    const uint raw = as_type<uint>(x);
    const uint bits = (raw & 0x7fffffffu) ? raw : 0u;
    return bits ^ ((bits >> 31) ? ~0u : 0x80000000u);
}

// Reuse each key across all index heads and, for MTP, across
// both queries. Keep the four-term dot and the head accumulation order.
template<uint H>
kernel void kernel_m5_dsa_scores_decode(
        constant ds4_metal_args_m5_dsa_select &a,
        device const float *qi, device const float *wi,
        device const float *keys, device float *scores,
        uint group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint j = group * 8u + sg;
    const uint width = a.pos0 + a.n_tokens;
    if (j >= width) return;
    float key[4];
    FOR_UNROLL (uint i = 0; i < 4; i++) key[i] = keys[(uint64_t)j * 128 + i * 32 + lane];
    for (uint t = 0; t < a.n_tokens; t++) {
        if (j > a.pos0 + t) continue;
        float score = 0.0f;
        FOR_UNROLL (uint h = 0; h < H; h++) {
            const uint qh = t * H + h;
            float dot = 0.0f;
            FOR_UNROLL (uint i = 0; i < 4; i++) dot += qi[qh * 128 + i * 32 + lane] * key[i];
            score += wi[qh] * max(0.0f, simd_sum(dot));
        }
        if (!lane) scores[(uint64_t)t * width + j] = score * rsqrt((float)(a.idx_heads * a.idx_head_dim));
    }
}

typedef decltype(kernel_m5_dsa_scores_decode<4>) m5_dsa_decode_fn;
template [[host_name("kernel_m5_dsa_scores_nano")]] kernel m5_dsa_decode_fn kernel_m5_dsa_scores_decode<4>;
template [[host_name("kernel_m5_dsa_scores_flash")]] kernel m5_dsa_decode_fn kernel_m5_dsa_scores_decode<8>;

// Split very long decode rows over independent blocks. Each radix pass
// writes a private histogram. Its reduction advances the same threshold
// as kernel_m5_dsa_select. The last reduction assigns disjoint output
// runs in block order, keeping equal scores in ascending position order.
struct m5_dsa_blocks {
    uint tokens, pos, k, blocks, shift;
};

kernel void kernel_m5_dsa_hist(
        constant m5_dsa_blocks &a, device const float *scores, device uint *work,
        uint2 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint t = group.y, n = a.pos + t + 1;
    const uint span = (n + a.blocks - 1) / a.blocks;
    const uint begin = group.x * span, end = min(begin + span, n);
    device const float *row = scores + (uint64_t)t * (a.pos + a.tokens);
    device uint *state = work + t * (2u + 257u * a.blocks);
    device uint *dst = state + 2 + group.x * 257u;
    const uint prefix = a.shift == 24 ? 0u : state[0];
    const uint mask = a.shift == 24 ? 0u : (~0u << (a.shift + 8));
    threadgroup atomic_uint bins[257];
    atomic_store_explicit(&bins[tid], 0u, memory_order_relaxed);
    if (tid == 0) atomic_store_explicit(&bins[256], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint above = 0;
    for (uint j = begin + tid; j < end; j += 256) {
        const uint key = m5_score_key(row[j]);
        if (a.shift == 0 && (key & mask) > prefix) above++;
        if ((key & mask) == prefix)
            atomic_fetch_add_explicit(&bins[(key >> a.shift) & 255u], 1u, memory_order_relaxed);
    }
    if (a.shift == 0) {
        const uint total = simd_sum(above);
        if (!lane) atomic_fetch_add_explicit(&bins[256], total, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dst[tid] = atomic_load_explicit(&bins[tid], memory_order_relaxed);
    if (a.shift == 0 && tid == 0) dst[256] = atomic_load_explicit(&bins[256], memory_order_relaxed);
}

kernel void kernel_m5_dsa_cut(
        constant m5_dsa_blocks &a, device uint *work,
        uint t [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    device uint *state = work + t * (2u + 257u * a.blocks);
    const uint prefix = a.shift == 24 ? 0u : state[0];
    const uint left = a.shift == 24 ? a.k : state[1];
    const uint bin = 255u - tid;
    uint value = 0;
    #pragma clang loop unroll_count(8)
    for (uint b = 0; b < 32; b++) value += state[2 + 257*b + bin];
    threadgroup uint sums[8], cut, need;
    uint prior = simd_prefix_exclusive_sum(value);
    if (lane == 31) sums[sg] = prior + value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0; g < sg; g++) prior += sums[g];
    if (prior < left && prior + value >= left) {
        cut = prefix | (bin << a.shift);
        need = left - prior;
    }
    // All reads of the old state and histograms must finish before reuse.
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (tid == 0) { state[0] = cut; state[1] = need; }
    if (a.shift != 0) return;

    // Each of the eight SIMD groups reduces four blocks. The last byte
    // can be zero for many tied scores, so parallelize the tail as well.
    threadgroup uint2 counts[32];
    const uint last = cut & 255u;
    for (uint block = sg; block < 32; block += 8) {
        device const uint *h = state + 2 + 257u * block;
        uint above = 0;
        for (uint b = last + 1 + lane; b < 256; b += 32) above += h[b];
        const uint sum = simd_sum(above);
        if (!lane) counts[block] = uint2(h[256] + sum, h[last]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (sg == 0) {
        const uint2 pos = simd_prefix_exclusive_sum(counts[lane]);
        state[2 + 257u * lane] = pos.x;
        state[3 + 257u * lane] = a.k - need + pos.y;
    }
}

kernel void kernel_m5_dsa_emit(
        constant m5_dsa_blocks &a, device const float *scores,
        device const uint *work, device int *sel,
        uint2 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint t = group.y, n = a.pos + t + 1;
    const uint span = (n + a.blocks - 1) / a.blocks;
    const uint begin = group.x * span, end = min(begin + span, n);
    device const float *row = scores + (uint64_t)t * (a.pos + a.tokens);
    device int *dst = sel + (uint64_t)t * a.k;
    device const uint *state = work + t * (2u + 257u * a.blocks);
    const uint cut = state[0];
    uint2 base = uint2(state[2 + 257u * group.x], state[3 + 257u * group.x]);
    threadgroup uint2 counts[8];
    for (uint start = begin; start < end; start += 256) {
        const uint j = start + tid;
        const uint key = j < end ? m5_score_key(row[j]) : 0;
        const uint2 take = uint2(key > cut, key == cut && j < end);
        const uint2 rank = simd_prefix_exclusive_sum(take);
        if (lane == 31) counts[sg] = rank + take;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint2 pos = base + rank;
        for (uint i = 0; i < 8; i++) {
            if (i < sg) pos += counts[i];
            base += counts[i];
        }
        if (take.x) dst[pos.x] = (int)j;
        if (take.y && pos.y < a.k) dst[pos.y] = (int)j;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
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

    // A full float4 array would exceed 32 KiB including softmax statistics.
    // Reduce two heads at a time with the same FP32 order as attn_pair.
    threadgroup float2 part[8][256], high[8], weight[8];
    FOR_UNROLL (uint pair = 0; pair < 2; pair++) {
        if (!lane) {
            high[sg] = pair ? peak.zw : peak.xy;
            weight[sg] = pair ? den.zw : den.xy;
        }
        for (uint i = 0; i < 8; i++) part[sg][32*i + lane] = pair ? acc[i].zw : acc[i].xy;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float2 m = high[0];
        for (uint i = 1; i < 8; i++) m = max(m, high[i]);
        float2 total = 0, val = 0;
        for (uint i = 0; i < 8; i++) {
            const float2 f = exp(high[i] - m);
            total += f * weight[i];
            val += f * part[i][tid];
        }
        out[row + pair*512 + tid] = val.x / total.x;
        out[row + pair*512 + 256 + tid] = val.y / total.y;
        if (pair == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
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

/* The four lanes that own a row supply two adjacent columns apiece.
 * Read the FP32 fragments directly in the same lane layout as the
 * V4.1 indexer. Keep qwen4_mm_stage8's scales and product order. */
template<uint Q>
static inline float2 m5_expert_pair(device const char *row, uint b, uint col) {
    if constexpr (Q == 39) {
        device const uchar *blk = (device const uchar *)row + 17u * b;
        const float d = ds4_metal_e8m0_to_f32(blk[0]);
        device const uchar *q = blk + 1u + (col & 15u);
        const uint shift = (col >> 4) * 4u;
        return d * float2(ds4_metal_mxfp4_values[(q[0] >> shift) & 15u],
                          ds4_metal_mxfp4_values[(q[1] >> shift) & 15u]);
    } else {
        device const uchar *blk = (device const uchar *)row + 84u * (b >> 3);
        const float d = (float)(*(device const half *)(blk + 80));
        const float dmin = (float)(*(device const half *)(blk + 82));
        const uint scale = blk[2u * (b & 7u) + (col >> 4)];
        const float ds = d * (float)(scale & 15u), dm = dmin * (float)(scale >> 4);
        device const uchar *q = blk + 16u + 32u * ((b >> 2) & 1u) + col;
        const uint shift = (b & 3u) * 2u;
        return ds * float2((q[0] >> shift) & 3u, (q[1] >> shift) & 3u) - dm;
    }
}

/* Multiply 32 expert rows by N routes in float. Scatter by the
 * original token and route so the reduction retains router order. */
template<uint N, uint Q>
static inline void m5_expert_tile(
        constant m5_mm_args &a, device const float *x, device const char *w,
        device const int *list, device float *out, uint n, uint row,
        uint first, ushort tid, ushort sg, threadgroup float *A,
        threadgroup float *B) {
    const short2 xy = dsv41_mma_coord(tid & 31u);
    constexpr uint elements = N / 4;  // 128 threads load N rows of 32 floats
    constexpr uint threads = 128 / N;
    const uint item = first + tid / threads;
    const uint pair = item < n ? uint(list[item]) : 0;
    const uint src = a.up ? pair / a.top_k : pair;
    simdgroup_float8x8 acc[N / 8];
    for (uint j = 0; j < N / 8; j++) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    for (uint b = 0; b < a.cols / 32u; b++) {
        if constexpr (!Q) {
#ifdef DS4_TRELLIS_H
            m5_stage8(w, b, tid % 4, a.type, A + tid * 8);
#else
            qwen4_mm_stage8(w, b, tid % 4, a.type, A + tid * 8);
#endif
        }
        for (uint j = 0; j < elements; j += 2)
            *(threadgroup float2 *)(B + elements * tid + j) = *(device const float2 *)
                (x + (uint64_t)src * a.cols + 32u * b + elements * (tid % threads) + j);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 32; k += 8) {
            simdgroup_float8x8 l, r;
            if constexpr (Q) {
                const float2 pair_w = m5_expert_pair<Q>(w, b, k + (uint)xy.x);
                l.thread_elements()[0] = pair_w.x;
                l.thread_elements()[1] = pair_w.y;
            } else {
                simdgroup_load(l, A + sg * 256u + k, 32, 0, false);
            }
            for (uint j = 0; j < N / 8; j++) {
                simdgroup_load(r, B + 256 * j + k, 32, 0, true);
                simdgroup_multiply_accumulate(acc[j], l, r, acc[j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // The last K barrier retires B. Reuse its space for the scatter.
    for (uint j = 0; j < N / 8; j++) simdgroup_store(acc[j], B + 256 * j + sg * 8, 32, 0, true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (item < n) {
        for (uint i = 0; i < elements; i++) {
            float y = B[elements * tid + i];
            out[(uint64_t)pair * a.rows + row + elements * (tid % threads) + i] =
                a.up ? m5_sqrelu_val(y, a.clamp_scale) : y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template<uint Q>
kernel void kernel_m5_expert_mm_t(
        constant m5_mm_args &a,
        device const float *x, device const int *lists, device const int *counts,
        device const int *slots, device const char *weights, device float *out,
        uint3 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint e = group.z, row = group.x * 32u;
    const uint n = counts[e];
    if (group.y * 32u >= n) return;
    device const int *list = lists + e * a.tokens;
    const uint slot = a.streamed ? uint(slots[list[0]]) : e;
    const uint wr = Q ? 8u * sg + (uint)dsv41_mma_coord(tid & 31u).y : tid / 4u;
    device const char *w = weights + ((uint64_t)slot * a.rows + row + wr) * a.stride;
    threadgroup float A[Q ? 1 : 32 * 32], B[32 * 32];
    // Keep a fixed 32-route stride across the grid, but size the last
    // product for its live routes, including tails of popular experts.
    for (uint first = group.y * 32u; first < n; first += 32u * a.tiles) {
        const uint remaining = n - first;
        if (remaining <= 8) m5_expert_tile<8, Q>(a, x, w, list, out, n, row, first, tid, sg, A, B);
        else if (remaining <= 16) m5_expert_tile<16, Q>(a, x, w, list, out, n, row, first, tid, sg, A, B);
        else m5_expert_tile<32, Q>(a, x, w, list, out, n, row, first, tid, sg, A, B);
    }
}

typedef decltype(kernel_m5_expert_mm_t<0>) m5_expert_mm_fn;
template [[host_name("kernel_m5_expert_mm")]] kernel m5_expert_mm_fn kernel_m5_expert_mm_t<0>;
template [[host_name("kernel_m5_expert_mm_mxfp4")]] kernel m5_expert_mm_fn kernel_m5_expert_mm_t<39>;
template [[host_name("kernel_m5_expert_mm_q2k")]] kernel m5_expert_mm_fn kernel_m5_expert_mm_t<10>;

// Store one descriptor per live tile after the 512 expert counts.
// Low nine bits identify the expert, next six identify its 32-route tile.
// Both projections use the same list order, including incomplete tiles.
kernel void kernel_m5_panel_jobs(
        constant uint &ne, device int *counts, ushort lane [[thread_index_in_simdgroup]]) {
    uint jobs = 0;
    for (uint base = 0; base < ne; base += 32) {
        const uint e = base + lane;
        const uint n = uint(counts[e]), tiles = (n + 31u) / 32u;
        const uint start = jobs + simd_prefix_exclusive_sum(tiles);
        jobs += simd_sum(tiles);
        for (uint i = 0; i < tiles; i++)
            counts[ne + 1 + start + i] = int((i << 9) | e);
    }
    if (!lane) counts[ne] = int(jobs);
}

// One SIMD group holds both sides of a 16-row product. Each right-hand
// fragment is reused for two groups of eight rows. Read the original
// token by route. Only the last partial tile needs a scatter by route.
template<uint N>
static inline void m5_mxfp4_reg16_tile(
        constant m5_mm_args &a, device const float *x, device const char *w,
        device const int *list, device float *out, uint n, uint row,
        uint first, short2 xy) {
    simdgroup_float8x8 acc[2][N];
    uint route[N], pair[N][2], off[N][2];
    FOR_UNROLL (uint j = 0; j < N; j++) {
        route[j] = first + j * 8u + uint(xy.x);
        FOR_UNROLL (uint c = 0; c < 2; c++) {
            pair[j][c] = route[j] + c < n ? uint(list[route[j] + c]) : 0u;
            off[j][c] = (pair[j][c] / a.top_k) * a.cols + uint(xy.y);
        }
        FOR_UNROLL (uint i = 0; i < 2; i++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    }
    for (uint b = 0; b < a.cols / 32u; b++) {
        FOR_UNROLL (uint k = 0; k < 32; k += 8) {
            simdgroup_float8x8 r[N];
            FOR_UNROLL (uint j = 0; j < N; j++) {
                r[j].thread_elements()[0] = x[off[j][0] + b * 32u + k];
                r[j].thread_elements()[1] = x[off[j][1] + b * 32u + k];
            }
            FOR_UNROLL (uint i = 0; i < 2; i++) {
                simdgroup_float8x8 l;
                const float2 v = m5_expert_pair<39>(w + i * 8u * a.stride, b, k + uint(xy.x));
                l.thread_elements()[0] = v.x;
                l.thread_elements()[1] = v.y;
                FOR_UNROLL (uint j = 0; j < N; j++)
                    simdgroup_multiply_accumulate(acc[i][j], l, r[j], acc[i][j]);
            }
        }
    }
    // Each group of 32 routes owns 32 distinct rows of the intermediate.
    // Use one physical row per 128 K values, split into four 128 x 8
    // panels. The down projection can then load 8 x 8 fragments directly.
    if constexpr (N == 4) {
        if (first + 32u <= n) {
            const uint physical = uint(list[first + row / 128u]);
            device float *base = out + physical * 4096u + (row & 127u) * 8u;
            FOR_UNROLL (uint i = 0; i < 2; i++) {
                FOR_UNROLL (uint j = 0; j < N; j++) {
                    acc[i][j].thread_elements()[0] = m5_sqrelu_val(acc[i][j].thread_elements()[0], a.clamp_scale);
                    acc[i][j].thread_elements()[1] = m5_sqrelu_val(acc[i][j].thread_elements()[1], a.clamp_scale);
                    simdgroup_store(acc[i][j], base + j * 1024u + i * 64u, 8u, 0, false);
                }
            }
            return;
        }
    }
    // A partial group keeps the ordinary per-route layout.
    FOR_UNROLL (uint j = 0; j < N; j++) {
        FOR_UNROLL (uint c = 0; c < 2; c++) {
            if (route[j] + c >= n) continue;
            device float *dst = out + pair[j][c] * a.rows + row + uint(xy.y);
            FOR_UNROLL (uint i = 0; i < 2; i++)
                dst[8u * i] = m5_sqrelu_val(acc[i][j].thread_elements()[c], a.clamp_scale);
        }
    }
}

kernel void kernel_m5_panel_up(
        constant m5_mm_args &a,
        device const float *x, device const int *lists, device const int *counts,
        device const int *slots, device const char *weights, device float *out,
        uint3 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    if (group.y >= uint(counts[512])) return;
    const uint job = uint(counts[513 + group.y]);
    const uint e = job & 511u, row = group.x * 16u;
    const uint first = ((job >> 9u) & 63u) * 32u;
    const uint n = counts[e];
    device const int *list = lists + e * a.tokens;
    const short2 xy = dsv41_mma_coord(lane);
    device const char *w = weights + ((uint64_t)e * a.rows + row + uint(xy.y)) * a.stride;
    const uint remaining = n - first;
    if (remaining <= 8) m5_mxfp4_reg16_tile<1>(a, x, w, list, out, n, row, first, xy);
    else if (remaining <= 16) m5_mxfp4_reg16_tile<2>(a, x, w, list, out, n, row, first, xy);
    else m5_mxfp4_reg16_tile<4>(a, x, w, list, out, n, row, first, xy);
}

// One SIMD group computes 16 rows by 32 routes. Each 128-column
// half of a Q2_K block shares 32 bytes across four two-bit planes.
template<uint M>
static inline void m5_panel_product(
        constant m5_mm_args &a, device const float *x, device const char *weights,
        device const int *list, device float *out, uint e, uint row,
        uint first, short2 xy) {
    simdgroup_float8x8 acc[M][4];
    FOR_UNROLL (uint i = 0; i < M; i++)
        FOR_UNROLL (uint j = 0; j < 4; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    device const char *w = weights + ((uint64_t)e * 768u + row + uint(xy.y)) * 1344u;
    for (uint b = 0; b < 128u; b += 4u) {
        const uint physical = uint(list[first + b / 4u]);
        device const float *base = x + physical * 4096u;
        ushort codes[M][4];
        float2 factors[M];
        uint2 scales[M];
        FOR_UNROLL (uint i = 0; i < M; i++) {
            device const uchar *blk = (device const uchar *)w + i * 8u * 1344u + (b / 8u) * 84u;
            device const uchar *p = blk + 16u + (b & 4u) * 8u + uint(xy.x);
            FOR_UNROLL (uint k = 0; k < 4; k++)
                codes[i][k] = *(device const ushort *)(p + 8u * k);
            // Four successive two-bit planes use these eight scale bytes.
            scales[i] = uint2(*(device const packed_uint2 *)(blk + (b & 4u) * 2u));
            factors[i] = float2(*(device const packed_half2 *)(blk + 80u));
        }
        #pragma clang loop unroll(disable)
        for (uint s = 0; s < 4u; s++) {
            float2 ds[M], dm[M];
            FOR_UNROLL (uint i = 0; i < M; i++) {
                const ushort sc2 = ushort(scales[i][s >> 1u] >> ((s & 1u) * 16u));
                const uint2 sc = uint2(as_type<uchar2>(sc2));
                ds[i] = factors[i].x * float2(sc & 15u);
                dm[i] = factors[i].y * float2(sc >> 4u);
            }
            FOR_UNROLL (uint k = 0; k < 4u; k++) {
                simdgroup_float8x8 r[4];
                FOR_UNROLL (uint j = 0; j < 4; j++)
                    simdgroup_load(r[j], base + j * 1024u + s * 256u + k * 64u, 8u, 0, false);
                FOR_UNROLL (uint i = 0; i < M; i++) {
                    const ushort pair_bits = ushort((uint(codes[i][k]) >> (2u * s)) & 0x0303u);
                    const float2 pair_w = ds[i][k / 2] * float2(as_type<uchar2>(pair_bits)) - dm[i][k / 2];
                    simdgroup_float8x8 l;
                    l.thread_elements()[0] = pair_w.x;
                    l.thread_elements()[1] = pair_w.y;
                    FOR_UNROLL (uint j = 0; j < 4; j++)
                        simdgroup_multiply_accumulate(acc[i][j], l, r[j], acc[i][j]);
                }
            }
        }
    }
    FOR_UNROLL (uint j = 0; j < 4; j++) {
        FOR_UNROLL (uint c = 0; c < 2; c++) {
            const uint p = uint(list[first + j * 8u + uint(xy.x) + c]);
            FOR_UNROLL (uint i = 0; i < M; i++)
                out[p * 768u + row + 8u * i + uint(xy.y)] = acc[i][j].thread_elements()[c];
        }
    }
}

kernel void kernel_m5_panel_down(
        constant m5_mm_args &a,
        device const float *x, device const int *lists, device const int *counts,
        device const int *slots, device const char *weights, device float *out,
        uint3 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (group.y >= uint(counts[512])) return;
    const uint job = uint(counts[513 + group.y]);
    const uint e = job & 511u, row = group.x * 32u;
    const uint n = counts[e], first = ((job >> 9u) & 63u) * 32u;
    device const int *list = lists + e * a.tokens;
    const short2 xy = dsv41_mma_coord(tid & 31u);
    if (first + 32u <= n) {
        // Four SIMD groups cover 64 rows here, versus 32 in the tail.
        if (group.x < 12u)
            m5_panel_product<2>(a, x, weights, list, out, e, row * 2u + sg * 16u, first, xy);
        return;
    }
    const uint wr = sg * 8u + uint(xy.y);
    device const char *w = weights + ((uint64_t)e * a.rows + row + wr) * a.stride;
    threadgroup float A[1], B[32 * 32];
    const uint remaining = n - first;
    if (remaining <= 8) m5_expert_tile<8, 10>(a, x, w, list, out, n, row, first, tid, sg, A, B);
    else if (remaining <= 16) m5_expert_tile<16, 10>(a, x, w, list, out, n, row, first, tid, sg, A, B);
    else m5_expert_tile<32, 10>(a, x, w, list, out, n, row, first, tid, sg, A, B);
}

// Pack 9 expert bits, 8 tile bits (up to 192 tiles per expert) and
// 14 bits for the unused lanes in all preceding experts' tails.
// There are at most 511 * 31 such lanes, even for 6144 tokens.
kernel void kernel_m5_flash_jobs(
        constant uint &ne, device int *counts, ushort lane [[thread_index_in_simdgroup]]) {
    uint jobs = 0, routes = 0;
    for (uint base = 0; base < ne; base += 32) {
        const uint e = base + lane, n = uint(counts[e]), tiles = (n + 31u) / 32u;
        const uint j0 = jobs + simd_prefix_exclusive_sum(tiles);
        const uint r0 = routes + simd_prefix_exclusive_sum(n);
        jobs += simd_sum(tiles);
        routes += simd_sum(n);
        const uint padding = j0 * 32u - r0;
        for (uint i = 0; i < tiles; i++)
            counts[ne + 1 + j0 + i] = int(e | (i << 9) | (padding << 17));
    }
    if (!lane) counts[ne] = int(jobs);
}

// The up product writes [7168, live routes] for each tile, without padding.
// The down product reads contiguous routes and scatters by the router id.
template<uint N, bool UP, uint M, bool Q2, bool FULL_DOWN = false>
static inline void m5_flash_panel_product(
        constant m5_mm_args &a, device const float *x, device const char *w,
        device const int *list, device float *out, uint n, uint row,
        uint offset, short2 xy) {
    constexpr uint C = UP ? 1536u : 7168u;
    constexpr uint R = UP ? 7168u : 1536u;
    constexpr uint stride = Q2 ? C / 256u * 84u : C / 32u * 17u;
    simdgroup_float8x8 acc[M][N];
    uint route[N], pair[N][2], off[N][2];
    FOR_UNROLL (uint j = 0; j < N; j++) {
        route[j] = j * 8u + uint(xy.x);
        FOR_UNROLL (uint c = 0; c < 2; c++) {
            pair[j][c] = route[j] + c < n ? uint(list[route[j] + c]) : 0u;
            off[j][c] = (pair[j][c] / 10u) * C + uint(xy.y);
        }
        FOR_UNROLL (uint i = 0; i < M; i++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0);
    }
    if constexpr (!UP) x += offset * C;
    // MXFP4 pairs share a byte across two half-blocks. Q2_K shares
    // the same codes across four successive 32-column planes.
    constexpr uint planes = Q2 ? 4u : 1u;
    for (uint b = 0; b < C / 32u; b += planes) {
        float scales[M];
        uchar2 codes[M][2];
        ushort bits[M][4];
        float2 factors[M];
        uint2 meta[M];
        FOR_UNROLL (uint i = 0; i < M; i++) {
            device const uchar *wr = (device const uchar *)w + i * 8u * stride;
            if constexpr (Q2) {
                device const uchar *blk = wr + (b / 8u) * 84u;
                device const uchar *p = blk + 16u + (b & 4u) * 8u + uint(xy.x);
                FOR_UNROLL (uint k = 0; k < 4; k++)
                    bits[i][k] = *(device const ushort *)(p + 8u * k);
                meta[i] = uint2(*(device const packed_uint2 *)(blk + (b & 4u) * 2u));
                factors[i] = float2(*(device const packed_half2 *)(blk + 80u));
            } else {
                device const uchar *blk = wr + 17u * b;
                scales[i] = ds4_metal_e8m0_to_f32(blk[0]);
                FOR_UNROLL (uint k = 0; k < 2; k++) {
                    device const uchar *code = blk + 1u + uint(xy.x) + 8u * k;
                    codes[i][k] = uchar2(code[0], code[1]);
                }
            }
        }
        #pragma clang loop unroll(disable)
        for (uint s = 0; s < planes; s++) {
            float2 ds[M], dm[M];
            if constexpr (Q2) {
                FOR_UNROLL (uint i = 0; i < M; i++) {
                    const ushort sc2 = ushort(meta[i][s >> 1u] >> ((s & 1u) * 16u));
                    const uint2 sc = uint2(as_type<uchar2>(sc2));
                    ds[i] = factors[i].x * float2(sc & 15u);
                    dm[i] = factors[i].y * float2(sc >> 4u);
                }
            }
            FOR_UNROLL (uint k = 0; k < 4; k++) {
                simdgroup_float8x8 r[N];
                const uint col = 32u * (b + s) + 8u * k;
                FOR_UNROLL (uint j = 0; j < N; j++) {
                    if constexpr (FULL_DOWN) {
                        // Full panels have an even stride and each lane
                        // consumes two adjacent, aligned routes.
                        const uint pos = (col + uint(xy.y)) * 32u;
                        const float2 v = *(device const float2 *)(x + pos + route[j]);
                        r[j].thread_elements()[0] = v.x;
                        r[j].thread_elements()[1] = v.y;
                    } else if constexpr (!UP) {
                        const uint pos = (col + uint(xy.y)) * n;
                        r[j].thread_elements()[0] = x[pos + min(route[j], n - 1u)];
                        r[j].thread_elements()[1] = x[pos + min(route[j] + 1u, n - 1u)];
                    } else {
                        r[j].thread_elements()[0] = x[off[j][0] + col];
                        r[j].thread_elements()[1] = x[off[j][1] + col];
                    }
                }
                FOR_UNROLL (uint i = 0; i < M; i++) {
                    simdgroup_float8x8 l;
                    if constexpr (Q2) {
                        const ushort v = ushort((uint(bits[i][k]) >> (2u * s)) & 0x0303u);
                        const float2 pair_w = ds[i][k / 2] * float2(as_type<uchar2>(v)) - dm[i][k / 2];
                        l.thread_elements()[0] = pair_w.x;
                        l.thread_elements()[1] = pair_w.y;
                    } else {
                        const uint2 code = (uint2(codes[i][k & 1u]) >> ((k >> 1u) * 4u)) & 15u;
                        l.thread_elements()[0] = scales[i] * ds4_metal_mxfp4_values[code.x];
                        l.thread_elements()[1] = scales[i] * ds4_metal_mxfp4_values[code.y];
                    }
                    FOR_UNROLL (uint j = 0; j < N; j++)
                        simdgroup_multiply_accumulate(acc[i][j], l, r[j], acc[i][j]);
                }
            }
        }
    }
    FOR_UNROLL (uint j = 0; j < N; j++) {
        FOR_UNROLL (uint c = 0; c < 2; c++) {
            if (route[j] + c >= n) continue;
            FOR_UNROLL (uint i = 0; i < M; i++) {
                const uint z = row + 8u * i + uint(xy.y);
                const float v = acc[i][j].thread_elements()[c];
                if constexpr (UP) out[offset * R + z * n + route[j] + c] = m5_sqrelu_val(v, a.clamp_scale);
                else out[pair[j][c] * R + z] = v;
            }
        }
    }
}

template<bool UP, uint M, bool Q2 = false>
kernel void kernel_m5_flash_panel(
        constant m5_mm_args &a,
        device const float *x, device const int *lists, device const int *counts,
        device const int *slots, device const char *weights, device float *out,
        uint3 group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    if (group.y >= uint(counts[512])) return;
    const uint job = uint(counts[513 + group.y]), e = job & 511u, first = ((job >> 9) & 255u) * 32u;
    const uint n = min(uint(counts[e]) - first, 32u), row = group.x * (8u * M);
    const uint offset = group.y * 32u - (job >> 17);
    device const int *list = lists + e * a.tokens + first;
    // A tile contains a single logical expert. The SSD cache keeps its
    // slot pinned until this entire chunk has finished.
    const uint slot = a.streamed ? uint(slots[list[0]]) : e;
    const short2 xy = dsv41_mma_coord(lane);
    device const char *w = weights + ((uint64_t)slot * a.rows + row + uint(xy.y)) * a.stride;
    if (Q2 && !UP && n == 32u) m5_flash_panel_product<4, UP, M, Q2, true>(a, x, w, list, out, n, row, offset, xy);
    else if (n <= 8) m5_flash_panel_product<1, UP, M, Q2>(a, x, w, list, out, n, row, offset, xy);
    else if (n <= 16) m5_flash_panel_product<2, UP, M, Q2>(a, x, w, list, out, n, row, offset, xy);
    else if (n <= 24) m5_flash_panel_product<3, UP, M, Q2>(a, x, w, list, out, n, row, offset, xy);
    else m5_flash_panel_product<4, UP, M, Q2>(a, x, w, list, out, n, row, offset, xy);
}
typedef decltype(kernel_m5_flash_panel<true, 2>) m5_flash_panel_fn;
template [[host_name("kernel_m5_flash_panel_up")]] kernel m5_flash_panel_fn kernel_m5_flash_panel<true, 2>;
template [[host_name("kernel_m5_flash_panel_down")]] kernel m5_flash_panel_fn kernel_m5_flash_panel<false, 4>;

template [[host_name("kernel_m5_flash_q2_up")]] kernel m5_flash_panel_fn kernel_m5_flash_panel<true, 2, true>;
template [[host_name("kernel_m5_flash_q2_down")]] kernel m5_flash_panel_fn kernel_m5_flash_panel<false, 2, true>;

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

// Q2_K lane assignment and per-lane order match qwen4_row_dot. Each
// lane expands its eight contiguous weights from two packed words. Load
// the two scales together and reuse eight input values for adjacent rows.
template<uint NB>
static inline float2 m5_q2_dot2(device const char *row, device const float *x, ushort lane) {
    const uint g = lane >> 1u, l = (lane & 1u) * 8u;
    const uint q = 16u + (g / 8u) * 32u + (g & 1u) * 16u + l;
    const uint shift = ((g >> 1u) & 3u) * 2u;
    float2 acc = 0;
    for (uint b = 0; b < NB; b++) {
        device const float4 *v = (device const float4 *)(x + b * 256u + g * 16u + l);
        const float4 lo = v[0], hi = v[1];
        FOR_UNROLL (uint r = 0; r < 2; r++) {
            device const uchar *p = (device const uchar *)row + (b + r * NB) * 84u;
            const uint sc = p[g];
            const packed_half2 factors = *(device const packed_half2 *)(p + 80u);
            const float ds = float(factors.x) * float(sc & 15u);
            const float dm = float(factors.y) * float(sc >> 4u);
            device const packed_uchar4 *qw = (device const packed_uchar4 *)(p + q);
            const uint a = as_type<uint>(uchar4(qw[0])) >> shift;
            const uint c = as_type<uint>(uchar4(qw[1])) >> shift;
            FOR_UNROLL (uint i = 0; i < 4; i++)
                acc[r] += (ds * float((a >> (i * 8u)) & 3u) - dm) * lo[i];
            FOR_UNROLL (uint i = 0; i < 4; i++)
                acc[r] += (ds * float((c >> (i * 8u)) & 3u) - dm) * hi[i];
        }
    }
    return float2(simd_sum(acc.x), simd_sum(acc.y));
}

// Flash Q2_K decode, one token. A SIMD group produces two rows.
kernel void kernel_m5_q2_up(
        constant ds4_metal_args_m5_moe_up &a,
        device const float *latent, device const int *ids,
        device const char *weights, device float *out,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = group.x * 8u + 2u * sg;
    const int e = ids[group.y];
    if (e < 0) return;
    device const char *w = weights + uint64_t(e) * a.exp_bytes + uint64_t(row) * a.row_bytes;
    const float2 val = m5_q2_dot2<6>(w, latent, lane);
    if (!lane) {
        const uint base = group.y * 7168u + row;
        out[base] = m5_sqrelu_val(val.x, a.clamp_scale);
        out[base + 1u] = m5_sqrelu_val(val.y, a.clamp_scale);
    }
}

// One SIMD group per selected expert. Keep the final weighted sum
// in router order, including for SSD slots and skipped experts.
kernel void kernel_m5_q2_down(
        constant ds4_metal_args_m5_moe_down &a,
        device const float *h, device const int *ids, device const float *weights,
        device const char *w, device float *out,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = group.x * 2u;
    threadgroup float2 part[10];
    const int e = ids[sg];
    float2 val = 0;
    if (e >= 0) {
        device const char *p = w + uint64_t(e) * a.exp_bytes + uint64_t(row) * a.row_bytes;
        val = m5_q2_dot2<28>(p, h + sg * 7168u, lane);
    }
    if (!lane) part[sg] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg && !lane) {
        float2 acc = 0;
        for (uint k = 0; k < 10; k++) {
            if (ids[k] >= 0) acc += weights[k] * part[k];
        }
        out[row] = acc.x;
        out[row + 1u] = acc.y;
    }
}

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

/* R rows per SIMD group: each activation is loaded once for all of them.
 * Every row keeps the block order, lane split and reduction of
 * m5_mxfp4_dot2, so the results are the same bits. */
constant constexpr uint M5_MXFP4_ROWS = 4u;
template<uint R>
static inline void m5_mxfp4_dot_rows(device const char *w, uint64_t stride, device const float *x,
                                     uint in_dim, ushort lane, thread float *y) {
    const uint nb = in_dim >> 5, ix = (uint)(lane >> 2), it = (uint)(lane & 3u);
    float a[R];
    FOR_UNROLL (uint r = 0; r < R; r++) a[r] = 0.0f;
    for (uint ib = ix; ib < nb; ib += 8u) {
        device const float *xb = x + (ib << 5) + (it << 2);
        const float4 xlo = *(device const float4 *)(xb);
        const float4 xhi = *(device const float4 *)(xb + 16u);
        FOR_UNROLL (uint r = 0; r < R; r++) {
            device const uchar *b = (device const uchar *)(w + r * stride + (uint64_t)ib * 17u);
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
            a[r] = fma(d, s, a[r]);
        }
    }
    FOR_UNROLL (uint r = 0; r < R; r++) y[r] = simd_sum(a[r]);
}

/* Row counts are multiples of 4.
 * Grid: (ceil(ff_exp / 16), top_k, n_tokens); threadsPerThreadgroup = (32, 4, 1) */
kernel void kernel_m5_moe_up_sqrelu_mxfp4_rows4(
        constant ds4_metal_args_m5_moe_up & args,
        device const float   *latent,   /* [T][LD] */
        device const int32_t *top_idx,  /* [T][K] */
        device const char    *w_up,     /* [NE][FE][LD] */
        device float         *h_out,    /* [T][K][FE] */
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tgpig.x * 4u + (uint)sgitg) * M5_MXFP4_ROWS;
    const uint k = tgpig.y;
    const uint t = tgpig.z;
    if (row0 >= args.ff_exp || k >= args.top_k || t >= args.n_tokens) return;

    const int32_t ei = top_idx[(uint64_t)t * args.top_k + k];
    if (ei < 0) return;
    const uint e = (uint)ei;
    device const char  *wbase = w_up + (uint64_t)e * args.exp_bytes + (uint64_t)row0 * args.row_bytes;
    device const float *xt    = latent + (uint64_t)t * args.latent_dim;
    float v[M5_MXFP4_ROWS];
    m5_mxfp4_dot_rows<M5_MXFP4_ROWS>(wbase, args.row_bytes, xt, args.latent_dim, tiisg, v);
    if (tiisg == 0) {
        device float *h = h_out + ((uint64_t)t * args.top_k + k) * args.ff_exp + row0;
        FOR_UNROLL (uint r = 0; r < M5_MXFP4_ROWS; r++) h[r] = m5_sqrelu_val(v[r], args.clamp_scale);
    }
}

kernel void kernel_m5_moe_down_accum_mxfp4_rows4(
        constant ds4_metal_args_m5_moe_down & args,
        device const float   *h_in,    /* [T][K][FE] */
        device const int32_t *top_idx, /* [T][K] */
        device const float   *top_w,   /* [T][K] */
        device const char    *w_dn,    /* [NE][LD][FE] */
        device float         *out,     /* [T][LD] */
        uint2  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = tgpig.x * M5_MXFP4_ROWS, t = tgpig.y;
    if (row0 >= args.latent_dim || t >= args.n_tokens) return;

    /* Assign a SIMD group to each selected expert. Keep the final weighted
     * sum in router order, including for SSD slots and skipped TP experts. */
    threadgroup float values[16][M5_MXFP4_ROWS];
    const uint tk = t * args.top_k + sgitg;
    const int ei = top_idx[tk];
    float y[M5_MXFP4_ROWS];
    FOR_UNROLL (uint r = 0; r < M5_MXFP4_ROWS; r++) y[r] = 0.0f;
    if (ei >= 0) {
        device const char *w = w_dn + (uint64_t)ei * args.exp_bytes + (uint64_t)row0 * args.row_bytes;
        device const float *h = h_in + (uint64_t)tk * args.ff_exp;
        m5_mxfp4_dot_rows<M5_MXFP4_ROWS>(w, args.row_bytes, h, args.ff_exp, tiisg, y);
    }
    if (tiisg == 0) FOR_UNROLL (uint r = 0; r < M5_MXFP4_ROWS; r++) values[sgitg][r] = y[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0 && tiisg < M5_MXFP4_ROWS) {
        float acc = 0;
        for (uint k = 0; k < args.top_k; k++) {
            if (top_idx[tk+k] >= 0) acc = fma(top_w[tk+k], values[k][tiisg], acc);
        }
        out[(uint64_t)t * args.latent_dim + row0 + tiisg] = acc;
    }
}

// Nano short prefill. Pack two routes for a given expert in a word.
// T < 64 and top_k = 10, so each route fits in ten bits. Use the same
// index twice for a singleton. Group the jobs by expert for cache reuse.
kernel void kernel_m5_short_jobs(
        constant m5_mm_args &a, device const int *lists, device uint *counts,
        ushort lane [[thread_index_in_simdgroup]]) {
    uint start = 0;
    for (uint e = lane; e < 512u; e += 32u) {
        const uint n = counts[e], jobs = (n + 1u) / 2u;
        const uint first = start + simd_prefix_exclusive_sum(jobs);
        start += simd_sum(jobs);
        device const int *list = lists + e * a.tokens;
        for (uint i = 0; i < jobs; i++) {
            const uint lo = list[2u * i], hi = 2u * i + 1u < n ? list[2u * i + 1u] : lo;
            counts[513u + first + i] = (e << 20u) | (hi << 10u) | lo;
        }
    }
    if (lane == 0) counts[512] = start;
}

// Each SIMD group owns two adjacent rows and up to two routes. Keep
// m5_mxfp4_dot2's eight products per lane, block order and reduction.
// A two-row verifier often has many singletons. Give those the same
// single-input dot product as ordinary decode.
kernel void kernel_m5_short_up(
        constant m5_mm_args &a, device const float *x,
        device const int *lists, device const uint *counts,
        device const int *ids, device const char *weights, device float *out,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (group.y >= counts[512]) return;
    const uint job = counts[513u + group.y];
    const uint e = job >> 20u, lo = job & 1023u, hi = (job >> 10u) & 1023u;
    const uint row = group.x * 8u + 2u * sg;
    device const uchar *w = (device const uchar *)weights + (uint64_t)(e * a.rows + row) * a.stride;
    if (a.tokens == 2u && lo == hi) {
        device const char *row0 = (device const char *)w;
        const float2 v = m5_mxfp4_dot2(row0, row0 + a.stride, true,
                                       x + (lo / 10u) * a.cols, a.cols, lane);
        if (!lane) {
            out[lo * a.rows + row] = m5_sqrelu_val(v.x, a.clamp_scale);
            out[lo * a.rows + row + 1u] = m5_sqrelu_val(v.y, a.clamp_scale);
        }
        return;
    }
    const uint ix = lane >> 2u, off = (lane & 3u) << 2u;
    device const float *x0 = x + (lo / 10u) * a.cols + off;
    device const float *x1 = x + (hi / 10u) * a.cols + off;
    float2 ac = 0, bc = 0;
    for (uint ib = ix; ib < (a.cols >> 5u); ib += 8u) {
        const float4 al = *(device const float4 *)(x0 + ib*32u);
        const float4 ah = *(device const float4 *)(x0 + ib*32u + 16u);
        const float4 bl = *(device const float4 *)(x1 + ib*32u);
        const float4 bh = *(device const float4 *)(x1 + ib*32u + 16u);
        FOR_UNROLL (uint r = 0; r < 2; r++) {
            device const uchar *p = w + ib*17u + r*a.stride;
            const float d = ds4_metal_e8m0_to_f32(p[0]);
            device const uchar *z = p + 1u + off;
            const uint q0 = z[0], q1 = z[1], q2 = z[2], q3 = z[3];
            const float a0 = ds4_metal_mxfp4_values[q0 & 15u], a1 = ds4_metal_mxfp4_values[q1 & 15u];
            const float a2 = ds4_metal_mxfp4_values[q2 & 15u], a3 = ds4_metal_mxfp4_values[q3 & 15u];
            const float a4 = ds4_metal_mxfp4_values[q0 >> 4u], a5 = ds4_metal_mxfp4_values[q1 >> 4u];
            const float a6 = ds4_metal_mxfp4_values[q2 >> 4u], a7 = ds4_metal_mxfp4_values[q3 >> 4u];
            const float sa = al.x*a0 + al.y*a1 + al.z*a2 + al.w*a3 +
                             ah.x*a4 + ah.y*a5 + ah.z*a6 + ah.w*a7;
            const float sb = bl.x*a0 + bl.y*a1 + bl.z*a2 + bl.w*a3 +
                             bh.x*a4 + bh.y*a5 + bh.z*a6 + bh.w*a7;
            ac[r] = fma(d, sa, ac[r]);
            bc[r] = fma(d, sb, bc[r]);
        }
    }
    const float2 va = float2(simd_sum(ac.x), simd_sum(ac.y));
    const float2 vb = float2(simd_sum(bc.x), simd_sum(bc.y));
    if (!lane) {
        out[lo * a.rows + row] = m5_sqrelu_val(va.x, a.clamp_scale);
        out[lo * a.rows + row + 1u] = m5_sqrelu_val(va.y, a.clamp_scale);
        if (lo != hi) {
            out[hi * a.rows + row] = m5_sqrelu_val(vb.x, a.clamp_scale);
            out[hi * a.rows + row + 1u] = m5_sqrelu_val(vb.y, a.clamp_scale);
        }
    }
}

// Use qwen4_row_dot's Q2_K lane assignment and per-lane accumulation
// order. Expand each weight once for both activation vectors. Scatter
// to the original slots for the subsequent router-ordered reduction.
kernel void kernel_m5_short_down(
        constant m5_mm_args &a, device const float *x,
        device const int *lists, device const uint *counts,
        device const int *ids, device const char *weights, device float *out,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (group.y >= counts[512]) return;
    const uint job = counts[513u + group.y];
    const uint e = job >> 20u, lo = job & 1023u, hi = (job >> 10u) & 1023u;
    const uint row = group.x * 8u + 2u * sg;
    device const uchar *w = (device const uchar *)weights + (uint64_t)(e * a.rows + row) * a.stride;
    const uint g = lane / 2u, l = (lane % 2u) * 8u;
    const uint q = 16u + 32u * (g / 8u) + 16u * (g & 1u) + l;
    const uint shift = ((g / 2u) & 3u) * 2u;
    float2 ac = 0, bc = 0;
    for (uint b = 0; b < a.cols / 256u; b++) {
        const uint off = b * 256u + g * 16u + l;
        device const float4 *xa = (device const float4 *)(x + lo * a.cols + off);
        device const float4 *xb = (device const float4 *)(x + hi * a.cols + off);
        const float4 a0 = xa[0], a1 = xa[1], b0 = xb[0], b1 = xb[1];
        device const uchar *p = w + b * 84u;
        device const uchar *r = p + a.stride;
        const uint2 sc = uint2(p[g],r[g]);
        const packed_half2 sa = *(device const packed_half2 *)(p + 80u);
        const packed_half2 sb = *(device const packed_half2 *)(r + 80u);
        const float2 ds = float2(sa.x, sb.x) * float2(sc & 15u);
        const float2 dm = float2(sa.y, sb.y) * float2(sc >> 4u);
        device const packed_uchar4 *qa = (device const packed_uchar4 *)(p + q);
        device const packed_uchar4 *qb = (device const packed_uchar4 *)(r + q);
        const uint2 q0 = uint2(as_type<uint>(uchar4(qa[0])), as_type<uint>(uchar4(qb[0]))) >> shift;
        const uint2 q1 = uint2(as_type<uint>(uchar4(qa[1])), as_type<uint>(uchar4(qb[1]))) >> shift;
        for (uint i = 0; i < 4; i++) {
            const float2 v = ds * float2((q0 >> (8u*i)) & 3u) - dm;
            ac += v * a0[i];
            bc += v * b0[i];
        }
        for (uint i = 0; i < 4; i++) {
            const float2 v = ds * float2((q1 >> (8u*i)) & 3u) - dm;
            ac += v * a1[i];
            bc += v * b1[i];
        }
    }
    const float2 va = float2(simd_sum(ac.x), simd_sum(ac.y));
    const float2 vb = float2(simd_sum(bc.x), simd_sum(bc.y));
    if (!lane) {
        out[lo * a.rows + row] = va.x;
        out[lo * a.rows + row + 1u] = va.y;
        if (lo != hi) {
            out[hi * a.rows + row] = vb.x;
            out[hi * a.rows + row + 1u] = vb.y;
        }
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

// Convert and transpose the activations into the lane order consumed by
// the right-hand fragments. Every group handles K32 by 32 activations.
kernel void kernel_m5_q8_pack_x(
        constant ds4_metal_args_mul_mm &args, device const float *x,
        device half *dst, uint2 g [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const uint K = uint(args.ne00);
    x += (g.y * K + g.x) * 32u;
    dst += (g.y * K + g.x * 32u) * 32u;
    const uint lane = tid%32u, j = tid/32u;
    const short2 xy = dsv41_mma_coord(ushort(lane));
    const uint tx = uint(xy.x), ty = uint(xy.y);
    const uint tok = j*8u + tx;
    threadgroup half tile[32][33];
    const half2x4 a = half2x4(*(device const float2x4 *)(x + (tid/4u)*K + (tid%4u)*8u));
    FOR_UNROLL (ushort k = 0; k < 8; k++)
        tile[tid/4u][(tid%4u)*8u+k] = a[k/4u][k%4u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    half2x4 out;
    FOR_UNROLL (ushort k = 0; k < 4; k++) {
        const half2 v = half2(tile[tok][ty+k*8u],tile[tok+1][ty+k*8u]);
        out[k/2][2*(k%2)] = v.x;
        out[k/2][2*(k%2)+1] = v.y;
    }
    *(device half2x4 *)(dst + tid*8u) = out;
}

// One SIMD group handles 16 rows and 64 tokens. Dequantize two Q8_0
// rows per lane in registers. Store the transposed result in token order.
// One SIMD group computes 16 rows by 64 tokens without a shared tile.
// Preserve the generic Q8 conversion to half and accumulate K in the
// same sequence of eight-column steps before transposing the output.
kernel void kernel_m5_q8_block(
        constant ds4_metal_args_mul_mm &args, device const block_q8_0 *w,
        device const half *x, device float *dst,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint A = 2, B = 8;
    const short2 xy = dsv41_mma_coord(ushort(lane));
    const uint tx = uint(xy.x), ty = uint(xy.y);
    const uint row = group.y*A*8u, token = group.x*B*8u;
    const uint nb = uint(args.ne00)/32u;
    w += (row+ty)*nb;
    x += (token/32u)*32u*uint(args.ne00);
    simdgroup_float8x8 acc[A*B];
    FOR_UNROLL (ushort j = 0; j < A*B; j++) acc[j] = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (uint b = 0; b < nb; b++) {
        device const half *p = x + b*1024u;
        half2x4 v4[B];
        FOR_UNROLL (ushort j = 0; j < B; j++)
            v4[j] = *(device const half2x4 *)(p + (j/4u)*32u*uint(args.ne00) + (j%4u)*256u + lane*8u);
        float d[A];
        char2 codes[A][4];
        FOR_UNROLL (ushort i = 0; i < A; i++) {
            device const block_q8_0 *q = w + b + i*8u*nb;
            d[i] = q->d;
            FOR_UNROLL (ushort k = 0; k < 4; k++)
                codes[i][k] = *(device const char2 *)(q->qs + tx + k*8u);
        }
        FOR_UNROLL (ushort k = 0; k < 4; k++) {
            simdgroup_half8x8 v[B];
            FOR_UNROLL (ushort j = 0; j < B; j++) {
                v[j].thread_elements()[0] = v4[j][k/2][2*(k%2)];
                v[j].thread_elements()[1] = v4[j][k/2][2*(k%2)+1];
            }
            FOR_UNROLL (ushort i = 0; i < A; i++) {
                const half2 wt = half2(d[i]*float2(codes[i][k]));
                simdgroup_half8x8 u;
                u.thread_elements()[0] = wt.x;
                u.thread_elements()[1] = wt.y;
                FOR_UNROLL (ushort j = 0; j < B; j++)
                    simdgroup_multiply_accumulate(acc[i*B+j], u, v[j], acc[i*B+j]);
            }
        }
    }
    device float *out = dst + token*args.ne0 + row;
    FOR_UNROLL (ushort j = 0; j < A*B; j++)
        simdgroup_store(acc[j], out + 8u*(j%B)*args.ne0 + 8u*(j/B), args.ne0, 0, true);
}

// Nano's FP32 gate. Tile eight tokens and four experts without changing
// the dot products or either SIMD reduction of kernel_mul_mv_t_t_4_impl.
// Only six of the original eight groups cover data (3072 / 512).
kernel void kernel_m5_router_f32(
        constant ds4_metal_args_m5_gemv &args,
        device const float4 *x, device const float4 *w, device float *out,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = group.x * 4u, first = group.y * 8u;
    const uint k = (sg * 32u + lane) * 4u;
    threadgroup float partial[32][6];
    float4 weights[4][4];
    FOR_UNROLL (uint r = 0; r < 4; r++)
        FOR_UNROLL (uint i = 0; i < 4; i++)
            weights[r][i] = w[(row + r) * 768u + k + i];
    FOR_UNROLL (uint t = 0; t < 8; t++) {
        const uint token = min(first + t, args.n_tokens - 1u);
        float4 v[4];
        FOR_UNROLL (uint i = 0; i < 4; i++) v[i] = x[token * 768u + k + i];
        FOR_UNROLL (uint r = 0; r < 4; r++) {
            float sum = 0;
            FOR_UNROLL (uint i = 0; i < 4; i++) sum += dot(weights[r][i], v[i]);
            const float p = simd_sum(sum);
            if (lane == 0) partial[t * 4 + r][sg] = p;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = sg; j < 32; j += 6) {
        const float total = simd_sum(lane < 6 ? partial[j][lane] : 0.0f);
        const uint token = first + j / 4u;
        if (lane == 0 && token < args.n_tokens)
            out[token * 512u + row + j % 4u] = total;
    }
}

/* Flash spans eleven 512-value stripes. Keep the same eight SIMD groups
 * as the plain F32 kernel: the first three groups accumulate twice. */
kernel void kernel_m5_flash_router_f32(
        constant ds4_metal_args_m5_gemv &args,
        device const float4 *x, device const float4 *w, device float *out,
        uint2 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = group.x * 4u, first = group.y * 4u;
    const uint k = (sg * 32u + lane) * 4u;
    threadgroup float partial[16][8];
    float sums[4][4] = {};
    for (uint off = k; off < 1408u; off += 1024u) {
        float4 weights[4][4];
        FOR_UNROLL (uint r = 0; r < 4; r++)
            FOR_UNROLL (uint i = 0; i < 4; i++)
                weights[r][i] = w[(row + r) * 1408u + off + i];
        FOR_UNROLL (uint t = 0; t < 4; t++) {
            const uint token = min(first + t, args.n_tokens - 1u);
            float4 v[4];
            FOR_UNROLL (uint i = 0; i < 4; i++) v[i] = x[token * 1408u + off + i];
            FOR_UNROLL (uint r = 0; r < 4; r++) {
                float sum = 0;
                FOR_UNROLL (uint i = 0; i < 4; i++) sum += dot(weights[r][i], v[i]);
                sums[t][r] += sum;
            }
        }
    }
    FOR_UNROLL (uint t = 0; t < 4; t++)
        FOR_UNROLL (uint r = 0; r < 4; r++) {
            const float p = simd_sum(sums[t][r]);
            if (lane == 0) partial[t * 4 + r][sg] = p;
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j = sg; j < 16; j += 8) {
        const float total = simd_sum(lane < 8 ? partial[j][lane] : 0.0f);
        const uint token = first + j / 4u;
        if (lane == 0 && token < args.n_tokens)
            out[token * 512u + row + j % 4u] = total;
    }
}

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
