/* Mistral 5 (Nano / Flash / Mini) CUDA + ROCm kernels.
 * Included by both ds4_cuda.cu (NVIDIA CUDA) and ds4_rocm.cu (AMD ROCm)
 * right after ds4_qwen4_cuda.cuh / rocm/ds4_rocm_qwen4.cuh so model
 * residency, streams, and multi-quant dot products are shared verbatim. */

namespace m5_gpu {

#ifdef __HIP_PLATFORM_AMD__
using qwen4_rocm::dot;
using qwen4_rocm::scalar;
using qwen4_rocm::row_bytes;
using qwen4_rocm::sum;
using qwen4_rocm::block_sum;

static const char *weight_ptr(const void *map, uint64_t size, uint64_t off, uint64_t bytes) {
    if (!map || !bytes || off > size || bytes > size - off) return NULL;
    return cuda_model_range_ptr(map, off, bytes, "Mistral 5 weights", false);
}

static inline cudaStream_t m5_stream(void) { return (cudaStream_t)0; }
static inline bool m5_stream_capturing(cudaStream_t) { return false; }
static inline bool m5_use_mxfp4_mmq(void) {
    const char *s = getenv("DS4_CUDA_MMQ");
    if (s && s[0] == '0') return false;
    return ds4_mmq_init(0) == 0;
}
static inline bool m5_tp_disabled(void) { return true; }
#else
using qwen4_cuda::dot;
using qwen4_cuda::scalar;
using qwen4_cuda::row_bytes;
using qwen4_cuda::sum;
using qwen4_cuda::block_sum;

static const char *weight_ptr(const void *map, uint64_t size, uint64_t off, uint64_t bytes) {
    if (!map || !bytes || off > size || bytes > size - off) return NULL;
    return cuda_resolve_weight_ptr(map, off, bytes, 0, "Mistral 5 weights");
}

static inline cudaStream_t m5_stream(void) { return cuda_decode_stream(); }
static inline bool m5_stream_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone;
}
static inline bool m5_use_mxfp4_mmq(void) { return cuda_use_mxfp4_mmq(); }
static inline bool m5_tp_disabled(void) { return g_network_tp_rank < 0; }
#endif

static bool has_bytes(const ds4_gpu_tensor *t, uint64_t bytes) {
    return t && t->ptr && bytes <= t->bytes;
}

static const uint32_t *g_m5_d_pos0 = NULL;

__device__ __constant__ float m5_mxfp4_lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static int ok_launch(const char *what) {
    return cuda_ok(cudaGetLastError(), what);
}

__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplusf(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ float logsigmoidf(float x) {
    return x >= 0.0f ? -log1pf(expf(-x)) : (x - log1pf(expf(x)));
}

__device__ __forceinline__ float siluf(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float clamp_sqreluf(float x, float clamp_scale) {
    if (clamp_scale > 0.0f) x = clamp_scale * tanhf(x / clamp_scale);
    return x > 0.0f ? x * x : 0.0f;
}

/* 1. Embedding lookup + replicate across n_wr Wide Residual streams */
__global__ void embed_replicate_kernel(float *R_out, const int32_t *token_ids,
        const char *embd, uint32_t weight_type, uint64_t stride,
        uint32_t T, uint32_t E, uint32_t V, uint32_t WR) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || d >= E) return;
    int32_t id = token_ids[t];
    if (id < 0 || (uint32_t)id >= V) id = 0;
    const float v = scalar(embd + (uint64_t)id * stride, d, weight_type);
    for (uint32_t s = 0; s < WR; s++) {
        R_out[((uint64_t)t * WR + s) * E + d] = v;
    }
}

/* 2. Fused Wide Residual reader + RMSNorm (vectorized float4, 1024 threads) */
__global__ void wr_read_rms_kernel(float *out, const float *R,
        const float *read_logit, const float *norm_w,
        uint32_t T, uint32_t E, uint32_t WR, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    __shared__ float sw[8];
    __shared__ float sh_sum[32];
    if (threadIdx.x < WR) sw[threadIdx.x] = sigmoidf(read_logit[threadIdx.x]);
    __syncthreads();

    const float *Rt = R + (uint64_t)t * WR * E;
    float *yt = out + (uint64_t)t * E;
    float ss = 0.0f;
    if ((E & 3u) == 0u && E <= 4096u * 4u) {
        const uint32_t E4 = E >> 2u;
        const float4 *Rt4 = (const float4 *)Rt;
        const float4 *nw4 = (const float4 *)norm_w;
        float4 *yt4 = (float4 *)yt;
        /* Fast path: when E <= 4 * blockDim.x (covers Nano E=3072/4096, Flash E=4096),
         * keep acc4 in registers to eliminate the yt global write+reread round-trip! */
        if (E4 <= blockDim.x) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const uint32_t d4 = threadIdx.x;
            if (d4 < E4) {
                for (uint32_t s = 0; s < WR; s++) {
                    const float w = sw[s];
                    const float4 v = Rt4[(uint64_t)s * E4 + d4];
                    acc.x += w * v.x; acc.y += w * v.y;
                    acc.z += w * v.z; acc.w += w * v.w;
                }
                ss = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
            }
            const float inv_rms = rsqrtf(block_sum(ss, sh_sum) / (float)E + eps);
            if (d4 < E4) {
                const float4 nw = nw4[d4];
                yt4[d4] = make_float4(acc.x * inv_rms * nw.x, acc.y * inv_rms * nw.y,
                                      acc.z * inv_rms * nw.z, acc.w * inv_rms * nw.w);
            }
            return;
        }
        for (uint32_t d4 = threadIdx.x; d4 < E4; d4 += blockDim.x) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t s = 0; s < WR; s++) {
                const float w = sw[s];
                const float4 v = Rt4[(uint64_t)s * E4 + d4];
                acc.x += w * v.x; acc.y += w * v.y;
                acc.z += w * v.z; acc.w += w * v.w;
            }
            yt4[d4] = acc;
            ss += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
        }
        const float inv_rms = rsqrtf(block_sum(ss, sh_sum) / (float)E + eps);
        for (uint32_t d4 = threadIdx.x; d4 < E4; d4 += blockDim.x) {
            const float4 acc = yt4[d4];
            const float4 nw = nw4[d4];
            yt4[d4] = make_float4(acc.x * inv_rms * nw.x, acc.y * inv_rms * nw.y,
                                  acc.z * inv_rms * nw.z, acc.w * inv_rms * nw.w);
        }
        return;
    }
    for (uint32_t d = threadIdx.x; d < E; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < WR; s++) acc += sw[s] * Rt[(uint64_t)s * E + d];
        yt[d] = acc;
        ss += acc * acc;
    }
    const float inv_rms = rsqrtf(block_sum(ss, sh_sum) / (float)E + eps);
    for (uint32_t d = threadIdx.x; d < E; d += blockDim.x) {
        yt[d] = yt[d] * inv_rms * norm_w[d];
    }
}

/* 3. Wide Residual writer (+ optional fused u_add) */
__global__ void wr_write_kernel(float *R, const float *u, const float *u_add,
        const float *write_logit, const float *retain_logit,
        uint32_t T, uint32_t E, uint32_t WR, float max_forget) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || d >= E) return;
    __shared__ float ww[8];
    __shared__ float disc[8];
    if (threadIdx.x == 0) {
        for (uint32_t s = 0; s < WR; s++) {
            ww[s] = 2.0f * sigmoidf(write_logit[s]);
            disc[s] = 1.0f - max_forget * sigmoidf(-retain_logit[s]);
        }
    }
    __syncthreads();
    const float val = u[(uint64_t)t * E + d] + (u_add ? u_add[(uint64_t)t * E + d] : 0.0f);
    float *Rt = R + (uint64_t)t * WR * E;
    for (uint32_t s = 0; s < WR; s++) {
        const uint64_t idx = (uint64_t)s * E + d;
        Rt[idx] = disc[s] * Rt[idx] + ww[s] * val;
    }
}

/* 4. Standalone RMSNorm */
__global__ void rmsnorm_kernel(float *out, const float *x, const float *w,
        uint32_t T, uint32_t D, uint32_t dst_row_offset, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    __shared__ float sh_sum[8];
    const float *xt = x + (uint64_t)t * D;
    float *yt = out + (uint64_t)(dst_row_offset + t) * D;
    float ss = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = xt[d];
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, sh_sum) / (float)D + eps);
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        yt[d] = xt[d] * inv * w[d];
    }
}

/* 5. LayerNorm with bias */
__global__ void layernorm_kernel(float *out, const float *x,
        const float *g, const float *b,
        uint32_t T, uint32_t D, uint32_t dst_row_offset, const uint32_t *d_row_off, float eps) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t row_off = d_row_off ? *d_row_off : dst_row_offset;
    __shared__ float sh_sum[8];
    const float *xt = x + (uint64_t)t * D;
    float *yt = out + (uint64_t)(row_off + t) * D;
    float s1 = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) s1 += xt[d];
    const float mean = block_sum(s1, sh_sum) / (float)D;
    float s2 = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float diff = xt[d] - mean;
        s2 += diff * diff;
    }
    const float inv = rsqrtf(block_sum(s2, sh_sum) / (float)D + eps);
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        yt[d] = (xt[d] - mean) * inv * g[d] + b[d];
    }
}

/* 6. Clamped Squared ReLU in-place */
__global__ void sqrelu_kernel(float *x, uint32_t count, float clamp_scale) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] = clamp_sqreluf(x[i], clamp_scale);
}

__global__ void moe_down_weighted_sum_kernel(float *out, const float *down_slots,
        const int32_t *top_idx, const float *top_w,
        uint32_t T, uint32_t K, uint32_t LD) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || d >= LD) return;
    float sum = 0.0f;
    for (uint32_t k = 0; k < K; k++) {
        const uint32_t slot = t * K + k;
        if (top_idx[slot] >= 0) {
            sum += top_w[slot] * down_slots[(uint64_t)slot * LD + d];
        }
    }
    out[(uint64_t)t * LD + d] = sum;
}

static float *mmq_down_scratch(size_t need_bytes, cudaStream_t stream) {
    static float *g_ptr[16] = {};
    static size_t g_cap[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return NULL;
    if (g_ptr[dev] && g_cap[dev] >= need_bytes) return g_ptr[dev];
    if (m5_stream_capturing(stream)) {
        return NULL;
    }
    size_t alloc_bytes = g_cap[dev] ? g_cap[dev] * 2u : (16u * 1024u * 1024u);
    if (alloc_bytes < need_bytes) alloc_bytes = need_bytes;
    if (g_ptr[dev]) {
        (void)cudaDeviceSynchronize();
#ifndef __HIP_PLATFORM_AMD__
        ds4_gpu_decode_graphs_invalidate();
#endif
        (void)cudaFree(g_ptr[dev]);
        g_ptr[dev] = NULL;
        g_cap[dev] = 0;
    }
    float *p = NULL;
    if (cudaMalloc(&p, alloc_bytes) != cudaSuccess || !p) { (void)cudaGetLastError(); return NULL; }
    g_ptr[dev] = p;
    g_cap[dev] = alloc_bytes;
    return p;
}

/* 7. Causal depthwise conv1d + SiLU with rolling history */
__global__ void conv1d_silu_kernel(float *out, float *hist, float *hist_snap_t0, const float *x,
        const float *cw, uint32_t T, uint32_t C, uint32_t K) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const uint32_t ht = K > 1u ? K - 1u : 0u;
    float hbuf[8];
    for (uint32_t j = 0; j < ht; j++) hbuf[j] = hist[(uint64_t)j * C + c];
    const float *wc = cw + (uint64_t)c * K;
    for (uint32_t t = 0; t < T; t++) {
        const float cur = x[(uint64_t)t * C + c];
        float acc = 0.0f;
        for (uint32_t j = 0; j < ht; j++) acc += hbuf[j] * wc[j];
        acc += cur * wc[ht];
        out[(uint64_t)t * C + c] = siluf(acc);
        for (uint32_t j = 0; j + 1u < ht; j++) hbuf[j] = hbuf[j + 1u];
        if (ht > 0) hbuf[ht - 1u] = cur;
        if (t == 0u && hist_snap_t0) {
            for (uint32_t j = 0; j < ht; j++) hist_snap_t0[(uint64_t)j * C + c] = hbuf[j];
        }
    }
    for (uint32_t j = 0; j < ht; j++) hist[(uint64_t)j * C + c] = hbuf[j];
}

/* 8. Generalized Delta Product (GDP, n_h Householder steps) recurrent scan.
 * One block per v-head; one thread per dv column (blockDim.x = v_head_dim).
 * S[dk, dv] stays resident in registers across all T tokens! */
__global__ void gdp_scan_kernel(float *o_out, float *S_buf, float *S_snap_t0,
        const float *q, const float *k, const float *v,
        const float *dec_raw, const float *beta_raw,
        const float *a_log, const float *dt_bias,
        uint32_t T, uint32_t qk_heads, uint32_t v_heads,
        uint32_t qk_d, uint32_t v_d, uint32_t nh, float decay_lb) {
    const uint32_t hv = blockIdx.x;
    const uint32_t dv = threadIdx.x;
    if (hv >= v_heads || dv >= v_d) return;

    const uint32_t hqk = hv / (v_heads / qk_heads);
    const uint32_t qk_dim = qk_heads * qk_d;
    const uint32_t v_dim = v_heads * v_d;
    const float q_scale = rsqrtf((float)qk_d);
    const float a_exp = expf(a_log[hv]);
    const float dt_b = dt_bias[hv];

    float *Sh = S_buf + (uint64_t)hv * qk_d * v_d;
    float s_col[128];
    for (uint32_t dk = 0; dk < qk_d; dk++) {
        s_col[dk] = Sh[(uint64_t)dk * v_d + dv];
    }

    __shared__ float k_sh[128];
    __shared__ float q_sh[128];
    __shared__ float red[8];

    for (uint32_t t = 0; t < T; t++) {
        /* 1. Decay gate (clamped lower bound in log-space, applied before u=0) */
        float ld = -a_exp * softplusf(dec_raw[(uint64_t)t * v_heads + hv] + dt_b);
        if (decay_lb < 0.0f && ld < decay_lb) ld = decay_lb;
        const float alpha = expf(ld);
        for (uint32_t dk = 0; dk < qk_d; dk++) s_col[dk] *= alpha;

        /* 2. nh sequential Householder delta steps */
        for (uint32_t step = 0; step < nh; step++) {
            const float *kt = k + (uint64_t)t * nh * qk_dim + (uint64_t)(hqk * nh + step) * qk_d;
            float kn2 = 0.0f;
            for (uint32_t dk = dv; dk < qk_d; dk += blockDim.x) {
                const float kv = kt[dk];
                k_sh[dk] = kv;
                kn2 += kv * kv;
            }
            const float kinv = rsqrtf(block_sum(kn2, red) + 1e-6f);
            for (uint32_t dk = dv; dk < qk_d; dk += blockDim.x) k_sh[dk] *= kinv;
            __syncthreads();

            const float beta = sigmoidf(beta_raw[(uint64_t)t * nh * v_heads + (uint64_t)hv * nh + step]);
            const float vt = v[(uint64_t)t * nh * v_dim + (uint64_t)(hv * nh + step) * v_d + dv];
            float sk = 0.0f;
            for (uint32_t dk = 0; dk < qk_d; dk++) sk += s_col[dk] * k_sh[dk];
            const float delta = beta * (vt - sk);
            for (uint32_t dk = 0; dk < qk_d; dk++) s_col[dk] += k_sh[dk] * delta;
            __syncthreads();
        }

        /* 3. Query readout */
        const float *qt = q + ((uint64_t)t * qk_dim + (uint64_t)hqk * qk_d);
        float qn2 = 0.0f;
        for (uint32_t dk = dv; dk < qk_d; dk += blockDim.x) {
            const float qv = qt[dk];
            q_sh[dk] = qv;
            qn2 += qv * qv;
        }
        const float qinv = rsqrtf(block_sum(qn2, red) + 1e-6f) * q_scale;
        for (uint32_t dk = dv; dk < qk_d; dk += blockDim.x) q_sh[dk] *= qinv;
        __syncthreads();

        float acc = 0.0f;
        for (uint32_t dk = 0; dk < qk_d; dk++) acc += s_col[dk] * q_sh[dk];
        o_out[((uint64_t)t * v_dim) + (uint64_t)hv * v_d + dv] = acc;
        if (t == 0u && S_snap_t0) {
            float *Ssnap = S_snap_t0 + (uint64_t)hv * qk_d * v_d;
            for (uint32_t dk = 0; dk < qk_d; dk++) {
                Ssnap[(uint64_t)dk * v_d + dv] = s_col[dk];
            }
        }
        __syncthreads();
    }

    for (uint32_t dk = 0; dk < qk_d; dk++) {
        Sh[(uint64_t)dk * v_d + dv] = s_col[dk];
    }
}

#ifndef __HIP_PLATFORM_AMD__
/* V-column tiles keep GDP state in registers and increase block parallelism. */
template<int BV_PER_WARP>
__global__ void gdp_scan_tiled_kernel(float * __restrict__ o_out,
        float * __restrict__ S_buf, float * __restrict__ S_snap_t0,
        const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
        const float * __restrict__ dec_raw, const float * __restrict__ beta_raw,
        const float * __restrict__ a_log, const float * __restrict__ dt_bias,
        uint32_t T, uint32_t qk_heads, uint32_t v_heads, uint32_t v_d, uint32_t nh, float decay_lb) {
    const uint32_t hv = blockIdx.x;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t dv0 = (blockIdx.y * (blockDim.x >> 5) + warp) * BV_PER_WARP;
    if (hv >= v_heads || dv0 >= v_d) return;

    const uint32_t hqk = hv / (v_heads / qk_heads);
    const uint32_t qk_dim = qk_heads * 128u;
    const uint32_t v_dim = v_heads * v_d;
    const float q_scale = rsqrtf(128.0f);
    const float a_exp = expf(a_log[hv]);
    const float dt_b = dt_bias[hv];
    const uint32_t dk0 = lane << 2;

    float *Sh = S_buf + (uint64_t)hv * 128u * v_d + (uint64_t)dk0 * v_d + dv0;
    float s_reg[4][BV_PER_WARP];
    #pragma unroll
    for (int r = 0; r < 4; r++) {
        #pragma unroll
        for (int c = 0; c < BV_PER_WARP; c++) {
            s_reg[r][c] = Sh[(uint64_t)r * v_d + c];
        }
    }

    for (uint32_t t = 0; t < T; t++) {
        float ld = -a_exp * softplusf(dec_raw[(uint64_t)t * v_heads + hv] + dt_b);
        if (decay_lb < 0.0f && ld < decay_lb) ld = decay_lb;
        const float alpha = expf(ld);
        #pragma unroll
        for (int r = 0; r < 4; r++)
            #pragma unroll
            for (int c = 0; c < BV_PER_WARP; c++) s_reg[r][c] *= alpha;

        for (uint32_t step = 0; step < nh; step++) {
            const float4 k4 = *(const float4 *)(k + (uint64_t)t * nh * qk_dim + (uint64_t)(hqk * nh + step) * 128u + dk0);
            const float kn2 = sum(k4.x * k4.x + k4.y * k4.y + k4.z * k4.z + k4.w * k4.w);
            const float kinv = rsqrtf(kn2 + 1e-6f);
            const float kx = k4.x * kinv, ky = k4.y * kinv, kz = k4.z * kinv, kw = k4.w * kinv;
            const float beta = sigmoidf(beta_raw[(uint64_t)t * nh * v_heads + (uint64_t)hv * nh + step]);

            #pragma unroll
            for (int c = 0; c < BV_PER_WARP; c++) {
                const float vt = v[(uint64_t)t * nh * v_dim + (uint64_t)(hv * nh + step) * v_d + dv0 + c];
                const float part = s_reg[0][c] * kx + s_reg[1][c] * ky + s_reg[2][c] * kz + s_reg[3][c] * kw;
                const float sk = sum(part);
                const float delta = beta * (vt - sk);
                s_reg[0][c] += kx * delta;
                s_reg[1][c] += ky * delta;
                s_reg[2][c] += kz * delta;
                s_reg[3][c] += kw * delta;
            }
        }

        const float4 q4 = *(const float4 *)(q + (uint64_t)t * qk_dim + (uint64_t)hqk * 128u + dk0);
        const float qn2 = sum(q4.x * q4.x + q4.y * q4.y + q4.z * q4.z + q4.w * q4.w);
        const float qinv = rsqrtf(qn2 + 1e-6f) * q_scale;
        const float qx = q4.x * qinv, qy = q4.y * qinv, qz = q4.z * qinv, qw = q4.w * qinv;

        #pragma unroll
        for (int c = 0; c < BV_PER_WARP; c++) {
            const float part = s_reg[0][c] * qx + s_reg[1][c] * qy + s_reg[2][c] * qz + s_reg[3][c] * qw;
            const float acc = sum(part);
            if (lane == 0u) {
                o_out[((uint64_t)t * v_dim) + (uint64_t)hv * v_d + dv0 + c] = acc;
            }
        }

        if (t == 0u && S_snap_t0) {
            float *Ssnap = S_snap_t0 + (uint64_t)hv * 128u * v_d + (uint64_t)dk0 * v_d + dv0;
            #pragma unroll
            for (int r = 0; r < 4; r++)
                #pragma unroll
                for (int c = 0; c < BV_PER_WARP; c++) Ssnap[(uint64_t)r * v_d + c] = s_reg[r][c];
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; r++)
        #pragma unroll
        for (int c = 0; c < BV_PER_WARP; c++) Sh[(uint64_t)r * v_d + c] = s_reg[r][c];
}
#endif

/* 9. Mamba2 grouped gated RMSNorm: rmsnorm_group(o * silu(gate)) * w */
__global__ void gdp_gated_rms_kernel(float *out, const float *o, const float *gate,
        const float *w, uint32_t T, uint32_t n_groups, uint32_t group_size, float eps) {
    const uint32_t g = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || g >= n_groups) return;
    __shared__ float sh_sum[8];
    const uint32_t total = n_groups * group_size;
    const uint64_t base = (uint64_t)t * total + (uint64_t)g * group_size;
    const float *wg = w + (uint64_t)g * group_size;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < group_size; i += blockDim.x) {
        const float v = o[base + i] * siluf(gate[base + i]);
        out[base + i] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, sh_sum) / (float)group_size + eps);
    for (uint32_t i = threadIdx.x; i < group_size; i += blockDim.x) {
        out[base + i] = out[base + i] * inv * wg[i];
    }
}

/* 10. KV cache store */
__global__ void kv_store_kernel(float *kv_k, float *kv_v,
        const float *k_in, const float *v_in,
        uint32_t T, uint32_t kv_dim, uint32_t pos0_arg, const uint32_t *d_pos0) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T || d >= kv_dim) return;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint64_t dst = (uint64_t)(pos0 + t) * kv_dim + d;
    const uint64_t src = (uint64_t)t * kv_dim + d;
    kv_k[dst] = k_in[src];
    kv_v[dst] = v_in[src];
}

/* 11a. DSA indexer score pass (stride-looped for static CUDA Graph launch grid) */
__global__ void dsa_scores_kernel(float *scores, const float *qi, const float *wi,
        const float *idx_k, uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t IH, uint32_t ID, uint32_t top_k, uint32_t stride) {
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t seq_len = pos0 + t + 1u;
    if (seq_len <= top_k) return; /* dense window: scores are not needed */
    const float *qt = qi + (uint64_t)t * IH * ID;
    const float *wt = wi + (uint64_t)t * IH;
    const uint32_t step = gridDim.x * blockDim.x;
    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < seq_len; j += step) {
        const float *kj = idx_k + (uint64_t)j * ID;
        float s = 0.0f;
        for (uint32_t ih = 0; ih < IH; ih++) {
            const float *qh = qt + (uint64_t)ih * ID;
            float dotp = 0.0f;
            for (uint32_t d = 0; d < ID; d++) dotp += qh[d] * kj[d];
            if (dotp > 0.0f) s += wt[ih] * dotp;
        }
        scores[(uint64_t)t * stride + j] = s;
    }
}

#ifndef __HIP_PLATFORM_AMD__
/* One warp per key makes the 128-float K row contiguous across lanes. */
__global__ void dsa_scores_warp_kernel(float * __restrict__ scores,
        const float * __restrict__ qi, const float * __restrict__ wi,
        const float * __restrict__ idx_k, uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t IH, uint32_t top_k, uint32_t stride) {
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t seq_len = pos0 + t + 1u;
    if (seq_len <= top_k) return;

    __shared__ float qt_sh[8 * 128];
    __shared__ float wt_sh[8];
    const float *qt = qi + (uint64_t)t * IH * 128u;
    const float *wt = wi + (uint64_t)t * IH;
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < IH * 32u; i += blockDim.x) {
        ((float4 *)qt_sh)[i] = ((const float4 *)qt)[i];
    }
    if (tid < IH) wt_sh[tid] = wt[tid];
    __syncthreads();

    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t warps_per_block = blockDim.x >> 5;
    const uint32_t j_step = gridDim.x * warps_per_block;

    for (uint32_t j = blockIdx.x * warps_per_block + warp; j < seq_len; j += j_step) {
        const float4 k4 = ((const float4 *)idx_k)[(uint64_t)j * 32u + lane];
        float s = 0.0f;
        for (uint32_t ih = 0; ih < IH; ih++) {
            const float4 q4 = ((const float4 *)(qt_sh + ih * 128u))[lane];
            const float dotp = sum(q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w);
            if (dotp > 0.0f) s += wt_sh[ih] * dotp;
        }
        if (lane == 0u) scores[(uint64_t)t * stride + j] = s;
    }
}
#endif

/* Order-preserving IEEE-754 float -> uint32 key (NaN mapped to -FLT_MAX). */
__device__ __forceinline__ uint32_t f32_to_ord(float f) {
    if (!(f == f)) f = -3.402823466e+38f;
    const uint32_t u = __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

/* 11b. DSA top-k selection (256-thread parallel; 4-pass IEEE-754 radix-select for
 * real top_k > 64 (~500x faster at ctx > 2048), exact ordered select for small synthetic K). */
__global__ void dsa_topk_kernel(int32_t *sel, float *scores,
        uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t top_k, uint32_t stride) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t seq_len = pos0 + t + 1u;
    if (seq_len <= top_k) return; /* attn_nope_mqa_kernel skips sel when seq_len <= top_k */
    int32_t *dst = sel + (uint64_t)t * top_k;
    float *sc = scores + (uint64_t)t * stride;
    const uint32_t tid = threadIdx.x;

    if (top_k > 64u) {
        __shared__ uint32_t hist[256];
        __shared__ uint32_t sh_prefix;
        __shared__ uint32_t sh_need;
        __shared__ uint32_t sh_out_cnt;
        if (tid == 0) { sh_prefix = 0u; sh_need = top_k; sh_out_cnt = 0u; }
        __syncthreads();

        for (int shift = 24; shift >= 0; shift -= 8) {
            hist[tid] = 0u;
            __syncthreads();
            const uint32_t prefix = sh_prefix;
            const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
            for (uint32_t j = tid; j < seq_len; j += blockDim.x) {
                const uint32_t u = f32_to_ord(sc[j]);
                if ((u & mask) == prefix) {
                    atomicAdd(&hist[(u >> shift) & 0xffu], 1u);
                }
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t need = sh_need;
                for (int b = 255; b >= 0; b--) {
                    const uint32_t c = hist[b];
                    if (c < need) {
                        need -= c;
                    } else {
                        sh_prefix = prefix | ((uint32_t)b << shift);
                        sh_need = need;
                        break;
                    }
                }
            }
            __syncthreads();
        }

        const uint32_t thresh = sh_prefix;
        /* Pass 1: emit all indices strictly greater than threshold */
        for (uint32_t j = tid; j < seq_len; j += blockDim.x) {
            if (f32_to_ord(sc[j]) > thresh) {
                const uint32_t pos = atomicAdd(&sh_out_cnt, 1u);
                if (pos < top_k) dst[pos] = (int32_t)j;
            }
        }
        __syncthreads();
        /* Pass 2: fill remaining slots with lowest-index ties == threshold */
        if (tid == 0) {
            uint32_t cnt = sh_out_cnt;
            for (uint32_t j = 0; j < seq_len && cnt < top_k; j++) {
                if (f32_to_ord(sc[j]) == thresh) {
                    dst[cnt++] = (int32_t)j;
                }
            }
        }
        return;
    }

    __shared__ float sh_v[256];
    __shared__ int32_t sh_i[256];
    for (uint32_t k = 0; k < top_k; k++) {
        float best = -3.402823466e+38f;
        int32_t best_j = 0x7fffffff;
        for (uint32_t j = tid; j < seq_len; j += blockDim.x) {
            const float v = sc[j];
            if (v > best || (v == best && (int32_t)j < best_j)) { best = v; best_j = (int32_t)j; }
        }
        sh_v[tid] = best;
        sh_i[tid] = best_j;
        __syncthreads();
        for (uint32_t s = blockDim.x >> 1u; s > 0u; s >>= 1u) {
            if (tid < s) {
                const float ov = sh_v[tid + s];
                const int32_t oi = sh_i[tid + s];
                if (ov > sh_v[tid] || (ov == sh_v[tid] && oi < sh_i[tid])) {
                    sh_v[tid] = ov; sh_i[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int32_t pick = sh_i[0];
            dst[k] = pick;
            if (pick >= 0 && (uint32_t)pick < seq_len) sc[pick] = -3.402823466e+38f;
        }
        __syncthreads();
    }
}

/* 12. Online-softmax NoPE MQA (dense or DSA sparse) */
__global__ void attn_nope_mqa_kernel(float *out, const float *q,
        const float *kv_k, const float *kv_v, const int32_t *sel,
        uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t n_heads, uint32_t n_kv_heads,
        uint32_t head_dim, uint32_t dsa_top_k) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (t >= T || h >= n_heads || d >= head_dim) return;

    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t kh = h / (n_heads / n_kv_heads);
    const uint32_t kv_dim = n_kv_heads * head_dim;
    const uint32_t seq_len = pos0 + t + 1u;
    const bool sparse = sel != NULL && seq_len > dsa_top_k;
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    const float scale = rsqrtf((float)head_dim);

    const float qd = q[((uint64_t)t * n_heads + h) * head_dim + d];
    const int32_t *sel_t = sel ? (sel + (uint64_t)t * dsa_top_k) : NULL;

    __shared__ float sh_sum[8];
    float m_run = -3.4e38f;
    float l_run = 0.0f;
    float acc = 0.0f;

    for (uint32_t it = 0; it < n_iter; it++) {
        const int32_t pos = sparse ? sel_t[it] : (int32_t)it;
        if (pos < 0 || (uint32_t)pos >= seq_len) continue;
        const uint64_t kv_off = (uint64_t)pos * kv_dim + (uint64_t)kh * head_dim + d;
        const float prod = qd * kv_k[kv_off];
        const float score = block_sum(prod, sh_sum) * scale;
        const float m_new = fmaxf(m_run, score);
        const float e_old = expf(m_run - m_new);
        const float e_new = expf(score - m_new);
        acc = acc * e_old + e_new * kv_v[kv_off];
        l_run = l_run * e_old + e_new;
        m_run = m_new;
    }

    out[((uint64_t)t * n_heads + h) * head_dim + d] = l_run > 0.0f ? (acc / l_run) : 0.0f;
}

#ifndef __HIP_PLATFORM_AMD__
/* All 16 Nano query heads share each staged KV row; splits reduce online softmax partials. */
__global__ void attn_nope_mqa_grouped_kernel(
        float * __restrict__ tmp_buf,
        float * __restrict__ out_direct,
        const float * __restrict__ q,
        const float * __restrict__ kv_k,
        const float * __restrict__ kv_v,
        const int32_t * __restrict__ sel,
        uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t n_heads, uint32_t dsa_top_k, uint32_t n_splits) {
    const uint32_t split_id = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (t >= T) return;

    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t seq_len = pos0 + t + 1u;
    const bool sparse = (sel != NULL) && (seq_len > dsa_top_k);
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    const int32_t *sel_t = sel ? (sel + (uint64_t)t * dsa_top_k) : NULL;
    const float scale = rsqrtf(256.0f);

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h0 = warp;
    const uint32_t h1 = warp + 8u;
    const bool has_h0 = h0 < n_heads;
    const bool has_h1 = h1 < n_heads;
    const float4 *q_base = (const float4 *)(q + (uint64_t)t * n_heads * 256u);
    float4 q0_a = make_float4(0, 0, 0, 0), q0_b = make_float4(0, 0, 0, 0);
    float4 q1_a = make_float4(0, 0, 0, 0), q1_b = make_float4(0, 0, 0, 0);
    if (has_h0) {
        q0_a = q_base[h0 * 64u + lane * 2u + 0u];
        q0_b = q_base[h0 * 64u + lane * 2u + 1u];
    }
    if (has_h1) {
        q1_a = q_base[h1 * 64u + lane * 2u + 0u];
        q1_b = q_base[h1 * 64u + lane * 2u + 1u];
    }

    const uint32_t per_split = (n_iter + n_splits - 1u) / n_splits;
    const uint32_t it_start = split_id * per_split;
    const uint32_t it_end = min(it_start + per_split, n_iter);

    constexpr uint32_t TK = 4;
    __shared__ float4 k_sh[TK][64];
    __shared__ float4 v_sh[TK][64];

    float m0 = -3.4e38f, l0 = 0.0f;
    float m1 = -3.4e38f, l1 = 0.0f;
    float4 acc0_a = make_float4(0, 0, 0, 0), acc0_b = make_float4(0, 0, 0, 0);
    float4 acc1_a = make_float4(0, 0, 0, 0), acc1_b = make_float4(0, 0, 0, 0);

    for (uint32_t base = it_start; base < it_end; base += TK) {
        const uint32_t cnt = min(TK, it_end - base);
        const uint32_t sub = tid >> 6;
        const uint32_t c_idx = tid & 63u;
        if (sub < cnt) {
            const int32_t pos = sparse ? sel_t[base + sub] : (int32_t)(base + sub);
            if (pos >= 0 && (uint32_t)pos < seq_len) {
                k_sh[sub][c_idx] = ((const float4 *)kv_k)[(uint64_t)pos * 64u + c_idx];
                v_sh[sub][c_idx] = ((const float4 *)kv_v)[(uint64_t)pos * 64u + c_idx];
            } else {
                k_sh[sub][c_idx] = make_float4(0, 0, 0, 0);
                v_sh[sub][c_idx] = make_float4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t u = 0; u < TK; u++) {
            if (u >= cnt) break;
            const int32_t pos = sparse ? sel_t[base + u] : (int32_t)(base + u);
            if (pos < 0 || (uint32_t)pos >= seq_len) continue;
            const float4 ka = k_sh[u][lane * 2u + 0u];
            const float4 kb = k_sh[u][lane * 2u + 1u];
            const float4 va = v_sh[u][lane * 2u + 0u];
            const float4 vb = v_sh[u][lane * 2u + 1u];

            if (has_h0) {
                const float p0 = q0_a.x*ka.x + q0_a.y*ka.y + q0_a.z*ka.z + q0_a.w*ka.w
                               + q0_b.x*kb.x + q0_b.y*kb.y + q0_b.z*kb.z + q0_b.w*kb.w;
                const float sc = sum(p0) * scale;
                const float mn = fmaxf(m0, sc);
                const float eo = expf(m0 - mn);
                const float en = expf(sc - mn);
                acc0_a.x = acc0_a.x * eo + en * va.x; acc0_a.y = acc0_a.y * eo + en * va.y;
                acc0_a.z = acc0_a.z * eo + en * va.z; acc0_a.w = acc0_a.w * eo + en * va.w;
                acc0_b.x = acc0_b.x * eo + en * vb.x; acc0_b.y = acc0_b.y * eo + en * vb.y;
                acc0_b.z = acc0_b.z * eo + en * vb.z; acc0_b.w = acc0_b.w * eo + en * vb.w;
                l0 = l0 * eo + en;
                m0 = mn;
            }
            if (has_h1) {
                const float p1 = q1_a.x*ka.x + q1_a.y*ka.y + q1_a.z*ka.z + q1_a.w*ka.w
                               + q1_b.x*kb.x + q1_b.y*kb.y + q1_b.z*kb.z + q1_b.w*kb.w;
                const float sc = sum(p1) * scale;
                const float mn = fmaxf(m1, sc);
                const float eo = expf(m1 - mn);
                const float en = expf(sc - mn);
                acc1_a.x = acc1_a.x * eo + en * va.x; acc1_a.y = acc1_a.y * eo + en * va.y;
                acc1_a.z = acc1_a.z * eo + en * va.z; acc1_a.w = acc1_a.w * eo + en * va.w;
                acc1_b.x = acc1_b.x * eo + en * vb.x; acc1_b.y = acc1_b.y * eo + en * vb.y;
                acc1_b.z = acc1_b.z * eo + en * vb.z; acc1_b.w = acc1_b.w * eo + en * vb.w;
                l1 = l1 * eo + en;
                m1 = mn;
            }
        }
        __syncthreads();
    }

    if (n_splits == 1u) {
        float4 *ob = (float4 *)(out_direct + (uint64_t)t * n_heads * 256u);
        if (has_h0) {
            const float inv = l0 > 0.0f ? (1.0f / l0) : 0.0f;
            ob[h0 * 64u + lane * 2u + 0u] = make_float4(acc0_a.x*inv, acc0_a.y*inv, acc0_a.z*inv, acc0_a.w*inv);
            ob[h0 * 64u + lane * 2u + 1u] = make_float4(acc0_b.x*inv, acc0_b.y*inv, acc0_b.z*inv, acc0_b.w*inv);
        }
        if (has_h1) {
            const float inv = l1 > 0.0f ? (1.0f / l1) : 0.0f;
            ob[h1 * 64u + lane * 2u + 0u] = make_float4(acc1_a.x*inv, acc1_a.y*inv, acc1_a.z*inv, acc1_a.w*inv);
            ob[h1 * 64u + lane * 2u + 1u] = make_float4(acc1_b.x*inv, acc1_b.y*inv, acc1_b.z*inv, acc1_b.w*inv);
        }
        return;
    }
    const uint64_t slot0 = ((uint64_t)t * n_splits + split_id) * n_heads + h0;
    const uint64_t slot1 = ((uint64_t)t * n_splits + split_id) * n_heads + h1;
    if (has_h0) {
        float *p0 = tmp_buf + slot0 * 260u;
        if (lane == 0u) { p0[0] = m0; p0[1] = l0; }
        float4 *pa = (float4 *)(p0 + 4u);
        pa[lane * 2u + 0u] = acc0_a;
        pa[lane * 2u + 1u] = acc0_b;
    }
    if (has_h1) {
        float *p1 = tmp_buf + slot1 * 260u;
        if (lane == 0u) { p1[0] = m1; p1[1] = l1; }
        float4 *pa = (float4 *)(p1 + 4u);
        pa[lane * 2u + 0u] = acc1_a;
        pa[lane * 2u + 1u] = acc1_b;
    }
}

__global__ void attn_nope_mqa_merge_kernel(
        float * __restrict__ out,
        const float * __restrict__ tmp_buf,
        uint32_t T, uint32_t n_heads, uint32_t n_splits) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (h >= n_heads || t >= T || d >= 256u) return;

    float m_run = -3.4e38f;
    float l_run = 0.0f;
    float acc = 0.0f;
    for (uint32_t s = 0; s < n_splits; s++) {
        const uint64_t slot = ((uint64_t)t * n_splits + s) * n_heads + h;
        const float *p = tmp_buf + slot * 260u;
        const float ls = p[1];
        if (ls <= 0.0f) continue;
        const float ms = p[0];
        const float vs = p[4u + d];
        const float m_new = fmaxf(m_run, ms);
        const float eo = expf(m_run - m_new);
        const float en = expf(ms - m_new);
        acc = acc * eo + en * vs;
        l_run = l_run * eo + en * ls;
        m_run = m_new;
    }
    out[((uint64_t)t * n_heads + h) * 256u + d] = l_run > 0.0f ? (acc / l_run) : 0.0f;
}
#endif

/* 13. MoE Router (score or logit bias space, logsigmoid-normalized softmax * routed_scale) */
/* 13. Parallel MoE router: 256 threads/token, exact tie-breaking (e < best_e) */
__global__ void moe_router_kernel(int32_t *top_idx, float *top_w,
        const float *logits, const float *bias,
        uint32_t T, uint32_t NE, uint32_t K, bool bias_logit, float routed_scale) {
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid = threadIdx.x;
    const float *lt = logits + (uint64_t)t * NE;
    int32_t *idx_t = top_idx + (uint64_t)t * K;
    float *w_t = top_w + (uint64_t)t * K;

    __shared__ float sh_sc[512];
    __shared__ float sh_v[8];
    __shared__ uint32_t sh_i[8];
    __shared__ uint32_t picked_idx[16];

    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t n_warps = blockDim.x >> 5u;

    const bool use_sh = (NE <= 512u);
    if (use_sh) {
        for (uint32_t e = tid; e < NE; e += blockDim.x) {
            const float lv = lt[e];
            sh_sc[e] = (bias_logit ? lv : sigmoidf(lv)) + bias[e];
        }
        __syncthreads();
    }

    for (uint32_t k = 0; k < K; k++) {
        float best = -3.402823466e+38f;
        uint32_t best_e = 0xffffffffu;
        if (use_sh) {
            for (uint32_t e = tid; e < NE; e += blockDim.x) {
                const float s = sh_sc[e];
                if (s > best || (s == best && e < best_e)) { best = s; best_e = e; }
            }
        } else {
            for (uint32_t e = tid; e < NE; e += blockDim.x) {
                bool used = false;
                for (uint32_t u = 0; u < k; u++) { if (picked_idx[u] == e) { used = true; break; } }
                if (used) continue;
                const float lv = lt[e];
                const float s = (bias_logit ? lv : sigmoidf(lv)) + bias[e];
                if (s > best || (s == best && e < best_e)) { best = s; best_e = e; }
            }
        }
        /* Intra-warp top-1 reduction via warp shuffle (zero barriers) */
        for (int off = 16; off > 0; off >>= 1) {
#ifdef __HIP_PLATFORM_AMD__
            const float ov = __shfl_down(best, off, 32);
            const uint32_t oi = __shfl_down(best_e, off, 32);
#else
            const float ov = __shfl_down_sync(0xffffffffu, best, off);
            const uint32_t oi = __shfl_down_sync(0xffffffffu, best_e, off);
#endif
            if (ov > best || (ov == best && oi < best_e)) { best = ov; best_e = oi; }
        }
        if (lane == 0) { sh_v[warp] = best; sh_i[warp] = best_e; }
        __syncthreads();
        if (tid == 0) {
            float bv = sh_v[0];
            uint32_t be = sh_i[0];
            for (uint32_t w = 1; w < n_warps; w++) {
                const float ov = sh_v[w];
                const uint32_t oi = sh_i[w];
                if (ov > bv || (ov == bv && oi < be)) { bv = ov; be = oi; }
            }
            if (be >= NE) be = 0u;
            picked_idx[k] = be;
            if (use_sh) sh_sc[be] = -3.402823466e+38f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float ls[16];
        float mx = -3.402823466e+38f;
        for (uint32_t k = 0; k < K; k++) {
            ls[k] = logsigmoidf(lt[picked_idx[k]]);
            if (ls[k] > mx) mx = ls[k];
        }
        float denom = 0.0f;
        for (uint32_t k = 0; k < K; k++) {
            ls[k] = expf(ls[k] - mx);
            denom += ls[k];
        }
        const float mult = denom > 0.0f ? (routed_scale / denom) : 0.0f;
        for (uint32_t k = 0; k < K; k++) {
            idx_t[k] = (int32_t)picked_idx[k];
            w_t[k] = ls[k] * mult;
        }
    }
}

/* 14. Multi-quant dense matvec (4 warps per block = 128 threads) */
template<unsigned TYPE>
__global__ void dense_gemv_kernel(float *out, const char *W, const float *x,
        uint32_t T, uint32_t in_dim, uint32_t out_dim, uint64_t stride) {
    const uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t t = blockIdx.y;
    if (t >= T || row >= out_dim) return;
    const float v = dot<TYPE>(W + (uint64_t)row * stride, x + (uint64_t)t * in_dim, in_dim);
    if ((threadIdx.x & 31u) == 0u) out[(uint64_t)t * out_dim + row] = v;
}

/* 15. Multi-quant MoE experts up + clamped SqReLU */
template<unsigned TYPE>
__global__ void moe_up_sqrelu_kernel(float *h_out, const float *latent,
        const int32_t *top_idx, const char *W_up,
        uint32_t T, uint32_t K, uint32_t LD, uint32_t FE,
        uint64_t row_stride, uint64_t exp_stride, float clamp_scale) {
    const uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t tk = blockIdx.y;
    if (tk >= T * K || row >= FE) return;
    const uint32_t t = tk / K;
    const int32_t ei = top_idx[tk];
    if (ei < 0) return;
    const uint32_t e = (uint32_t)ei;
    const float v = dot<TYPE>(W_up + (uint64_t)e * exp_stride + (uint64_t)row * row_stride,
                              latent + (uint64_t)t * LD, LD);
    if ((threadIdx.x & 31u) == 0u) {
        h_out[(uint64_t)tk * FE + row] = clamp_sqreluf(v, clamp_scale);
    }
}

/* 15b. Vectorized MXFP4 (type 39) 2-row-per-warp block dot product.
 * 4 lanes per 17-byte block (8 blocks/warp/iter); loads aligned float4 xlo/xhi
 * ONCE and dots against 2 rows simultaneously using constant-cache FP4 LUT. */
__device__ __forceinline__ float2 mxfp4_dot2(const char *row0, const char *row1,
        bool has1, const float *x, uint32_t in_dim) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb = in_dim >> 5;
    const uint32_t ix = lane >> 2;  /* 0..7 */
    const uint32_t it = lane & 3u;  /* 0..3 */
    float a0 = 0.0f;
    float a1 = 0.0f;
    for (uint32_t ib = ix; ib < nb; ib += 8u) {
        const float *xb = x + (ib << 5) + (it << 2);
        const float4 xlo = *(const float4 *)(xb);
        const float4 xhi = *(const float4 *)(xb + 16u);
        {
            const uint8_t *b = (const uint8_t *)(row0 + (uint64_t)ib * 17u);
            const uint32_t e8 = (uint32_t)b[0];
            const float d = e8 == 0u ? 0x1p-127f : __uint_as_float(e8 << 23);
            const uint8_t *qp = b + 1u + (it << 2);
            const uint32_t q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
            const float s =
                fmaf(xlo.x, m5_mxfp4_lut[q0 & 15u],
                fmaf(xlo.y, m5_mxfp4_lut[q1 & 15u],
                fmaf(xlo.z, m5_mxfp4_lut[q2 & 15u],
                fmaf(xlo.w, m5_mxfp4_lut[q3 & 15u],
                fmaf(xhi.x, m5_mxfp4_lut[q0 >> 4],
                fmaf(xhi.y, m5_mxfp4_lut[q1 >> 4],
                fmaf(xhi.z, m5_mxfp4_lut[q2 >> 4],
                     xhi.w * m5_mxfp4_lut[q3 >> 4])))))));
            a0 = fmaf(d, s, a0);
        }
        if (has1) {
            const uint8_t *b = (const uint8_t *)(row1 + (uint64_t)ib * 17u);
            const uint32_t e8 = (uint32_t)b[0];
            const float d = e8 == 0u ? 0x1p-127f : __uint_as_float(e8 << 23);
            const uint8_t *qp = b + 1u + (it << 2);
            const uint32_t q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
            const float s =
                fmaf(xlo.x, m5_mxfp4_lut[q0 & 15u],
                fmaf(xlo.y, m5_mxfp4_lut[q1 & 15u],
                fmaf(xlo.z, m5_mxfp4_lut[q2 & 15u],
                fmaf(xlo.w, m5_mxfp4_lut[q3 & 15u],
                fmaf(xhi.x, m5_mxfp4_lut[q0 >> 4],
                fmaf(xhi.y, m5_mxfp4_lut[q1 >> 4],
                fmaf(xhi.z, m5_mxfp4_lut[q2 >> 4],
                     xhi.w * m5_mxfp4_lut[q3 >> 4])))))));
            a1 = fmaf(d, s, a1);
        }
    }
    return make_float2(sum(a0), has1 ? sum(a1) : 0.0f);
}

/* Grid: (ceil(FE / 8), T * K); blockDim = 128 (4 warps x 2 rows = 8 rows/block) */
__global__ void moe_up_sqrelu_mxfp4_kernel(float *h_out, const float *latent,
        const int32_t *top_idx, const char *W_up,
        uint32_t T, uint32_t K, uint32_t LD, uint32_t FE,
        uint64_t row_stride, uint64_t exp_stride, float clamp_scale) {
    const uint32_t row0 = (blockIdx.x * 4u + (threadIdx.x >> 5)) * 2u;
    const uint32_t tk = blockIdx.y;
    if (tk >= T * K || row0 >= FE) return;
    const bool has1 = (row0 + 1u) < FE;
    const uint32_t t = tk / K;
    const int32_t ei = top_idx[tk];
    if (ei < 0) return;
    const uint32_t e = (uint32_t)ei;
    const char *wbase = W_up + (uint64_t)e * exp_stride + (uint64_t)row0 * row_stride;
    const float2 v = mxfp4_dot2(wbase, wbase + row_stride, has1, latent + (uint64_t)t * LD, LD);
    if ((threadIdx.x & 31u) == 0u) {
        const uint64_t out_off = (uint64_t)tk * FE + row0;
        h_out[out_off] = clamp_sqreluf(v.x, clamp_scale);
        if (has1) h_out[out_off + 1u] = clamp_sqreluf(v.y, clamp_scale);
    }
}

/* Parallel-K MXFP4 down projection + weighted accumulate.
 * Grid: (ceil(LD / 2), T); blockDim = 128 (4 warps cooperate across K experts
 * on the SAME 2 rows -> 1024-1792 blocks saturating all SMs, deterministic reduction!) */
__global__ void moe_down_accum_mxfp4_kernel(float *out, const float *h_in,
        const int32_t *top_idx, const float *top_w, const char *W_dn,
        uint32_t T, uint32_t K, uint32_t FE, uint32_t LD,
        uint64_t row_stride, uint64_t exp_stride) {
    const uint32_t row0 = blockIdx.x * 2u;
    const uint32_t t = blockIdx.y;
    if (t >= T || row0 >= LD) return;
    const bool has1 = (row0 + 1u) < LD;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t k = warp; k < K; k += 4u) {
        const uint32_t tk = t * K + k;
        const int32_t ei = top_idx[tk];
        if (ei < 0) continue;
        const uint32_t e = (uint32_t)ei;
        const float wk = top_w[tk];
        const char *wbase = W_dn + (uint64_t)e * exp_stride + (uint64_t)row0 * row_stride;
        const float2 v = mxfp4_dot2(wbase, wbase + row_stride, has1, h_in + (uint64_t)tk * FE, FE);
        acc0 = fmaf(wk, v.x, acc0);
        acc1 = fmaf(wk, v.y, acc1);
    }
    __shared__ float sh0[4];
    __shared__ float sh1[4];
    if (lane == 0u) {
        sh0[warp] = acc0;
        sh1[warp] = acc1;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        const uint64_t out_off = (uint64_t)t * LD + row0;
        out[out_off] = (sh0[0] + sh0[1]) + (sh0[2] + sh0[3]);
        if (has1) out[out_off + 1u] = (sh1[0] + sh1[1]) + (sh1[2] + sh1[3]);
    }
}

/* 16. Multi-quant MoE experts down + weighted accumulate over K experts */
template<unsigned TYPE>
__global__ void moe_down_accum_kernel(float *out, const float *h_in,
        const int32_t *top_idx, const float *top_w, const char *W_dn,
        uint32_t T, uint32_t K, uint32_t FE, uint32_t LD,
        uint64_t row_stride, uint64_t exp_stride) {
    const uint32_t row = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t t = blockIdx.y;
    if (t >= T || row >= LD) return;
    float acc = 0.0f;
    for (uint32_t k = 0; k < K; k++) {
        const uint32_t tk = t * K + k;
        const int32_t ei = top_idx[tk];
        if (ei < 0) continue;
        const uint32_t e = (uint32_t)ei;
        const float v = dot<TYPE>(W_dn + (uint64_t)e * exp_stride + (uint64_t)row * row_stride,
                                  h_in + (uint64_t)tk * FE, FE);
        acc += top_w[tk] * v;
    }
    if ((threadIdx.x & 31u) == 0u) out[(uint64_t)t * LD + row] = acc;
}

/* 17. TP expert shard filter */
__global__ void tp_filter_experts_kernel(int32_t *idx_out, float *w_out,
        const int32_t *idx_in, const float *w_in,
        uint32_t count, uint32_t exp_first, uint32_t exp_count) {
    const uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= count) return;
    const int32_t e = idx_in[gid];
    if (e >= (int32_t)exp_first && e < (int32_t)(exp_first + exp_count)) {
        idx_out[gid] = e - (int32_t)exp_first;
        w_out[gid]   = w_in[gid];
    } else {
        idx_out[gid] = -1;
        w_out[gid]   = 0.0f;
    }
}

template<typename LaunchFn>
static int dispatch_quant(uint32_t type, LaunchFn fn) {
    switch (type) {
    case 0:  fn.template operator()<0>();  return 1;
    case 1:  fn.template operator()<1>();  return 1;
    case 2:  fn.template operator()<2>();  return 1;
    case 8:  fn.template operator()<8>();  return 1;
    case 10: fn.template operator()<10>(); return 1;
    case 12: fn.template operator()<12>(); return 1;
    case 16: fn.template operator()<16>(); return 1;
    case 30: fn.template operator()<30>(); return 1;
    case 39: fn.template operator()<39>(); return 1;
    default: return 0;
    }
}

struct LaunchDense {
    float *out; const char *W; const float *x;
    uint32_t T, in_dim, out_dim; uint64_t stride;
    dim3 grid; cudaStream_t stream;
    template<unsigned TYPE> void operator()() const {
        dense_gemv_kernel<TYPE><<<grid, 128, 0, stream>>>(out, W, x, T, in_dim, out_dim, stride);
    }
};

struct LaunchMoeUp {
    float *h_out; const float *latent; const int32_t *top_idx; const char *W_up;
    uint32_t T, K, LD, FE; uint64_t row_stride, exp_stride; float clamp_scale;
    dim3 grid; cudaStream_t stream;
    template<unsigned TYPE> void operator()() const {
        moe_up_sqrelu_kernel<TYPE><<<grid, 128, 0, stream>>>(
            h_out, latent, top_idx, W_up, T, K, LD, FE, row_stride, exp_stride, clamp_scale);
    }
};

struct LaunchMoeDown {
    float *out; const float *h_in; const int32_t *top_idx; const float *top_w; const char *W_dn;
    uint32_t T, K, FE, LD; uint64_t row_stride, exp_stride;
    dim3 grid; cudaStream_t stream;
    template<unsigned TYPE> void operator()() const {
        moe_down_accum_kernel<TYPE><<<grid, 128, 0, stream>>>(
            out, h_in, top_idx, top_w, W_dn, T, K, FE, LD, row_stride, exp_stride);
    }
};

} /* namespace m5_gpu */

extern "C" int ds4_gpu_m5_embed_replicate_tensor(
        ds4_gpu_tensor *R_out, const ds4_gpu_tensor *token_ids,
        const void *model_map, uint64_t model_size, uint64_t embd_offset, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_embd, uint32_t n_vocab, uint32_t n_wr) {
    const uint64_t stride = m5_gpu::row_bytes(weight_type, n_embd);
    if (!stride || !n_tokens || !n_embd || !n_vocab || !n_wr || n_wr > 8u) return 0;
    if (!m5_gpu::has_bytes(R_out, (uint64_t)n_tokens * n_wr * n_embd * sizeof(float)) ||
        !m5_gpu::has_bytes(token_ids, (uint64_t)n_tokens * sizeof(int32_t))) return 0;
    const char *embd = m5_gpu::weight_ptr(model_map, model_size, embd_offset, (uint64_t)n_vocab * stride);
    if (!embd) return 0;
    const dim3 grid((n_embd + 255u) / 256u, n_tokens);
    m5_gpu::embed_replicate_kernel<<<grid, 256, 0, m5_gpu::m5_stream()>>>(
        (float *)R_out->ptr, (const int32_t *)token_ids->ptr, embd, weight_type, stride,
        n_tokens, n_embd, n_vocab, n_wr);
    return m5_gpu::ok_launch("Mistral 5 embed_replicate");
}

extern "C" int ds4_gpu_m5_wr_read_rms_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *R,
        const void *model_map, uint64_t model_size, uint64_t read_offset, uint64_t norm_offset,
        uint32_t n_tokens, uint32_t n_embd, uint32_t n_wr, float eps) {
    if (!n_tokens || !n_embd || !n_wr || n_wr > 8u) return 0;
    if (!m5_gpu::has_bytes(out, (uint64_t)n_tokens * n_embd * sizeof(float)) ||
        !m5_gpu::has_bytes(R, (uint64_t)n_tokens * n_wr * n_embd * sizeof(float))) return 0;
    const float *rl = (const float *)m5_gpu::weight_ptr(model_map, model_size, read_offset, (uint64_t)n_wr * sizeof(float));
    const float *nw = (const float *)m5_gpu::weight_ptr(model_map, model_size, norm_offset, (uint64_t)n_embd * sizeof(float));
    if (!rl || !nw) return 0;
    const uint32_t tpb = (n_embd >= 2048u) ? 1024u : ((n_embd >= 1024u) ? 512u : 256u);
    m5_gpu::wr_read_rms_kernel<<<n_tokens, tpb, 0, m5_gpu::m5_stream()>>>(
        (float *)out->ptr, (const float *)R->ptr, rl, nw, n_tokens, n_embd, n_wr, eps);
    return m5_gpu::ok_launch("Mistral 5 wr_read_rms");
}

extern "C" int ds4_gpu_m5_wr_write_tensor(
        ds4_gpu_tensor *R, const ds4_gpu_tensor *u, const ds4_gpu_tensor *u_add,
        const void *model_map, uint64_t model_size, uint64_t write_offset, uint64_t retain_offset,
        uint32_t n_tokens, uint32_t n_embd, uint32_t n_wr, float max_forget) {
    if (!n_tokens || !n_embd || !n_wr || n_wr > 8u) return 0;
    if (!m5_gpu::has_bytes(R, (uint64_t)n_tokens * n_wr * n_embd * sizeof(float)) ||
        !m5_gpu::has_bytes(u, (uint64_t)n_tokens * n_embd * sizeof(float))) return 0;
    if (u_add && !m5_gpu::has_bytes(u_add, (uint64_t)n_tokens * n_embd * sizeof(float))) return 0;
    const float *wl = (const float *)m5_gpu::weight_ptr(model_map, model_size, write_offset, (uint64_t)n_wr * sizeof(float));
    const float *rl = (const float *)m5_gpu::weight_ptr(model_map, model_size, retain_offset, (uint64_t)n_wr * sizeof(float));
    if (!wl || !rl) return 0;
    const dim3 grid((n_embd + 255u) / 256u, n_tokens);
    m5_gpu::wr_write_kernel<<<grid, 256, 0, m5_gpu::m5_stream()>>>(
        (float *)R->ptr, (const float *)u->ptr, u_add ? (const float *)u_add->ptr : NULL,
        wl, rl, n_tokens, n_embd, n_wr, max_forget);
    return m5_gpu::ok_launch("Mistral 5 wr_write");
}

extern "C" int ds4_gpu_m5_rmsnorm_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t norm_offset,
        uint32_t n_tokens, uint32_t dim, uint32_t dst_row_offset, float eps) {
    if (!n_tokens || !dim) return 0;
    if (!m5_gpu::has_bytes(out, (uint64_t)(dst_row_offset + n_tokens) * dim * sizeof(float)) ||
        !m5_gpu::has_bytes(x, (uint64_t)n_tokens * dim * sizeof(float))) return 0;
    const float *nw = (const float *)m5_gpu::weight_ptr(model_map, model_size, norm_offset, (uint64_t)dim * sizeof(float));
    if (!nw) return 0;
    m5_gpu::rmsnorm_kernel<<<n_tokens, 256, 0, m5_gpu::m5_stream()>>>(
        (float *)out->ptr, (const float *)x->ptr, nw, n_tokens, dim, dst_row_offset, eps);
    return m5_gpu::ok_launch("Mistral 5 rmsnorm");
}

extern "C" void ds4_gpu_m5_set_decode_pos_tensor(const ds4_gpu_tensor *d_pos0) {
    m5_gpu::g_m5_d_pos0 = (d_pos0 && d_pos0->ptr) ? (const uint32_t *)d_pos0->ptr : NULL;
}

extern "C" int ds4_gpu_m5_layernorm_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t g_offset, uint64_t b_offset,
        uint32_t n_tokens, uint32_t dim, uint32_t dst_row_offset, float eps) {
    if (!n_tokens || !dim) return 0;
    const bool use_dpos = (dst_row_offset == UINT32_MAX && m5_gpu::g_m5_d_pos0 != NULL);
    const uint64_t min_out = use_dpos ? ((uint64_t)n_tokens * dim * sizeof(float))
                                      : ((uint64_t)(dst_row_offset + n_tokens) * dim * sizeof(float));
    if (!m5_gpu::has_bytes(out, min_out) ||
        !m5_gpu::has_bytes(x, (uint64_t)n_tokens * dim * sizeof(float))) return 0;
    const float *gw = (const float *)m5_gpu::weight_ptr(model_map, model_size, g_offset, (uint64_t)dim * sizeof(float));
    const float *bw = (const float *)m5_gpu::weight_ptr(model_map, model_size, b_offset, (uint64_t)dim * sizeof(float));
    if (!gw || !bw) return 0;
    m5_gpu::layernorm_kernel<<<n_tokens, 256, 0, m5_gpu::m5_stream()>>>(
        (float *)out->ptr, (const float *)x->ptr, gw, bw, n_tokens, dim,
        use_dpos ? 0u : dst_row_offset, use_dpos ? m5_gpu::g_m5_d_pos0 : NULL, eps);
    return m5_gpu::ok_launch("Mistral 5 layernorm");
}

extern "C" int ds4_gpu_m5_sqrelu_tensor(ds4_gpu_tensor *x, uint32_t count, float clamp_scale) {
    if (!count) return 1;
    if (!m5_gpu::has_bytes(x, (uint64_t)count * sizeof(float))) return 0;
    m5_gpu::sqrelu_kernel<<<(count + 255u) / 256u, 256, 0, m5_gpu::m5_stream()>>>(
        (float *)x->ptr, count, clamp_scale);
    return m5_gpu::ok_launch("Mistral 5 sqrelu");
}

extern "C" int ds4_gpu_m5_conv1d_silu_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *hist, ds4_gpu_tensor *hist_snap_t0,
        const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t cw_offset,
        uint32_t n_tokens, uint32_t channels, uint32_t conv_k) {
    if (!n_tokens || !channels || !conv_k || conv_k > 8u) return 0;
    const uint32_t ht = conv_k > 1u ? conv_k - 1u : 1u;
    if (!m5_gpu::has_bytes(out, (uint64_t)n_tokens * channels * sizeof(float)) ||
        !m5_gpu::has_bytes(x, (uint64_t)n_tokens * channels * sizeof(float)) ||
        !m5_gpu::has_bytes(hist, (uint64_t)ht * channels * sizeof(float)) ||
        (hist_snap_t0 && !m5_gpu::has_bytes(hist_snap_t0, (uint64_t)ht * channels * sizeof(float)))) return 0;
    const float *cw = (const float *)m5_gpu::weight_ptr(model_map, model_size, cw_offset, (uint64_t)channels * conv_k * sizeof(float));
    if (!cw) return 0;
    m5_gpu::conv1d_silu_kernel<<<(channels + 255u) / 256u, 256, 0, m5_gpu::m5_stream()>>>(
        (float *)out->ptr, (float *)hist->ptr,
        hist_snap_t0 ? (float *)hist_snap_t0->ptr : NULL,
        (const float *)x->ptr, cw, n_tokens, channels, conv_k);
    return m5_gpu::ok_launch("Mistral 5 conv1d_silu");
}

extern "C" int ds4_gpu_m5_gdp_scan_tensor(
        ds4_gpu_tensor *o_out, ds4_gpu_tensor *S_buf, ds4_gpu_tensor *S_snap_t0,
        const ds4_gpu_tensor *q, const ds4_gpu_tensor *k, const ds4_gpu_tensor *v,
        const ds4_gpu_tensor *dec_raw, const ds4_gpu_tensor *beta_raw,
        const void *model_map, uint64_t model_size, uint64_t a_log_offset, uint64_t dt_bias_offset,
        uint32_t n_tokens, uint32_t qk_heads, uint32_t v_heads,
        uint32_t qk_head_dim, uint32_t v_head_dim, uint32_t num_householder,
        float decay_lower_bound) {
    if (!n_tokens || !qk_heads || !v_heads || !qk_head_dim || !v_head_dim || qk_head_dim > 128u || v_head_dim > 256u) return 0;
    const float *al = (const float *)m5_gpu::weight_ptr(model_map, model_size, a_log_offset, (uint64_t)v_heads * sizeof(float));
    const float *db = (const float *)m5_gpu::weight_ptr(model_map, model_size, dt_bias_offset, (uint64_t)v_heads * sizeof(float));
    if (!al || !db) return 0;
    if (!m5_gpu::has_bytes(o_out, (uint64_t)n_tokens * v_heads * v_head_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(S_buf, (uint64_t)v_heads * qk_head_dim * v_head_dim * sizeof(float)) ||
        (S_snap_t0 && !m5_gpu::has_bytes(S_snap_t0, (uint64_t)v_heads * qk_head_dim * v_head_dim * sizeof(float)))) return 0;
#ifndef __HIP_PLATFORM_AMD__
    if (n_tokens >= 32u && qk_head_dim == 128u && (v_head_dim & 7u) == 0u &&
        (v_heads % qk_heads) == 0u &&
        (((uintptr_t)q->ptr | (uintptr_t)k->ptr) & 15u) == 0u) {
        dim3 grid(v_heads, v_head_dim / 8u);
        m5_gpu::gdp_scan_tiled_kernel<2><<<grid, 128, 0, m5_gpu::m5_stream()>>>(
            (float *)o_out->ptr, (float *)S_buf->ptr,
            S_snap_t0 ? (float *)S_snap_t0->ptr : NULL,
            (const float *)q->ptr, (const float *)k->ptr, (const float *)v->ptr,
            (const float *)dec_raw->ptr, (const float *)beta_raw->ptr, al, db,
            n_tokens, qk_heads, v_heads, v_head_dim, num_householder, decay_lower_bound);
        return m5_gpu::ok_launch("Mistral 5 gdp_scan tiled");
    }
#endif
    m5_gpu::gdp_scan_kernel<<<v_heads, v_head_dim, 0, m5_gpu::m5_stream()>>>(
        (float *)o_out->ptr, (float *)S_buf->ptr,
        S_snap_t0 ? (float *)S_snap_t0->ptr : NULL,
        (const float *)q->ptr, (const float *)k->ptr, (const float *)v->ptr,
        (const float *)dec_raw->ptr, (const float *)beta_raw->ptr, al, db,
        n_tokens, qk_heads, v_heads, qk_head_dim, v_head_dim, num_householder, decay_lower_bound);
    return m5_gpu::ok_launch("Mistral 5 gdp_scan");
}

extern "C" int ds4_gpu_m5_gdp_gated_rms_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *o, const ds4_gpu_tensor *gate,
        const void *model_map, uint64_t model_size, uint64_t norm_offset,
        uint32_t n_tokens, uint32_t n_groups, uint32_t group_size, float eps) {
    if (!n_tokens || !n_groups || !group_size) return 0;
    const uint64_t total = (uint64_t)n_groups * group_size;
    if (!m5_gpu::has_bytes(out, (uint64_t)n_tokens * total * sizeof(float)) ||
        !m5_gpu::has_bytes(o, (uint64_t)n_tokens * total * sizeof(float)) ||
        !m5_gpu::has_bytes(gate, (uint64_t)n_tokens * total * sizeof(float))) return 0;
    const float *nw = (const float *)m5_gpu::weight_ptr(model_map, model_size, norm_offset, total * sizeof(float));
    if (!nw) return 0;
    const dim3 grid(n_groups, n_tokens);
    m5_gpu::gdp_gated_rms_kernel<<<grid, 256, 0, m5_gpu::m5_stream()>>>(
        (float *)out->ptr, (const float *)o->ptr, (const float *)gate->ptr, nw,
        n_tokens, n_groups, group_size, eps);
    return m5_gpu::ok_launch("Mistral 5 gdp_gated_rms");
}

extern "C" int ds4_gpu_m5_kv_store_tensor(
        ds4_gpu_tensor *kv_k, ds4_gpu_tensor *kv_v,
        const ds4_gpu_tensor *k_in, const ds4_gpu_tensor *v_in,
        uint32_t n_tokens, uint32_t kv_dim, uint32_t pos0) {
    if (!n_tokens || !kv_dim) return 0;
    if (!m5_gpu::has_bytes(kv_k, (uint64_t)(pos0 + n_tokens) * kv_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(kv_v, (uint64_t)(pos0 + n_tokens) * kv_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(k_in, (uint64_t)n_tokens * kv_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(v_in, (uint64_t)n_tokens * kv_dim * sizeof(float))) return 0;
    const dim3 grid((kv_dim + 255u) / 256u, n_tokens);
    m5_gpu::kv_store_kernel<<<grid, 256, 0, m5_gpu::m5_stream()>>>(
        (float *)kv_k->ptr, (float *)kv_v->ptr, (const float *)k_in->ptr, (const float *)v_in->ptr,
        n_tokens, kv_dim, pos0, m5_gpu::g_m5_d_pos0);
    return m5_gpu::ok_launch("Mistral 5 kv_store");
}

extern "C" int ds4_gpu_m5_dsa_select_tensor(
        ds4_gpu_tensor *sel, ds4_gpu_tensor *scores,
        const ds4_gpu_tensor *qi, const ds4_gpu_tensor *wi, const ds4_gpu_tensor *idx_k,
        uint32_t n_tokens, uint32_t pos0, uint32_t idx_heads, uint32_t idx_head_dim, uint32_t top_k) {
    if (!n_tokens || !idx_heads || !idx_head_dim || !top_k) return 0;
    const uint32_t max_seq = pos0 + n_tokens;
    const uint32_t stride = (uint32_t)(scores->bytes / (sizeof(float) * (uint64_t)n_tokens));
    if (stride < max_seq) return 0;
    if (!m5_gpu::has_bytes(sel, (uint64_t)n_tokens * top_k * sizeof(int32_t)) ||
        !m5_gpu::has_bytes(qi, (uint64_t)n_tokens * idx_heads * idx_head_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(wi, (uint64_t)n_tokens * idx_heads * sizeof(float)) ||
        !m5_gpu::has_bytes(idx_k, (uint64_t)max_seq * idx_head_dim * sizeof(float))) return 0;
    const uint32_t span = m5_gpu::g_m5_d_pos0 ? stride : max_seq;
#ifndef __HIP_PLATFORM_AMD__
    if (idx_head_dim == 128u && idx_heads <= 8u &&
        (((uintptr_t)qi->ptr | (uintptr_t)idx_k->ptr) & 15u) == 0u) {
        const uint32_t bx = ((span + 7u) / 8u) < 512u ? ((span + 7u) / 8u) : 512u;
        const dim3 grid(bx ? bx : 1u, n_tokens);
        m5_gpu::dsa_scores_warp_kernel<<<grid, 256, 0, m5_gpu::m5_stream()>>>(
            (float *)scores->ptr, (const float *)qi->ptr, (const float *)wi->ptr, (const float *)idx_k->ptr,
            n_tokens, pos0, m5_gpu::g_m5_d_pos0, idx_heads, top_k, stride);
        if (!m5_gpu::ok_launch("Mistral 5 dsa_scores warp")) return 0;
    } else
#endif
    {
        const uint32_t bx = ((span + 255u) / 256u) < 64u ? ((span + 255u) / 256u) : 64u;
        const dim3 grid(bx ? bx : 1u, n_tokens);
        m5_gpu::dsa_scores_kernel<<<grid, 256, 0, m5_gpu::m5_stream()>>>(
            (float *)scores->ptr, (const float *)qi->ptr, (const float *)wi->ptr, (const float *)idx_k->ptr,
            n_tokens, pos0, m5_gpu::g_m5_d_pos0, idx_heads, idx_head_dim, top_k, stride);
        if (!m5_gpu::ok_launch("Mistral 5 dsa_scores")) return 0;
    }
    m5_gpu::dsa_topk_kernel<<<n_tokens, 256, 0, m5_gpu::m5_stream()>>>(
        (int32_t *)sel->ptr, (float *)scores->ptr, n_tokens, pos0, m5_gpu::g_m5_d_pos0, top_k, stride);
    return m5_gpu::ok_launch("Mistral 5 dsa_topk");
}

extern "C" int ds4_gpu_m5_attn_nope_mqa_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *kv_k, const ds4_gpu_tensor *kv_v, const ds4_gpu_tensor *sel,
        uint32_t n_tokens, uint32_t pos0, uint32_t n_heads, uint32_t n_kv_heads,
        uint32_t head_dim, uint32_t dsa_top_k) {
    if (!n_tokens || !n_heads || !n_kv_heads || !head_dim || head_dim > 256u) return 0;
    if (!m5_gpu::has_bytes(out, (uint64_t)n_tokens * n_heads * head_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(q, (uint64_t)n_tokens * n_heads * head_dim * sizeof(float))) return 0;
#ifndef __HIP_PLATFORM_AMD__
    const uint64_t kv_row = (uint64_t)n_kv_heads * head_dim * sizeof(float);
    const uint64_t host_seq = (uint64_t)pos0 + n_tokens;
    const uint64_t capacity_seq = kv_k && kv_row ? kv_k->bytes / kv_row : 0;
    const uint64_t dispatch_seq = m5_gpu::g_m5_d_pos0 ? capacity_seq : host_seq;
    const uint64_t max_iter = sel && dispatch_seq > dsa_top_k ? dsa_top_k : dispatch_seq;
    const bool split = n_tokens <= 4u && max_iter >= 513u;
    const bool grouped = n_tokens > 4u && max_iter >= 2048u;
    if (kv_k && kv_v && n_heads == 16u && n_kv_heads == 1u && head_dim == 256u && (split || grouped) &&
        (((uintptr_t)q->ptr | (uintptr_t)kv_k->ptr | (uintptr_t)kv_v->ptr) & 15u) == 0u &&
        host_seq <= capacity_seq && m5_gpu::has_bytes(kv_k, host_seq * kv_row) &&
        m5_gpu::has_bytes(kv_v, host_seq * kv_row) &&
        (!sel || m5_gpu::has_bytes(sel, (uint64_t)n_tokens * dsa_top_k * sizeof(int32_t)))) {
        const uint32_t n_splits = split ? 24u : 1u;
        const uint64_t need = (uint64_t)n_tokens * n_splits * n_heads * 260u * sizeof(float);
        cudaStream_t stream = m5_gpu::m5_stream();
        float *scratch = split ? m5_gpu::mmq_down_scratch((size_t)need, stream) : NULL;
        if (!split || scratch) {
            const dim3 grid(n_splits, n_tokens);
            m5_gpu::attn_nope_mqa_grouped_kernel<<<grid, 256, 0, stream>>>(
                scratch, (float *)out->ptr, (const float *)q->ptr,
                (const float *)kv_k->ptr, (const float *)kv_v->ptr,
                sel ? (const int32_t *)sel->ptr : NULL,
                n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, dsa_top_k, n_splits);
            if (!m5_gpu::ok_launch("Mistral 5 attn_nope_mqa grouped")) return 0;
            if (!split) return 1;
            const dim3 merge_grid(n_heads, n_tokens);
            m5_gpu::attn_nope_mqa_merge_kernel<<<merge_grid, 256, 0, stream>>>(
                (float *)out->ptr, scratch, n_tokens, n_heads, n_splits);
            return m5_gpu::ok_launch("Mistral 5 attn_nope_mqa merge");
        }
    }
#endif
    const dim3 grid(n_heads, n_tokens);
    m5_gpu::attn_nope_mqa_kernel<<<grid, head_dim, 0, m5_gpu::m5_stream()>>>(
        (float *)out->ptr, (const float *)q->ptr, (const float *)kv_k->ptr, (const float *)kv_v->ptr,
        sel ? (const int32_t *)sel->ptr : NULL,
        n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, head_dim, dsa_top_k);
    return m5_gpu::ok_launch("Mistral 5 attn_nope_mqa");
}

extern "C" int ds4_gpu_m5_moe_router_tensor(
        ds4_gpu_tensor *top_idx, ds4_gpu_tensor *top_w, const ds4_gpu_tensor *logits,
        const void *model_map, uint64_t model_size, uint64_t bias_offset,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        bool bias_logit, float routed_scale) {
    if (!n_tokens || !n_experts || !top_k || top_k > 16u) return 0;
    if (!m5_gpu::has_bytes(top_idx, (uint64_t)n_tokens * top_k * sizeof(int32_t)) ||
        !m5_gpu::has_bytes(top_w, (uint64_t)n_tokens * top_k * sizeof(float)) ||
        !m5_gpu::has_bytes(logits, (uint64_t)n_tokens * n_experts * sizeof(float))) return 0;
    const float *bias = (const float *)m5_gpu::weight_ptr(model_map, model_size, bias_offset, (uint64_t)n_experts * sizeof(float));
    if (!bias) return 0;
    m5_gpu::moe_router_kernel<<<n_tokens, 256, 0, m5_gpu::m5_stream()>>>(
        (int32_t *)top_idx->ptr, (float *)top_w->ptr, (const float *)logits->ptr, bias,
        n_tokens, n_experts, top_k, bias_logit, routed_scale);
    return m5_gpu::ok_launch("Mistral 5 moe_router");
}

static int m5_try_mxfp4_mmq_up(
        float *h_out, const float *latent, const int32_t *ids, const void *W,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        uint32_t latent_dim, uint32_t ff_exp, float clamp_scale) {
    if ((latent_dim % 256u) != 0u || !m5_gpu::m5_use_mxfp4_mmq()) return 0;
    const cudaStream_t stream = m5_gpu::m5_stream();
    int rc = -1;
    if (n_tokens <= 8u) {
        rc = ds4_mmq_mxfp4_moe_vec(W, latent, ids, h_out,
                (int)ff_exp, (int)latent_dim, (int)n_tokens, (int)n_experts, (int)top_k, stream);
    } else if (m5_gpu::m5_tp_disabled()) {
        rc = ds4_mmq_mxfp4_moe(W, latent, ids, h_out,
                (int)ff_exp, (int)latent_dim, (int)n_tokens, (int)n_experts, (int)top_k, stream);
    }
    if (rc != 0) return 0;
    const uint32_t cnt = n_tokens * top_k * ff_exp;
    m5_gpu::sqrelu_kernel<<<(cnt + 255u) / 256u, 256, 0, stream>>>(h_out, cnt, clamp_scale);
    return m5_gpu::ok_launch("Mistral 5 moe_up_mmq_sqrelu") ? 1 : -1;
}

static int m5_try_mxfp4_mmq_down(
        float *out, const float *h_in, const int32_t *ids, const float *top_w, const void *W,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        uint32_t ff_exp, uint32_t latent_dim) {
    if ((ff_exp % 256u) != 0u || !m5_gpu::m5_use_mxfp4_mmq()) return 0;
    const cudaStream_t stream = m5_gpu::m5_stream();
    const size_t need = (size_t)n_tokens * top_k * latent_dim * sizeof(float);
    float *scratch = m5_gpu::mmq_down_scratch(need, stream);
    if (n_tokens <= 8u) {
        /* Parallel across all n_tokens*top_k expert slots (~6x faster than serial qwarp32)! */
        if (scratch && ds4_mmq_mxfp4_moe_vec(W, h_in, ids, scratch,
                (int)latent_dim, (int)ff_exp, (int)(n_tokens * top_k), (int)n_experts, 1, stream) == 0) {
            m5_gpu::moe_down_weighted_sum_kernel<<<dim3((latent_dim + 255u) / 256u, n_tokens), 256, 0, stream>>>(
                out, scratch, ids, top_w, n_tokens, top_k, latent_dim);
            return m5_gpu::ok_launch("Mistral 5 moe_down_mmq_vec_sum") ? 1 : -1;
        }
        if (ds4_mmq_mxfp4_moe_down_sum_vec(W, h_in, ids, top_w, out,
                (int)latent_dim, (int)ff_exp, (int)n_tokens, (int)n_experts, (int)top_k, stream) == 0) {
            return 1;
        }
        return 0;
    }
    if (m5_gpu::m5_tp_disabled()) {
        if (scratch && ds4_mmq_mxfp4_moe(W, h_in, ids, scratch,
                (int)latent_dim, (int)ff_exp, (int)(n_tokens * top_k), (int)n_experts, 1, stream) == 0) {
            m5_gpu::moe_down_weighted_sum_kernel<<<dim3((latent_dim + 255u) / 256u, n_tokens), 256, 0, stream>>>(
                out, scratch, ids, top_w, n_tokens, top_k, latent_dim);
            return m5_gpu::ok_launch("Mistral 5 moe_down_mmq_sum") ? 1 : -1;
        }
    }
    return 0;
}

extern "C" int ds4_gpu_m5_moe_experts_up_sqrelu_tensor(
        ds4_gpu_tensor *h_out, const ds4_gpu_tensor *latent, const ds4_gpu_tensor *top_idx,
        const void *model_map, uint64_t model_size, uint64_t w_up_offset, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        uint32_t latent_dim, uint32_t ff_exp, float clamp_scale) {
    const uint64_t row_stride = m5_gpu::row_bytes(weight_type, latent_dim);
    if (!row_stride || !n_tokens || !n_experts || !top_k || !ff_exp) return 0;
    const uint64_t exp_stride = (uint64_t)ff_exp * row_stride;
    const char *W = m5_gpu::weight_ptr(model_map, model_size, w_up_offset, (uint64_t)n_experts * exp_stride);
    if (!W) return 0;
    if (weight_type == 39u) {
        const int mmq_rc = m5_try_mxfp4_mmq_up((float *)h_out->ptr, (const float *)latent->ptr,
                (const int32_t *)top_idx->ptr, W, n_tokens, n_experts, top_k, latent_dim, ff_exp, clamp_scale);
        if (mmq_rc != 0) return mmq_rc > 0 ? 1 : 0;
    }
    if (weight_type == 39u && (latent_dim & 31u) == 0u) {
        m5_gpu::moe_up_sqrelu_mxfp4_kernel<<<dim3((ff_exp + 7u) / 8u, n_tokens * top_k), 128, 0, m5_gpu::m5_stream()>>>(
            (float *)h_out->ptr, (const float *)latent->ptr, (const int32_t *)top_idx->ptr, W,
            n_tokens, top_k, latent_dim, ff_exp, row_stride, exp_stride, clamp_scale);
        return m5_gpu::ok_launch("Mistral 5 moe_up_mxfp4");
    }
    const m5_gpu::LaunchMoeUp fn{
        (float *)h_out->ptr, (const float *)latent->ptr, (const int32_t *)top_idx->ptr, W,
        n_tokens, top_k, latent_dim, ff_exp, row_stride, exp_stride, clamp_scale,
        dim3((ff_exp + 3u) / 4u, n_tokens * top_k), m5_gpu::m5_stream()
    };
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 moe_up");
}

extern "C" int ds4_gpu_m5_moe_experts_up_sqrelu_buf_tensor(
        ds4_gpu_tensor *h_out, const ds4_gpu_tensor *latent, const ds4_gpu_tensor *slot_idx,
        const ds4_gpu_tensor *w_up_pool, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_slots, uint32_t top_k,
        uint32_t latent_dim, uint32_t ff_exp, float clamp_scale) {
    const uint64_t row_stride = m5_gpu::row_bytes(weight_type, latent_dim);
    if (!row_stride || !n_tokens || !n_slots || !top_k || !ff_exp || !w_up_pool || !w_up_pool->ptr) return 0;
    const uint64_t min_exp_stride = (uint64_t)ff_exp * row_stride;
    const uint64_t exp_stride = w_up_pool->bytes / n_slots;
    if (exp_stride < min_exp_stride || w_up_pool->bytes != (uint64_t)n_slots * exp_stride) return 0;
    if (weight_type == 39u && exp_stride == min_exp_stride) {
        const int mmq_rc = m5_try_mxfp4_mmq_up((float *)h_out->ptr, (const float *)latent->ptr,
                (const int32_t *)slot_idx->ptr, w_up_pool->ptr, n_tokens, n_slots, top_k, latent_dim, ff_exp, clamp_scale);
        if (mmq_rc != 0) return mmq_rc > 0 ? 1 : 0;
    }
    if (weight_type == 39u && (latent_dim & 31u) == 0u) {
        m5_gpu::moe_up_sqrelu_mxfp4_kernel<<<dim3((ff_exp + 7u) / 8u, n_tokens * top_k), 128, 0, m5_gpu::m5_stream()>>>(
            (float *)h_out->ptr, (const float *)latent->ptr, (const int32_t *)slot_idx->ptr,
            (const char *)w_up_pool->ptr,
            n_tokens, top_k, latent_dim, ff_exp, row_stride, exp_stride, clamp_scale);
        return m5_gpu::ok_launch("Mistral 5 moe_up_buf_mxfp4");
    }
    const m5_gpu::LaunchMoeUp fn{
        (float *)h_out->ptr, (const float *)latent->ptr, (const int32_t *)slot_idx->ptr,
        (const char *)w_up_pool->ptr,
        n_tokens, top_k, latent_dim, ff_exp, row_stride, exp_stride, clamp_scale,
        dim3((ff_exp + 3u) / 4u, n_tokens * top_k), m5_gpu::m5_stream()
    };
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 moe_up_buf");
}

extern "C" int ds4_gpu_m5_moe_experts_down_accum_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *h_in,
        const ds4_gpu_tensor *top_idx, const ds4_gpu_tensor *top_w,
        const void *model_map, uint64_t model_size, uint64_t w_dn_offset, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        uint32_t ff_exp, uint32_t latent_dim) {
    const uint64_t row_stride = m5_gpu::row_bytes(weight_type, ff_exp);
    if (!row_stride || !n_tokens || !n_experts || !top_k || !latent_dim) return 0;
    const uint64_t exp_stride = (uint64_t)latent_dim * row_stride;
    const char *W = m5_gpu::weight_ptr(model_map, model_size, w_dn_offset, (uint64_t)n_experts * exp_stride);
    if (!W) return 0;
    if (weight_type == 39u) {
        const int mmq_rc = m5_try_mxfp4_mmq_down((float *)out->ptr, (const float *)h_in->ptr,
                (const int32_t *)top_idx->ptr, (const float *)top_w->ptr, W,
                n_tokens, n_experts, top_k, ff_exp, latent_dim);
        if (mmq_rc != 0) return mmq_rc > 0 ? 1 : 0;
    }
    if (weight_type == 39u && (ff_exp & 31u) == 0u) {
        m5_gpu::moe_down_accum_mxfp4_kernel<<<dim3((latent_dim + 1u) / 2u, n_tokens), 128, 0, m5_gpu::m5_stream()>>>(
            (float *)out->ptr, (const float *)h_in->ptr, (const int32_t *)top_idx->ptr,
            (const float *)top_w->ptr, W, n_tokens, top_k, ff_exp, latent_dim, row_stride, exp_stride);
        return m5_gpu::ok_launch("Mistral 5 moe_down_mxfp4");
    }
    const m5_gpu::LaunchMoeDown fn{
        (float *)out->ptr, (const float *)h_in->ptr, (const int32_t *)top_idx->ptr,
        (const float *)top_w->ptr, W,
        n_tokens, top_k, ff_exp, latent_dim, row_stride, exp_stride,
        dim3((latent_dim + 3u) / 4u, n_tokens), m5_gpu::m5_stream()
    };
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 moe_down");
}

extern "C" int ds4_gpu_m5_moe_experts_down_accum_buf_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *h_in,
        const ds4_gpu_tensor *slot_idx, const ds4_gpu_tensor *top_w,
        const ds4_gpu_tensor *w_dn_pool, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_slots, uint32_t top_k,
        uint32_t ff_exp, uint32_t latent_dim) {
    const uint64_t row_stride = m5_gpu::row_bytes(weight_type, ff_exp);
    if (!row_stride || !n_tokens || !n_slots || !top_k || !latent_dim || !w_dn_pool || !w_dn_pool->ptr) return 0;
    const uint64_t min_exp_stride = (uint64_t)latent_dim * row_stride;
    const uint64_t exp_stride = w_dn_pool->bytes / n_slots;
    if (exp_stride < min_exp_stride || w_dn_pool->bytes != (uint64_t)n_slots * exp_stride) return 0;
    if (weight_type == 39u && exp_stride == min_exp_stride) {
        const int mmq_rc = m5_try_mxfp4_mmq_down((float *)out->ptr, (const float *)h_in->ptr,
                (const int32_t *)slot_idx->ptr, (const float *)top_w->ptr, w_dn_pool->ptr,
                n_tokens, n_slots, top_k, ff_exp, latent_dim);
        if (mmq_rc != 0) return mmq_rc > 0 ? 1 : 0;
    }
    if (weight_type == 39u && (ff_exp & 31u) == 0u) {
        m5_gpu::moe_down_accum_mxfp4_kernel<<<dim3((latent_dim + 1u) / 2u, n_tokens), 128, 0, m5_gpu::m5_stream()>>>(
            (float *)out->ptr, (const float *)h_in->ptr, (const int32_t *)slot_idx->ptr,
            (const float *)top_w->ptr, (const char *)w_dn_pool->ptr,
            n_tokens, top_k, ff_exp, latent_dim, row_stride, exp_stride);
        return m5_gpu::ok_launch("Mistral 5 moe_down_buf_mxfp4");
    }
    const m5_gpu::LaunchMoeDown fn{
        (float *)out->ptr, (const float *)h_in->ptr, (const int32_t *)slot_idx->ptr,
        (const float *)top_w->ptr, (const char *)w_dn_pool->ptr,
        n_tokens, top_k, ff_exp, latent_dim, row_stride, exp_stride,
        dim3((latent_dim + 3u) / 4u, n_tokens), m5_gpu::m5_stream()
    };
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 moe_down_buf");
}

extern "C" int ds4_gpu_m5_dense_gemv_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t w_offset, uint32_t weight_type,
        uint32_t n_tokens, uint32_t in_dim, uint32_t out_dim) {
    const uint64_t stride = m5_gpu::row_bytes(weight_type, in_dim);
    if (!stride || !n_tokens || !in_dim || !out_dim) return 0;
    if (!m5_gpu::has_bytes(out, (uint64_t)n_tokens * out_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(x, (uint64_t)n_tokens * in_dim * sizeof(float))) return 0;
    const char *W = m5_gpu::weight_ptr(model_map, model_size, w_offset, (uint64_t)out_dim * stride);
    if (!W) return 0;
    const m5_gpu::LaunchDense fn{
        (float *)out->ptr, W, (const float *)x->ptr, n_tokens, in_dim, out_dim, stride,
        dim3((out_dim + 3u) / 4u, n_tokens), m5_gpu::m5_stream()
    };
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 dense_gemv");
}

extern "C" int ds4_gpu_m5_tp_filter_experts_tensor(
        ds4_gpu_tensor *idx_out, ds4_gpu_tensor *w_out,
        const ds4_gpu_tensor *idx_in, const ds4_gpu_tensor *w_in,
        uint32_t count, uint32_t exp_first, uint32_t exp_count) {
    if (!count) return 1;
    if (!m5_gpu::has_bytes(idx_out, (uint64_t)count * sizeof(int32_t)) ||
        !m5_gpu::has_bytes(w_out, (uint64_t)count * sizeof(float)) ||
        !m5_gpu::has_bytes(idx_in, (uint64_t)count * sizeof(int32_t)) ||
        !m5_gpu::has_bytes(w_in, (uint64_t)count * sizeof(float))) return 0;
    m5_gpu::tp_filter_experts_kernel<<<(count + 63u) / 64u, 64, 0, m5_gpu::m5_stream()>>>(
        (int32_t *)idx_out->ptr, (float *)w_out->ptr,
        (const int32_t *)idx_in->ptr, (const float *)w_in->ptr,
        count, exp_first, exp_count);
    return m5_gpu::ok_launch("Mistral 5 tp_filter_experts");
}
