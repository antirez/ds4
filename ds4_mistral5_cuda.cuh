/* Mistral 5 (Nano / Flash / Mini) CUDA + ROCm kernels.
 * Included by both ds4_cuda.cu (NVIDIA CUDA) and ds4_rocm.cu (AMD ROCm)
 * right after ds4_qwen4_cuda.cuh / rocm/ds4_rocm_qwen4.cuh so model
 * residency, streams, and multi-quant dot products are shared verbatim. */

namespace m5_gpu {

#ifdef __HIP_PLATFORM_AMD__
using qwen4_rocm::dot;
using qwen4_rocm::value4;
using qwen4_rocm::scalar;
using qwen4_rocm::row_bytes;
using qwen4_rocm::sum;
using qwen4_rocm::block_sum;

static const char *weight_ptr(const void *map, uint64_t size, uint64_t off, uint64_t bytes) {
    if (!map || !bytes || off > size || bytes > size - off) return NULL;
    return cuda_model_range_ptr(map, off, bytes, "Mistral 5 weights", false);
}
#else
using qwen4_cuda::dot;
using qwen4_cuda::value4;
using qwen4_cuda::scalar;
using qwen4_cuda::row_bytes;
using qwen4_cuda::sum;
using qwen4_cuda::block_sum;

static const char *weight_ptr(const void *map, uint64_t size, uint64_t off, uint64_t bytes) {
    if (!map || !bytes || off > size || bytes > size - off) return NULL;
    return cuda_resolve_weight_ptr(map, off, bytes, 0, "Mistral 5 weights");
}
#endif

static uint64_t expert_row_bytes(unsigned type, unsigned cols) {
    if (type == 128 || type == 129)
        return cols%256 ? 0 : (cols/256)*(type==128 ? 66u : 84u);
    return row_bytes(type,cols);
}

static bool has_bytes(const ds4_gpu_tensor *t, uint64_t bytes) {
    return t && t->ptr && bytes <= t->bytes;
}

static const uint32_t *g_m5_d_pos0 = NULL;
#ifndef __HIP_PLATFORM_AMD__
static thread_local bool tp_verify = false;
#else
static constexpr bool tp_verify = false;
#endif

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
        /* Flash has 1408 float4s per row. Keep both passes in registers,
         * preserving the per-thread sum and block reduction order. */
        if (E4 <= 2 * blockDim.x) {
            float4 tmp[2];
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const uint32_t d4 = threadIdx.x + i * blockDim.x;
                if (d4 >= E4) continue;
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (uint32_t s = 0; s < WR; s++) {
                    const float w = sw[s];
                    const float4 v = Rt4[(uint64_t)s * E4 + d4];
                    acc.x += w * v.x; acc.y += w * v.y;
                    acc.z += w * v.z; acc.w += w * v.w;
                }
                tmp[i] = acc;
                ss += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
            }
            const float inv_rms = rsqrtf(block_sum(ss, sh_sum) / (float)E + eps);
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const uint32_t d4 = threadIdx.x + i * blockDim.x;
                if (d4 >= E4) continue;
                const float4 nw = nw4[d4], acc = tmp[i];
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

#ifndef __HIP_PLATFORM_AMD__
/* Feed the updated three residuals straight into the next reader.
 * Both kernels use 1024 threads and the same two float4s per lane. */
template<bool Add>
__global__ void tp_wr_write_read(float4 *out, float4 *R, const float4 *u, const float4 *add,
        const float *wl, const float *rl, const float *read, const float4 *norm, float eps, float forget) {
    constexpr unsigned D = 5632 / 4;
    const unsigned t = blockIdx.x, x = threadIdx.x;
    __shared__ float ww[3], keep[3], sw[3], sh[32];
    if (x < 3) {
        ww[x] = 2.0f * sigmoidf(wl[x]);
        keep[x] = 1.0f - forget * sigmoidf(-rl[x]);
        sw[x] = sigmoidf(read[x]);
    }
    __syncthreads();
    float ss = 0;
    float4 tmp[2];
#pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
        const unsigned i = x + j * blockDim.x;
        if (i >= D) continue;
        float4 v = u[t*D+i];
        const float4 z = Add ? add[t*D+i] : make_float4(0, 0, 0, 0);
        v.x += z.x; v.y += z.y; v.z += z.z; v.w += z.w;
        float4 m = make_float4(0, 0, 0, 0);
#pragma unroll
        for (unsigned h = 0; h < 3; ++h) {
            const unsigned k = (t*3+h)*D+i;
            float4 a = R[k];
            const float p = keep[h], q = ww[h], s = sw[h];
            a.x = p*a.x + __fmul_rn(q, v.x); a.y = p*a.y + __fmul_rn(q, v.y);
            a.z = p*a.z + __fmul_rn(q, v.z); a.w = p*a.w + __fmul_rn(q, v.w);
            R[k] = a;
            m.x += s*a.x; m.y += s*a.y; m.z += s*a.z; m.w += s*a.w;
        }
        tmp[j] = m;
        ss += m.x*m.x + m.y*m.y + m.z*m.z + m.w*m.w;
    }
    const float inv = rsqrtf(block_sum(ss, sh) / 5632.0f + eps);
#pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
        const unsigned i = x + j * blockDim.x;
        if (i >= D) continue;
        const float4 f = norm[i], v = tmp[j];
        out[t*D+i] = make_float4(v.x*inv*f.x, v.y*inv*f.y, v.z*inv*f.z, v.w*inv*f.w);
    }
}
#endif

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

#ifndef __HIP_PLATFORM_AMD__
static float *mmq_down_scratch(size_t need_bytes, cudaStream_t stream) {
    static float *g_ptr[16] = {};
    static size_t g_cap[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return NULL;
    if (g_ptr[dev] && g_cap[dev] >= need_bytes) return g_ptr[dev];
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return NULL;
    }
    size_t alloc_bytes = 4u * 1024u * 1024u;
    if (alloc_bytes < need_bytes) alloc_bytes = need_bytes;
    if (g_ptr[dev]) {
        /* Decode graphs capture the expert output pointer. A larger prefill
         * can move it between requests, even in the same session. */
        ds4_gpu_decode_graphs_invalidate();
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
#endif

/* 7. Causal depthwise conv1d + SiLU with rolling history */
__global__ void conv1d_silu_kernel(float *out, float *hist, float *hist_snap_t0, const float *x,
        const float *cw, uint32_t T, uint32_t C, uint32_t K) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const uint32_t ht = K > 1u ? K - 1u : 0u;
    // Only the first tile reads the incoming history. Each later tile
    // gets its three preceding values directly from the input.
    if (gridDim.y > 1) {
        const uint32_t first = blockIdx.y * 8u;
        const float *prev = first ? x + (first - 3) * C : hist;
        float a = prev[c], b = prev[C + c], d = prev[2 * C + c];
        const float *w = cw + c * 4;
        for (uint32_t t = first; t < T && t < first + 8; t++) {
            const float v = x[t * C + c];
            const float y = a * w[0] + b * w[1] + d * w[2] + v * w[3];
            out[t * C + c] = siluf(y);
            a = b; b = d; d = v;
        }
        if (!first) {
            for (uint32_t j = 0; j < 3; j++) hist[j * C + c] = x[(T - 3 + j) * C + c];
        }
        return;
    }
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
        if (t + 1 < T && hist_snap_t0) {
            for (uint32_t j = 0; j < ht; j++) hist_snap_t0[((uint64_t)t * ht + j) * C + c] = hbuf[j];
        }
    }
    for (uint32_t j = 0; j < ht; j++) hist[(uint64_t)j * C + c] = hbuf[j];
}

#ifndef __HIP_PLATFORM_AMD__

struct m5_conv_args {
    float *out, *hist, *snap;
    const float *x, *weight;
};

/* Q, K, and V have independent rolling histories. Split channels
 * between CTAs and emit every prefix needed by partial acceptance. */
__global__ void tp_conv4(m5_conv_args q, m5_conv_args k, m5_conv_args v, unsigned T) {
    constexpr unsigned Q = 2560, K = 7680, V = 3840;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned C = i < Q ? Q : i < Q+K ? K : V;
    const unsigned c = i < Q ? i : i < Q+K ? i-Q : i-Q-K;
    const m5_conv_args a = i < Q ? q : i < Q+K ? k : v;
    const float4 w = ((const float4 *)a.weight)[c];
    float h0 = a.hist[c], h1 = a.hist[C+c], h2 = a.hist[2*C+c];
    for (unsigned t = 0; t < T; ++t) {
        const float u = a.x[t*C+c];
        float y = __fmaf_rn(h0, w.x, 0.0f);
        y = __fmaf_rn(h1, w.y, y);
        y = __fmaf_rn(h2, w.z, y);
        y = __fmaf_rn(u, w.w, y);
        a.out[t*C+c] = siluf(y);
        float *dst = t+1 == T ? a.hist : a.snap + 3*t*C;
        dst[c] = h1;
        dst[C+c] = h2;
        dst[2*C+c] = u;
        h0 = h1; h1 = h2; h2 = u;
    }
}

/* One warp owns the 128 channels of one query or key. Fold the
 * normalization into its convolution, before the 64 value columns
 * would repeat it. Only the first tile reads or replaces history. */
__device__ __forceinline__ float tp_conv_silu(float a, float b, float c, float d, float4 w) {
    // Match the rounded second product of the tiled conv1d kernel.
    return siluf(a * w.x + __fmul_rn(b, w.y) + c * w.z + d * w.w);
}

template<bool Query>
__global__ void tp_conv_norm(m5_conv_args a, float *scalar, const float *al, const float *dt,
                             unsigned T, float lower) {
    constexpr unsigned H = Query ? 20 : 60, C = H * 32;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x, h = i / 32;
    const unsigned first = blockIdx.y * 4;
    const float4 *x = (const float4 *)a.x;
    float4 *hist = (float4 *)a.hist;
    const float4 *prev = first ? x + (first - 3) * C : hist;
    float4 p = prev[i], q = prev[C+i], r = prev[2*C+i];
    const float4 *w = (const float4 *)a.weight + i * 4;
    for (unsigned t = first; t < T && t < first + 4; ++t) {
        const float4 v = x[t*C+i];
        const float4 y = make_float4(tp_conv_silu(p.x, q.x, r.x, v.x, w[0]),
                                     tp_conv_silu(p.y, q.y, r.y, v.y, w[1]),
                                     tp_conv_silu(p.z, q.z, r.z, v.z, w[2]),
                                     tp_conv_silu(p.w, q.w, r.w, v.w, w[3]));
        float scale = rsqrtf(sum(y.x*y.x + y.y*y.y + y.z*y.z + y.w*y.w) + 1e-6f);
        if (Query) scale *= rsqrtf(128.0f);
        ((float4 *)a.out)[t*C+i] = make_float4(y.x*scale, y.y*scale, y.z*scale, y.w*scale);
        p = q; q = r; r = v;
        if (!(i & 31)) {
            const unsigned j = t*H + h;
            if (Query) {
                const float ld = -expf(al[h]) * softplusf(scalar[j] + dt[h]);
                scalar[j] = expf(lower < 0 ? fmaxf(ld, lower) : ld);
            } else scalar[j] = sigmoidf(scalar[j]);
        }
    }
    if (!first) {
        for (unsigned j = 0; j < 3; ++j) hist[j*C+i] = x[(T-3+j)*C+i];
    }
}
#endif

/* A value column has no dependencies on its neighbours. Split each
 * 128-element column across a warp and keep four state values per lane.
 * The three Householder updates still run in order, in float. */
template<bool Prepared = false>
__global__ void gdp_scan_warp_kernel(float *out, float *state, float *snap,
        const float4 *q, const float4 *k, const float *v,
        const float *dec, const float *beta, const float *a_log, const float *dt_bias,
        uint32_t T, uint32_t H, float decay_lb) {
    const uint32_t lane = threadIdx.x % 32, h = blockIdx.y;
    const uint32_t col = blockIdx.x * 4 + threadIdx.x / 32;
    float *base = state + (h * 128u + 4u * lane) * 64u + col;
    float sx = base[0], sy = base[64], sz = base[128], sw = base[192];
    const float a = Prepared ? 0 : -expf(a_log[h]), b = Prepared ? 0 : dt_bias[h];
    for (uint32_t t = 0; t < T; t++) {
        const uint32_t row = t * H + h;
        float decay = dec[row];
        if (!Prepared) {
            const float ld = a * softplusf(decay + b);
            decay = expf(decay_lb < 0 ? fmaxf(ld, decay_lb) : ld);
        }
        sx *= decay; sy *= decay; sz *= decay; sw *= decay;
#pragma unroll
        for (int u = 0; u < 3; u++) {
            const uint32_t step = 3u * row + u;
            float4 key = k[step * 32u + lane];
            if (!Prepared) {
                const float norm = rsqrtf(sum(key.x*key.x + key.y*key.y + key.z*key.z + key.w*key.w) + 1e-6f);
                key.x *= norm; key.y *= norm; key.z *= norm; key.w *= norm;
            }
            const float pred = sum(sx*key.x + sy*key.y + sz*key.z + sw*key.w);
            const float delta = (Prepared ? beta[step] : sigmoidf(beta[step])) * (v[step * 64u + col] - pred);
            sx += key.x * delta; sy += key.y * delta;
            sz += key.z * delta; sw += key.w * delta;
        }
        /* A rejected MTP draft needs the state just after token zero. */
        if (snap && !t) {
            float *saved = snap + (base - state);
            saved[0] = sx; saved[64] = sy; saved[128] = sz; saved[192] = sw;
        }
        float4 query = q[row * 32u + lane];
        if (!Prepared) {
            const float norm = rsqrtf(sum(query.x*query.x + query.y*query.y +
                                          query.z*query.z + query.w*query.w) + 1e-6f) * rsqrtf(128.0f);
            query.x *= norm; query.y *= norm; query.z *= norm; query.w *= norm;
        }
        const float value = sum(sx*query.x + sy*query.y + sz*query.z + sw*query.w);
        if (!lane) out[row * 64u + col] = value;
    }
    base[0] = sx; base[64] = sy; base[128] = sz; base[192] = sw;
}

/* 8. Generalized Delta Product (GDP, n_h Householder steps) recurrent scan.
 * One block per v-head; one thread per dv column (blockDim.x = v_head_dim).
 * S[dk, dv] stays resident in registers across all T tokens! */
template<bool Fixed>
__global__ void gdp_scan_kernel(float *o_out, float *S_buf, float *S_snap_t0,
        const float *q, const float *k, const float *v,
        const float *dec_raw, const float *beta_raw,
        const float *a_log, const float *dt_bias,
        uint32_t T, uint32_t qk_heads, uint32_t v_heads,
        uint32_t qk_arg, uint32_t v_arg, uint32_t nh_arg, float decay_lb) {
    const uint32_t qk_d = Fixed ? 128u : qk_arg;
    const uint32_t v_d = Fixed ? 64u : v_arg;
    const uint32_t nh = Fixed ? 3u : nh_arg;
    const uint32_t hv = blockIdx.x;
    const uint32_t dv = threadIdx.x;
    if (hv >= v_heads || dv >= v_d) return;

    const uint32_t hqk = hv / (v_heads / qk_heads);
    const uint32_t qk_dim = qk_heads * qk_d;
    const uint32_t v_dim = v_heads * v_d;
    /* Keep this operand dynamic. A constant-folded reciprocal square
     * root rounds differently from the single-token device operation. */
    const float q_scale = rsqrtf((float)qk_arg);
    const float a_exp = expf(a_log[hv]);
    const float dt_b = dt_bias[hv];

    float *Sh = S_buf + (uint64_t)hv * qk_d * v_d;
    float s_col[128];
#pragma unroll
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
#pragma unroll
        for (uint32_t dk = 0; dk < qk_d; dk++) s_col[dk] *= alpha;

        /* 2. nh sequential Householder delta steps */
        for (uint32_t step = 0; step < nh; step++) {
            const float *kt = k + (uint64_t)t * nh * qk_dim + (uint64_t)(hqk * nh + step) * qk_d;
            float kn2 = 0.0f;
            for (uint32_t dk = dv; dk < qk_d; dk += v_d) {
                const float kv = kt[dk];
                k_sh[dk] = kv;
                kn2 += kv * kv;
            }
            const float kinv = rsqrtf(block_sum(kn2, red) + 1e-6f);
            for (uint32_t dk = dv; dk < qk_d; dk += v_d) k_sh[dk] *= kinv;
            __syncthreads();

            const float beta = sigmoidf(beta_raw[(uint64_t)t * nh * v_heads + (uint64_t)hv * nh + step]);
            const float vt = v[(uint64_t)t * nh * v_dim + (uint64_t)(hv * nh + step) * v_d + dv];
            float sk = 0.0f;
#pragma unroll
            for (uint32_t dk = 0; dk < qk_d; dk++) sk += s_col[dk] * k_sh[dk];
            const float delta = beta * (vt - sk);
#pragma unroll
            for (uint32_t dk = 0; dk < qk_d; dk++) s_col[dk] += k_sh[dk] * delta;
            __syncthreads();
        }

        /* 3. Query readout */
        const float *qt = q + ((uint64_t)t * qk_dim + (uint64_t)hqk * qk_d);
        float qn2 = 0.0f;
        for (uint32_t dk = dv; dk < qk_d; dk += v_d) {
            const float qv = qt[dk];
            q_sh[dk] = qv;
            qn2 += qv * qv;
        }
        const float qinv = rsqrtf(block_sum(qn2, red) + 1e-6f) * q_scale;
        for (uint32_t dk = dv; dk < qk_d; dk += v_d) q_sh[dk] *= qinv;
        __syncthreads();

        float acc = 0.0f;
#pragma unroll
        for (uint32_t dk = 0; dk < qk_d; dk++) acc += s_col[dk] * q_sh[dk];
        o_out[((uint64_t)t * v_dim) + (uint64_t)hv * v_d + dv] = acc;
        if (t + 1 < T && S_snap_t0) {
            float *Ssnap = S_snap_t0 + ((uint64_t)t * v_heads + hv) * qk_d * v_d;
#pragma unroll
            for (uint32_t dk = 0; dk < qk_d; dk++) {
                Ssnap[(uint64_t)dk * v_d + dv] = s_col[dk];
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (uint32_t dk = 0; dk < qk_d; dk++) {
        Sh[(uint64_t)dk * v_d + dv] = s_col[dk];
    }
}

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

/* Transpose 32 index keys in shared memory. Each warp reuses
 * them across R queries and all heads. Vectorize the query loads but
 * retain the original accumulation order for all 128 components. */
template<int NH, int R>
__global__ void dsa_scores_prefill(float *scores, const float *qi, const float *wi,
        const float *keys, uint32_t T, uint32_t pos0, uint32_t top_k, uint32_t stride) {
    const uint32_t first = blockIdx.x * 32u;
    const uint32_t end = pos0 + min(T, blockIdx.y * (8*R) + 8*R);
    if (end <= top_k || first >= end) return;
    const uint32_t lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ float key[32][129];
#pragma unroll
    for (uint32_t r = warp; r < 32; r += 8) {
        if (first + r < end) {
            const float4 v = ((const float4 *)keys)[(first + r) * 32u + lane];
            key[r][4*lane] = v.x; key[r][4*lane+1] = v.y;
            key[r][4*lane+2] = v.z; key[r][4*lane+3] = v.w;
        }
    }
    __syncthreads();
    const uint32_t t = blockIdx.y * (8*R) + warp;
    const uint32_t j = first + lane;
    if (t >= T || j >= end) return;
    float prod[R][NH] = {};
#pragma unroll 4
    for (int d = 0; d < 128; d += 4) {
        const float k0 = key[lane][d], k1 = key[lane][d+1];
        const float k2 = key[lane][d+2], k3 = key[lane][d+3];
#pragma unroll
        for (int r = 0; r < R; r++) {
            const unsigned q = min(t + 8*r, T - 1);
#pragma unroll
            for (int h = 0; h < NH; h++) {
                const float4 v = *(const float4 *)(qi + (q * NH + h) * 128u + d);
                prod[r][h] += v.x * k0;
                prod[r][h] += v.y * k1;
                prod[r][h] += v.z * k2;
                prod[r][h] += v.w * k3;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        const unsigned q = t + 8*r;
        if (q >= T || pos0 + q < top_k || j > pos0 + q) continue;
        float s = 0;
#pragma unroll
        for (int h = 0; h < NH; h++) {
            if (prod[r][h] > 0) s += wi[q * NH + h] * prod[r][h];
        }
        scores[(uint64_t)q * stride + j] = s;
    }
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

/* Order-preserving IEEE-754 float -> uint32 key (NaN mapped to -FLT_MAX). */
__device__ __forceinline__ uint32_t f32_to_ord(float f) {
    if (!(f == f)) f = -3.402823466e+38f;
    const uint32_t u = f == 0 ? 0u : __float_as_uint(f);
    const uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

/* Use the same 32-lane subgroups on wave32, wave64 and CUDA. */
__device__ __forceinline__ unsigned m5_vote(bool take) {
#ifdef __HIP_PLATFORM_AMD__
    return (unsigned)(__ballot(take) >> (threadIdx.x % warpSize & 32u));
#else
    return __ballot_sync(0xffffffffu, take);
#endif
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
        if (tid == 0) { sh_prefix = 0u; sh_need = top_k; }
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
#ifndef __HIP_PLATFORM_AMD__
            /* Scan the histogram from high to low in groups of 32. Only
             * the lane containing the requested rank updates the prefix.
             * Keep the same position order for ties in the pass below. */
            if (tid < 32) {
                unsigned need = sh_need;
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const unsigned bucket = 255u - (32 * j + tid);
                    const unsigned c = hist[bucket];
                    unsigned p = c;
#pragma unroll
                    for (int d = 1; d < 32; d *= 2) {
                        const unsigned q = __shfl_up_sync(0xffffffffu, p, d);
                        if (tid >= d) p += q;
                    }
                    const unsigned total = __shfl_sync(0xffffffffu, p, 31);
                    if (total >= need) {
                        if (p >= need && p - c < need) {
                            sh_prefix = prefix | (bucket << shift);
                            sh_need = need - (p - c);
                        }
                        break;
                    }
                    need -= total;
                }
            }
#else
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
#endif
            __syncthreads();
        }

        const uint32_t thresh = sh_prefix;
        /* Give each warp a consecutive range of keys. Count the winners
         * in each range, then use those counts to write them in position
         * order. The last sh_need slots go to the lowest-index ties. */
        const unsigned warp = tid / 32, lane = tid % 32;
        const unsigned span = ((seq_len + 255) / 256) * 32;
        const unsigned begin = warp * span, end = min(begin + span, seq_len);
        unsigned wins = 0, ties = 0;
        for (unsigned j = begin; j < end; j += 32) {
            const unsigned p = j + lane;
            const unsigned key = p < end ? f32_to_ord(sc[p]) : 0;
            wins += __popc(m5_vote(p < end && key > thresh));
            ties += __popc(m5_vote(p < end && key == thresh));
        }
        if (!lane) { hist[warp] = wins; hist[warp+8] = ties; }
        __syncthreads();
        unsigned win = 0, tie = top_k - sh_need;
        for (unsigned w = 0; w < warp; w++) { win += hist[w]; tie += hist[w+8]; }
        const unsigned before = (1u << lane) - 1u;
        for (unsigned j = begin; j < end; j += 32) {
            const unsigned p = j + lane;
            const unsigned key = p < end ? f32_to_ord(sc[p]) : 0;
            const unsigned above = m5_vote(p < end && key > thresh);
            const unsigned equal = m5_vote(p < end && key == thresh);
            if (p < end && key > thresh) dst[win + __popc(above & before)] = p;
            const unsigned rank = tie + __popc(equal & before);
            if (p < end && key == thresh && rank < top_k) dst[rank] = p;
            win += __popc(above);
            tie += __popc(equal);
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
template<int H>
__global__ void attn_nope_mqa_kernel(float *out, const float *q,
        const float *kv_k, const float *kv_v, const int32_t *sel,
        uint32_t T, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t n_heads, uint32_t n_kv_heads,
        uint32_t head_dim, uint32_t dsa_top_k) {
    const uint32_t h = blockIdx.x * H;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (t >= T || h >= n_heads || d >= head_dim) return;

    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t kh = H == 4 ? 0 : h / (n_heads / n_kv_heads);
    const uint32_t kv_dim = H == 4 ? 256 : n_kv_heads * head_dim;
    const uint32_t seq_len = pos0 + t + 1u;
    const bool sparse = sel != NULL && seq_len > dsa_top_k;
    const uint32_t n_iter = sparse ? dsa_top_k : seq_len;
    const float scale = rsqrtf((float)head_dim);

    /* For the full-size heads, each warp owns a disjoint subsequence of
     * keys. Only the final softmax merge needs a block-wide barrier. */
    if (head_dim == 256u) {
        const uint32_t lane = d % 32, warp = d / 32;
        const uint64_t row = ((uint64_t)t * n_heads + h) * 256u;
        // With a single KV head, neighbouring queries share every
        // key and value load. Their online softmaxes are independent.
        float query[H][8], accum[H][8] = {}, peak[H], den[H] = {};
#pragma unroll
        for (int u = 0; u < H; u++) {
            peak[u] = -FLT_MAX;
#pragma unroll
            for (int i = 0; i < 8; i++) query[u][i] = q[row + 256*u + 32*i + lane] * scale;
        }
        /* At most 32 keys per warp need no extra partitioning. Keep the
         * same short-history reduction for decode and either row of MTP.
         * The length is dynamic even inside a captured CUDA graph. */
        const unsigned parts = n_iter <= 256 ? 1 : gridDim.z;
        const unsigned first = (blockIdx.z < parts ? blockIdx.z * 8 + warp : n_iter);
#pragma unroll 1
        for (uint32_t it = first; it < n_iter; it += parts * 8) {
            const uint32_t pos = sparse ? (uint32_t)sel[(uint64_t)t * dsa_top_k + it] : it;
            if (pos >= seq_len) continue;
            const uint64_t base = (uint64_t)pos * kv_dim + kh * 256u + lane;
            float dotp[H] = {};
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const float key = kv_k[base + 32*i];
#pragma unroll
                for (int u = 0; u < H; u++) dotp[u] += query[u][i] * key;
            }
#pragma unroll
            for (int u = 0; u < H; u++) {
                const float score = sum(dotp[u]);
                const float next = fmaxf(peak[u], score);
                const float a = expf(peak[u] - next), b = expf(score - next);
#pragma unroll
                for (int i = 0; i < 8; i++) accum[u][i] = accum[u][i] * a + b * kv_v[base + 32*i];
                den[u] = den[u] * a + b;
                peak[u] = next;
            }
        }
        /* Recycle a single head's partials. Four independent buffers
         * would halve the number of resident blocks on Spark. */
        __shared__ float part[8][256], high[8], weight[8];
#pragma unroll
        for (int u = 0; u < H; u++) {
            if (u) __syncthreads();
            if (!lane) { high[warp] = peak[u]; weight[warp] = den[u]; }
#pragma unroll
            for (int i = 0; i < 8; i++) part[warp][32*i + lane] = accum[u][i];
            __syncthreads();
            float m = high[0];
#pragma unroll
            for (int i = 1; i < 8; i++) m = fmaxf(m, high[i]);
            float total = 0, val = 0;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const float a = expf(high[i] - m);
                total += a * weight[i];
                val += a * part[i][d];
            }
            if (gridDim.z == 1) {
                out[row + 256*u + d] = total > 0 ? val / total : 0;
            } else {
                float *p = out + (((t * n_heads + h + u) * gridDim.z + blockIdx.z) * 258u);
                p[d] = val;
                if (d == 0) { p[256] = m; p[257] = total; }
            }
        }
        return;
    }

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

/* A decode batch only supplies 16 heads on Nano. Split the KV walk
 * between several blocks per head, then merge the unnormalized vectors
 * using the maximum and denominator from each partition. */
__global__ void attn_merge_kernel(float *out, const float *parts) {
    constexpr unsigned count = 8;
    const unsigned d = threadIdx.x, row = blockIdx.x;
    const float *p = parts + row * count * 258;
    float peak = -FLT_MAX;
    for (unsigned i = 0; i < count; i++) peak = fmaxf(peak, p[i*258 + 256]);
    float den = 0, val = 0;
    for (unsigned i = 0; i < count; i++, p += 258) {
        const float a = expf(p[256] - peak);
        val += a * p[d];
        den += a * p[257];
    }
    out[row * 256 + d] = den > 0 ? val / den : 0;
}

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
        /* HIP takes a 64-bit lane mask even for wave32. */
#ifdef __HIP_PLATFORM_AMD__
        const unsigned long long mask = ~0ULL;
#else
        const unsigned mask = ~0u;
#endif
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(mask, best, off);
            const uint32_t oi = __shfl_down_sync(mask, best_e, off);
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
            picked_idx[k] = be;
            if (use_sh && be < NE) sh_sc[be] = -3.402823466e+38f;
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

#ifdef __HIP_PLATFORM_AMD__
/* MXFP4 weights are exact BF16 numbers. Split a float activation into
 * three BF16 terms so the matrix instructions see its low bits as well.
 * Accumulate the three products separately in FP32 before adding them. */
__global__ __launch_bounds__(128) void expert_mx_wmma(float *out, const float *x,
        const int *lists, const int *counts, const int *slots, const char *weights,
        unsigned T, unsigned top_k, unsigned cols, unsigned rows, uint64_t stride, bool up, float clamp) {
    using b16 = __bf16 __attribute__((ext_vector_type(16)));
    using qwen4_rocm::float8;
    const unsigned e = blockIdx.y, count = counts[e];
    if (blockIdx.z * 16 >= count) return;
    const int *list = lists + e * T;
    const unsigned slot = slots ? slots[list[0]] : e;
    const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
    const unsigned r0 = blockIdx.x * 64;
    const char *base = weights + ((uint64_t)slot * rows + r0) * stride;
    __shared__ __bf16 w[64][40], a[3][16][40];
    for (unsigned first = blockIdx.z * 16; first < count; first += 16 * gridDim.z) {
        const unsigned item = first + tid / 8;
        const unsigned p = item < count ? list[item] : 0;
        const unsigned src = (up ? p / top_k : p) * cols;
        float8 acc[3] = {};
        for (unsigned k = 0; k < cols; k += 32) {
            const unsigned col = (tid % 8) * 4;
            const float4 v = *(const float4 *)(x + src + k + col);
#pragma unroll
            for (unsigned i = 0; i < 4; i++) {
                float f = ((const float *)&v)[i];
#pragma unroll
                for (int j = 0; j < 3; j++) {
                    const __bf16 part = (__bf16)f;
                    a[j][tid / 8][col + i] = part;
                    f -= (float)part;
                }
            }
#pragma unroll
            for (unsigned r = tid / 8; r < 64; r += 16) {
                const float4 b = value4<39>(base + r * stride, k + col, nullptr, nullptr);
#pragma unroll
                for (unsigned i = 0; i < 4; i++) w[r][col+i] = (__bf16)((const float *)&b)[i];
            }
            __syncthreads();
#pragma unroll
            for (unsigned i = 0; i < 32; i += 16) {
                b16 wr;
                __builtin_memcpy(&wr, &w[wave * 16 + lane % 16][i], sizeof(wr));
#pragma unroll
                for (unsigned j = 0; j < 3; j++) {
                    b16 xr;
                    __builtin_memcpy(&xr, &a[j][lane % 16][i], sizeof(xr));
                    acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(xr, wr, acc[j]);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (unsigned i = 0; i < 8; i++) {
            const unsigned at = first + i*2 + lane/16;
            if (at >= count) continue;
            const float y = acc[0][i] + (acc[1][i] + acc[2][i]);
            out[(uint64_t)list[at] * rows + r0 + wave*16 + lane%16] =
                up ? clamp_sqreluf(y, clamp) : y;
        }
    }
}
#endif

#ifndef __HIP_PLATFORM_AMD__
/* Search the packed PCA table with an int8 query. Its positive scale
 * is common to the vocabulary and cancels in ranking. */
__global__ void draft_query(int8_t *q, const float *projected) {
    const unsigned i = threadIdx.x;
    const float x = projected[i];
    float high = fabsf(x);
    __shared__ float maxima[8];
    for (int d = 16; d; d >>= 1)
        high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, d));
    if (!(i % 32)) maxima[i / 32] = high;
    __syncthreads();
    high = maxima[i % 8];
    for (int d = 4; d; d >>= 1)
        high = fmaxf(high, __shfl_xor_sync(0xffffffffu, high, d));
    q[i] = high > 0 ? (int8_t)__float2int_rn(x * (127.0f / high)) : 0;
}

/* Two nominations per group reduce collisions at fixed reranking cost.
 * The final model still computes every logit from the original weights. */
__global__ void draft_candidates(int *ids, float *scores, const char *table, const int *query) {
    constexpr unsigned groups = DS4_M5_PCA_NOMINEES / 2;
    const unsigned group = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    const float *scales = (const float *)(table + 262144 * 256);
    unsigned first = group, second = group + groups;
    float high = -FLT_MAX, low = -FLT_MAX;
    for (unsigned id = group; id < 262144; id += groups) {
        const int *codes = (const int *)table + id * 64;
        int dot = __dp4a(codes[lane], query[lane], 0);
        dot = __dp4a(codes[lane+32], query[lane+32], dot);
        /* 256 * 127^2 is an exact integer in FP32. */
        const float v = scales[id] * sum((float)dot);
        if (v > high) {
            second = first;
            low = high;
            first = id;
            high = v;
        } else if (v > low) {
            second = id;
            low = v;
        }
    }
    if (!lane) {
        ids[group] = first;
        ids[group + groups] = second;
        scores[group] = high;
        scores[group + groups] = low;
    }
}

/* Rank 32 nominations in a warp, breaking ties by lane. The buckets
 * preserve id modulo G so the CPU can find the winning score cheaply. */
__global__ void draft_select(int *selected, const int *ids, const float *scores) {
    constexpr unsigned G = DS4_M5_PCA_NOMINEES / 32;
    static_assert(DS4_M5_PCA_COUNT % G == 0, "whole buckets");
    const unsigned g = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    const unsigned i = g + lane * G;
    const float v = scores[i];
    unsigned rank = 0;
#pragma unroll
    for (unsigned j = 0; j < 32; ++j) {
        const float u = __shfl_sync(0xffffffffu, v, j);
        rank += u > v || (u == v && j < lane);
    }
    if (rank < DS4_M5_PCA_COUNT / G) selected[g + rank * G] = ids[i];
}

__global__ void draft_scores(float *scores, const int *ids, const char *head, const float *x) {
    const unsigned i = blockIdx.x * 4 + threadIdx.x / 32;
    const float v = dot<8>(head + (uint64_t)ids[i] * (5632 / 32 * 34), x, 5632);
    if (!(threadIdx.x & 31)) scores[i] = v;
}

/* Return the winning ID and its probability within the PCA shortlist
 * in a single readback. The target still scores the full vocabulary. */
__global__ void draft_pick(int *out, const int *ids, const float *scores) {
    const int best = out[0];
    const float high = scores[best];
    float z = 0.0f;
    for (unsigned i = threadIdx.x; i < DS4_M5_PCA_COUNT; i += blockDim.x)
        z += __expf(scores[i] - high);
    __shared__ float partial[8];
    z = block_sum(z, partial);
    if (!threadIdx.x) {
        out[0] = ids[best];
        out[1] = __float_as_int(1.0f / z);
    }
}

/* A warp reuses one Q2_K weight row across up to four local routes.
 * Keep the lane stride and FMA order of dot<10>, including on down.
 * Reassigning adjacent components to a lane changes later router choices. */
__global__ void tp_q2_rows(float *out, const float *x, const int *lists,
        const int *counts, const char *weights, unsigned T, unsigned top_k,
        unsigned cols, unsigned rows, bool up, float clamp) {
    const unsigned e = blockIdx.y, count = counts[e];
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    const int *list = lists + e * T;
    const char *w = weights + ((uint64_t)e * rows + row) * (cols / 256 * 84);
    for (unsigned first = 4 * blockIdx.z; first < count; first += 4 * gridDim.z) {
        unsigned pair[4], src[4];
        float acc[4] = {};
#pragma unroll
        for (int j = 0; j < 4; j++) {
            pair[j] = list[first+j < count ? first+j : first];
            src[j] = (up ? pair[j] / top_k : pair[j]) * cols;
        }
#pragma unroll 8
        for (unsigned i = lane; i < cols; i += 32) {
            const float v = qwen4_cuda::value<10>(w, i);
#pragma unroll
            for (int j = 0; j < 4; j++) acc[j] += v * x[src[j]+i];
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const float v = sum(acc[j]);
            if (!lane && first+j < count)
                out[(uint64_t)pair[j] * rows + row] = up ? clamp_sqreluf(v, clamp) : v;
        }
    }
}
#endif

/* Read a weight row once for several tokens routed to the same expert.
 * The list entries retain original route order for the final reduction. */
template<unsigned TYPE>
__global__ void expert_mm_small(float *out, const float *x, const int *lists,
        const int *counts, const int *slots, const char *weights, uint32_t T,
        uint32_t top_k, uint32_t cols, uint32_t rows, uint64_t stride, bool up, float clamp) {
    constexpr unsigned B = 4;
    const unsigned e = blockIdx.y, count = counts[e];
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (blockIdx.z * B >= count) return;
    const int *list = lists + e * T;
    const unsigned slot = slots ? slots[list[0]] : e;
    const char *w = weights + ((uint64_t)slot * rows + row) * stride;
    __shared__ uint64_t grid[256];
    __shared__ uint8_t signs[128];
    if (TYPE == 16) {
        grid[threadIdx.x] = cuda_iq2xxs_grid[threadIdx.x];
        grid[threadIdx.x+128] = cuda_iq2xxs_grid[threadIdx.x+128];
        signs[threadIdx.x] = cuda_ksigns_iq2xs[threadIdx.x];
        __syncthreads();
    }
    for (unsigned first = blockIdx.z * B; first < count; first += B * gridDim.z) {
        unsigned pair[B], src[B];
        float acc[B] = {};
#pragma unroll
        for (int j = 0; j < B; j++) {
            pair[j] = list[first+j < count ? first+j : first];
            src[j] = (up ? pair[j] / top_k : pair[j]) * cols;
        }
        for (unsigned k = lane * 4; k < cols; k += 128) {
            const float4 v = value4<TYPE>(w, k, grid, signs);
#pragma unroll
            for (int j = 0; j < B; j++) {
                const float4 a = *(const float4 *)(x + src[j] + k);
                acc[j] += v.x*a.x + v.y*a.y + v.z*a.z + v.w*a.w;
            }
        }
#pragma unroll
        for (int j = 0; j < B; j++) {
            const float value = sum(acc[j]);
            if (lane == 0 && first+j < count)
                out[(uint64_t)pair[j] * rows + row] = up ? clamp_sqreluf(value, clamp) : value;
        }
    }
}

/* Multiply a 64-row tile by 16 routed activations. Unpack each set
 * of weights once, use float throughout, and scatter by original route. */
template<unsigned TYPE>
__global__ __launch_bounds__(128) void expert_mm_kernel(float *out, const float *x,
        const int *lists, const int *counts, const int *slots, const char *weights,
        unsigned T, unsigned top_k, unsigned cols, unsigned rows, uint64_t stride, bool up, float clamp) {
    const unsigned e = blockIdx.y, count = counts[e];
    if (blockIdx.z * 16 >= count) return;
    const int *list = lists + e * T;
    const unsigned slot = slots ? slots[list[0]] : e;
    const unsigned tid = threadIdx.x, row = blockIdx.x * 64;
    const char *base = weights + ((uint64_t)slot * rows + row) * stride;
    __shared__ float w[64][33], a[16][33];
    __shared__ uint64_t grid[TYPE == 16 ? 256 : 1];
    __shared__ uint8_t signs[TYPE == 16 ? 128 : 1];
    if (TYPE == 16) {
        grid[tid] = cuda_iq2xxs_grid[tid];
        grid[tid+128] = cuda_iq2xxs_grid[tid+128];
        signs[tid] = cuda_ksigns_iq2xs[tid];
        __syncthreads();
    }
    for (unsigned first = blockIdx.z * 16; first < count; first += 16 * gridDim.z) {
        const unsigned item = first + tid / 8;
        const unsigned p = item < count ? list[item] : 0;
        const unsigned src = (up ? p / top_k : p) * cols;
        float acc[2][4] = {};
        for (unsigned k = 0; k < cols; k += 32) {
            const unsigned col = (tid % 8) * 4;
            const float4 v = *(const float4 *)(x + src + k + col);
#pragma unroll
            for (unsigned i = 0; i < 4; i++) a[tid / 8][col + i] = ((const float *)&v)[i];
#pragma unroll
            for (unsigned r = tid / 8; r < 64; r += 16) {
                const float4 b = value4<TYPE>(base + r * stride, k + col, grid, signs);
#pragma unroll
                for (unsigned i = 0; i < 4; i++) w[r][col+i] = ((const float *)&b)[i];
            }
            __syncthreads();
#pragma unroll
            for (unsigned i = 0; i < 32; i++) {
#pragma unroll
                for (unsigned r = 0; r < 4; r++) {
#pragma unroll
                    for (unsigned t = 0; t < 2; t++)
                        acc[t][r] += w[tid % 16 + 16*r][i] * a[tid / 16 + 8*t][i];
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (unsigned t = 0; t < 2; t++) {
            const unsigned at = first + tid / 16 + 8*t;
            if (at >= count) continue;
#pragma unroll
            for (unsigned r = 0; r < 4; r++) {
                const float y = acc[t][r];
                out[(uint64_t)list[at] * rows + row + tid % 16 + 16*r] =
                    up ? clamp_sqreluf(y, clamp) : y;
            }
        }
    }
}

/* Preserve the 32-lane accumulation order of dot<10>. A warp reads
 * one aligned 84-byte block (four words of scales, sixteen of codes,
 * one half2 of multipliers) and distributes the words in registers.
 * The product of a half and two small integers is exact in FP32. */
#ifndef __HIP_PLATFORM_AMD__
template<int B, int R = 1>
__device__ __forceinline__ void q2_dot(const char *row, const float *const *x,
                                       unsigned cols, float *acc) {
    const unsigned lane = threadIdx.x & 31;
#pragma unroll (R == 1 ? 2 : 1)
    for (unsigned i = 0; i < cols / 256; i++) {
        /* Tile adjacent rows so each activation load feeds R accumulators. */
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const unsigned block = i + r * (cols / 256);
            const unsigned word = ((const unsigned *)row)[block * 21 + (lane < 21 ? lane : 20)];
            const unsigned packed = __shfl_sync(0xffffffffu, word, 20);
            const float d = dev_f16_to_f32((uint16_t)packed);
            const float m = dev_f16_to_f32((uint16_t)(packed >> 16));
#pragma unroll
            for (unsigned j = 0; j < 4; j++) {
                const unsigned scales = __shfl_sync(0xffffffffu, word, j) >> ((lane >> 4) * 8);
                const unsigned codes = __shfl_sync(0xffffffffu, word, 4 + j/2 * 8 + lane/4);
                const unsigned q = codes >> ((j % 2) * 4 + (lane % 4) * 8);
#pragma unroll
                for (unsigned k = 0; k < 2; k++) {
                    const unsigned sc = (scales >> (k * 16)) & 255;
                    const float v = d * ((sc & 15) * ((q >> (k * 2)) & 3)) - m * (sc >> 4);
                    const unsigned col = i * 256 + j * 64 + k * 32 + lane;
#pragma unroll
                    for (int n = 0; n < B; ++n) acc[r*B+n] += v * x[n][col];
                }
            }
        }
    }
}

/* Each warp consumes four rows and 256 columns at a time. Store its
 * 256 bytes of codes in lane order, with scales and multipliers in a
 * separate plane. Four original rows fit in shared memory, so a CTA
 * can transpose its entire tile in place without touching its neighbors. */
template<bool Pack>
__global__ void tp_q2_layout(unsigned *weights, unsigned blocks) {
    extern __shared__ unsigned tmp[];
    const unsigned words = 4 * blocks * 21;
    unsigned *tile = weights + (uint64_t)blockIdx.x * words;
    for (unsigned j = threadIdx.x; j < words; j += blockDim.x) tmp[j] = tile[j];
    __syncthreads();

    unsigned *laid = Pack ? tile : tmp;
    for (unsigned i = threadIdx.x / 32; i < blocks; i += blockDim.x / 32) {
        const unsigned lane = threadIdx.x % 32;
        unsigned *params = laid + blocks * 64 + i * 20;
        uint2 *codes = (uint2 *)laid + i * 32 + lane;
        uint2 v = {};
        if constexpr (!Pack) v = *codes;
#pragma unroll
        for (unsigned r = 0; r < 4; ++r) {
            const unsigned b = (r * blocks + i) * 21;
            if (lane < 4 || lane == 20) {
                unsigned &p = params[lane < 4 ? r*4 + lane : 16+r];
                if constexpr (Pack) p = tmp[b+lane];
                else tile[b+lane] = p;
            }
            const unsigned offset = (b+4)*4 + lane;
            if constexpr (Pack) {
                const uint8_t *q = (const uint8_t *)tmp + offset;
                unsigned &dst = r < 2 ? v.x : v.y;
                dst |= (q[0] | (unsigned)q[32] << 8) << (16*(r%2));
            } else {
                uint8_t *q = (uint8_t *)tile + offset;
                const unsigned src = (r < 2 ? v.x : v.y) >> (16*(r%2));
                q[0] = src;
                q[32] = src >> 8;
            }
        }
        if constexpr (Pack) *codes = v;
    }
}

/* Each half block has eight scales and four possible values per scale.
 * Build those 32 floats once across the warp. The lookup changes neither
 * the dequantization expression nor the sequence of FMAs in a lane. */
template<int B, bool Packed>
__device__ __forceinline__ void q2_tile_dot(const char *w, const float *const *x,
                                               unsigned blocks, float *acc) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned *tile = (const unsigned *)w;
#pragma unroll 1
    for (unsigned i = 0; i < blocks; ++i) {
        const unsigned *p = tile + blocks * 64 + 20*i;
        const uint2 codes = ((const uint2 *)tile)[32*i + lane];
        const unsigned word = p[lane < 20 ? lane : 19];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const unsigned h = __shfl_sync(0xffffffffu, word, 16+r);
            const float d = dev_f16_to_f32((uint16_t)h);
            const float m = dev_f16_to_f32((uint16_t)(h >> 16));
            const unsigned q = r < 2 ? codes.x : codes.y;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned scales = __shfl_sync(0xffffffffu, word, 4*r + 2*j + lane/16);
                const unsigned sc = scales >> (8 * ((lane/4) & 3));
                const float val = d * ((sc & 15) * (lane & 3)) - m * ((sc >> 4) & 15);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const unsigned code = (q >> (16*(r%2) + 8*j + 2*k)) & 3;
                    const float v = __shfl_sync(0xffffffffu, val, 8*k + 4*(lane/16) + code);
                    const unsigned col = i*256 + (j*4+k)*32 + lane;
#pragma unroll
                    for (int n = 0; n < B; ++n) {
                        if constexpr (Packed) {
                            const float4 vec = ((const float4 *)x[n/4])[col];
                            acc[4*n+r] += v * (n%4 == 0 ? vec.x : n%4 == 1 ? vec.y : n%4 == 2 ? vec.z : vec.w);
                        } else {
                            acc[4*n+r] += v * x[n][col];
                        }
                    }
                }
            }
        }
    }
}

/* Preserve the 16,8,4,2,1 XOR tree of sum(). Once both halves have
 * the same partial, keep a different output in each half. This leaves
 * result j in lane j, so adjacent lanes also store adjacent rows. */
template<int N>
__device__ __forceinline__ float q2_tile_sum(float *s) {
    const unsigned lane = threadIdx.x % 32;
#pragma unroll
    for (int delta = 16; delta; delta /= 2) {
        if (delta >= N) {
#pragma unroll
            for (int j = 0; j < N; ++j) s[j] += __shfl_xor_sync(0xffffffffu, s[j], delta);
        } else {
#pragma unroll
            for (int j = 0; j < delta; ++j) {
                if (j + delta >= N) {
                    s[j] += __shfl_xor_sync(0xffffffffu, s[j], delta);
                    continue;
                }
                const float a = s[j], b = s[j+delta];
                const float other = __shfl_xor_sync(0xffffffffu, lane & delta ? a : b, delta);
                s[j] = (lane & delta ? b : a) + other;
            }
        }
    }
    return s[0];
}

struct __align__(16) tp_group {
    short slots[6];
    int count;
};

/* Compact routes before launching the two large expert grids.
 * Group order is immaterial: partials are written to original slots
 * and the final reduction still visits them in top-k order. */
__global__ void tp_decode_groups(tp_group *groups, const int *ids, int pairs, int limit) {
    const int i = threadIdx.x;
    __shared__ int count;
    if (!i) count = 0;
    __syncthreads();
    const int e = i < pairs ? ids[i] : -1;
    if (e >= 0) {
        int n = 0;
        for (int j = 0; j < i; ++j) n += ids[j] == e;
        if (!(n % limit)) {
            tp_group group = {};
            group.slots[0] = i;
            group.count = 1;
            for (int j = i + 1; j < pairs && group.count < limit; ++j)
                if (ids[j] == e) group.slots[group.count++] = j;
            /* Fill the sixth input on a five-slot tail. */
            if (group.count == 5) group.slots[5] = i;
            groups[atomicAdd(&count, 1)] = group;
        }
    }
    __syncthreads();
    if (i >= count && i < pairs) groups[i] = {};
}

/* Sample a few channels throughout the matrix to decide if
 * a row map is worthwhile. The skip test below checks all blocks. */
__global__ void tp_sample_up(unsigned *zeros, const unsigned *weights, unsigned rows) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned j = (i * 43) % rows;
    const unsigned value = weights[j * 126 + 20];
    const unsigned mask = __ballot_sync(0xffffffffu, value == 0);
    if (!(i & 31)) atomicAdd(zeros, __popc(mask));
}

/* Reorder rows inside a 32-row page without changing their values.
 * A high bit in the last byte marks a whole four-row tile with zero
 * scale and offset in every block. The map also reverses the shuffle. */
template<bool Pack>
__global__ void tp_compact_up(unsigned *weights, uint8_t *order) {
    constexpr unsigned C = 1536 / 256, stride = C * 21;
    const unsigned i = threadIdx.x;
    unsigned *raw = weights + (uint64_t)blockIdx.x * stride * 32;
    uint8_t *pos = order + blockIdx.x * 32;
    __shared__ unsigned page[32 * stride];
    __shared__ unsigned perm[32];
    for (unsigned j = i; j < 32 * stride; j += blockDim.x) page[j] = raw[j];
    __syncthreads();
    if (i < 32) {
        if constexpr (Pack) {
            unsigned active = 0;
#pragma unroll
            for (unsigned j = 0; j < C; ++j) active |= page[i * stride + 21*j + 20];
            const unsigned mask = __ballot_sync(0xffffffffu, active != 0);
            const unsigned count = __popc(mask);
            const unsigned prev = __popc(mask & ((1u << i) - 1));
            const unsigned dst = active ? prev : count + i - prev;
            pos[dst] = i | ((dst%4 == 3 && dst-3 >= count) ? 128 : 0);
            perm[dst] = i;
        } else {
            perm[pos[i] & 31] = i;
        }
    }
    __syncthreads();
    for (unsigned j = i; j < 32 * stride; j += blockDim.x)
        raw[j] = page[perm[j / stride] * stride + j % stride];
}

template<int B, bool Up, bool Tiled, bool Compact = false>
__device__ __forceinline__ void tp_decode_dot(float *out, const float *x, const char *w,
        const int *slots, unsigned row, unsigned cols, unsigned rows, unsigned K, float clamp, unsigned order = 0) {
    if constexpr (Compact) {
        if (order & 0x80000000u) {
            const unsigned lane = threadIdx.x % 32;
            if (lane < 4) {
                const unsigned ch = (row & ~31u) + ((order >> (8*lane)) & 31);
#pragma unroll
                for (int j = 0; j < B; ++j) out[slots[j] * rows + ch] = 0;
            }
            return;
        }
    }
    const float *src[B];
    float acc[4*B] = {};
#pragma unroll
    for (int j = 0; j < B; ++j) src[j] = x + (Up ? slots[j] / K : slots[j]) * cols;
    if constexpr (Tiled) {
        q2_tile_dot<B,false>(w, src, cols/256, acc);
        const float v = q2_tile_sum<4*B>(acc);
        const unsigned lane = threadIdx.x % 32, r = lane % 4, j = lane / 4;
        /* The six-slot specialization pads a five-token group with
         * its first slot. Never have two lanes write that result. */
        if (j < B && !(B == 6 && j == 5 && slots[j] == slots[0])) {
            const unsigned ch = Compact ? (row & ~31u) + ((order >> (8*r)) & 31) : row+r;
            out[slots[j] * rows + ch] = Up ? clamp_sqreluf(v, clamp) : v;
        }
        return;
    }
    q2_dot<B,4>(w, src, cols, acc);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int j = 0; j < B; ++j) {
            const float v = sum(acc[r*B+j]);
            const unsigned ch = Compact ? (row & ~31u) + ((order >> (8*r)) & 31) : row+r;
            if (!(threadIdx.x & 31)) out[slots[j] * rows + ch] = Up ? clamp_sqreluf(v, clamp) : v;
        }
    }
}

template<bool Up, bool Tiled, bool Compact = false, int Limit = 4>
__global__ void tp_decode_rows(float *out, const float *x, const tp_group *groups,
        const int *ids, const char *weights, unsigned cols, unsigned rows, unsigned K, float clamp, unsigned pairs,
        const unsigned *perm = NULL) {
    /* About a third of all routes typically start a local group.
     * Stride over any excess without a host count or a grid of idle CTAs. */
    for (unsigned i = blockIdx.y; i < pairs; i += gridDim.y) {
        const tp_group group = groups[i];
        if (!group.count) return;
        int slots[Limit];
#pragma unroll
        for (int j = 0; j < Limit; ++j) slots[j] = group.slots[j];
        const unsigned row = 4 * (blockIdx.x * 2 + threadIdx.x / 32);
        const char *w = weights + ((uint64_t)ids[slots[0]] * rows + row) * (cols / 256 * 84);
        const unsigned order = Compact ? perm[(ids[slots[0]]*rows + row)/4] : 0;
        if (group.count == 1) tp_decode_dot<1,Up,Tiled,Compact>(out, x, w, slots, row, cols, rows, K, clamp, order);
        else if (group.count == 2) tp_decode_dot<2,Up,Tiled,Compact>(out, x, w, slots, row, cols, rows, K, clamp, order);
        else if (group.count == 3) tp_decode_dot<3,Up,Tiled,Compact>(out, x, w, slots, row, cols, rows, K, clamp, order);
        else if (Limit == 4 || group.count == 4) tp_decode_dot<4,Up,Tiled,Compact>(out, x, w, slots, row, cols, rows, K, clamp, order);
        else if constexpr (Limit == 6) tp_decode_dot<6,Up,Tiled,Compact>(out, x, w, slots, row, cols, rows, K, clamp, order);
    }
}

template<bool Up, int B, bool Packed>
__device__ __forceinline__ void q2_prompt_group(float *out, const float *x, const char *w,
        const int *list, unsigned count, unsigned ch, bool zero,
        unsigned top_k, unsigned cols, unsigned rows, float clamp) {
    const unsigned lane = threadIdx.x % 32;
    float acc[4*B] = {};
    if (!Up || !zero) {
        const float *src[B];
#pragma unroll
        for (int j = 0; j < (Packed ? (B+3)/4 : B); ++j) {
            if constexpr (Packed) src[j] = x + 4*j*cols;
            else {
                const unsigned slot = list[j < count ? j : 0];
                src[j] = x + (Up ? slot / top_k : slot) * cols;
            }
        }
        q2_tile_dot<B,Packed>(w, src, cols/256, acc);
    }
    /* A warp retires eight routed results at a time (four channels
     * per result). Reuse the same decoded weights for a longer tail. */
#pragma unroll
    for (int i = 0; i < (B + 7) / 8; ++i) {
        float v = 0;
        if (!Up || !zero) {
            if constexpr (B <= 8) v = q2_tile_sum<4*B>(acc);
            else v = i ? q2_tile_sum<4*(B-8)>(acc+32) : q2_tile_sum<32>(acc);
            if constexpr (Up) v = clamp_sqreluf(v, clamp);
        }
        const unsigned n = 8*i + lane/4;
        if constexpr (Packed && Up) {
            if (n < (B < 4 ? 4 : B)) out[(n/4 * rows + ch)*4 + n%4] = n < count ? v : 0;
        } else if (n < B && n < count) {
            out[(uint64_t)list[n] * rows + ch] = v;
        }
    }
}

/* Keep one warp on four weight rows across the entire expert list.
 * A short last group can reuse its first input but writes each slot once. */
template<bool Up, bool Packed = false>
__global__ void __launch_bounds__(128, Packed && !Up ? 3 : 4) tp_q2_tiled_rows(
        float *__restrict__ out, const float *__restrict__ x, const int *__restrict__ lists,
        const int *__restrict__ counts, const char *__restrict__ weights, unsigned T, unsigned top_k,
        unsigned cols, unsigned rows, float clamp, const unsigned *__restrict__ order = NULL) {
    const unsigned e = blockIdx.y, count = counts[e];
    const unsigned row = 4 * ((blockIdx.x * blockDim.x + threadIdx.x) / 32);
    if (!count || row >= rows) return;
    const int *list = lists + e * T;
    if constexpr (Packed) {
        x += counts[gridDim.y+e] * cols;
        if constexpr (Up) out += counts[gridDim.y+e] * rows;
    }
    const char *w = weights + ((uint64_t)e * rows + row) * (cols / 256 * 84);
    const unsigned perm = Up && order ? order[(e*rows+row)/4] : 0;
    const unsigned r = threadIdx.x % 4;
    const unsigned ch = Up && order ? (row & ~31u) + ((perm >> (8*r)) & 31) : row+r;
    const bool zero = (perm & 0x80000000u) != 0;
#pragma unroll 1
    for (unsigned first = 0; first < count; first += Packed ? 12 : 8) {
        const unsigned n = count - first;
        const float *src = Packed ? x + first * cols : x;
        float *dst = (Packed && Up) ? out + first * rows : out;
        if (n <= 2) q2_prompt_group<Up,2,Packed>(dst, src, w, list+first, n, ch, zero, top_k, cols, rows, clamp);
        else if (n <= 4) q2_prompt_group<Up,4,Packed>(dst, src, w, list+first, n, ch, zero, top_k, cols, rows, clamp);
        else if (!Packed || n <= 8) q2_prompt_group<Up,8,Packed>(dst, src, w, list+first, n, ch, zero, top_k, cols, rows, clamp);
        else if constexpr (Packed) q2_prompt_group<Up,12,true>(dst, src, w, list+first, n, ch, zero, top_k, cols, rows, clamp);
    }
}

/* Prefix the per-expert list lengths in groups of four. One warp per
 * expert keeps the scan independent of the number of prompt tokens. */
__global__ void tp_prompt_offsets(int *counts) {
    unsigned base = 0;
    for (unsigned j = threadIdx.x; j < blockIdx.x; j += 32) base += (counts[j] + 3) & ~3;
#pragma unroll
    for (int d = 16; d > 0; d /= 2) base += __shfl_down_sync(0xffffffffu, base, d);
    if (!threadIdx.x) counts[gridDim.x + blockIdx.x] = base;
}

__global__ void tp_prompt_inputs(float4 *out, const float *x, const int *lists, const int *counts,
                                  unsigned T, unsigned top_k, unsigned cols) {
    const unsigned e = blockIdx.y, count = counts[e];
    for (unsigned i = blockIdx.x*4; i < count; i += gridDim.x*4) {
        const int *list = lists + e*T + i;
        float4 *dst = out + ((counts[gridDim.y+e] + i)/4) * cols;
        const float *src[4];
#pragma unroll
        for (unsigned n = 0; n < 4; ++n)
            src[n] = x + (list[i+n < count ? n : 0] / top_k) * cols;
        for (unsigned j = threadIdx.x; j < cols; j += blockDim.x)
            dst[j] = make_float4(src[0][j], src[1][j], src[2][j], src[3][j]);
    }
}
#endif

template<unsigned TYPE>
__device__ __forceinline__ float expert_dot(const char *row, const float *x, unsigned cols) {
#ifndef __HIP_PLATFORM_AMD__
    if (TYPE == 10 && !(cols % 256)) {
        float acc = 0;
        q2_dot<1>(row, &x, cols, &acc);
        return sum(acc);
    }
#endif
    return dot<TYPE>(row, x, cols);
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
    const float v = expert_dot<TYPE>(W_up + (uint64_t)e * exp_stride + (uint64_t)row * row_stride,
                              latent + (uint64_t)t * LD, LD);
    if ((threadIdx.x & 31u) == 0u) {
        h_out[(uint64_t)tk * FE + row] = clamp_sqreluf(v, clamp_scale);
    }
}

/* The two nibbles in each byte multiply activations 16 positions apart.
 * On AMD two byte permutes supply all eight magnitudes without loads
 * from a table indexed by a different code in each lane. */
__device__ __forceinline__ float mxfp4_dot8(const uint8_t *q, float4 lo, float4 hi) {
    float2 w[4];
#if defined(__HIP_PLATFORM_AMD__)
    // All eight E2M1 magnitudes have a zero low byte in binary16.
    const uint32_t v = (uint32_t)q[0] | (uint32_t)q[1] << 8 |
                       (uint32_t)q[2] << 16 | (uint32_t)q[3] << 24;
    const uint32_t l = __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, v & 0x07070707u) |
                       ((v & 0x08080808u) << 4);
    const uint32_t h = __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, (v >> 4) & 0x07070707u) |
                       (v & 0x80808080u);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        w[i].x = __half2float(__ushort_as_half(((l >> (i*8)) & 255) << 8));
        w[i].y = __half2float(__ushort_as_half(((h >> (i*8)) & 255) << 8));
    }
#else
#pragma unroll
    for (int i = 0; i < 4; i++) {
        w[i] = make_float2(m5_mxfp4_lut[q[i] & 15u], m5_mxfp4_lut[q[i] >> 4]);
    }
#endif
    return fmaf(lo.x, w[0].x, fmaf(lo.y, w[1].x, fmaf(lo.z, w[2].x, fmaf(lo.w, w[3].x,
           fmaf(hi.x, w[0].y, fmaf(hi.y, w[1].y, fmaf(hi.z, w[2].y, hi.w * w[3].y)))))));
}

/* 15b. Four lanes per 17-byte block. Reuse each activation across two rows. */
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
            const float s = mxfp4_dot8(qp, xlo, xhi);
            a0 = fmaf(d, s, a0);
        }
        if (has1) {
            const uint8_t *b = (const uint8_t *)(row1 + (uint64_t)ib * 17u);
            const uint32_t e8 = (uint32_t)b[0];
            const float d = e8 == 0u ? 0x1p-127f : __uint_as_float(e8 << 23);
            const uint8_t *qp = b + 1u + (it << 2);
            const float s = mxfp4_dot8(qp, xlo, xhi);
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
        const float v = expert_dot<TYPE>(W_dn + (uint64_t)e * exp_stride + (uint64_t)row * row_stride,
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
    void trellis() const {
        const ds4_tq::Matrix w = {W_up, NULL, NULL, exp_stride};
        ds4_tq::mv<false,true><<<grid,128,0,stream>>>(h_out,w,w,latent,top_idx,NULL,LD,FE,K,clamp_scale);
    }
    template<unsigned TYPE> void operator()() const {
        moe_up_sqrelu_kernel<TYPE><<<grid, 128, 0, stream>>>(
            h_out, latent, top_idx, W_up, T, K, LD, FE, row_stride, exp_stride, clamp_scale);
    }
};

struct LaunchMoeDown {
    float *out; const float *h_in; const int32_t *top_idx; const float *top_w; const char *W_dn;
    uint32_t T, K, FE, LD; uint64_t row_stride, exp_stride;
    dim3 grid; cudaStream_t stream;
    void trellis() const {
        const ds4_tq::Matrix w = {W_dn, NULL, NULL, exp_stride};
        ds4_tq::mv<true,true><<<grid,128,0,stream>>>(out,w,w,h_in,top_idx,top_w,FE,LD,K,0);
    }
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
    m5_gpu::embed_replicate_kernel<<<grid, 256, 0, cuda_decode_stream()>>>(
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
    m5_gpu::wr_read_rms_kernel<<<n_tokens, tpb, 0, cuda_decode_stream()>>>(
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
    m5_gpu::wr_write_kernel<<<grid, 256, 0, cuda_decode_stream()>>>(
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
    m5_gpu::rmsnorm_kernel<<<n_tokens, 256, 0, cuda_decode_stream()>>>(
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
    m5_gpu::layernorm_kernel<<<n_tokens, 256, 0, cuda_decode_stream()>>>(
        (float *)out->ptr, (const float *)x->ptr, gw, bw, n_tokens, dim,
        use_dpos ? 0u : dst_row_offset, use_dpos ? m5_gpu::g_m5_d_pos0 : NULL, eps);
    return m5_gpu::ok_launch("Mistral 5 layernorm");
}

extern "C" int ds4_gpu_m5_sqrelu_tensor(ds4_gpu_tensor *x, uint32_t count, float clamp_scale) {
    if (!count) return 1;
    if (!m5_gpu::has_bytes(x, (uint64_t)count * sizeof(float))) return 0;
    m5_gpu::sqrelu_kernel<<<(count + 255u) / 256u, 256, 0, cuda_decode_stream()>>>(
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
        (hist_snap_t0 && !m5_gpu::has_bytes(hist_snap_t0, (uint64_t)(n_tokens-1) * ht * channels * sizeof(float)))) return 0;
    const float *cw = (const float *)m5_gpu::weight_ptr(model_map, model_size, cw_offset, (uint64_t)channels * conv_k * sizeof(float));
    if (!cw) return 0;
    const uint32_t tiles = conv_k == 4 && n_tokens >= 16 && !hist_snap_t0 ? (n_tokens + 7) / 8 : 1;
    m5_gpu::conv1d_silu_kernel<<<dim3((channels + 255u) / 256u, tiles), 256, 0, cuda_decode_stream()>>>(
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
        (S_snap_t0 && !m5_gpu::has_bytes(S_snap_t0, (uint64_t)(n_tokens-1) * v_heads * qk_head_dim * v_head_dim * sizeof(float)))) return 0;
    /* On CUDA the per-head kernel is already as fast for one or two
     * tokens. Keep its reduction order for those short calls. */
    if (
#ifndef __HIP_PLATFORM_AMD__
        n_tokens > 2 && !S_snap_t0 &&
#endif
        qk_heads == v_heads &&
        qk_head_dim == 128 && v_head_dim == 64 && num_householder == 3) {
        m5_gpu::gdp_scan_warp_kernel<<<dim3(16, v_heads), 128, 0, cuda_decode_stream()>>>(
            (float *)o_out->ptr, (float *)S_buf->ptr, S_snap_t0 ? (float *)S_snap_t0->ptr : NULL,
            (const float4 *)q->ptr, (const float4 *)k->ptr, (const float *)v->ptr,
            (const float *)dec_raw->ptr, (const float *)beta_raw->ptr, al, db,
            n_tokens, v_heads, decay_lower_bound);
        return m5_gpu::ok_launch("Mistral 5 gdp_scan_warp");
    }
    /* The fixed dimensions let CUDA keep the recurrent column in
     * registers while storing the original prefix snapshots. */
#ifndef __HIP_PLATFORM_AMD__
    if (S_snap_t0 && qk_head_dim == 128 && v_head_dim == 64 && num_householder == 3 &&
        g_network_tp_rank >= 0 && ds4_gpu_device_is_spark()) {
        m5_gpu::gdp_scan_kernel<true><<<v_heads, v_head_dim, 0, cuda_decode_stream()>>>(
            (float *)o_out->ptr, (float *)S_buf->ptr,
            S_snap_t0 ? (float *)S_snap_t0->ptr : NULL,
            (const float *)q->ptr, (const float *)k->ptr, (const float *)v->ptr,
            (const float *)dec_raw->ptr, (const float *)beta_raw->ptr, al, db,
            n_tokens, qk_heads, v_heads, qk_head_dim, v_head_dim, num_householder, decay_lower_bound);
        return m5_gpu::ok_launch("Mistral 5 TP gdp_scan");
    }
#endif
    m5_gpu::gdp_scan_kernel<false><<<v_heads, v_head_dim, 0, cuda_decode_stream()>>>(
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
    m5_gpu::gdp_gated_rms_kernel<<<grid, 256, 0, cuda_decode_stream()>>>(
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
    m5_gpu::kv_store_kernel<<<grid, 256, 0, cuda_decode_stream()>>>(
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
    if (!m5_gpu::g_m5_d_pos0 && max_seq <= top_k) return 1;
    bool tiled = !m5_gpu::tp_verify && n_tokens >= 8;
#ifndef __HIP_PLATFORM_AMD__
    /* Once the context exceeds top_k, transposing the keys also pays
     * off for a single Flash query. Each dot still walks d in order. */
    if (g_network_tp_rank >= 0 && idx_heads == 8 && ds4_gpu_device_is_spark()) tiled = true;
#endif
    if (!m5_gpu::g_m5_d_pos0 && tiled && idx_head_dim == 128 && (idx_heads == 4 || idx_heads == 8)) {
        const uint32_t cols = (max_seq + 31u) / 32u;
        if (idx_heads == 4) {
            const dim3 tiles(cols, (n_tokens + 31u) / 32u);
            m5_gpu::dsa_scores_prefill<4, 4><<<tiles, 256, 0, cuda_decode_stream()>>>(
                (float *)scores->ptr, (const float *)qi->ptr, (const float *)wi->ptr,
                (const float *)idx_k->ptr, n_tokens, pos0, top_k, stride);
        } else {
            /* On CUDA the eight-head product uses fewer registers and
             * runs faster with just one query per warp. */
#ifdef __HIP_PLATFORM_AMD__
            constexpr unsigned R = 4;
#else
            constexpr unsigned R = 1;
#endif
            const dim3 tiles(cols, (n_tokens + 8*R - 1) / (8*R));
            m5_gpu::dsa_scores_prefill<8, R><<<tiles, 256, 0, cuda_decode_stream()>>>(
                (float *)scores->ptr, (const float *)qi->ptr, (const float *)wi->ptr,
                (const float *)idx_k->ptr, n_tokens, pos0, top_k, stride);
        }
    } else {
        const uint32_t span = m5_gpu::g_m5_d_pos0 ? stride : max_seq;
        const uint32_t bx = ((span + 255u) / 256u) < 64u ? ((span + 255u) / 256u) : 64u;
        const dim3 grid(bx ? bx : 1u, n_tokens);
        m5_gpu::dsa_scores_kernel<<<grid, 256, 0, cuda_decode_stream()>>>(
            (float *)scores->ptr, (const float *)qi->ptr, (const float *)wi->ptr, (const float *)idx_k->ptr,
            n_tokens, pos0, m5_gpu::g_m5_d_pos0, idx_heads, idx_head_dim, top_k, stride);
    }
    if (!m5_gpu::ok_launch("Mistral 5 dsa_scores")) return 0;
    m5_gpu::dsa_topk_kernel<<<n_tokens, 256, 0, cuda_decode_stream()>>>(
        (int32_t *)sel->ptr, (float *)scores->ptr, n_tokens, pos0, m5_gpu::g_m5_d_pos0, top_k, stride);
    return m5_gpu::ok_launch("Mistral 5 dsa_topk");
}

extern "C" int ds4_gpu_m5_attn_nope_mqa_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *scratch, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *kv_k, const ds4_gpu_tensor *kv_v, const ds4_gpu_tensor *sel,
        uint32_t n_tokens, uint32_t pos0, uint32_t n_heads, uint32_t n_kv_heads,
        uint32_t head_dim, uint32_t dsa_top_k) {
    if (!n_tokens || !n_heads || !n_kv_heads || !head_dim || head_dim > 256u) return 0;
    if (!m5_gpu::has_bytes(out, (uint64_t)n_tokens * n_heads * head_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(q, (uint64_t)n_tokens * n_heads * head_dim * sizeof(float))) return 0;
    const bool paired = head_dim == 256 && n_kv_heads == 1 && n_heads % 2 == 0 && n_tokens >= 32;
    const unsigned parts = 8;
    /* Keep the same reduction tree for decode and speculative verification. */
    const bool split = head_dim == 256 && (n_tokens <= 4 || m5_gpu::tp_verify) &&
        m5_gpu::has_bytes(scratch, (uint64_t)n_tokens * n_heads * parts * 258 * sizeof(float));
    unsigned group = paired && !split ? 2 : 1;
#ifndef __HIP_PLATFORM_AMD__
    /* The common one-to-four-row batches already use split attention
     * without the wider TP verification flag. Share their KV loads too. */
    if ((group == 2 || split) && n_kv_heads == 1 && n_heads % 4 == 0 &&
        !m5_gpu::g_m5_d_pos0 && g_network_tp_rank >= 0 && ds4_gpu_device_is_spark()) group = 4;
#endif
    const dim3 grid(n_heads / group, n_tokens, split ? parts : 1);
#define M5_ATTN(H) m5_gpu::attn_nope_mqa_kernel<H><<<grid, head_dim, 0, cuda_decode_stream()>>>( \
        (float *)(split ? scratch : out)->ptr, (const float *)q->ptr, (const float *)kv_k->ptr, (const float *)kv_v->ptr, \
        sel ? (const int32_t *)sel->ptr : NULL, \
        n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, head_dim, dsa_top_k)
#ifndef __HIP_PLATFORM_AMD__
    if (group == 4) M5_ATTN(4);
    else
#endif
    if (group == 2) M5_ATTN(2);
    else M5_ATTN(1);
#undef M5_ATTN
    if (split) {
        if (!m5_gpu::ok_launch("Mistral 5 attn partitions")) return 0;
        m5_gpu::attn_merge_kernel<<<n_heads*n_tokens, 256, 0, cuda_decode_stream()>>>(
            (float *)out->ptr, (const float *)scratch->ptr);
    }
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
    m5_gpu::moe_router_kernel<<<n_tokens, 256, 0, cuda_decode_stream()>>>(
        (int32_t *)top_idx->ptr, (float *)top_w->ptr, (const float *)logits->ptr, bias,
        n_tokens, n_experts, top_k, bias_logit, routed_scale);
    return m5_gpu::ok_launch("Mistral 5 moe_router");
}

/* The packed MMQ entry points belong to the NVIDIA backend. HIP uses
 * the vectorized MXFP4 kernels below for both resident and streamed rows. */
#ifndef __HIP_PLATFORM_AMD__
static int m5_try_mxfp4_mmq_up(
        float *h_out, const float *latent, const int32_t *ids, const void *W,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        uint32_t latent_dim, uint32_t ff_exp, float clamp_scale, uint32_t max_rows = 0) {
    if (g_quality_mode || (latent_dim % 256u) != 0u || !cuda_use_mxfp4_mmq()) return 0;
    const cudaStream_t stream = cuda_decode_stream();
    int rc = -1;
    if (n_tokens <= 8u) {
        rc = ds4_mmq_mxfp4_moe_vec(W, latent, ids, h_out,
                (int)ff_exp, (int)latent_dim, (int)n_tokens, (int)n_experts, (int)top_k, stream);
    } else if (g_network_tp_rank < 0) {
        rc = ds4_mmq_mxfp4_moe_bounded(W, latent, ids, h_out,
                (int)ff_exp, (int)latent_dim, (int)n_tokens, (int)n_experts, (int)top_k,
                (int)(max_rows ? max_rows : n_tokens), stream);
    }
    if (rc != 0) return 0;
    const uint32_t cnt = n_tokens * top_k * ff_exp;
    m5_gpu::sqrelu_kernel<<<(cnt + 255u) / 256u, 256, 0, stream>>>(h_out, cnt, clamp_scale);
    return m5_gpu::ok_launch("Mistral 5 moe_up_mmq_sqrelu") ? 1 : -1;
}

static int m5_try_mxfp4_mmq_down(
        float *out, const float *h_in, const int32_t *ids, const float *top_w, const void *W,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        uint32_t ff_exp, uint32_t latent_dim, uint32_t max_rows = 0) {
    if (g_quality_mode || (ff_exp % 256u) != 0u || !cuda_use_mxfp4_mmq()) return 0;
    const cudaStream_t stream = cuda_decode_stream();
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
    if (g_network_tp_rank < 0) {
        if (scratch && ds4_mmq_mxfp4_moe_bounded(W, h_in, ids, scratch,
                (int)latent_dim, (int)ff_exp, (int)(n_tokens * top_k), (int)n_experts, 1,
                (int)(max_rows ? max_rows : n_tokens), stream) == 0) {
            m5_gpu::moe_down_weighted_sum_kernel<<<dim3((latent_dim + 255u) / 256u, n_tokens), 256, 0, stream>>>(
                out, scratch, ids, top_w, n_tokens, top_k, latent_dim);
            return m5_gpu::ok_launch("Mistral 5 moe_down_mmq_sum") ? 1 : -1;
        }
    }
    return 0;
}
#endif

#ifndef __HIP_PLATFORM_AMD__
static unsigned *m5_up_order(const void *weights) {
    const auto it = g_m5_up_order.find(weights);
    return it == g_m5_up_order.end() ? NULL : it->second;
}

static bool m5_up_compact(unsigned *weights, unsigned rows, bool pack) {
    if (pack) {
        unsigned *order = NULL;
        const cudaError_t err = cudaMalloc(&order, rows);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            return true;
        }
        if (err != cudaSuccess) return false;
        g_m5_up_order[weights] = order;
        if (cudaMemset(order, 0, sizeof(unsigned)) != cudaSuccess) return false;
        m5_gpu::tp_sample_up<<<32,128>>>(order, weights, rows);
        unsigned zeros = 0;
        if (cudaMemcpy(&zeros, order, sizeof(zeros), cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        if (zeros >= 4096 / 5) {
            m5_gpu::tp_compact_up<true><<<rows/32,128>>>(weights, (uint8_t *)order);
            return m5_gpu::ok_launch("Mistral 5 Q2_K sparse up");
        }
    } else if (unsigned *order = m5_up_order(weights)) {
        m5_gpu::tp_compact_up<false><<<rows/32,128>>>(weights, (uint8_t *)order);
        if (!m5_gpu::ok_launch("Mistral 5 Q2_K restore up")) return false;
    }
    if (unsigned *order = m5_up_order(weights)) {
        g_m5_up_order.erase(weights);
        return cudaFree(order) == cudaSuccess;
    }
    return true;
}

/* Only the CUDA cache allocation may be transformed. Never write into a
 * registered, borrowed or file-backed mapping. Resolve the entire list
 * before changing the first layer. Unbind reverses the transformation. */
extern "C" int ds4_gpu_m5_tp_q2_layout(const void *map, uint64_t size,
        const uint64_t *offsets, uint32_t count, uint32_t ne, uint32_t latent, uint32_t width, bool pack) {
    if (!map || !offsets || !count || count % 2 || !ne || ne > 512 || !latent || !width ||
        latent % 256 || width % 256 || latent > 8192 || width > 8192 || g_n_gpus > 1) return 0;
    const uint64_t bytes = (uint64_t)ne * width * (latent / 256 * 84);
    std::vector<char *> targets;
    for (unsigned i = 0; i < count; ++i) {
        const uint64_t off = offsets[i];
        if (off > size || bytes > size-off) return 0;
        char *dst = NULL;
        for (const cuda_model_range &r : g_model_ranges) {
            if (r.host_base != map || off < r.offset || off + bytes > r.offset + r.bytes) continue;
            if (r.host_registered || r.borrowed || !r.device_ptr) return 0;
            dst = r.device_ptr + (off-r.offset);
            break;
        }
        if (!dst || (uintptr_t)dst % 8 || dst != m5_gpu::weight_ptr(map, size, off, bytes)) return 0;
        for (unsigned j = 0; j < i; ++j)
            if (off < offsets[j]+bytes && offsets[j] < off+bytes) return 0;
        targets.push_back(dst);
    }
    for (unsigned i = 0; i < count; ++i) {
        const unsigned blocks = (i % 2 ? width : latent) / 256;
        const unsigned tiles = ne * (i % 2 ? latent : width) / 4;
        const unsigned shared = 4 * blocks * 84;
        unsigned *dst = (unsigned *)targets[i];
        const bool compact = !(i%2) && latent == 1536;
        if (compact && pack && !m5_up_compact(dst, ne*width, true)) return -1;
        if (pack) m5_gpu::tp_q2_layout<true><<<tiles,128,shared>>>(dst, blocks);
        else m5_gpu::tp_q2_layout<false><<<tiles,128,shared>>>(dst, blocks);
        if (!m5_gpu::ok_launch("Mistral 5 Q2_K layout")) return -1;
        if (compact && !pack && !m5_up_compact(dst, ne*width, false)) return -1;
    }
    return cuda_ok(cudaDeviceSynchronize(), "Mistral 5 Q2_K layout") ? 1 : -1;
}

extern "C" int ds4_gpu_m5_tp_q2_decode(
        ds4_gpu_tensor *out, ds4_gpu_tensor *hidden, ds4_gpu_tensor *partial,
        ds4_gpu_tensor *groups, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *ids, const ds4_gpu_tensor *weights,
        const void *map, uint64_t size, uint64_t up, uint64_t down,
        uint32_t ne, uint32_t tokens, uint32_t top_k,
        uint32_t latent, uint32_t width, float clamp, bool tiled) {
    const uint64_t pairs = (uint64_t)tokens * top_k;
    if (!ne || !tokens || tokens > 16 || !top_k || pairs > 256 ||
        !latent || latent % 256 || !width || width % 256 ||
        pairs * latent > UINT32_MAX || pairs * width > UINT32_MAX ||
        !m5_gpu::has_bytes(out, (uint64_t)tokens * latent * 4) ||
        !m5_gpu::has_bytes(hidden, pairs * width * 4) ||
        !m5_gpu::has_bytes(partial, pairs * latent * 4) ||
        !m5_gpu::has_bytes(groups, pairs * sizeof(m5_gpu::tp_group)) ||
        !m5_gpu::has_bytes(x, (uint64_t)tokens * latent * 4) ||
        !m5_gpu::has_bytes(ids, pairs * 4) || !m5_gpu::has_bytes(weights, pairs * 4)) return 0;
    const uint64_t bytes = (uint64_t)ne * width * (latent / 256 * 84);
    const char *wu = m5_gpu::weight_ptr(map, size, up, bytes);
    const char *wd = m5_gpu::weight_ptr(map, size, down, bytes);
    if (!wu || !wd) return 0;
    cudaStream_t stream = cuda_decode_stream();
    const int *idx = (const int *)ids->ptr;
    m5_gpu::tp_group *list = (m5_gpu::tp_group *)groups->ptr;
    float *h = (float *)hidden->ptr, *part = (float *)partial->ptr;
    const unsigned blocks = tokens == 1 ? pairs : (pairs + 2) / 3;
    /* Long blocks often hit the same expert more than four times.
     * Keep the lower register count for short blocks. */
    const bool wide = tiled && tokens >= 8;
    m5_gpu::tp_decode_groups<<<1,pairs > 128 ? 256 : 128,0,stream>>>(list, idx, pairs, wide ? 6 : 4);
    if (tiled) {
        const auto launch = [&](auto limit) {
            constexpr int N = decltype(limit)::value;
            if (const unsigned *order = m5_up_order(wu))
                m5_gpu::tp_decode_rows<true,true,true,N><<<dim3(width/8, blocks),64,0,stream>>>(
                    h, (const float *)x->ptr, list, idx, wu, latent, width, top_k, clamp, pairs, order);
            else
                m5_gpu::tp_decode_rows<true,true,false,N><<<dim3(width/8, blocks),64,0,stream>>>(
                    h, (const float *)x->ptr, list, idx, wu, latent, width, top_k, clamp, pairs);
            m5_gpu::tp_decode_rows<false,true,false,N><<<dim3(latent/8, blocks),64,0,stream>>>(
                part, h, list, idx, wd, width, latent, top_k, 0, pairs);
        };
        if (wide) launch(std::integral_constant<int,6>{});
        else launch(std::integral_constant<int,4>{});
    } else {
        m5_gpu::tp_decode_rows<true,false><<<dim3(width/8, blocks),64,0,stream>>>(
            h, (const float *)x->ptr, list, idx, wu, latent, width, top_k, clamp, pairs);
        m5_gpu::tp_decode_rows<false,false><<<dim3(latent/8, blocks),64,0,stream>>>(
            part, h, list, idx, wd, width, latent, top_k, 0, pairs);
    }
    /* Restore the exact route order, skipping the peer's slots. */
    m5_gpu::moe_down_weighted_sum_kernel<<<dim3(latent/256, tokens),256,0,stream>>>(
        (float *)out->ptr, part, idx, (const float *)weights->ptr, tokens, top_k, latent);
    return m5_gpu::ok_launch("Mistral 5 Q2_K TP decode");
}

/* Keep groups of four contiguous across both projections. The partial
 * buffer is idle until the down product, so it doubles as packed input. */
extern "C" int ds4_gpu_m5_tp_q2_prompt(ds4_gpu_tensor *partial, ds4_gpu_tensor *hidden,
        const ds4_gpu_tensor *x, const ds4_gpu_tensor *lists, ds4_gpu_tensor *counts,
        const void *map, uint64_t size, uint64_t up, uint64_t down, uint32_t ne,
        uint32_t tokens, uint32_t top_k, uint32_t latent, uint32_t width, float clamp) {
    const uint64_t pairs = (uint64_t)tokens * top_k, padded = pairs + 3u*ne;
    if (!ne || ne > 512 || !tokens || !top_k || !latent || !width || latent % 256 || width % 256 ||
        padded > UINT32_MAX / latent || padded > UINT32_MAX / width ||
        !m5_gpu::has_bytes(x, (uint64_t)tokens * latent * 4) ||
        !m5_gpu::has_bytes(lists, (uint64_t)ne * tokens * 4) ||
        !m5_gpu::has_bytes(counts, (uint64_t)ne * 8) ||
        !m5_gpu::has_bytes(partial, padded * latent * 4) ||
        !m5_gpu::has_bytes(hidden, padded * width * 4)) return 0;
    const uint64_t bytes = (uint64_t)ne * width * (latent / 256 * 84);
    const char *wu = m5_gpu::weight_ptr(map, size, up, bytes);
    const char *wd = m5_gpu::weight_ptr(map, size, down, bytes);
    if (!wu || !wd) return 0;
    cudaStream_t stream = cuda_decode_stream();
    int *n = (int *)counts->ptr;
    const int *list = (const int *)lists->ptr;
    float *h = (float *)hidden->ptr, *part = (float *)partial->ptr;
    m5_gpu::tp_prompt_offsets<<<ne,32,0,stream>>>(n);
    m5_gpu::tp_prompt_inputs<<<dim3(8,ne),256,0,stream>>>(
        (float4 *)part, (const float *)x->ptr, list, n, tokens, top_k, latent);
    m5_gpu::tp_q2_tiled_rows<true,true><<<dim3(width/16,ne),128,0,stream>>>(
        h, part, list, n, wu, tokens, top_k, latent, width, clamp, m5_up_order(wu));
    /* Nonlocal routes must contribute zero to the original top-k sum. */
    if (!cuda_ok(cudaMemsetAsync(part, 0, pairs * latent * 4, stream), "Mistral 5 Q2_K partials")) return 0;
    m5_gpu::tp_q2_tiled_rows<false,true><<<dim3(latent/16,ne),128,0,stream>>>(
        part, h, list, n, wd, tokens, top_k, width, latent, 0);
    return m5_gpu::ok_launch("Mistral 5 Q2_K TP prompt");
}

extern "C" int ds4_gpu_m5_tp_q2_rows(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts,
        const void *map, uint64_t size, uint64_t offset,
        uint32_t ne, uint32_t tokens, uint32_t top_k,
        uint32_t cols, uint32_t rows, bool up, float clamp, bool tiled) {
    const uint64_t pairs = (uint64_t)tokens * top_k;
    if (!ne || ne > 512 || !tokens || !top_k || !cols || cols % 256 || !rows || rows % 4 ||
        pairs > UINT32_MAX / cols ||
        !m5_gpu::has_bytes(x, (up ? tokens : pairs) * cols * 4) ||
        !m5_gpu::has_bytes(lists, (uint64_t)ne * tokens * 4) ||
        !m5_gpu::has_bytes(counts, (uint64_t)ne * 4) ||
        !m5_gpu::has_bytes(out, pairs * rows * 4)) return 0;
    const uint64_t bytes = (uint64_t)ne * rows * (cols / 256 * 84);
    const char *w = m5_gpu::weight_ptr(map, size, offset, bytes);
    if (!w) return 0;
    if (tiled) {
        if (rows % 8) return 0;
        const dim3 grid((rows + 15) / 16, ne);
        if (up) m5_gpu::tp_q2_tiled_rows<true><<<grid,128,0,cuda_decode_stream()>>>(
            (float *)out->ptr, (const float *)x->ptr, (const int *)lists->ptr,
            (const int *)counts->ptr, w, tokens, top_k, cols, rows, clamp, m5_up_order(w));
        else m5_gpu::tp_q2_tiled_rows<false><<<grid,128,0,cuda_decode_stream()>>>(
            (float *)out->ptr, (const float *)x->ptr, (const int *)lists->ptr,
            (const int *)counts->ptr, w, tokens, top_k, cols, rows, clamp);
        return m5_gpu::ok_launch("Mistral 5 Q2_K TP tiled prompt");
    }
    const dim3 grid(rows / 4, ne, tokens >= 512 ? 3 : 1);
    m5_gpu::tp_q2_rows<<<grid,128,0,cuda_decode_stream()>>>(
        (float *)out->ptr, (const float *)x->ptr, (const int *)lists->ptr,
        (const int *)counts->ptr, w, tokens, top_k, cols, rows, up, clamp);
    return m5_gpu::ok_launch("Mistral 5 Q2_K TP grouped rows");
}
#endif

extern "C" int ds4_gpu_m5_expert_mm_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts,
        const ds4_gpu_tensor *ids, const ds4_gpu_tensor *pool,
        const void *map, uint64_t size, uint64_t offset, uint32_t type,
        uint32_t n_weights, uint32_t ne, uint32_t tokens, uint32_t top_k,
        uint32_t cols, uint32_t rows, bool up, float clamp) {
    const uint64_t stride = m5_gpu::expert_row_bytes(type, cols);
    const uint64_t bytes = (uint64_t)n_weights * rows * stride;
    const uint64_t pairs = (uint64_t)tokens * top_k;
    if (!stride || !tokens || !top_k || !ne || cols % 128 || rows % 64 ||
        !m5_gpu::has_bytes(x, (up ? tokens : pairs) * cols * 4) ||
        !m5_gpu::has_bytes(lists, (uint64_t)ne * tokens * 4) ||
        !m5_gpu::has_bytes(counts, (uint64_t)ne * 4) ||
        !m5_gpu::has_bytes(ids, pairs * 4) || (pool && !m5_gpu::has_bytes(pool, bytes)) ||
        !m5_gpu::has_bytes(out, pairs * rows * 4)) return 0;
    const char *w = pool ? (const char *)pool->ptr : m5_gpu::weight_ptr(map, size, offset, bytes);
    if (!w) return 0;
    if (type == 128 || type == 129) {
        if (up != (type == 128) || rows%64 || cols%256) return 0;
        const ds4_tq::Matrix matrix = {w, NULL, NULL, stride*rows};
        if (g_quality_mode) {
            /* The grouped caller reduces weighted rows itself. Produce one
             * full-precision result per pair, even for the down projection. */
            if (pairs > 65535) return 0;
            const dim3 grid(rows/4, (unsigned)pairs);
            auto dst = (float *)out->ptr;
            auto src = (const float *)x->ptr;
            auto selected = (const int *)ids->ptr;
            if (up) ds4_tq::mv<false,true><<<grid,128,0,cuda_decode_stream()>>>(
                dst,matrix,matrix,src,selected,NULL,cols,rows,top_k,clamp);
            else ds4_tq::mv<true,true><<<grid,128,0,cuda_decode_stream()>>>(
                dst,matrix,matrix,src,selected,NULL,cols,rows,1,0);
            return m5_gpu::ok_launch("Mistral 5 trellis float experts");
        }
        const dim3 tiles(rows/64, ne, tokens >= 2048 ? 4 : tokens >= 512 ? 2 : 1);
        const int *slots = pool ? (const int *)ids->ptr : NULL;
#define M5_TRELLIS(PASS, N) ds4_tq::mm<ds4_tq::PASS,N><<<tiles,128,0,cuda_decode_stream()>>>( \
        (float *)out->ptr, matrix, (const float *)x->ptr, NULL, NULL, (const int *)counts->ptr, \
        (const int *)lists->ptr, tokens, cols, rows, top_k, clamp, slots)
        if (pairs >= 24u * ne) {
            if (up) M5_TRELLIS(SqUp,32);
            else M5_TRELLIS(Down,32);
        } else {
            if (up) M5_TRELLIS(SqUp,16);
            else M5_TRELLIS(Down,16);
        }
#undef M5_TRELLIS
        return m5_gpu::ok_launch("Mistral 5 trellis experts");
    }
#ifdef __HIP_PLATFORM_AMD__
    if (type == 39 && ds4_rocm_is_gfx1151() && !g_quality_mode) {
        const dim3 tiles(rows / 64, ne, tokens >= 2048 ? 4 : tokens >= 512 ? 2 : 1);
        m5_gpu::expert_mx_wmma<<<tiles, 128, 0, cuda_decode_stream()>>>(
            (float *)out->ptr, (const float *)x->ptr, (const int *)lists->ptr, (const int *)counts->ptr,
            pool ? (const int *)ids->ptr : NULL, w, tokens, top_k, cols, rows, stride, up, clamp);
        return m5_gpu::ok_launch("Mistral 5 expert MXFP4 WMMA");
    }
#else
    /* For mixed MXFP4/Q2_K use the usual CUDA MXFP4 product for up.
     * The grouped float product handles down and --quality. */
    if (type == 39 && up) {
        const int rc = m5_try_mxfp4_mmq_up((float *)out->ptr, (const float *)x->ptr,
                (const int32_t *)ids->ptr, w, tokens, n_weights, top_k, cols, rows, clamp);
        if (rc) return rc > 0;
    }
#endif
    /* The 16-route tile amortizes unpacking over more tokens, but
     * spends most of its time on padding when the lists are short. */
#ifdef __HIP_PLATFORM_AMD__
    const bool small = pairs < 16u * ne;
#else
    const bool small = pairs < 6u * ne;
#endif
    const dim3 grid = small ? dim3(rows / 4, ne, tokens >= 512 ? 3 : 1)
                            : dim3(rows / 64, ne, tokens >= 2048 ? 4 : tokens >= 512 ? 2 : 1);
#define M5_PRODUCT(kernel, Q) m5_gpu::kernel<Q><<<grid, 128, 0, cuda_decode_stream()>>>( \
        (float *)out->ptr, (const float *)x->ptr, (const int *)lists->ptr, (const int *)counts->ptr, \
        pool ? (const int *)ids->ptr : NULL, w, tokens, top_k, cols, rows, stride, up, clamp)
#define M5_MM(Q) do { \
        if (small) M5_PRODUCT(expert_mm_small, Q); \
        else M5_PRODUCT(expert_mm_kernel, Q); \
    } while (0)
    if (type == 10) M5_MM(10);
    else if (type == 16) M5_MM(16);
    else if (type == 39) M5_MM(39);
    else return 0;
#undef M5_MM
#undef M5_PRODUCT
    return m5_gpu::ok_launch("Mistral 5 expert_mm");
}

extern "C" int ds4_gpu_m5_moe_experts_up_sqrelu_tensor(
        ds4_gpu_tensor *h_out, const ds4_gpu_tensor *latent, const ds4_gpu_tensor *top_idx,
        const void *model_map, uint64_t model_size, uint64_t w_up_offset, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        uint32_t latent_dim, uint32_t ff_exp, float clamp_scale) {
    const uint64_t row_stride = m5_gpu::expert_row_bytes(weight_type, latent_dim);
    if (!row_stride || !n_tokens || !n_experts || !top_k || !ff_exp) return 0;
    const uint64_t exp_stride = (uint64_t)ff_exp * row_stride;
    const char *W = m5_gpu::weight_ptr(model_map, model_size, w_up_offset, (uint64_t)n_experts * exp_stride);
    if (!W) return 0;
#ifndef __HIP_PLATFORM_AMD__
    if (weight_type == 39u) {
        const int mmq_rc = m5_try_mxfp4_mmq_up((float *)h_out->ptr, (const float *)latent->ptr,
                (const int32_t *)top_idx->ptr, W, n_tokens, n_experts, top_k, latent_dim, ff_exp, clamp_scale);
        if (mmq_rc != 0) return mmq_rc > 0 ? 1 : 0;
    }
#endif
    if (weight_type == 39u && (latent_dim & 31u) == 0u) {
        m5_gpu::moe_up_sqrelu_mxfp4_kernel<<<dim3((ff_exp + 7u) / 8u, n_tokens * top_k), 128, 0, cuda_decode_stream()>>>(
            (float *)h_out->ptr, (const float *)latent->ptr, (const int32_t *)top_idx->ptr, W,
            n_tokens, top_k, latent_dim, ff_exp, row_stride, exp_stride, clamp_scale);
        return m5_gpu::ok_launch("Mistral 5 moe_up_mxfp4");
    }
    const m5_gpu::LaunchMoeUp fn{
        (float *)h_out->ptr, (const float *)latent->ptr, (const int32_t *)top_idx->ptr, W,
        n_tokens, top_k, latent_dim, ff_exp, row_stride, exp_stride, clamp_scale,
        dim3((ff_exp + 3u) / 4u, n_tokens * top_k), cuda_decode_stream()
    };
    if (weight_type == 128) { fn.trellis(); return m5_gpu::ok_launch("Mistral 5 TQ2 up"); }
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 moe_up");
}

extern "C" int ds4_gpu_m5_moe_experts_up_sqrelu_buf_tensor(
        ds4_gpu_tensor *h_out, const ds4_gpu_tensor *latent, const ds4_gpu_tensor *slot_idx,
        const ds4_gpu_tensor *w_up_pool, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_slots, uint32_t top_k, uint32_t max_rows,
        uint32_t latent_dim, uint32_t ff_exp, float clamp_scale) {
    const uint64_t row_stride = m5_gpu::expert_row_bytes(weight_type, latent_dim);
    if (!row_stride || !n_tokens || !n_slots || !top_k || !ff_exp) return 0;
    const uint64_t exp_stride = (uint64_t)ff_exp * row_stride;
    if (!m5_gpu::has_bytes(w_up_pool, (uint64_t)n_slots * exp_stride)) return 0;
#ifndef __HIP_PLATFORM_AMD__
    if (weight_type == 39u) {
        const int mmq_rc = m5_try_mxfp4_mmq_up((float *)h_out->ptr, (const float *)latent->ptr,
                (const int32_t *)slot_idx->ptr, w_up_pool->ptr, n_tokens, n_slots, top_k, latent_dim, ff_exp, clamp_scale, max_rows);
        if (mmq_rc != 0) return mmq_rc > 0 ? 1 : 0;
    }
#endif
    if (weight_type == 39u && (latent_dim & 31u) == 0u) {
        m5_gpu::moe_up_sqrelu_mxfp4_kernel<<<dim3((ff_exp + 7u) / 8u, n_tokens * top_k), 128, 0, cuda_decode_stream()>>>(
            (float *)h_out->ptr, (const float *)latent->ptr, (const int32_t *)slot_idx->ptr,
            (const char *)w_up_pool->ptr,
            n_tokens, top_k, latent_dim, ff_exp, row_stride, exp_stride, clamp_scale);
        return m5_gpu::ok_launch("Mistral 5 moe_up_buf_mxfp4");
    }
    const m5_gpu::LaunchMoeUp fn{
        (float *)h_out->ptr, (const float *)latent->ptr, (const int32_t *)slot_idx->ptr,
        (const char *)w_up_pool->ptr,
        n_tokens, top_k, latent_dim, ff_exp, row_stride, exp_stride, clamp_scale,
        dim3((ff_exp + 3u) / 4u, n_tokens * top_k), cuda_decode_stream()
    };
    if (weight_type == 128) { fn.trellis(); return m5_gpu::ok_launch("Mistral 5 TQ2 up"); }
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 moe_up_buf");
}

extern "C" int ds4_gpu_m5_moe_experts_down_accum_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *h_in,
        const ds4_gpu_tensor *top_idx, const ds4_gpu_tensor *top_w,
        const void *model_map, uint64_t model_size, uint64_t w_dn_offset, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_experts, uint32_t top_k,
        uint32_t ff_exp, uint32_t latent_dim) {
    const uint64_t row_stride = m5_gpu::expert_row_bytes(weight_type, ff_exp);
    if (!row_stride || !n_tokens || !n_experts || !top_k || !latent_dim) return 0;
    const uint64_t exp_stride = (uint64_t)latent_dim * row_stride;
    const char *W = m5_gpu::weight_ptr(model_map, model_size, w_dn_offset, (uint64_t)n_experts * exp_stride);
    if (!W) return 0;
#ifndef __HIP_PLATFORM_AMD__
    if (weight_type == 39u) {
        const int mmq_rc = m5_try_mxfp4_mmq_down((float *)out->ptr, (const float *)h_in->ptr,
                (const int32_t *)top_idx->ptr, (const float *)top_w->ptr, W,
                n_tokens, n_experts, top_k, ff_exp, latent_dim);
        if (mmq_rc != 0) return mmq_rc > 0 ? 1 : 0;
    }
#endif
    if (weight_type == 39u && (ff_exp & 31u) == 0u) {
        m5_gpu::moe_down_accum_mxfp4_kernel<<<dim3((latent_dim + 1u) / 2u, n_tokens), 128, 0, cuda_decode_stream()>>>(
            (float *)out->ptr, (const float *)h_in->ptr, (const int32_t *)top_idx->ptr,
            (const float *)top_w->ptr, W, n_tokens, top_k, ff_exp, latent_dim, row_stride, exp_stride);
        return m5_gpu::ok_launch("Mistral 5 moe_down_mxfp4");
    }
    const m5_gpu::LaunchMoeDown fn{
        (float *)out->ptr, (const float *)h_in->ptr, (const int32_t *)top_idx->ptr,
        (const float *)top_w->ptr, W,
        n_tokens, top_k, ff_exp, latent_dim, row_stride, exp_stride,
        dim3((latent_dim + 3u) / 4u, n_tokens), cuda_decode_stream()
    };
    if (weight_type == 129) { fn.trellis(); return m5_gpu::ok_launch("Mistral 5 TQ2_5 down"); }
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 moe_down");
}

extern "C" int ds4_gpu_m5_moe_experts_down_accum_buf_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *h_in,
        const ds4_gpu_tensor *slot_idx, const ds4_gpu_tensor *top_w,
        const ds4_gpu_tensor *w_dn_pool, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_slots, uint32_t top_k, uint32_t max_rows,
        uint32_t ff_exp, uint32_t latent_dim) {
    const uint64_t row_stride = m5_gpu::expert_row_bytes(weight_type, ff_exp);
    if (!row_stride || !n_tokens || !n_slots || !top_k || !latent_dim) return 0;
    const uint64_t exp_stride = (uint64_t)latent_dim * row_stride;
    if (!m5_gpu::has_bytes(w_dn_pool, (uint64_t)n_slots * exp_stride)) return 0;
#ifndef __HIP_PLATFORM_AMD__
    if (weight_type == 39u) {
        const int mmq_rc = m5_try_mxfp4_mmq_down((float *)out->ptr, (const float *)h_in->ptr,
                (const int32_t *)slot_idx->ptr, (const float *)top_w->ptr, w_dn_pool->ptr,
                n_tokens, n_slots, top_k, ff_exp, latent_dim, max_rows);
        if (mmq_rc != 0) return mmq_rc > 0 ? 1 : 0;
    }
#endif
    if (weight_type == 39u && (ff_exp & 31u) == 0u) {
        m5_gpu::moe_down_accum_mxfp4_kernel<<<dim3((latent_dim + 1u) / 2u, n_tokens), 128, 0, cuda_decode_stream()>>>(
            (float *)out->ptr, (const float *)h_in->ptr, (const int32_t *)slot_idx->ptr,
            (const float *)top_w->ptr, (const char *)w_dn_pool->ptr,
            n_tokens, top_k, ff_exp, latent_dim, row_stride, exp_stride);
        return m5_gpu::ok_launch("Mistral 5 moe_down_buf_mxfp4");
    }
    const m5_gpu::LaunchMoeDown fn{
        (float *)out->ptr, (const float *)h_in->ptr, (const int32_t *)slot_idx->ptr,
        (const float *)top_w->ptr, (const char *)w_dn_pool->ptr,
        n_tokens, top_k, ff_exp, latent_dim, row_stride, exp_stride,
        dim3((latent_dim + 3u) / 4u, n_tokens), cuda_decode_stream()
    };
    if (weight_type == 129) { fn.trellis(); return m5_gpu::ok_launch("Mistral 5 TQ2_5 down"); }
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 moe_down_buf");
}

#ifndef __HIP_PLATFORM_AMD__
/* Keep the decode reduction order for the longer TP blocks without
 * changing dispatch for a short prompt of the same size. */
extern "C" void ds4_gpu_m5_tp_verify(int active) {
    m5_gpu::tp_verify = active;
}

extern "C" int ds4_gpu_m5_project_q8_tensor(
        ds4_gpu_tensor *const *out, const ds4_gpu_tensor *x,
        const void *map, uint64_t size, const uint64_t *offsets, const uint32_t *rows,
        uint32_t count, uint32_t tokens, uint32_t cols) {
    if (g_quality_mode || g_q8_dequant_gemm_enabled || (tokens > 8 && tokens != 16) ||
        cols % 256 || !cuda_use_mxfp4_mmq()) return 0;
    if (count > 6 || !count || !cols || !tokens ||
        !m5_gpu::has_bytes(x, (uint64_t)tokens * cols * sizeof(float))) return -1;
    ds4_mmq_projection proj[6] = {};
    for (unsigned i = 0; i < count; i++) {
        if (!m5_gpu::has_bytes(out[i], (uint64_t)tokens * rows[i] * sizeof(float))) return -1;
        proj[i].w = m5_gpu::weight_ptr(map, size, offsets[i], (uint64_t)rows[i] * (cols/32) * 34);
        if (!proj[i].w || !rows[i]) return -1;
        proj[i].out = (float *)out[i]->ptr;
        proj[i].rows = rows[i];
        if (!m5_q8_pack(&proj[i], cols)) return -1;
    }
    return ds4_mmq_q8_0_project(proj, count, (const float *)x->ptr, tokens, cols, cuda_decode_stream()) == 0 ? 1 : -1;
}

extern "C" int ds4_gpu_m5_prompt_q8(ds4_gpu_tensor *const *out, const ds4_gpu_tensor *x,
        const void *map, uint64_t size, const uint64_t *offsets, const uint32_t *rows,
        uint32_t count, uint32_t tokens, uint32_t cols, uint32_t half_mask, ds4_gpu_tensor *scratch) {
    if (g_quality_mode || g_q8_dequant_gemm_enabled || !cuda_use_mmq() ||
        !ds4_gpu_device_is_spark() || tokens <= 16 || tokens > 8192 ||
        cols < 5632 || cols > 22528 || cols % 512) return 0;
    if (!out || !offsets || !rows || !count || count > 6 ||
        !m5_gpu::has_bytes(x, (uint64_t)tokens * cols * sizeof(float))) return -1;
    const unsigned tile = tokens % DS4_M5_TP_PROMPT_ROWS ? tokens : DS4_M5_TP_PROMPT_ROWS;
    ds4_mmq_projection proj[6] = {};
    for (unsigned i = 0; i < count; ++i) {
        if (!rows[i] || rows[i] > 22528 ||
            !m5_gpu::has_bytes(out[i], (uint64_t)tokens * rows[i] * sizeof(float))) return -1;
        proj[i].w = m5_gpu::weight_ptr(map, size, offsets[i], (uint64_t)rows[i] * (cols/32) * 34);
        proj[i].out = (float *)out[i]->ptr;
        proj[i].rows = rows[i];
        if (!proj[i].w) return -1;
        const bool split_rows = half_mask & (1u << i);
        if (!ds4_mmq_q8_0_prompt_packed(rows[i], tile, cols, split_rows)) continue;
        if (split_rows) {
            // Mixer halves are also the decode weights.
            if (!m5_q8_pack(&proj[i], cols)) return -1;
        } else if (count == 1 && tokens >= 1024 && scratch) {
            // The verification FFN uses partial projections. Keep its
            // cache available and stage one full matrix for all tiles.
            const unsigned blocks = rows[i] * (cols / 32);
            if (!m5_gpu::has_bytes(scratch, (uint64_t)blocks * 34)) continue;
            m5_q8_pack_kernel<<<(blocks + 255)/256,256,0,cuda_decode_stream()>>>(
                    (uint16_t *)scratch->ptr, (const uint16_t *)proj[i].w, blocks);
            if (!m5_gpu::ok_launch("Mistral 5 Q8 prompt pack")) return -1;
            proj[i].packed = scratch->ptr;
        }
    }
    if (ds4_mmq_q8_0_prompt(proj, count, half_mask, (const float *)x->ptr, tokens, cols,
                            tile, cuda_decode_stream())) return -1;
    return 1;
}
#endif

#ifndef __HIP_PLATFORM_AMD__
/* The global maximum is at least the local maximum. A gap of
 * more than four already implies exp(gap) < 0.019. Leave the actual
 * cutoff, expf, accumulation order and random draw to the CPU sampler. */
static __global__ void m5_tp_filter(ds4_m5_tp_candidates *out, const float *scores,
                                    const float *high, unsigned width) {
    const unsigned t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const float v = scores[t * width + i];
    if (!isfinite(v) || high[t] <= -1.0e30f) {
        atomicMax(&out[t].count, DS4_M5_TP_CANDIDATES + 1u);
    } else if (v - high[t] >= -4.0f) {
        const unsigned j = atomicAdd(&out[t].count, 1u);
        if (j < DS4_M5_TP_CANDIDATES) {
            out[t].id[j] = i;
            out[t].logits[j] = v;
        }
    }
}

extern "C" int ds4_gpu_m5_tp_candidates(ds4_gpu_tensor *out, const ds4_gpu_tensor *scores,
                                         uint32_t rows, uint32_t width) {
    const uint64_t bytes = rows * sizeof(ds4_m5_tp_candidates);
    if (!width || !rows || rows > 16 || width > 262144 ||
        !m5_gpu::has_bytes(out, bytes + 8 * rows) ||
        !m5_gpu::has_bytes(scores, (uint64_t)rows * width * 4)) return 0;
    cudaStream_t stream = cuda_decode_stream();
    ds4_m5_tp_candidates *data = (ds4_m5_tp_candidates *)out->ptr;
    unsigned *ids = (unsigned *)(data + rows);
    float *high = (float *)(ids + rows);
    const float *src = (const float *)scores->ptr;
    if (cudaMemsetAsync(data, 0, bytes, stream) != cudaSuccess) return 0;
    indexer_top1_value_kernel<<<rows,1024,0,stream>>>(ids, high, src, width, rows, 0);
    m5_tp_filter<<<dim3((width + 255)/256, rows),256,0,stream>>>(data, src, high, width);
    return m5_gpu::ok_launch("Mistral 5 TP min-p candidates");
}

static bool m5_tp_conv_views(m5_gpu::m5_conv_args a[3], const ds4_m5_tp_conv qkv[3],
                             const void *map, uint64_t size, uint32_t rows, bool save) {
    constexpr unsigned channels[] = {2560, 7680, 3840};
    for (unsigned j = 0; j < 3; ++j) {
        const ds4_m5_tp_conv &p = qkv[j];
        const unsigned stride = channels[j] * sizeof(float);
        const char *w = m5_gpu::weight_ptr(map, size, p.weight_offset, 4 * stride);
        if (!w || (uintptr_t)w % alignof(float4) ||
            !m5_gpu::has_bytes(p.x, rows * stride) || !m5_gpu::has_bytes(p.out, rows * stride) ||
            !m5_gpu::has_bytes(p.hist, 3 * stride) ||
            (save && !m5_gpu::has_bytes(p.snap, 3 * (rows-1) * stride))) return false;
        a[j] = {(float *)p.out->ptr, (float *)p.hist->ptr, save ? (float *)p.snap->ptr : NULL,
                (const float *)p.x->ptr, (const float *)w};
    }
    return true;
}

extern "C" int ds4_gpu_m5_tp_conv4(const ds4_m5_tp_conv qkv[3], const void *map, uint64_t size,
                                    uint32_t rows) {
    if (!qkv || rows < 2 || rows > 16) return 0;
    m5_gpu::m5_conv_args a[3];
    if (!m5_tp_conv_views(a, qkv, map, size, rows, true)) return 0;
    m5_gpu::tp_conv4<<<(2560+7680+3840)/256,256,0,cuda_decode_stream()>>>(a[0], a[1], a[2], rows);
    return m5_gpu::ok_launch("Mistral 5 TP GDP convolutions");
}

extern "C" int ds4_gpu_m5_tp_wr_write_read(ds4_gpu_tensor *out, ds4_gpu_tensor *R,
        const ds4_gpu_tensor *u, const ds4_gpu_tensor *add, const void *map, uint64_t size,
        uint64_t write, uint64_t retain, uint64_t read, uint64_t norm, uint32_t T,
        float eps, float forget) {
    const uint64_t bytes = 5632ull * T * sizeof(float);
    const float *wl = (const float *)m5_gpu::weight_ptr(map, size, write, 3 * sizeof(float));
    const float *rl = (const float *)m5_gpu::weight_ptr(map, size, retain, 3 * sizeof(float));
    const float *sw = (const float *)m5_gpu::weight_ptr(map, size, read, 3 * sizeof(float));
    const float4 *nw = (const float4 *)m5_gpu::weight_ptr(map, size, norm, 5632 * sizeof(float));
    if (!T || T > 8192 || !wl || !rl || !sw || !nw || (uintptr_t)nw % alignof(float4) ||
        !m5_gpu::has_bytes(out, bytes) || !m5_gpu::has_bytes(R, 3 * bytes) ||
        !m5_gpu::has_bytes(u, bytes) || (add && !m5_gpu::has_bytes(add, bytes))) return 0;
    if (add) m5_gpu::tp_wr_write_read<true><<<T,1024,0,cuda_decode_stream()>>>(
        (float4 *)out->ptr, (float4 *)R->ptr, (const float4 *)u->ptr, (const float4 *)add->ptr,
        wl, rl, sw, nw, eps, forget);
    else m5_gpu::tp_wr_write_read<false><<<T,1024,0,cuda_decode_stream()>>>(
        (float4 *)out->ptr, (float4 *)R->ptr, (const float4 *)u->ptr, NULL,
        wl, rl, sw, nw, eps, forget);
    return m5_gpu::ok_launch("Mistral 5 TP wide residual write and read");
}

extern "C" int ds4_gpu_m5_tp_prompt_gdp(const ds4_m5_tp_conv qkv[3], ds4_gpu_tensor *out,
        ds4_gpu_tensor *state, ds4_gpu_tensor *dec, ds4_gpu_tensor *beta, const void *map,
        uint64_t size, uint64_t a_offset, uint64_t dt_offset, uint32_t rows, float lower) {
    constexpr unsigned H = 20;
    const uint64_t row = H * sizeof(float);
    const float *al = (const float *)m5_gpu::weight_ptr(map, size, a_offset, row);
    const float *dt = (const float *)m5_gpu::weight_ptr(map, size, dt_offset, row);
    m5_gpu::m5_conv_args a[3];
    if (!qkv || rows <= 16 || rows > 8192 || !al || !dt ||
        !m5_tp_conv_views(a, qkv, map, size, rows, false) ||
        !m5_gpu::has_bytes(out, rows*row*64) || !m5_gpu::has_bytes(state, row*128*64) ||
        !m5_gpu::has_bytes(dec, rows*row) || !m5_gpu::has_bytes(beta, rows*row*3)) return 0;
    cudaStream_t stream = cuda_decode_stream();
    const unsigned tiles = (rows+3)/4;
    m5_gpu::tp_conv_norm<true><<<dim3(5,tiles),128,0,stream>>>(
        a[0], (float *)dec->ptr, al, dt, rows, lower);
    m5_gpu::tp_conv_norm<false><<<dim3(15,tiles),128,0,stream>>>(
        a[1], (float *)beta->ptr, NULL, NULL, rows, lower);
    m5_gpu::conv1d_silu_kernel<<<dim3(15,(rows+7)/8),256,0,stream>>>(
        a[2].out, a[2].hist, NULL, a[2].x, a[2].weight, rows, 3840, 4);
    m5_gpu::gdp_scan_warp_kernel<true><<<dim3(16,H),128,0,stream>>>(
        (float *)out->ptr, (float *)state->ptr, NULL,
        (const float4 *)a[0].out, (const float4 *)a[1].out, a[2].out,
        (const float *)dec->ptr, (const float *)beta->ptr, NULL, NULL, rows, H, lower);
    return m5_gpu::ok_launch("Mistral 5 TP prompt GDP");
}

/* Derive the same pivot on both ranks without another exchange.
 * The bounds leave space for the latent vector in the down gate. */
struct m5_shared_plan {
    int pivot[2];
    int range[2][2];
};

static __global__ void m5_shared_split(m5_shared_plan *plan, const int *ids,
                                       int pairs, int rank) {
    const int i = threadIdx.x;
    int difference = 0;
    for (int j = i; j < pairs; j += 32) {
        const int e = ids[j];
        int prev = 0;
        for (int k = 0; k < j; ++k) prev += ids[k] == e;
        if (!(prev % (pairs >= 80 ? 6 : 4))) difference += e < 256 ? -1 : 1;
    }
    for (unsigned d = 16; d; d >>= 1)
        difference += __shfl_down_sync(0xffffffffu, difference, d);
    if (i) return;
    /* One extra routed tile costs about as much as 700 shared
     * up/down rows. Move half the difference and account for the
     * worker's router and top-k, which scale with the batch size. */
    const int shift = 352 * difference + 256 + 64 * min(8, pairs / 10);
    const int up = max(-2048, min(2048, shift));
    const int down = max(-1280, min(1280, shift));
    plan->pivot[0] = 3584 + up;
    plan->pivot[1] = 2816 + down;
    for (int j = 0; j < 2; j++) {
        const int pitch = j ? 4096 : 5632;
        plan->range[j][0] = rank ? plan->pivot[j] - 1536 : 0;
        plan->range[j][1] = rank ? pitch : plan->pivot[j];
    }
}

extern "C" int ds4_gpu_m5_tp_shared_q8(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        ds4_gpu_tensor *scratch, const ds4_gpu_tensor *ids,
        const void *map, uint64_t size, uint64_t offset,
        uint32_t rows, uint32_t rank, int down) {
    const unsigned cols = down ? 7168 : 5632, pitch = down ? 4096 : 5632;
    if (rows < 2 || (rows > 8 && rows != 16) || rank > 1 || (down != 0 && down != 1) ||
        !m5_gpu::has_bytes(out, rows * pitch * 4) || !m5_gpu::has_bytes(x, rows * cols * 4) ||
        !m5_gpu::has_bytes(scratch, sizeof(m5_shared_plan)) || !m5_gpu::has_bytes(ids, rows * 10 * 4))
        return 0;
    const unsigned stride = (cols / 32) * 34;
    m5_shared_plan *plan = (m5_shared_plan *)scratch->ptr;
    ds4_mmq_projection p = {};
    p.w = m5_gpu::weight_ptr(map, size, offset + rank * 1536 * stride, pitch * stride);
    p.out = (float *)out->ptr;
    p.rows = pitch;
    p.row_range = plan->range[down];
    if (!p.w || !m5_q8_pack(&p, cols)) return 0;
    cudaStream_t stream = cuda_decode_stream();
    if (!down) m5_shared_split<<<1,32,0,stream>>>(plan, (const int *)ids->ptr, rows * 10, rank);
    return ds4_mmq_q8_0_project(&p, 1, (const float *)x->ptr, rows, cols, stream) == 0;
}

/* Coalesce strided GEMV stores into the registered network slab.
 * The optional side data is either a latent vector or two equal
 * arrays of router IDs and weights, copied bit-for-bit. */
static __global__ void m5_publish_rows(unsigned *out, const float *proj,
        unsigned pitch, const unsigned *tail, const unsigned *tail2, unsigned extra,
        const m5_shared_plan *plan, float clamp) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned t = blockIdx.y;
    if (i < pitch) {
        const unsigned j = t * pitch + i;
        float v = 0;
        if (!plan || (i >= plan->range[tail != NULL][0] && i < plan->range[tail != NULL][1])) {
            v = proj[j];
            if (plan && !tail) v = m5_gpu::clamp_sqreluf(v, clamp);
        }
        out[j] = __float_as_uint(v);
    }
    if (i < extra) {
        const unsigned k = t * extra + i, rows = gridDim.y;
        out[rows * pitch + k] = tail[k];
        if (tail2) out[rows * (pitch + extra) + k] = tail2[k];
    }
}

extern "C" int ds4_gpu_m5_tp_publish(ds4_gpu_tensor *out, const ds4_gpu_tensor *proj,
        uint32_t rows, uint32_t pitch, const ds4_gpu_tensor *tail, const ds4_gpu_tensor *tail2,
        uint32_t extra, const ds4_gpu_tensor *plan, float clamp) {
    if (!rows || rows > 16 || !pitch || pitch > 65536 || extra > pitch ||
        (!!tail != !!extra) || (tail2 && !tail) ||
        (plan && (tail2 || !(extra ? pitch == 4096 && extra == 1536 : pitch == 5632) ||
                  !m5_gpu::has_bytes(plan, sizeof(m5_shared_plan)))) ||
        !m5_gpu::has_bytes(proj, rows * pitch * 4) ||
        (tail && !m5_gpu::has_bytes(tail, rows * extra * 4)) ||
        (tail2 && !m5_gpu::has_bytes(tail2, rows * extra * 4)) ||
        !m5_gpu::has_bytes(out, rows * (pitch + (tail2 ? 2 : 1) * extra) * 4)) return 0;
    m5_publish_rows<<<dim3((pitch+127)/128, rows),128,0,cuda_decode_stream()>>>(
        (unsigned *)out->ptr, (const float *)proj->ptr, pitch,
        tail ? (const unsigned *)tail->ptr : NULL, tail2 ? (const unsigned *)tail2->ptr : NULL,
        extra, plan ? (const m5_shared_plan *)plan->ptr : NULL, clamp);
    return m5_gpu::ok_launch("Mistral 5 TP publish");
}

/* Read the registered TP slab directly. Interleave both projections
 * by token and, at the end of each FFN, add routed outputs in rank order. */
static __global__ void m5_join_rows(float *out, float *routed, const float *left,
        const float *right, unsigned width, unsigned latent, unsigned pitch, unsigned shift,
        const m5_shared_plan *plan, unsigned *tail, unsigned *tail2, unsigned tail_width) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (i < width) {
        const unsigned pivot = plan ? plan->pivot[latent != 0] : width + shift;
        const unsigned offset = 2 * width - pitch + shift;
        const unsigned j = i + width;
        out[t * 2 * width + i] = i < pivot ? left[t * (pitch+shift) + i] : right[t * (pitch-shift) + i - offset];
        out[t * 2 * width + j] = j < pivot ? left[t * (pitch+shift) + j] : right[t * (pitch-shift) + j - offset];
    }
    /* Read the remote shortcut or the two route arrays while fetching
     * the projection itself. The head and tail arrays are contiguous. */
    if (i < tail_width) {
        const unsigned k = t * tail_width + i, rows = gridDim.y;
        if (tail2) {
            tail[k] = __float_as_uint(right[rows * (pitch-shift) + k]);
            tail2[k] = __float_as_uint(right[rows * (pitch-shift+tail_width) + k]);
        } else {
            tail[k] = __float_as_uint(left[rows * (pitch+shift) + k]);
        }
    }
    if (i < latent) {
        const unsigned j = gridDim.y * pitch + t * latent + i;
        routed[t * latent + i] = left[j] + right[j];
    }
}

extern "C" int ds4_gpu_m5_tp_join(ds4_gpu_tensor *out, ds4_gpu_tensor *routed,
        const ds4_gpu_tensor *left, const ds4_gpu_tensor *right,
        uint32_t rows, uint32_t width, uint32_t shift, uint32_t latent, const ds4_gpu_tensor *plan,
        ds4_gpu_tensor *tail, ds4_gpu_tensor *tail2, uint32_t tail_width) {
    if (tail_width > width || (!!tail_width != !!tail) || (tail2 && !tail) ||
        (tail && (latent || plan || !m5_gpu::has_bytes(tail, (uint64_t)rows * tail_width * 4))) ||
        (tail2 && !m5_gpu::has_bytes(tail2, (uint64_t)rows * tail_width * 4))) return 0;
    if (shift && (plan || latent || shift >= width)) return 0;
    if (plan && (!m5_gpu::has_bytes(plan, sizeof(m5_shared_plan)) ||
                 !(latent == 1536 ? width == 2816 : latent == 0 && width == 3584))) return 0;
    const unsigned pitch = plan ? 5632 - latent : width;
    const uint64_t cols = (uint64_t)rows * width, extra = (uint64_t)rows * latent;
    if (!rows || rows > 65535 || (rows > 16 && (shift || plan || tail || latent)) ||
        !width || cols + extra > UINT32_MAX / 2 ||
        !m5_gpu::has_bytes(out, cols * 8) || (extra && !m5_gpu::has_bytes(routed, extra * 4)) ||
        !m5_gpu::has_bytes(left, ((uint64_t)rows * (pitch+shift+(tail2 ? 0 : tail_width)) + extra) * 4) ||
        !m5_gpu::has_bytes(right, ((uint64_t)rows * (pitch-shift+(tail2 ? 2*tail_width : 0)) + extra) * 4)) return 0;
    const unsigned n = width > latent ? width : latent;
    m5_join_rows<<<dim3((n+127)/128, rows),128,0,cuda_decode_stream()>>>(
        (float *)out->ptr, latent ? (float *)routed->ptr : NULL,
        (const float *)left->ptr, (const float *)right->ptr, width, latent, pitch, shift,
        plan ? (const m5_shared_plan *)plan->ptr : NULL,
        tail ? (unsigned *)tail->ptr : NULL, tail2 ? (unsigned *)tail2->ptr : NULL, tail_width);
    return m5_gpu::ok_launch("Mistral 5 TP join");
}

/* Reduce one row per warp after a single block barrier. Match the FP32
 * halving tree of block_sum_f32_256, even for packed router weights. */
template<int N>
static __global__ void m5_tp_router_mm_kernel(float *out, const float *w, const float *x,
                                               const uint16_t *packed) {
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    float sum[N] = {};
#pragma unroll 2
    for (unsigned i = tid; i < 5632; i += 256) {
        const unsigned j = row * 5632 + i;
        const float v = packed ? __uint_as_float((unsigned)packed[j] << 16) : w[j];
#pragma unroll
        for (int t = 0; t < N; t++) sum[t] += v * x[t * 5632 + i];
    }
    __shared__ float partial[N][256];
#pragma unroll
    for (int t = 0; t < N; t++) partial[t][tid] = sum[t];
    __syncthreads();
    const unsigned lane = tid % 32;
    for (unsigned t = tid / 32; t < N; t += 8) {
        const float *p = partial[t] + lane;
        float v = ((p[0] + p[128]) + (p[64] + p[192])) + ((p[32] + p[160]) + (p[96] + p[224]));
        for (int d = 16; d; d >>= 1) v += __shfl_down_sync(0xffffffffu, v, d);
        if (!lane) out[t * gridDim.x + row] = v;
    }
}
#endif

extern "C" int ds4_gpu_m5_dense_gemv_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t w_offset, uint32_t weight_type,
        uint32_t n_tokens, uint32_t in_dim, uint32_t out_dim) {
#ifndef __HIP_PLATFORM_AMD__
    if (weight_type == 0 && in_dim == 5632 && out_dim == 512 && n_tokens >= 1 &&
        (n_tokens <= 8 || (m5_gpu::tp_verify && n_tokens == 16))) {
        if (!m5_gpu::has_bytes(out, (uint64_t)n_tokens * out_dim * sizeof(float)) ||
            !m5_gpu::has_bytes(x, (uint64_t)n_tokens * in_dim * sizeof(float))) return 0;
        const float *w = (const float *)m5_gpu::weight_ptr(model_map, model_size, w_offset,
                                                          (uint64_t)in_dim * out_dim * sizeof(float));
        if (!w) return 0;
        float *dst = (float *)out->ptr;
        const float *src = (const float *)x->ptr;
        cudaStream_t stream = cuda_decode_stream();
        const uint16_t *packed;
        if (!m5_router_view(w, &packed)) return 0;
        switch (n_tokens) {
            case 1: m5_tp_router_mm_kernel<1><<<out_dim,256,0,stream>>>(dst, w, src, packed); break;
            case 2: m5_tp_router_mm_kernel<2><<<out_dim,256,0,stream>>>(dst, w, src, packed); break;
            case 3: m5_tp_router_mm_kernel<3><<<out_dim,256,0,stream>>>(dst, w, src, packed); break;
            case 4: m5_tp_router_mm_kernel<4><<<out_dim,256,0,stream>>>(dst, w, src, packed); break;
            case 5: m5_tp_router_mm_kernel<5><<<out_dim,256,0,stream>>>(dst, w, src, packed); break;
            case 6: m5_tp_router_mm_kernel<6><<<out_dim,256,0,stream>>>(dst, w, src, packed); break;
            case 7: m5_tp_router_mm_kernel<7><<<out_dim,256,0,stream>>>(dst, w, src, packed); break;
            case 8: m5_tp_router_mm_kernel<8><<<out_dim,256,0,stream>>>(dst, w, src, packed); break;
            case 16: m5_tp_router_mm_kernel<16><<<out_dim,256,0,stream>>>(dst, w, src, packed); break;
        }
        return m5_gpu::ok_launch("Mistral 5 TP router matmul");
    }
    /* Fast Q8 products also quantize the input. For --quality keep it in
     * FP32 for every batch size, including one-token decode and MTP. */
    if (weight_type == 8 && !g_quality_mode && (in_dim & 31u) == 0u) {
        if (g_network_tp_rank >= 0 && ds4_gpu_device_is_spark() && (n_tokens <= 4 || m5_gpu::tp_verify) && in_dim >= 1024) {
            int rc = ds4_gpu_m5_project_q8_tensor(&out, x, model_map, model_size,
                                                 &w_offset, &out_dim, 1, n_tokens, in_dim);
            if (rc) return rc > 0;
        }
        return ds4_gpu_matmul_q8_0_tensor(out, model_map, model_size, w_offset,
                                          in_dim, out_dim, x, n_tokens);
    }
#endif
    const uint64_t stride = m5_gpu::row_bytes(weight_type, in_dim);
    if (!stride || !n_tokens || !in_dim || !out_dim) return 0;
    if (!m5_gpu::has_bytes(out, (uint64_t)n_tokens * out_dim * sizeof(float)) ||
        !m5_gpu::has_bytes(x, (uint64_t)n_tokens * in_dim * sizeof(float))) return 0;
    const char *W = m5_gpu::weight_ptr(model_map, model_size, w_offset, (uint64_t)out_dim * stride);
    if (!W) return 0;
    const m5_gpu::LaunchDense fn{
        (float *)out->ptr, W, (const float *)x->ptr, n_tokens, in_dim, out_dim, stride,
        dim3((out_dim + 3u) / 4u, n_tokens), cuda_decode_stream()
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
    m5_gpu::tp_filter_experts_kernel<<<(count + 63u) / 64u, 64, 0, cuda_decode_stream()>>>(
        (int32_t *)idx_out->ptr, (float *)w_out->ptr,
        (const int32_t *)idx_in->ptr, (const float *)w_in->ptr,
        count, exp_first, exp_count);
    return m5_gpu::ok_launch("Mistral 5 tp_filter_experts");
}

/* One warp owns a patch/head. Rotate Q and K once, then accumulate the
 * bidirectional softmax without materializing a patches-by-patches matrix. */
namespace m5_gpu {
__global__ void vis_rotate(float2 *q, float2 *k, const float *cs, const float *sn, unsigned heads) {
    unsigned pair = threadIdx.x;
    unsigned pos = blockIdx.x / heads * 64 + pair;
    unsigned i = blockIdx.x * 64 + pair;
    float c = cs[pos], s = sn[pos];
    float2 a = q[i], b = k[i];
    q[i] = make_float2(a.x*c - a.y*s, a.x*s + a.y*c);
    k[i] = make_float2(b.x*c - b.y*s, b.x*s + b.y*c);
}

__global__ void vis_attend(float4 *out, const float4 *q, const float4 *k, const float4 *v,
                            unsigned rows, unsigned heads) {
    unsigned h = blockIdx.y;
    unsigned row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= rows) return;
    unsigned i = (row * heads + h) * 32 + threadIdx.x;
    float4 a = q[i], acc = make_float4(0,0,0,0);
    float mx = -INFINITY, den = 0;
    for (unsigned j = 0; j < rows; j++) {
        unsigned b = (j * heads + h) * 32 + threadIdx.x;
        float4 t = k[b], u = v[b];
        float score = sum(a.x*t.x + a.y*t.y + a.z*t.z + a.w*t.w) * rsqrtf(128.0f);
        float next = fmaxf(mx, score), old = expf(mx-next), prob = expf(score-next);
        acc.x = acc.x*old + prob*u.x;
        acc.y = acc.y*old + prob*u.y;
        acc.z = acc.z*old + prob*u.z;
        acc.w = acc.w*old + prob*u.w;
        den = den*old + prob;
        mx = next;
    }
    out[i] = make_float4(acc.x/den, acc.y/den, acc.z/den, acc.w/den);
}
}

extern "C" int ds4_gpu_m5_vision_attention_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *q, ds4_gpu_tensor *k, const ds4_gpu_tensor *v,
        const ds4_gpu_tensor *cosine, const ds4_gpu_tensor *sine,
        uint32_t rows, uint32_t heads) {
    const uint64_t n = (uint64_t)rows * heads * 128u * sizeof(float);
    const uint64_t r = (uint64_t)rows * 64u * sizeof(float);
    if (!rows || !heads || !m5_gpu::has_bytes(out,n) || !m5_gpu::has_bytes(q,n) ||
        !m5_gpu::has_bytes(k,n) || !m5_gpu::has_bytes(v,n) ||
        !m5_gpu::has_bytes(cosine,r) || !m5_gpu::has_bytes(sine,r)) return 0;
    m5_gpu::vis_rotate<<<rows*heads,64,0,cuda_decode_stream()>>>(
        (float2 *)q->ptr, (float2 *)k->ptr, (const float *)cosine->ptr, (const float *)sine->ptr, heads);
    if (!m5_gpu::ok_launch("Mistral vision RoPE")) return 0;
    /* Neighbouring queries in the same head read the same K and V rows.
     * Group them so they can share cache lines. On Strix Halo the old
     * per-patch layout could time out the GPU on a single large image. */
#ifdef __HIP_PLATFORM_AMD__
    const unsigned queries = 32;
#else
    const unsigned queries = 8;
#endif
    const dim3 grid((rows + queries - 1) / queries, heads);
    m5_gpu::vis_attend<<<grid,dim3(32, queries),0,cuda_decode_stream()>>>(
        (float4 *)out->ptr, (const float4 *)q->ptr, (const float4 *)k->ptr, (const float4 *)v->ptr,
        rows, heads);
    return m5_gpu::ok_launch("Mistral vision attention");
}

#ifndef __HIP_PLATFORM_AMD__
extern "C" int ds4_gpu_m5_pca_draft(ds4_gpu_tensor *id, ds4_gpu_tensor *scratch,
        const ds4_gpu_tensor *x, const ds4_gpu_tensor *pca,
        const void *map, uint64_t size, uint64_t offset) {
    constexpr unsigned count = DS4_M5_PCA_COUNT, pool = DS4_M5_PCA_NOMINEES;
    if (!m5_gpu::has_bytes(id, 8) || !m5_gpu::has_bytes(scratch, (256 + 2 * (count + pool)) * 4 + 256) ||
        !m5_gpu::has_bytes(x, 5632 * 4) || !m5_gpu::has_bytes(pca, 5632 * 512 + 262144 * 260)) return 0;
    const char *head = m5_gpu::weight_ptr(map, size, offset, 262144ull * (5632 / 32 * 34));
    if (!head) return 0;
    const char *basis = (const char *)pca->ptr;
    float *projected = (float *)scratch->ptr;
    int *ids = (int *)(projected + 256);
    float *scores = projected + 256 + count;
    cudaStream_t stream = cuda_decode_stream();
    m5_gpu::dense_gemv_kernel<1><<<64,128,0,stream>>>(projected, basis,
            (const float *)x->ptr, 1, 5632, 256, 5632 * 2);
    int *nominated = (int *)(scores + count);
    float *estimates = (float *)(nominated + pool);
    int *query = (int *)(estimates + pool);
    m5_gpu::draft_query<<<1,256,0,stream>>>((int8_t *)query, projected);
    m5_gpu::draft_candidates<<<pool/8,128,0,stream>>>(nominated, estimates, basis + 5632 * 512, query);
    m5_gpu::draft_select<<<pool/128,128,0,stream>>>(ids, nominated, estimates);
    m5_gpu::draft_scores<<<count/4,128,0,stream>>>(scores, ids, head, (const float *)x->ptr);
    indexer_top1_kernel<<<1,1024,0,stream>>>((uint32_t *)id->ptr, scores, count, 1);
    m5_gpu::draft_pick<<<1,256,0,stream>>>((int *)id->ptr, ids, scores);
    return m5_gpu::ok_launch("Mistral 5 PCA proposal");
}
#endif
