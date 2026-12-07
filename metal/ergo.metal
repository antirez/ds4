/* Each subgroup owns one output row. Sharing one weight decode across four
 * tokens preserves the per-token accumulation order and amortizes the IQ2
 * codebook lookups. The trailing 1–3 tokens use independent scalar groups. */
#ifdef __METAL_VERSION__
#define ERGO_DEVICE device
#define ERGO_SHARED threadgroup
#define ERGO_INLINE inline
#define ERGO_GRID ds4_metal_iq2xxs_grid
#define ERGO_SIGNS ds4_metal_ksigns_iq2xs
#define ERGO_HALF(bits) float(as_type<half>((ushort)(bits)))
#define ERGO_FLOAT(bits) as_type<float>((uint)(bits))
#else
#define ERGO_DEVICE
#define ERGO_SHARED
#define ERGO_INLINE static __device__ __forceinline__
#define ERGO_GRID cuda_iq2xxs_grid
#define ERGO_SIGNS cuda_ksigns_iq2xs
#define ERGO_HALF(bits) __half2float(__ushort_as_half((unsigned short)(bits)))
#define ERGO_FLOAT(bits) __uint_as_float((unsigned int)(bits))
#endif

/* One codebook lookup produces eight adjacent coefficients. Metal matrix
 * tiles are row-major. CUDA and HIP transpose into padded shared memory
 * so each group of lanes can read neighboring output rows together. */
template <unsigned STRIDE>
ERGO_INLINE void ergo_unpack_eight(ERGO_SHARED float *dst, ERGO_DEVICE const unsigned char *block,
                                   unsigned type, unsigned lane) {
    if (type == 16) {
        unsigned sub = lane / 4, entry = lane % 4;
        ERGO_DEVICE const unsigned short *q = (ERGO_DEVICE const unsigned short *)(block + 2 + 8 * sub);
        unsigned fields = q[2] | ((unsigned)q[3] << 16);
        uint64_t grid = ERGO_GRID[block[2 + 8 * sub + entry]];
        unsigned signs = ERGO_SIGNS[(fields >> (7 * entry)) & 127];
        float scale = ERGO_HALF(*(ERGO_DEVICE const unsigned short *)block) * ((fields >> 28) + 0.5f) * 0.25f;
        for (unsigned j = 0; j < 8; j++) {
            float v = scale * ((grid >> (8 * j)) & 255);
            dst[j * STRIDE] = signs & (1u << j) ? -v : v;
        }
    } else {
        unsigned g = lane / 2, start = 16 + 32 * (g / 8) + 16 * (g % 2) + 8 * (lane % 2);
        unsigned shift = 2 * ((g / 2) % 4);
        float scale = ERGO_HALF(*(ERGO_DEVICE const unsigned short *)(block + 80)) * (block[g] & 15);
        float bias = ERGO_HALF(*(ERGO_DEVICE const unsigned short *)(block + 82)) * (block[g] >> 4);
        for (unsigned j = 0; j < 8; j++)
            dst[j * STRIDE] = scale * ((block[start + j] >> shift) & 3) - bias;
    }
}

ERGO_INLINE float ergo_dot_reduce(float sum) {
#ifdef __METAL_VERSION__
    return simd_sum(sum);
#else
    for (unsigned d = 16; d; d /= 2) {
#ifdef __HIPCC__
        sum += __shfl_down(sum, d, 32);
#else
        sum += __shfl_down_sync(0xffffffffu, sum, d);
#endif
    }
    return sum;
#endif
}

/* Each codebook entry encodes eight unsigned magnitudes and their signs. */
ERGO_INLINE float ergo_iq2_value(uint64_t grid, unsigned signs, unsigned k) {
    float magnitude = (float)((grid >> (8 * k)) & 255);
    return signs & (1u << k) ? -magnitude : magnitude;
}

template <unsigned T>
ERGO_INLINE void ergo_dot(ERGO_DEVICE float *out, ERGO_DEVICE const unsigned char *row,
                          ERGO_DEVICE const float *x, unsigned type, unsigned width, unsigned rows,
                          unsigned lane) {
    float sum[T] = {};
    if (type == 30) {
        ERGO_DEVICE const unsigned short *w = (ERGO_DEVICE const unsigned short *)row;
        for (unsigned i = lane; i < width; i += 32) {
            float value = ERGO_FLOAT((unsigned)w[i] << 16);
            for (unsigned t = 0; t < T; t++)
                sum[t] += value * x[(size_t)t * width + i];
        }
    } else if (type == 16) {
        unsigned sub = lane / 4, entry = lane % 4;
        for (unsigned base = 0; base < width; base += 256, row += 66) {
            ERGO_DEVICE const unsigned short *words = (ERGO_DEVICE const unsigned short *)(row + 2 + 8 * sub);
            unsigned fields = words[2] | ((unsigned)words[3] << 16);
            unsigned signs = ERGO_SIGNS[(fields >> (7 * entry)) & 127];
            uint64_t grid = ERGO_GRID[row[2 + 8 * sub + entry]];
            float partial[T] = {};
            for (unsigned k = 0; k < 8; k++) {
                float v = ergo_iq2_value(grid, signs, k);
                for (unsigned t = 0; t < T; t++)
                    partial[t] += v * x[t * width + base + lane * 8 + k];
            }
            float d =
                ERGO_HALF(*(ERGO_DEVICE const unsigned short *)row) * (0.5f + (float)(fields >> 28)) * 0.25f;
            for (unsigned t = 0; t < T; t++)
                sum[t] += partial[t] * d;
        }
    } else {
        unsigned group = lane / 2, offset = (lane % 2) * 8;
        unsigned q = 16 + 32 * (group / 8) + 16 * (group % 2) + offset;
        unsigned shift = 2 * ((group / 2) % 4);
        for (unsigned base = 0; base < width; base += 256, row += 84) {
            float scale = ERGO_HALF(*(ERGO_DEVICE const unsigned short *)(row + 80)) * (row[group] & 15);
            float minval = ERGO_HALF(*(ERGO_DEVICE const unsigned short *)(row + 82)) * (row[group] >> 4);
            for (unsigned k = 0; k < 8; k++) {
                float v = scale * ((row[q + k] >> shift) & 3) - minval;
                for (unsigned t = 0; t < T; t++)
                    sum[t] += v * x[t * width + base + lane * 8 + k];
            }
        }
    }
    for (unsigned t = 0; t < T; t++) {
        float value = ergo_dot_reduce(sum[t]);
        if (!lane)
            out[(size_t)t * rows] = value;
    }
}

#ifdef __METAL_VERSION__
kernel void kernel_ergo_project(device float *out [[buffer(0)]],
                                device const unsigned char *weight [[buffer(1)]],
                                device const float *x [[buffer(2)]], constant uint *p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint simd [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    unsigned row = group.x * 4 + simd;
    if (row < p[2])
        ergo_dot<1>(out + (ulong)group.y * p[2] + row, weight + (ulong)row * p[3], x + (ulong)group.y * p[1],
                    p[0], p[1], p[2], lane);
}

/* Four rows reuse the same activation loads. Group-local copies of the IQ2
 * tables amortize independent codebook reads across the projection width. */
kernel void kernel_ergo_iq2_mv(device float *out [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                               device const float *x [[buffer(2)]], constant uint *p [[buffer(3)]],
                               uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup ulong grids[256];
    threadgroup uchar masks[128];
    uint tid = 32 * simd + lane;
    grids[tid] = ERGO_GRID[tid];
    grids[tid + 128] = ERGO_GRID[tid + 128];
    masks[tid] = ERGO_SIGNS[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint row = group * 16 + simd * 4;
    uint sub = lane / 4, entry = lane % 4;
    weight += (ulong)row * p[3];
    float sum[4] = {};
    for (uint base = 0; base < p[1]; base += 256, weight += 66) {
        float values[8];
        for (uint k = 0; k < 8; k++)
            values[k] = x[base + lane * 8 + k];
        for (uint r = 0; r < 4; r++) {
            device const uchar *block = weight + (ulong)r * p[3];
            device const ushort *words = (device const ushort *)(block + 2 + 8 * sub);
            uint fields = words[2] | ((uint)words[3] << 16);
            ulong grid = grids[block[2 + 8 * sub + entry]];
            uint signs = masks[(fields >> (7 * entry)) & 127];
            float partial = 0;
            for (uint k = 0; k < 8; k++)
                partial += ergo_iq2_value(grid, signs, k) * values[k];
            float d = ERGO_HALF(*(device const ushort *)block) * (0.5f + float(fields >> 28)) * 0.25f;
            sum[r] += partial * d;
        }
    }
    for (uint r = 0; r < 4; r++) {
        float value = simd_sum(sum[r]);
        if (!lane)
            out[row + r] = value;
    }
}

/* Share a BF16 weight load across four prompt rows, keeping the scalar
 * kernel's sequence of products and its SIMD reduction for each output. */
kernel void kernel_ergo_bf16_project4(device float *out [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                                      device const float *x [[buffer(2)]], constant uint *p [[buffer(3)]],
                                      uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    uint row = group.x * 4 + simd, quads = p[4] / 4;
    if (row >= p[2]) return;
    uint token = group.y < quads ? group.y * 4 : group.y + 3 * quads;
    weight += (ulong)row * p[3];
    x += (ulong)token * p[1];
    out += (ulong)token * p[2] + row;
    if (group.y < quads)
        ergo_dot<4>(out, weight, x, 30, p[1], p[2], lane);
    else
        ergo_dot<1>(out, weight, x, 30, p[1], p[2], lane);
}

/* Each SIMD group computes one quarter of K for the same eight tokens and
 * eight output rows. Keep dequantized weights and matrix products in F32.
 * A tail reads the last valid token and writes only the requested rows. */
kernel void kernel_ergo_quant_mm8(device float *out [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                                  device const float *x [[buffer(2)]], constant uint *p [[buffer(3)]],
                                  uint2 group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint type = p[0], width = p[1], rows = p[2], stride = p[3], batch = p[4];
    const uint row0 = group.x * 8, token0 = group.y * 8;
    const uint row = lane / 4, entry = lane % 4;
    // Each lane owns two adjacent columns of the 8x8 activation fragment.
    const uint col = (row & 2) * 2 + (lane % 2) * 2, token = (row & 4) + (lane / 2) % 4;
    device const float *input = x + (ulong)min(token0 + token, batch - 1) * width;
    device const uchar *weight = weights + (ulong)(row0 + row) * stride;
    threadgroup float tile[4][8 * 32], partial[4][64];
    simdgroup_float8x8 sum = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (uint k = simd * 32; k < width; k += 128) {
        device const uchar *block = weight + (k / 256) * (type == 16 ? 66 : 84);
        ergo_unpack_eight<1>(tile[simd] + row * 32 + entry * 8, block, type, (k % 256) / 8 + entry);
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint j = 0; j < 4; j++) {
            simdgroup_float8x8 a, wt;
            a.thread_elements()[0] = input[k + j * 8 + col];
            a.thread_elements()[1] = input[k + j * 8 + col + 1];
            simdgroup_load(wt, tile[simd] + j * 8, 32, 0, true);
            simdgroup_multiply_accumulate(sum, a, wt, sum);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(sum, partial[simd], 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint index = simd * 32 + lane, dst_token = token0 + index / 8;
    if (index < 64 && dst_token < batch)
        out[(ulong)dst_token * rows + row0 + index % 8] =
            partial[0][index] + partial[1][index] + partial[2][index] + partial[3][index];
}
#else
static __global__ void kernel_ergo_project(float *out, const unsigned char *weight, const float *x,
                                           unsigned type, unsigned width, unsigned rows, unsigned stride) {
    unsigned lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row < rows)
        ergo_dot<1>(out + (size_t)blockIdx.y * rows + row, weight + (size_t)row * stride,
                    x + (size_t)blockIdx.y * width, type, width, rows, lane);
}
#ifndef __HIPCC__
static __global__ void kernel_ergo_project4(float *out, const unsigned char *weight, const float *x,
                                            unsigned type, unsigned width, unsigned rows, unsigned stride,
                                            unsigned quads) {
    unsigned lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows)
        return;
    unsigned token = blockIdx.y < quads ? blockIdx.y * 4 : blockIdx.y + 3 * quads;
    if (blockIdx.y < quads)
        ergo_dot<4>(out + (size_t)token * rows + row, weight + (size_t)row * stride,
                    x + (size_t)token * width, type, width, rows, lane);
    else
        ergo_dot<1>(out + (size_t)token * rows + row, weight + (size_t)row * stride,
                    x + (size_t)token * width, type, width, rows, lane);
}
#endif
/* Each block shares a 32-row weight tile across 16 or 32 routed tokens.
 * Decode directly to F32. Only the valid token tail is written. */
template <unsigned TYPE, unsigned T>
static __global__ void ergo_tiled_projection(float *out, const unsigned char *weights, const float *x,
                                             unsigned width, unsigned rows, unsigned batch) {
    constexpr unsigned R = 32, K = 32;
    __shared__ float wtile[K * (R + 1)], xtile[T][K];
    float sum[T / 8][2] = {};
    unsigned tid = threadIdx.x, r = tid / 4, entry = tid % 4;
    unsigned row_base = blockIdx.x * R, token_base = blockIdx.y * T;
    const unsigned stride = width / 256 * (TYPE == 16 ? 66 : 84);
    const unsigned char *row = weights + (size_t)(row_base + r) * stride;
    for (unsigned k = 0; k < width; k += K) {
        const unsigned char *block = row + (k / 256) * (TYPE == 16 ? 66 : 84);
        ergo_unpack_eight<R + 1>(wtile + entry * 8 * (R + 1) + r, block, TYPE, (k % 256) / 8 + entry);
        for (unsigned i = tid; i < T * K; i += 128) {
            unsigned t = token_base + i / K;
            xtile[i / K][i % K] = t < batch ? x[(size_t)t * width + k + i % K] : 0;
        }
        __syncthreads();
#pragma unroll
        for (unsigned j = 0; j < K; j++) {
            float a = wtile[j * (R + 1) + tid % 16], b = wtile[j * (R + 1) + tid % 16 + 16];
#pragma unroll
            for (unsigned q = 0; q < T / 8; q++) {
                float v = xtile[q * 8 + tid / 16][j];
                sum[q][0] = fmaf(a, v, sum[q][0]);
                sum[q][1] = fmaf(b, v, sum[q][1]);
            }
        }
        __syncthreads();
    }
    for (unsigned q = 0; q < T / 8; q++) {
        unsigned t = token_base + q * 8 + tid / 16;
        if (t < batch) {
            out[(size_t)t * rows + row_base + tid % 16] = sum[q][0];
            out[(size_t)t * rows + row_base + tid % 16 + 16] = sum[q][1];
        }
    }
}
#endif
#undef ERGO_DEVICE
#undef ERGO_SHARED
#undef ERGO_INLINE
#undef ERGO_GRID
#undef ERGO_SIGNS
#undef ERGO_HALF

#ifdef __METAL_VERSION__
/* Keep these values in the same order as ds4_ergo_op in ds4_ergo_gpu.h. */
enum ds4_ergo_op { ERGO_NORM, ERGO_MIX, ERGO_RELU2, ERGO_GATHER, ERGO_ROUTE, ERGO_SUM, ERGO_PREP, ERGO_ATTN, ERGO_ROUTER };
struct ds4_ergo_args {
    uint op, dim, rows, heads, kv_heads, head_dim, pos, cap, window, used, expert;
    float eps, theta;
};
#define ERGO_PTR device
#define ERGO_FN inline
#define ERGO_REDUCE(x) simd_sum(x)
#define ERGO_BITS(x) as_type<uint>(x)
#define ERGO_RSQRT(x) rsqrt(x)
#define ERGO_ROW_PARAMS                                                                                      \
    constant ds4_ergo_args &p, device float *out, device float *aux, device const float *x,                  \
        device const float *w, device const float *v, device const int *map
#else
#define ERGO_PTR
#define ERGO_FN static __device__ __forceinline__
#define ERGO_BITS(x) __float_as_uint(x)
#define ERGO_RSQRT(x) rsqrtf(x)
#define ERGO_ROW_PARAMS                                                                                      \
    const ds4_ergo_args &p, float *out, float *aux, const float *x, const float *w, const float *v,          \
        const int *map
ERGO_FN float ergo_sum32(float x) {
    for (unsigned d = 16; d; d /= 2) {
#ifdef __HIPCC__
        x += __shfl_xor(x, d, 32);
#else
        x += __shfl_xor_sync(0xffffffffu, x, d);
#endif
    }
    return x;
}
#define ERGO_REDUCE(x) ergo_sum32(x)
#endif

ERGO_FN unsigned short ergo_bf16(float x) {
    unsigned bits = ERGO_BITS(x);
    return (unsigned short)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
ERGO_FN float ergo_expand_bf16(unsigned short x) { return ERGO_FLOAT((unsigned)x << 16); }
ERGO_FN float ergo_bf(float x) { return ergo_expand_bf16(ergo_bf16(x)); }

/* One subgroup selects one token's routes. For the production shape each
 * lane ranks eight experts. The wider specialization also accepts fixtures
 * and future models up to the graph's 1024-expert limit. */
ERGO_FN float ergo_sigmoid(float x) {
#ifdef __METAL_VERSION__
    return precise::divide(1.f, 1.f + precise::exp(-x));
#elif defined(__HIPCC__)
    return __fdiv_rn(1.f, 1.f + ds4_precise_expf(-x));
#else
    /* NVCC's --use_fast_math lowers expf to the approximate intrinsic. */
    return __fdiv_rn(1.f, 1.f + (float)exp(-(double)x));
#endif
}

template <unsigned ITEMS>
ERGO_FN void ergo_select_routes(ERGO_PTR int *choices, ERGO_PTR const float *logits, ERGO_PTR const float *bias,
                                unsigned n, unsigned k, unsigned lane) {
    float ranks[ITEMS];
    unsigned live = 0, invalid = 0;
    for (unsigned j = 0; j < ITEMS && lane + 32 * j < n; j++) {
        unsigned expert = lane + 32 * j;
        float x = logits[expert], b = bias[expert];
        /* Check bits even when the backend enables finite-math optimizations. */
        invalid |= (ERGO_BITS(x) & 0x7fffffffu) >= 0x7f800000u || (ERGO_BITS(b) & 0x7fffffffu) >= 0x7f800000u;
        ranks[j] = ergo_sigmoid(x) + b;
        live |= 1u << j;
    }
    bool ambiguous = ERGO_REDUCE((float)invalid) != 0;
    float previous = 0;
    for (unsigned slot = 0; slot < k + (k < n); slot++) {
        float best = -INFINITY;
        unsigned id = n;
        for (unsigned j = 0; j < ITEMS; j++) {
            if ((live & (1u << j)) && (ranks[j] > best || (id == n && ranks[j] == best))) {
                best = ranks[j];
                id = lane + 32 * j;
            }
        }
#ifdef __METAL_VERSION__
        float highest = simd_max(best);
        id = simd_min(id < n && best == highest ? id : n);
        best = highest;
#else
        for (unsigned d = 16; d; d >>= 1) {
#ifdef __HIPCC__
            float other = __shfl_xor(best, d, 32);
            unsigned peer = __shfl_xor(id, d, 32);
#else
            float other = __shfl_xor_sync(0xffffffffu, best, d);
            unsigned peer = __shfl_xor_sync(0xffffffffu, id, d);
#endif
            if (other > best || (other == best && peer < id)) {
                best = other;
                id = peer;
            }
        }
#endif
        /* GPU and CPU exp/div implementations can differ slightly. Include
         * the first omitted expert, and defer close ranks to the CPU before
         * any choice is used to schedule SSD reads. */
        if (slot && previous - best <= 0x1p-19f * fmax(1.f, fabs(previous)))
            ambiguous = true;
        if (ambiguous || id == n) {
            if (lane == 0) choices[0] = -1;
            return;
        }
        if (slot == k)
            break;
        if (lane == id % 32)
            live &= ~(1u << (id / 32));
        if (lane == 0) {
            choices[2 * slot] = (int)id;
            choices[2 * slot + 1] = (int)ERGO_BITS(logits[id]);
        }
        previous = best;
    }
}

#ifdef __METAL_VERSION__
kernel void kernel_ergo_router(constant ds4_ergo_args &p [[buffer(0)]], device int *choices [[buffer(1)]],
                               device const float *logits [[buffer(3)]], device const float *bias [[buffer(4)]],
                               uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    unsigned row = group * 4 + simd;
#else
static __global__ void kernel_ergo_router(ds4_ergo_args p, int *choices, const float *logits, const float *bias) {
    unsigned row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
#endif
    if (row >= p.rows)
        return;
    logits += (size_t)row * p.dim;
    choices += (size_t)row * p.used * 2;
    if (p.dim <= 256)
        ergo_select_routes<8>(choices, logits, bias, p.dim, p.used, lane);
    else
        ergo_select_routes<32>(choices, logits, bias, p.dim, p.used, lane);
}

/* Ops 0..5 operate on residual or expert rows. Preserve the released BF16
 * boundaries, especially each expert's output norm before weighted reduction.
 * Residual accumulation, probabilities and vocabulary logits stay in F32. */
ERGO_FN void ergo_row(ERGO_ROW_PARAMS, unsigned row, unsigned lane) {
    unsigned dim = p.dim;
    size_t off = (size_t)row * dim;
    if (p.op == ERGO_NORM || p.op == ERGO_MIX || p.op == ERGO_ROUTE) {
        float sum = 0;
        for (unsigned i = lane; i < dim; i += 32) {
            float a = x[off + i];
            if (p.op == ERGO_MIX || p.op == ERGO_ROUTE || p.used)
                a = ergo_bf(a);
            sum += a * a;
        }
        float inv = ERGO_RSQRT(ERGO_REDUCE(sum) / dim + p.eps);
        size_t scale = p.op == ERGO_ROUTE ? (size_t)p.expert * dim : 0;
        for (unsigned i = lane; i < dim; i += 32) {
            float a = x[off + i];
            float norm = (p.op == ERGO_NORM && !p.used ? a : ergo_bf(a)) * inv * w[scale + i];
            if (p.op == ERGO_MIX) {
                float g = v[i], branch = 1.f / (1.f + exp(-g));
                out[off + i] = norm * branch + aux[off + i] * sqrt((1.f + branch) / (1.f + exp(g)));
            } else if (p.op == ERGO_ROUTE) {
                unsigned route = map[2 * row + 1];
                out[(size_t)route * dim + i] = ergo_bf(norm) * v[route];
            } else
                out[off + i] = ergo_bf(norm);
        }
    } else if (p.op == ERGO_RELU2 || p.op == ERGO_GATHER || p.op == ERGO_SUM) {
        for (unsigned i = lane; i < dim; i += 32) {
            if (p.op == ERGO_RELU2) {
                float a = fmax(ergo_bf(x[off + i]), 0.f);
                out[off + i] = ergo_bf(a * a);
            } else if (p.op == ERGO_GATHER) {
                out[off + i] = x[(size_t)map[2 * row] * dim + i];
            } else {
                float sum = 0;
                for (unsigned s = 0; s < p.used; s++)
                    sum += x[(off * p.used) + (size_t)s * dim + i];
                out[off + i] = ergo_bf(ergo_bf(sum) + v[off + i]);
            }
        }
    } else if (p.op == ERGO_PREP) {
        unsigned heads = p.heads + 2 * p.kv_heads, token = row / heads, h = row % heads;
        unsigned d = p.head_dim, pos = p.pos + token;
        size_t src = (size_t)row * d;
        bool key = h >= p.heads && h < p.heads + p.kv_heads;
        bool value = h >= p.heads + p.kv_heads;
        unsigned kh = h < p.heads ? 0 : (h - p.heads) % p.kv_heads;
        size_t cached = (((size_t)value * p.cap + (pos % p.cap)) * p.kv_heads + kh) * d;
        ERGO_PTR unsigned short *kv = (ERGO_PTR unsigned short *)aux;
        if (value) {
            for (unsigned i = lane; i < d; i += 32)
                kv[cached + i] = ergo_bf16(x[src + i]);
            return;
        }
        float sum = 0;
        for (unsigned i = lane; i < d; i += 32) {
            float a = ergo_bf(x[src + i]);
            sum += a * a;
        }
        float inv = ERGO_RSQRT(ERGO_REDUCE(sum) / d + p.eps);
        ERGO_PTR const float *scale = key ? v : w;
        for (unsigned i = lane; i < d / 2; i += 32) {
            float a = ergo_bf(ergo_bf(x[src + 2 * i]) * inv * scale[2 * i]);
            float b = ergo_bf(ergo_bf(x[src + 2 * i + 1]) * inv * scale[2 * i + 1]);
            if (p.window) {
                ERGO_PTR const float *cs = (ERGO_PTR const float *)map + (size_t)token * d + 2 * i;
                float c = cs[0], s = cs[1];
                float rotated = ergo_bf(a * c - b * s);
                b = ergo_bf(b * c + a * s);
                a = rotated;
            }
            if (key) {
                kv[cached + 2 * i] = (unsigned short)(ERGO_BITS(a) >> 16);
                kv[cached + 2 * i + 1] = (unsigned short)(ERGO_BITS(b) >> 16);
            } else {
                size_t dst = ((size_t)token * p.heads + h) * d + 2 * i;
                out[dst] = a;
                out[dst + 1] = b;
            }
        }
    } else {
        unsigned token = row / p.heads, h = row % p.heads, d = p.head_dim, pos = p.pos + token;
        unsigned kh = h / (p.heads / p.kv_heads),
                 first = p.window && pos + 1 > p.window ? pos + 1 - p.window : 0;
        size_t qoff = (size_t)row * d, span = (size_t)p.cap * p.kv_heads * d;
        ERGO_PTR const unsigned short *kv = (ERGO_PTR const unsigned short *)aux;
        float acc[4] = {0, 0, 0, 0}, q[4] = {0, 0, 0, 0}, denom = 0, maximum = -1.e30f;
        for (unsigned i = lane; i < d; i += 32)
            q[i / 32] = x[qoff + i];
        for (unsigned j = first; j <= pos; j++) {
            size_t k = ((size_t)(j % p.cap) * p.kv_heads + kh) * d;
            float dot = 0;
            for (unsigned i = lane; i < d; i += 32)
                dot += q[i / 32] * ergo_expand_bf16(kv[k + i]);
            float score = ERGO_REDUCE(dot) * ERGO_RSQRT((float)d);
            float next = fmax(maximum, score), a = exp(maximum - next), b = exp(score - next);
            denom = denom * a + b;
            for (unsigned i = lane; i < d; i += 32)
                acc[i / 32] = acc[i / 32] * a + b * ergo_expand_bf16(kv[span + k + i]);
            maximum = next;
        }
        for (unsigned i = lane; i < d; i += 32)
            out[qoff + i] = ergo_bf(acc[i / 32] / denom);
    }
}

#ifdef __METAL_VERSION__
/* Each SIMD group computes scores for independent cache positions. Stage one
 * tile so every output follows the original left-to-right softmax recurrence. */
kernel void kernel_ergo_attn_decode(constant ds4_ergo_args &p [[buffer(0)]], device float *out [[buffer(1)]],
                                    device const ushort *kv [[buffer(2)]], device const float *query [[buffer(3)]],
                                    uint head [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint D = 128, TILE = 32;
    const uint kh = head / (p.heads / p.kv_heads);
    const uint count = p.window ? min(p.pos + 1, p.window) : p.pos + 1;
    const uint first = p.pos + 1 - count;
    const size_t span = (size_t)p.cap * p.kv_heads * D, qbase = (size_t)head * D;
    threadgroup float scores[TILE];
    threadgroup ushort values[TILE][D];
    float q[4];
    for (uint i = 0; i < 4; i++)
        q[i] = query[qbase + 32 * i + lane];
    float acc = 0, denom = 0, maximum = -1.e30f;
    for (uint start = 0; start < count; start += TILE) {
        uint live = min(TILE, count - start);
        for (uint t = simd; t < live; t += 4) {
            uint slot = (first + start + t) % p.cap;
            size_t k = ((size_t)slot * p.kv_heads + kh) * D;
            float dot = 0;
            for (uint i = lane; i < p.head_dim; i += 32) {
                dot += q[i / 32] * ergo_expand_bf16(kv[k + i]);
                values[t][i] = kv[span + k + i];
            }
            float score = simd_sum(dot) * rsqrt((float)p.head_dim);
            if (lane == 0)
                scores[t] = score;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < live; t++) {
            float score = scores[t], next = fmax(maximum, score);
            float a = exp(maximum - next), b = exp(score - next);
            denom = denom * a + b;
            /* Match the contraction in the row kernel: round b * V first. */
            acc = fma(acc, a, b * ergo_expand_bf16(values[t][tid]));
            maximum = next;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    out[qbase + tid] = ergo_bf(acc / denom);
}

kernel void kernel_ergo_rows(constant ds4_ergo_args &p [[buffer(0)]], device float *out [[buffer(1)]],
                             device float *aux [[buffer(2)]], device const float *x [[buffer(3)]],
                             device const float *w [[buffer(4)]], device const float *v [[buffer(5)]],
                             device const int *map [[buffer(6)]], uint group [[threadgroup_position_in_grid]],
                             uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint row = group * 4 + simd;
    if (row < p.rows)
        ergo_row(p, out, aux, x, w, v, map, row, lane);
}
#else
static __global__ void kernel_ergo_rows(ds4_ergo_args p, float *out, float *aux, const float *x,
                                        const float *w, const float *v, const int *map) {
    unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row < p.rows)
        ergo_row(p, out, aux, x, w, v, map, row, threadIdx.x % 32);
}
#endif
#undef ERGO_PTR
#undef ERGO_FN
#undef ERGO_REDUCE
#undef ERGO_BITS
#undef ERGO_FLOAT
#undef ERGO_RSQRT
#undef ERGO_ROW_PARAMS

#if defined(__METAL_VERSION__) && defined(DS4_METAL_HAS_TENSOR)
/* A 32-token tile consumes 64 resident weight rows at once. Keep both
 * operands in BF16 and the accumulator in F32, including large ReLU² values. */
kernel void kernel_ergo_bf16_mm(device float *out [[buffer(0)]], device bfloat *weights [[buffer(1)]],
                                device const float *x [[buffer(2)]], constant uint *p [[buffer(3)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    constexpr int M = 64, N = 32, K = 32;
    int width = p[1], rows = p[2], batch = p[4];
    int row = group.x * M, token = group.y * N, live = min(N, batch - token);
    threadgroup bfloat activation[N * K];
    auto a = tensor(activation, dextents<int32_t, 2>(K, N));
    auto w = tensor(weights + (size_t)row * width, dextents<int32_t, 2>(width, M));
    matmul2d<matmul2d_descriptor(N, M, K, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>>
        mm;
    auto acc = mm.template get_destination_cooperative_tensor<decltype(a), decltype(w), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); i++)
        if (acc.is_valid_element(i))
            acc[i] = 0;
    for (int k = 0; k < width; k += K) {
        for (int at = tid; at < N * K; at += 128) {
            int t = at / K;
            activation[at] = t < live ? bfloat(x[(size_t)(token + t) * width + k + at % K]) : bfloat(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tile = w.slice(k, 0);
        mm.run(a, tile, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto dest =
        tensor(out + (size_t)token * rows + row, dextents<int32_t, 2>(M, live), array<int, 2>({1, rows}));
    acc.store(dest);
}

/* Decode 64 rows of packed weights once for up to 32 tokens. The input
 * tensor view bounds the last tile. Both operands and the sum are F32. */
kernel void kernel_ergo_quant_mm(device float *out [[buffer(0)]], device const uchar *weights [[buffer(1)]],
                                 device float *x [[buffer(2)]], constant uint *p [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]]) {
    constexpr int M = 64, N = 32, K = 32;
    int width = p[1], rows = p[2], batch = p[4], stride = p[3];
    int row = group.x * M, token = group.y * N, live = min(N, batch - token);
    threadgroup float tile[M * K];
    auto a = tensor(x + (size_t)token * width, dextents<int32_t, 2>(width, live));
    auto w = tensor(tile, dextents<int32_t, 2>(K, M));
    matmul2d<matmul2d_descriptor(N, M, K, false, true, false, matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<4>>
        mm;
    auto acc = mm.template get_destination_cooperative_tensor<decltype(a), decltype(w), float>();
    for (uint16_t i = 0; i < acc.get_capacity(); i++)
        if (acc.is_valid_element(i))
            acc[i] = 0;
    for (int k = 0; k < width; k += K) {
        for (unsigned at = tid; at < M * K / 8; at += 128) {
            unsigned r = at / (K / 8), col = k + (at % (K / 8)) * 8, lane = (col / 8) % 32;
            device const uchar *packed = weights + (size_t)(row + r) * stride;
            unsigned block_size = p[0] == 16 ? 66 : 84;
            ergo_unpack_eight<1>(tile + at * 8, packed + (col / 256) * block_size, p[0], lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto current = a.slice(k, 0);
        mm.run(current, w, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto dest =
        tensor(out + (size_t)token * rows + row, dextents<int32_t, 2>(M, live), array<int, 2>({1, rows}));
    acc.store(dest);
}
#endif
