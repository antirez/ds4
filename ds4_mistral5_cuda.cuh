/* Mistral 5 (Nano / Flash / Mini) CUDA + ROCm kernels.
 * Included by both ds4_cuda.cu (NVIDIA CUDA) and ds4_rocm.cu (AMD ROCm)
 * right after ds4_qwen4_cuda.cuh / rocm/ds4_rocm_qwen4.cuh so model
 * residency, streams, and multi-quant dot products are shared verbatim. */

#ifdef __HIP_PLATFORM_AMD__
#include <type_traits>
#endif

namespace m5_gpu {

#ifdef __HIP_PLATFORM_AMD__
using qwen4_rocm::dot;
using qwen4_rocm::value4;
using qwen4_rocm::scalar;
using qwen4_rocm::row_bytes;
using qwen4_rocm::sum;
using qwen4_rocm::block_sum;

/* Small Q8 projections share a tile of activations across eight waves. */
template<unsigned WAVES, unsigned NT, unsigned KT, unsigned PAD, unsigned VEC>
__launch_bounds__(WAVES*32u,1)
__global__ void flash_q8_small(float *out,
        const unsigned char *w, const __half *x, const float *xs, const float *ws,
        unsigned T, unsigned K, unsigned M, unsigned begin, unsigned length) {
    using qwen4_rocm::float8;
    using qwen4_rocm::half16;
    static_assert(KT%32==0 && NT%16==0);
    constexpr unsigned NF=NT/16, MT=WAVES*16;
    const unsigned block_m=blockIdx.x*MT, block_t=blockIdx.y*NT;
    const unsigned tid=threadIdx.x, wave=tid>>5, lane=tid&31, lane16=lane&15;
    const unsigned row0=block_m+wave*16, my_row=row0+lane16;
    const unsigned safe_row=my_row<M ? my_row : M-1;
    const uint64_t rb=(uint64_t)(K/32)*34;
    const unsigned char *wr=w+(uint64_t)safe_row*rb;
    const float winv=1.0f/ws[safe_row];
    __shared__ _Float16 sx[NT][KT+PAD];
    float8 acc[NF]={};
    for (unsigned k0=0;k0<length;k0+=KT) {
        for (unsigned j=tid*VEC;j<NT*KT;j+=WAVES*32*VEC) {
            const unsigned tok=j/KT, kk=j%KT;
            #pragma unroll
            for (unsigned z=0;z<VEC;z++) {
                const unsigned gt=block_t+tok, gk=begin+k0+kk+z;
                if (kk+z<KT) sx[tok][kk+z]=(gt<T && gk<begin+length) ? (_Float16)x[(uint64_t)gt*K+gk] : (_Float16)0;
            }
        }
        __syncthreads();
        #pragma unroll
        for (unsigned kb=0;kb<KT/32;kb++) {
            if (k0+kb*32>=length) break;
            const unsigned char *bp=wr+(uint64_t)((begin+k0)/32+kb)*34;
            uint16_t sb; __builtin_memcpy(&sb,bp,2);
            const float sc=qwen4_rocm::qwen_f16_to_f32(sb)*winv;
            const int8_t *q=(const int8_t *)(bp+2);
            half16 a0,a1;
            #pragma unroll
            for (unsigned i=0;i<16;i++) {
                a0[i]=(_Float16)(sc*(float)(int)q[i]);
                a1[i]=(_Float16)(sc*(float)(int)q[16+i]);
            }
            #pragma unroll
            for (unsigned f=0;f<NF;f++) {
                const unsigned tok=f*16+lane16;
                const _Float16 *xp=&sx[tok][kb*32];
                const half16 b0=*(const half16 *)xp, b1=*(const half16 *)(xp+16);
                acc[f]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0,b0,acc[f]);
                acc[f]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1,b1,acc[f]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned f=0;f<NF;f++) {
        const unsigned tok=block_t+f*16+lane16;
        if (tok>=T) continue;
        #pragma unroll
        for (unsigned j=0;j<8;j++) {
            const unsigned row=row0+2*j+(lane>>4);
            if (row<M) {
                const uint64_t dst=(uint64_t)tok*M+row;
                const float v=acc[f][j]*xs[tok]*ws[row];
                out[dst]=begin ? out[dst]+v : v;
            }
        }
    }
}

/* Each wave owns 16 vocabulary entries spaced 16384 apart. Keep the
 * best partial dot and finish the remaining columns for the draft only. */
template<unsigned G>
__global__ static void flash_draft_finish_kernel(float *scores, const char *w, const float *x, unsigned cut, unsigned end) {
    static_assert(G >= 2 && G <= 32 && (G & (G-1)) == 0);
    const unsigned lane = threadIdx.x & 31;
    const unsigned group = blockIdx.x * 4 + (threadIdx.x >> 5);
    unsigned id = group + (lane % G) * (262144 / G);
    float best = scores[id];
    #pragma unroll
    for (int d = G / 2; d; d >>= 1) {
        const float other = __shfl_xor(best, d, 32);
        const unsigned peer = __shfl_xor(id, d, 32);
        if (other > best || (other == best && peer < id)) {
            best = other;
            id = peer;
        }
    }
    const char *row = w + (uint64_t)id * 5984;
    float acc = 0.0f;
    #pragma unroll 2
    for (unsigned i = cut + lane * 4; i < end; i += 128) {
        const char *b = row + (i / 32) * 34;
        const float scale = __half2float(*(const __half *)b);
        const uint16_t *q = (const uint16_t *)(b + 2 + i % 32);
        const float4 v = *(const float4 *)(x + i);
        float part = (float)(int8_t)q[0] * v.x;
        part += (float)(int8_t)(q[0] >> 8) * v.y;
        part += (float)(int8_t)q[1] * v.z;
        part += (float)(int8_t)(q[1] >> 8) * v.w;
        acc += part * scale;
    }
    const float score = best + qwen4_rocm::sum(acc);
    if (lane < G) {
        const unsigned dst = group + lane * (262144 / G);
        scores[dst] = dst == id ? score : -3.402823466e+38f;
    }
}

/* Each input to the predictor is [enorm(next_embedding), hnorm(readout)].
 * Avoid one device copy for each half-row of the interleaved matrix. */
__global__ void flash_pair_norm_kernel(float *out, const float *tokens, const float *hidden,
                                      const float *carry, const float *enorm, const float *hnorm,
                                      unsigned dim, float eps) {
    const unsigned t = blockIdx.x;
    const bool h = blockIdx.y != 0;
    const float *x = tokens + (uint64_t)t * dim;
    if (h) {
        if (!t && carry) x = carry;
        else x = hidden + (uint64_t)(t - (carry != nullptr)) * dim;
    }
    const float *w = h ? hnorm : enorm;
    float *y = out + ((uint64_t)t * 2 + h) * dim;
    __shared__ float partial[8];
    float ss = 0;
    for (unsigned d = threadIdx.x; d < dim; d += blockDim.x) ss += x[d] * x[d];
    const float inv = rsqrtf(block_sum(ss, partial) / (float)dim + eps);
    for (unsigned d = threadIdx.x; d < dim; d += blockDim.x) y[d] = x[d] * inv * w[d];
}

/* The first slot holds the selected draft ID. Return its confidence
 * in the second slot so extending the draft needs no logits readback. */
__global__ static void flash_draft_mass_kernel(int32_t *result, const float *scores) {
    const unsigned tid = threadIdx.x;
    const float best = scores[result[0]];
    float v = 0;
    #pragma unroll 4
    for (unsigned i = tid; i < 262144; i += 512) {
        const float d = scores[i] - best;
        // Calibrate the proposal only. The target keeps its full scores.
        if (d >= -16.f) v += expf(1.5f * d);
    }
    __shared__ float partial[16];
    float mass = qwen4_rocm::sum(v);
    if (!(tid & 31)) partial[tid >> 5] = mass;
    __syncthreads();
    if (tid < 32) {
        mass = qwen4_rocm::sum(tid < 16 ? partial[tid] : 0.f);
        if (!tid) result[1] = __float_as_int(1.f / mass);
    }
}

// The max operation is independent of order for finite row magnitudes.
__device__ __forceinline__ int flash_scale_exponent(float mx) {
    __shared__ float partial[8];
    const unsigned lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    #pragma unroll
    for (unsigned d = 16; d; d >>= 1) mx = fmaxf(mx, __shfl_xor(mx, d, 32));
    if (lane == 0) partial[wave] = mx;
    __syncthreads();
    mx = partial[lane % 8];
    #pragma unroll
    for (unsigned d = 4; d; d >>= 1) mx = fmaxf(mx, __shfl_xor(mx, d, 32));
    return mx > 0 ? max(-120, min(120, (int)((__float_as_uint(mx) >> 23) & 255) - 127)) : 0;
}

template<unsigned N>
__global__ __launch_bounds__(256) void flash_pack_half(float *scale, __half *out, const float *x, unsigned K) {
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    const uint64_t start = (uint64_t)row*K;
    float4 v[N];
    float mx = 0;
    #pragma unroll
    for (unsigned i = 0; i < N; i++) {
        const unsigned k = 4 * (tid + 256*i);
        if (k < K) {
            v[i] = *(const float4 *)(x + start + k);
            mx = fmaxf(mx, fmaxf(fabsf(v[i].x), fabsf(v[i].y)));
            mx = fmaxf(mx, fmaxf(fabsf(v[i].z), fabsf(v[i].w)));
        }
    }
    const int e = flash_scale_exponent(mx);
    const float inv = __uint_as_float((unsigned)(127 - e) << 23);
    if (!tid) scale[row] = __uint_as_float((unsigned)(127 + e) << 23);
    #pragma unroll
    for (unsigned i = 0; i < N; i++) {
        const unsigned k = 4 * (tid + 256*i);
        if (k < K) {
            __half a[4];
            #pragma unroll
            for (unsigned j = 0; j < 4; j++) a[j] = __float2half_rn(((float*)&v[i])[j] * inv);
            __builtin_memcpy(out + start + k, a, 8);
        }
    }
}

template<unsigned N>
__global__ __launch_bounds__(256) void flash_pack_scale(float *scale, const char *w, unsigned K) {
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    const char *r = w + (uint64_t)row * (K / 32 * 34);
    float mx = 0;
    for (unsigned i = tid*N; i < K; i += 256*N) {
        const char *b = r + (i / 32) * 34;
        int8_t q[N];
        __builtin_memcpy(q, b + 2 + i % 32, N);
        int v = 0;
        #pragma unroll
        for (unsigned j = 0; j < N; j++) v = max(v, abs((int)q[j]));
        const float d = __half2float(*(const __half *)b);
        mx = fmaxf(mx, fabsf(d * (float)v));
    }
    const int e = flash_scale_exponent(mx);
    if (!tid) scale[row] = __uint_as_float((unsigned)(127 + e) << 23);
}

/* Flash prefill. The selected dimensions are divisible by MT and KT.
 * Use a fixed-length block access even when the last token panel is short. */
template<unsigned GROUP>
__global__ __launch_bounds__(512)
void flash_dense_q8(float *__restrict__ out, const unsigned char *__restrict__ w,
        const __half *__restrict__ x, const float *__restrict__ xs, const float *__restrict__ ws,
        unsigned T, unsigned K, unsigned M) {
    using qwen4_rocm::float8;
    using qwen4_rocm::half16;
    constexpr unsigned WAVES = 16, NT = 96, KT = 128, MT = 256, NF = 6, PAD = 8;
    unsigned bx = blockIdx.x, by = blockIdx.y;
    if constexpr (GROUP > 1) {
        const unsigned y = by / GROUP * GROUP;
        const unsigned nt = min(GROUP, (unsigned)gridDim.y - y);
        const unsigned serial = bx + (by - y) * gridDim.x;
        bx = serial / nt;
        by = serial % nt + y;
    }
    const unsigned tid = threadIdx.x, lane = tid % 32, idx = tid % 16, wave = tid / 32;
    const unsigned row0 = bx * MT + wave * 16, token0 = by * NT;
    const unsigned char *wr = w + (uint64_t)(row0 + idx) * (K / 32 * 34);
    const float inv = 1.0f / ws[row0 + idx];
    __shared__ _Float16 tile[NT][KT + PAD];
    float8 partial[NF];

    // Accumulate each segment exactly as in a separate launch. Only the
    // running FP32 sum stays in registers instead of passing through out.
    const unsigned stride = K > 4096 ? 1024 : K;
    #pragma unroll 1
    for (unsigned offset = 0; offset < K; offset += stride) {
        const unsigned stop = min(K, offset + stride);
        float8 acc[NF] = {};
        for (unsigned k = offset; k < stop; k += KT) {
            #pragma unroll
            for (unsigned j = tid * 8; j < NT * KT; j += WAVES * 256) {
                const unsigned t = j / KT, c = j % KT;
                if (token0 + t < T) {
                    __builtin_memcpy(&tile[t][c], x + (uint64_t)(token0 + t) * K + k + c, 16);
                } else {
                    __builtin_memset(&tile[t][c], 0, 16);
                }
            }
            __syncthreads();
            #pragma unroll
            for (unsigned step = 0; step < KT; step += 32) {
                const unsigned char *b = wr + ((k + step) / 32) * 34;
                const float scale = qwen4_rocm::qwen_f16_to_f32(*(const uint16_t *)b) * inv;
                half16 pair[2];
                // Convert four unsigned bytes at once. The FP32 FMA subtracts
                // the exact offset introduced by flipping each sign bit.
                #pragma unroll
                for (unsigned j = 0; j < 8; j++) {
                    uint32_t u;
                    __builtin_memcpy(&u, b + 2 + 4*j, 4);
                    u ^= 0x80808080u;
                    #pragma unroll
                    for (unsigned i = 0; i < 4; i++) {
                        const float v = (u >> (8*i)) & 255;
                        pair[j / 4][4*(j % 4) + i] = (_Float16)__builtin_fmaf(v, scale, -128.f * scale);
                    }
                }
                #pragma unroll
                for (unsigned f = 0; f < NF; f++) {
                    const _Float16 *p = &tile[f * 16 + idx][step];
                    half16 a, b1;
                    __builtin_memcpy(&a, p, sizeof(a));
                    __builtin_memcpy(&b1, p + 16, sizeof(b1));
                    acc[f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pair[0], a, acc[f]);
                    acc[f] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pair[1], b1, acc[f]);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (unsigned f = 0; f < NF; f++) {
            const unsigned t = token0 + f * 16 + idx;
            if (t >= T) continue;
            #pragma unroll
            for (unsigned j = 0; j < 8; j++) {
                const unsigned row = row0 + 2*j + lane / 16;
                const float v = acc[f][j] * xs[t] * ws[row];
                if (offset) {
                    #pragma clang fp reassociate(off)
                    partial[f][j] = partial[f][j] + v;
                } else {
                    partial[f][j] = v;
                }
            }
        }
    }
    #pragma unroll
    for (unsigned f = 0; f < NF; f++) {
        const unsigned t = token0 + f * 16 + idx;
        if (t >= T) continue;
        #pragma unroll
        for (unsigned j = 0; j < 8; j++) {
            const unsigned row = row0 + 2*j + lane / 16;
            const uint64_t dst = (uint64_t)t * M + row;
            out[dst] = partial[f][j];
        }
    }
}

/* A wave reads each packed weight for T query rows and reuses their
 * activation vectors across O output rows. Keep the one-token dot and
 * scale FMAs separate even when the compiler enables reassociation. */
template<unsigned T, unsigned O, int UNROLL>
__device__ __forceinline__ void flash_panel_dot(float *out, const char *__restrict__ w,
        const float *__restrict__ x, unsigned K, unsigned M, uint64_t stride, unsigned row) {
    const unsigned lane = threadIdx.x & 31;
    float acc[O][T] = {};
    #pragma unroll UNROLL
    for (unsigned i = lane * 4; i < K; i += 128) {
        float4 v[T];
        #pragma unroll
        for (unsigned t = 0; t < T; t++) {
            v[t] = *(const float4 *)(x + (uint64_t)t * K + i);
        }
        #pragma unroll
        for (unsigned j = 0; j < O; j++) {
            const char *b = w + (uint64_t)(row + j) * stride + (i / 32) * 34;
            const float scale = __half2float(*(const __half *)b);
            const uint16_t *q = (const uint16_t *)(b + 2 + i % 32);
            const unsigned q01 = q[0], q23 = q[1];
            #pragma unroll
            for (unsigned t = 0; t < T; t++) {
                float d = (float)(int8_t)q01 * v[t].x;
                d = __fmaf_rn((float)(int8_t)(q01 >> 8), v[t].y, d);
                d = __fmaf_rn((float)(int8_t)q23, v[t].z, d);
                d = __fmaf_rn((float)(int8_t)(q23 >> 8), v[t].w, d);
                acc[j][t] = __fmaf_rn(d, scale, acc[j][t]);
            }
        }
    }
    #pragma unroll
    for (unsigned j = 0; j < O; ++j) {
        #pragma unroll
        for (unsigned t = 0; t < T; t++) {
            const float v = qwen4_rocm::sum(acc[j][t]);
            if (!lane) out[t * M + row + j] = v;
        }
    }
}

template<unsigned T, unsigned O, int UNROLL>
__global__ __launch_bounds__(128) void flash_panel_q8(float *out, const char *__restrict__ w,
        const float *__restrict__ x, unsigned K, unsigned M, uint64_t stride) {
    const unsigned row = (blockIdx.x * 4 + (threadIdx.x >> 5)) * O;
    if (row >= M) return;
    if constexpr (T == 1) {
        out += (uint64_t)blockIdx.y * M;
        x += (uint64_t)blockIdx.y * K;
    }
    flash_panel_dot<T, O, UNROLL>(out, w, x, K, M, stride, row);
}

struct flash_mixer_q8_view {
    float *out[6];
    const char *weights[6];
};

// All projection boundaries are multiples of eight. Each wave stays
// inside one matrix, even if a block covers two adjacent matrices.
template<unsigned T, unsigned O, int UNROLL, bool GDP>
__global__ __launch_bounds__(128)
void flash_mixer_q8(flash_mixer_q8_view v, const float *__restrict__ x) {
    constexpr unsigned K = 5632, stride = K / 32 * 34;
    unsigned row = (blockIdx.x * 4 + threadIdx.x / 32) * O;
    unsigned M;
    float *out;
    const char *w;
    if constexpr (GDP) {
        if      (row < 5120)  { out = v.out[0]; w = v.weights[0]; M = 5120; }
        else if (row < 20480) { out = v.out[1]; w = v.weights[1]; M = 15360; row -= 5120; }
        else if (row < 28160) { out = v.out[2]; w = v.weights[2]; M = 7680;  row -= 20480; }
        else if (row < 28200) { out = v.out[3]; w = v.weights[3]; M = 40;    row -= 28160; }
        else if (row < 28320) { out = v.out[4]; w = v.weights[4]; M = 120;   row -= 28200; }
        else                  { out = v.out[5]; w = v.weights[5]; M = 2560;  row -= 28320; }
    } else {
        if      (row < 8192) { out = v.out[0]; w = v.weights[0]; M = 8192; }
        else if (row < 8448) { out = v.out[1]; w = v.weights[1]; M = 256; row -= 8192; }
        else                 { out = v.out[2]; w = v.weights[2]; M = 256; row -= 8448; }
    }
    flash_panel_dot<T, O, UNROLL>(out, w, x, K, M, stride, row);
}

template<class F>
static void flash_verify_rows(unsigned rows, F launch) {
    switch (rows) {
    case 2: launch(std::integral_constant<unsigned, 2>{}); break;
    case 3: launch(std::integral_constant<unsigned, 3>{}); break;
    case 4: launch(std::integral_constant<unsigned, 4>{}); break;
    case 5: launch(std::integral_constant<unsigned, 5>{}); break;
    case 6: launch(std::integral_constant<unsigned, 6>{}); break;
    case 7: launch(std::integral_constant<unsigned, 7>{}); break;
    case 8: launch(std::integral_constant<unsigned, 8>{}); break;
    }
}

/* Flash router, 512 experts by 5632 channels. Match the FP32 library's
 * circular dot order within each group of 32 experts. A thread computes
 * four experts by eight tokens, alternating between two K tiles. */
__global__ __launch_bounds__(128)
void flash_router_prefill(float *__restrict__ out, const float *__restrict__ w,
                          const float *__restrict__ x, unsigned T) {
#pragma clang fp reassociate(off)
    constexpr unsigned K = 5632;
    const unsigned tid = threadIdx.x;
    const unsigned first = blockIdx.y * 128;
    const unsigned expert = blockIdx.x * 32;
    const unsigned row = tid / 4, k = (tid % 4) * 4;
    const unsigned r0 = (tid % 8) * 4, t0 = (tid / 8) * 8;
    __shared__ float weights[2][16][36], inputs[2][16][132];
    float acc[8][4] = {};
#pragma unroll 1
    for (unsigned step = 0; step < K; step += 16) {
        const unsigned start = step + expert * 2;
        const unsigned base = (start < K ? start : start - K) + k;
        const unsigned p = step / 16 % 2;
        const float4 a = *(const float4 *)(w + (expert + row) * K + base);
        float4 b[4];
#pragma unroll
        for (unsigned j = 0; j < 4; j++) {
            const unsigned t = first + row + j * 32;
            b[j] = t < T ? *(const float4 *)(x + t * K + base) : make_float4(0, 0, 0, 0);
        }
        weights[p][k][row] = a.x;
        weights[p][k + 1][row] = a.y;
        weights[p][k + 2][row] = a.z;
        weights[p][k + 3][row] = a.w;
#pragma unroll
        for (unsigned j = 0; j < 4; j++) {
            const unsigned t = row + j * 32;
            inputs[p][k][t] = b[j].x;
            inputs[p][k + 1][t] = b[j].y;
            inputs[p][k + 2][t] = b[j].z;
            inputs[p][k + 3][t] = b[j].w;
        }
        __syncthreads();
#pragma unroll
        for (unsigned i = 0; i < 16; i++) {
            float av[4], bv[8];
            __builtin_memcpy(av, &weights[p][i][r0], sizeof(av));
            __builtin_memcpy(bv, &inputs[p][i][t0], sizeof(bv));
#pragma unroll
            for (unsigned t = 0; t < 8; t++) {
#pragma unroll
                for (unsigned r = 0; r < 4; r++)
                    acc[t][r] = __builtin_fmaf(av[r], bv[t], acc[t][r]);
            }
        }
    }
#pragma unroll
    for (unsigned i = 0; i < 8; i++) {
        const unsigned t = first + t0 + i;
        if (t < T) __builtin_memcpy(out + t * 512 + expert + r0, acc[i], sizeof(acc[i]));
    }
}

/* Share each router weight across the proposed tokens. Match the
 * single-token matmul_f32_kernel 256-thread reduction order. */
template<unsigned N>
__global__ static void flash_router_rows_kernel(float *out, const float *w, const float *x) {
    const unsigned tid = threadIdx.x, row = blockIdx.x;
    float acc[N] = {};
    #pragma unroll 2
    for (unsigned i = tid; i < 5632; i += 256) {
        const float weight = w[row * 5632 + i];
        #pragma unroll
        for (unsigned t = 0; t < N; t++) acc[t] += weight * x[t * 5632 + i];
    }
    __shared__ float partial[N][256];
    #pragma unroll
    for (unsigned t = 0; t < N; t++) partial[t][tid] = acc[t];
    __syncthreads();
    for (unsigned s = 128; s; s >>= 1) {
        if (tid < s) {
            #pragma unroll
            for (unsigned t = 0; t < N; t++) partial[t][tid] += partial[t][tid + s];
        }
        __syncthreads();
    }
    if (!tid) {
        #pragma unroll
        for (unsigned t = 0; t < N; t++) out[t * 512 + row] = partial[t][0];
    }
}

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
        if (hist_snap_t0 && t + 1 < T) {
            for (uint32_t j = 0; j < ht; j++) hist_snap_t0[((uint64_t)t * ht + j) * C + c] = hbuf[j];
        }
    }
    for (uint32_t j = 0; j < ht; j++) hist[(uint64_t)j * C + c] = hbuf[j];
}

/* A value column has no dependencies on its neighbours. Split each
 * 128-element column across a warp and keep four state values per lane.
 * The three Householder updates still run in order, in float. */
__global__ void gdp_scan_warp_kernel(float *out, float *state, float *snap,
        const float4 *q, const float4 *k, const float *v,
        const float *dec, const float *beta, const float *a_log, const float *dt_bias,
        uint32_t T, uint32_t H, float decay_lb) {
    const uint32_t lane = threadIdx.x % 32, h = blockIdx.y;
    const uint32_t col = blockIdx.x * 4 + threadIdx.x / 32;
    float *base = state + (h * 128u + 4u * lane) * 64u + col;
    float sx = base[0], sy = base[64], sz = base[128], sw = base[192];
    const float a = -expf(a_log[h]), b = dt_bias[h];
    for (uint32_t t = 0; t < T; t++) {
        const uint32_t row = t * H + h;
        const float ld = a * softplusf(dec[row] + b);
        const float decay = expf(decay_lb < 0 ? fmaxf(ld, decay_lb) : ld);
        sx *= decay; sy *= decay; sz *= decay; sw *= decay;
#pragma unroll
        for (int u = 0; u < 3; u++) {
            const uint32_t step = 3u * row + u;
            float4 key = k[step * 32u + lane];
            const float norm = rsqrtf(sum(key.x*key.x + key.y*key.y + key.z*key.z + key.w*key.w) + 1e-6f);
            key.x *= norm; key.y *= norm; key.z *= norm; key.w *= norm;
            const float pred = sum(sx*key.x + sy*key.y + sz*key.z + sw*key.w);
            const float delta = sigmoidf(beta[step]) * (v[step * 64u + col] - pred);
            sx += key.x * delta; sy += key.y * delta;
            sz += key.z * delta; sw += key.w * delta;
        }
        /* Save every prefix that may survive a partial rejection. */
        if (snap && t + 1 < T) {
            float *saved = snap + (uint64_t)t * H * 128u * 64u + (base - state);
            saved[0] = sx; saved[64] = sy; saved[128] = sz; saved[192] = sw;
        }
        float4 query = q[row * 32u + lane];
        const float norm = rsqrtf(sum(query.x*query.x + query.y*query.y +
                                      query.z*query.z + query.w*query.w) + 1e-6f) * rsqrtf(128.0f);
        query.x *= norm; query.y *= norm; query.z *= norm; query.w *= norm;
        const float value = sum(sx*query.x + sy*query.y + sz*query.z + sw*query.w);
        if (!lane) out[row * 64u + col] = value;
    }
    base[0] = sx; base[64] = sy; base[128] = sz; base[192] = sw;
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

#ifdef __HIP_PLATFORM_AMD__
/* One wave per head, one lane per key. Stage contiguous key slices,
 * then reuse all 128 components for both positions of an MTP pair. */
template<unsigned T>
__global__ void dsa_scores_pair(float *scores, const float *qi, const float *wi,
        const float *keys, uint32_t pos0_arg, const uint32_t *d_pos0,
        uint32_t top_k, uint32_t stride) {
    const uint32_t pos0 = d_pos0 ? *d_pos0 : pos0_arg;
    const uint32_t end = pos0 + T;
    const unsigned first = 32 * blockIdx.x;
    if (end <= top_k || first >= end) return;
    const unsigned lane = threadIdx.x % 32, h = threadIdx.x / 32;
    __shared__ float key[32][129];
    __shared__ float dots[T][8][32];
#pragma unroll
    for (unsigned r = h; r < 32; r += 8) {
        float4 v = {};
        if (first + r < end) v = ((const float4 *)keys)[(uint64_t)(first + r) * 32 + lane];
        key[r][4*lane] = v.x; key[r][4*lane+1] = v.y;
        key[r][4*lane+2] = v.z; key[r][4*lane+3] = v.w;
    }
    __syncthreads();
    float p[T] = {};
#pragma unroll 4
    for (unsigned d = 0; d < 128; d++) {
#pragma unroll
        for (unsigned t = 0; t < T; t++) p[t] += qi[(t*8+h)*128+d] * key[lane][d];
    }
#pragma unroll
    for (unsigned t = 0; t < T; t++) dots[t][h][lane] = p[t];
    __syncthreads();
    const unsigned j = first + lane;
    if (h >= T || j > pos0 + h || pos0 + h < top_k) return;
    float s = 0;
#pragma unroll
    for (unsigned i = 0; i < 8; i++) {
        const float dotp = dots[h][i][lane];
        if (dotp > 0.0f) s += wi[h*8+i] * dotp;
    }
    scores[(uint64_t)h * stride + j] = s;
}
#endif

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
#if defined(__gfx1151__)
            if (top_k == 2048u) {
                // Inclusive count of bins with this or a larger digit.
                const unsigned lane = tid % 32, wave = tid / 32;
                const unsigned count = hist[tid], need = sh_need;
                unsigned total = count;
#pragma unroll
                for (unsigned s = 1; s < 32; s *= 2) {
                    unsigned more = __shfl_down(total, s, 32);
                    total += lane + s < 32 ? more : 0;
                }
                __shared__ unsigned partial[8];
                if (!lane) partial[wave] = total;
                __syncthreads();
#pragma unroll
                for (unsigned w = 1; w < 8; w++) total += wave < w ? partial[w] : 0;
                const unsigned above = total - count;
                if (above < need && total >= need) {
                    sh_prefix = prefix | (tid << shift);
                    sh_need = need - above;
                }
            } else
#endif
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
    const uint32_t kh = h / (n_heads / n_kv_heads);
    const uint32_t kv_dim = n_kv_heads * head_dim;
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
        // key and value load. Their two online softmaxes are independent.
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
        const unsigned first = blockIdx.z < parts ? blockIdx.z * 8 + warp : n_iter;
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
        __shared__ float part[H][8][256], high[H][8], weight[H][8];
#pragma unroll
        for (int u = 0; u < H; u++) {
            if (!lane) { high[u][warp] = peak[u]; weight[u][warp] = den[u]; }
#pragma unroll
            for (int i = 0; i < 8; i++) part[u][warp][32*i + lane] = accum[u][i];
        }
        __syncthreads();
#pragma unroll
        for (int u = 0; u < H; u++) {
            float m = high[u][0];
#pragma unroll
            for (int i = 1; i < 8; i++) m = fmaxf(m, high[u][i]);
            float total = 0, val = 0;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const float a = expf(high[u][i] - m);
                total += a * weight[u][i];
                val += a * part[u][i][d];
            }
            if (gridDim.z == 1) {
                out[row + 256*u + d] = total > 0 ? val / total : 0;
            } else {
                float *p = out + (((t * n_heads + h) * gridDim.z + blockIdx.z) * 258u);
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
/* MXFP4 is exact in BF16. Use three BF16 terms for its activation.
 * For Q2_K split both operands and keep the leading product and both
 * first-order corrections. The residual product is omitted in fast mode. */
// Share each decoded Q2_K weight tile across up to 32 routed tokens.
template<unsigned TYPE, unsigned B = (TYPE == 10 ? 2 : 1)>
__global__ __launch_bounds__(128) void expert_wmma(float *out, const float *x,
        const int *lists, const int *counts, const int *slots, const char *weights,
        unsigned T, unsigned top_k, unsigned cols, unsigned rows, uint64_t stride, bool up, float clamp) {
    using b16 = __bf16 __attribute__((ext_vector_type(16)));
    using qwen4_rocm::float8;
    const unsigned e = blockIdx.y, count = counts[e];
    if (blockIdx.z * (16 * B) >= count) return;
    const int *list = lists + e * T;
    const unsigned slot = slots ? slots[list[0]] : e;
    const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
    const unsigned r0 = blockIdx.x * 64;
    const char *base = weights + ((uint64_t)slot * rows + r0) * stride;
    constexpr int nw = TYPE == 10 ? 2 : 1;
    constexpr int nx = TYPE == 10 ? 2 : 3;
    __shared__ __bf16 w[nw][64][40], a[nx][16 * B][40];
    for (unsigned first = blockIdx.z * (16 * B); first < count; first += 16 * B * gridDim.z) {
        unsigned src[B];
#pragma unroll
        for (unsigned b = 0; b < B; b++) {
            const unsigned item = first + 16*b + tid / 8;
            const unsigned p = item < count ? list[item] : 0;
            src[b] = (up ? p / top_k : p) * cols;
        }
        float8 acc[B][3] = {};
        for (unsigned k = 0; k < cols; k += 32) {
            const unsigned col = (tid % 8) * 4;
#pragma unroll
            for (unsigned b = 0; b < B; b++) {
                if (first + 16*b >= count) break;
                const float4 v = *(const float4 *)(x + src[b] + k + col);
#pragma unroll
                for (unsigned i = 0; i < 4; i++) {
                    float f = ((const float *)&v)[i];
#pragma unroll
                    for (int j = 0; j < nx; j++) {
                        const __bf16 part = (__bf16)f;
                        a[j][16*b + tid / 8][col + i] = part;
                        f -= (float)part;
                    }
                }
            }
            if (TYPE == 39) {
                // Columns c and c+16 use the two nibbles of the same bytes.
                // Give both to one lane so it can reuse the packed word and scale.
                const unsigned c = (tid % 4) * 4;
#pragma unroll
                for (unsigned r = tid / 4; r < 64; r += 32) {
#pragma unroll
                    for (unsigned half = 0; half < 2; half++) {
                        const unsigned off = c + 16 * half;
                        const float4 b = value4<39>(base + r * stride, k + off, nullptr, nullptr);
#pragma unroll
                        for (unsigned i = 0; i < 4; i++) w[0][r][off+i] = (__bf16)((const float *)&b)[i];
                    }
                }
            } else {
#pragma unroll
                for (unsigned r = tid / 8; r < 64; r += 16) {
                    const float4 b = value4<10>(base + r * stride, k + col, nullptr, nullptr);
#pragma unroll
                    for (unsigned i = 0; i < 4; i++) {
                        const float f = ((const float *)&b)[i];
                        const __bf16 part = (__bf16)f;
                        w[0][r][col+i] = part;
                        w[1][r][col+i] = (__bf16)(f - (float)part);
                    }
                }
            }
            __syncthreads();
#pragma unroll
            for (unsigned b = 0; b < B; b++) {
                if (first + 16*b >= count) break;
#pragma unroll
                for (unsigned i = 0; i < 32; i += 16) {
#pragma unroll
                    for (unsigned j = 0; j < 3; j++) {
                        const unsigned wi = TYPE == 10 && j == 2 ? 1 : 0;
                        const unsigned xi = wi ? 0 : j;
                        b16 wr, xr;
                        __builtin_memcpy(&wr, &w[wi][wave * 16 + lane % 16][i], sizeof(wr));
                        __builtin_memcpy(&xr, &a[xi][16*b + lane % 16][i], sizeof(xr));
                        acc[b][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(xr, wr, acc[b][j]);
                    }
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (unsigned b = 0; b < B; b++) {
#pragma unroll
            for (unsigned i = 0; i < 8; i++) {
                // Combine both corrections before adding the leading product.
#pragma clang fp reassociate(off)
                const unsigned at = first + 16*b + i*2 + lane/16;
                if (at >= count) continue;
                const float y = acc[b][0][i] + (acc[b][1][i] + acc[b][2][i]);
                out[(uint64_t)list[at] * rows + r0 + wave*16 + lane%16] =
                    up ? clamp_sqreluf(y, clamp) : y;
            }
        }
    }
}

/* One packed word holds four adjacent columns for four superposed
 * 32-column groups. A half-wave fragment has just four possible values. */
__device__ __forceinline__ void flash_q2_unpack(__bf16 *hi, __bf16 *lo, uint4 q,
        uint32_t s, uint32_t scale, unsigned shift) {
    const float sc = __half2float(__ushort_as_half(scale & 65535u)) * (s & 15u);
    const float mn = __half2float(__ushort_as_half(scale >> 16u)) * ((s >> 4u) & 15u);
    __bf16 a[4], b[4];
    #pragma unroll
    for (unsigned i = 0; i < 4; i++) {
        const float f = sc * (float)i - mn;
        a[i] = (__bf16)f;
        b[i] = (__bf16)(f - (float)a[i]);
    }
    unsigned h01, h23, l01, l23;
    __builtin_memcpy(&h01, a, 4);
    __builtin_memcpy(&h23, a + 2, 4);
    __builtin_memcpy(&l01, b, 4);
    __builtin_memcpy(&l23, b + 2, 4);
    #pragma unroll
    for (unsigned j = 0; j < 4; j++) {
        const unsigned bits = ((((unsigned *)&q)[j] >> shift) & 0x03030303u) * 2u;
        #pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            const unsigned sel = __builtin_amdgcn_perm(0u, bits, i ? 0x03030202u : 0x01010000u) | 0x01000100u;
            const unsigned h = __builtin_amdgcn_perm(h23, h01, sel);
            const unsigned l = __builtin_amdgcn_perm(l23, l01, sel);
            __builtin_memcpy(hi + 4*j + 2*i, &h, 4);
            __builtin_memcpy(lo + 4*j + 2*i, &l, 4);
        }
    }
}

/* Four consecutive values occupy the original sixteen bytes. Each
 * eight-byte half is either the leading term or its rounded residual. */
__device__ __forceinline__ uint4 flash_split4(float4 x) {
    __bf16 bits[8];
    #pragma unroll
    for (unsigned j = 0; j < 4; j++) {
        const float f = ((float *)&x)[j];
        bits[j] = (__bf16)f;
        bits[j + 4] = (__bf16)(f - (float)bits[j]);
    }
    uint4 q;
    __builtin_memcpy(&q, bits, sizeof(q));
    return q;
}
__global__ static void flash_split_tokens(uint4 *out, const float4 *x, unsigned count) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = flash_split4(x[i]);
}

/* Every expert contributes ceil(n/cols) tiles. 512 + floor(10*T/cols)
 * is an upper bound. Prefixes are ordered, so adjacent jobs tend to
 * read the same weights even when an expert has a very long route list. */
template<unsigned B>
__global__ __launch_bounds__(512) void flash_prefill_jobs(unsigned *work, const int *counts) {
    const unsigned e = threadIdx.x, wave = e/32, lane = e%32;
    constexpr unsigned cols = 16*B;
    const unsigned n = ((unsigned)counts[e] + cols-1)/cols;
    // Sum both counts in one scan. With T <= 6144 and ten routes
    // there are at most 61440 items and 1280 jobs. Each job packs
    // the expert, 80-row panel index and first hidden row in 9/7/16 bits.
    static_assert(B==5);
    unsigned total = n + ((unsigned)counts[e] << 16);
    #pragma unroll
    for (unsigned j = 1; j < 32; j *= 2) {
        const unsigned prev = __shfl_up(total, j, 32);
        if (lane >= j) total += prev;
    }
    __shared__ unsigned base[16];
    if (lane == 31) base[wave] = total;
    __syncthreads();
    #pragma unroll
    for (unsigned i = 0; i < 15; i++) if (i < wave) total += base[i];
    const unsigned first = (total >> 16) - (unsigned)counts[e];
    const unsigned jobs = total & 65535u;
    if (e == 511) work[0] = jobs;
    for (unsigned j = 0; j < n; j++)
        work[1+jobs-n+j] = e | (j << 9) | ((first + j*cols) << 16);
}

template<bool up>
__global__ __launch_bounds__(256) void flash_prefill_q2(float *out, const float *x,
        const int *lists, const int *counts, const unsigned *work, const char *weights, unsigned T, float clamp) {
    constexpr unsigned B = 5, top_k = 10, cols = up ? 1536 : 7168, rows = up ? 7168 : 1536;
    constexpr uint64_t stride = cols / 256 * 84;
    using b16 = __bf16 __attribute__((ext_vector_type(16)));
    using qwen4_rocm::float8;
    const unsigned index = blockIdx.y;
    if (index >= work[0]) return;
    const unsigned task = work[index + 1];
    const unsigned e = task & 511u, first = ((task >> 9) & 127u) * 80, count = counts[e];
    // The hidden rows of one job are adjacent within each 128-channel
    // block. Only the final projection scatters back to route order.
    const unsigned offset = task >> 16;
    const unsigned nr = count-first < 80 ? count-first : 80;
    constexpr unsigned S = 128;
    const int *list = lists + e * T;
    const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
    const unsigned r0 = blockIdx.x * 128;
    const char *base = weights + ((uint64_t)e * rows + r0) * stride;
    // Alternate buffers so staging the next 32 columns can overlap
    // the previous tile's WMMA. Each buffer is reused after a barrier.
    __shared__ __bf16 tiles[2][2][16 * B][40];
    {
        constexpr unsigned groups=(B+1)/2;
        unsigned src[groups];
        const unsigned part = tid / 128;
        const unsigned slot = (tid % 128) / 8;
#pragma unroll
        for (unsigned j = 0; j < groups; j++) {
            const unsigned item=first+16*(2*j+part)+slot;
            if constexpr (up) src[j] = item < count ? ((unsigned)list[item] / top_k) * cols : 0;
            else src[j] = offset * cols + (item < count ? (item-first) * S : 0);
        }
        float8 acc[B][3] = {};
        for (unsigned chunk = 0; chunk < cols; chunk += 128) {
            const unsigned r = wave * 16 + lane % 16;
            __bf16 local[2][16];
            b16 fragment[2][2];
            const unsigned c = (lane / 16) * 16;
            const unsigned char *blk = (const unsigned char *)base + r * stride + (chunk / 256) * 84;
            uint4 bits;
            __builtin_memcpy(&bits, blk + 16 + chunk % 256 / 128 * 32 + c, sizeof(bits));
            const unsigned scales = *(const unsigned *)(blk + 80);
            // Four successive 32-column strips share bytes of codes
            // and use successive scale pairs in the same eight bytes.
            uint2 table;
            __builtin_memcpy(&table, blk + (chunk % 256) / 16, sizeof(table));
#pragma unroll 4
            for (unsigned step = 0; step < 128; step += 32) {
                const unsigned k = chunk + step;
                auto &a = tiles[(step / 32) % 2];
                const unsigned col = (tid % 8) * 4;
#pragma unroll
                for (unsigned j=0; j<groups; j++) {
                    const unsigned panel=2*j+part;
                    if (panel>=B || first+16*panel>=count) break;
                    const unsigned column = up ? k : (k / S) * (nr*S) + k % S;
                    const uint4 pair = *(const uint4 *)(x + src[j] + column + col);
                    __builtin_memcpy(&a[0][16*panel+slot][col], &pair, 8);
                    __builtin_memcpy(&a[1][16*panel+slot][col], (const char *)&pair+8, 8);
                }
                const unsigned code = ((step < 64 ? table.x : table.y) >>
                        (step / 32 % 2 * 16 + c / 16 * 8)) & 255u;
                flash_q2_unpack(local[0], local[1], bits, code, scales, (k / 32 % 4) * 2);
#pragma unroll
                for (unsigned p=0; p<2; p++) {
#pragma unroll
                    for (unsigned col=0;col<16;col+=2) {
                        unsigned v;
                        __builtin_memcpy(&v,local[p]+col,4);
#if defined(__gfx1151__)
                        const unsigned other = __builtin_amdgcn_permlanex16(
                                v, v, 0x76543210, 0xfedcba98, true, false);
#else
                        const unsigned other = __shfl_xor(v, 16, 32);
#endif
                        unsigned left=lane<16?v:other,right=lane<16?other:v;
                        __builtin_memcpy((char*)&fragment[p][0]+col*2,&left,4);
                        __builtin_memcpy((char*)&fragment[p][1]+col*2,&right,4);
                    }
                }
                __syncthreads();
#pragma unroll
                for (unsigned b = 0; b < B; b++) {
                    if (first + 16*b >= count) break;
#pragma unroll
                    for (unsigned i = 0; i < 32; i += 16) {
#pragma unroll
                        for (unsigned j = 0; j < 3; j++) {
                            const unsigned wi = j == 2 ? 1 : 0;
                            const unsigned xi = wi ? 0 : j;
                            b16 wr, xr;
                            wr=fragment[wi][i/16];
                            __builtin_memcpy(&xr, &a[xi][16*b + lane % 16][i], sizeof(xr));
                            acc[b][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(xr, wr, acc[b][j]);
                        }
                    }
                }
            }
        }
#pragma unroll
        for (unsigned b = 0; b < B; b++) {
#pragma unroll
            for (unsigned i = 0; i < 8; i++) {
                // Combine both corrections before adding the leading product.
#pragma clang fp reassociate(off)
                const unsigned at = first + 16*b + i*2 + lane/16;
                if (at >= count) continue;
                const float y = acc[b][0][i] + (acc[b][1][i] + acc[b][2][i]);
                const unsigned channel = r0 + wave*16 + lane%16;
                const unsigned address = up
                    ? offset*rows + (channel / S) * (nr*S) + (at-first)*S + channel % S
                    : (unsigned)list[at]*rows + channel;
                if constexpr (up) {
                    const float f = clamp_sqreluf(y, clamp);
                    __bf16 pair[2];
                    pair[0] = (__bf16)f;
                    pair[1] = (__bf16)(f - (float)pair[0]);
                    __bf16 *p = (__bf16 *)out + (address / 4) * 8 + address % 4;
                    p[0] = pair[0];
                    p[4] = pair[1];
                } else {
                    out[address] = y;
                }
            }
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

// Each lane visits the same packed byte four times. Expand a full Q2_K
// block together so those loads and the two FP16 factors can be reused.
template<unsigned TYPE>
__device__ __forceinline__ float expert_dot(const char *row, const float *x, unsigned n) {
#if defined(__gfx1151__)
    if (TYPE == 10 && n % 256 == 0) {
        float acc = 0;
        const unsigned lane = threadIdx.x & 31;
        for (unsigned i = 0; i < n; i += 256) {
#pragma unroll
            for (unsigned j = 0; j < 8; j++) {
                const unsigned col = i + j * 32 + lane;
                acc = __builtin_fmaf(qwen4_rocm::value<10>(row, col), x[col], acc);
            }
        }
        return qwen4_rocm::sum(acc);
    }
#endif
    return dot<TYPE>(row, x, n);
}

#ifdef __HIP_PLATFORM_AMD__
__global__ static void flash_transpose(float *out, const float *in) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned i = (blockIdx.x * 4 + threadIdx.x / 32) * 128;
    ((float4 *)(out + i))[lane] = make_float4(in[i + lane], in[i + lane + 32], in[i + lane + 64], in[i + lane + 96]);
}

/* Each byte is a route position plus one. The first, fifth, ... use of
 * an expert owns the next group, even if its rank changes between rows.
 * At most 8 tokens * 10 routes fit in the shared list. */
__global__ static void flash_route_groups(uint32_t *groups, const int *ids, unsigned n) {
    __shared__ int experts[80];
    const unsigned p = threadIdx.x;
    if (p < n) experts[p] = ids[p];
    __syncthreads();
    if (p >= n) return;
    const int e = experts[p];
    unsigned rank = 0;
    for (unsigned j = 0; j < p; j++) rank += experts[j] == e;
    uint32_t word = 0;
    if (e >= 0 && !(rank & 3u)) {
        word = p + 1;
        unsigned shift = 8;
        for (unsigned j = p + 1; j < n && shift < 32; j++) {
            if (experts[j] == e) {
                word |= (j + 1) << shift;
                shift += 8;
            }
        }
    }
    groups[p] = word;
}

template<bool UP, int B>
__device__ __forceinline__ void flash_q2_group_dot(float *dst, const float *src,
        const char *weights, unsigned row, uint32_t word, float clamp) {
    constexpr unsigned K = UP ? 1536 : 7168;
    constexpr unsigned N = UP ? 7168 : 1536;
    const unsigned lane = threadIdx.x & 31;
    float acc[B] = {};
    unsigned tk[B];
    const float *x[B];
    #pragma unroll
    for (int r = 0; r < B; r++) {
        tk[r] = ((word >> (8 * r)) & 255u) - 1;
        x[r] = src + (UP ? tk[r] / 10 : tk[r]) * K;
    }
    #pragma unroll 2
    for (unsigned i = 0; i < K; i += 256) {
        // Four successive elements for each lane were written contiguously.
        #pragma unroll
        for (unsigned panel = 0; panel < 256; panel += 128) {
            float4 v[B];
            #pragma unroll
            for (int r = 0; r < B; r++) v[r] = ((const float4 *)(x[r] + i + panel))[lane];
            // Each half-wave uses either even or odd entries in
            // the table. Fetch all four in the same two words.
            const auto *b = (const unsigned char *)weights + i / 256 * 84;
            const unsigned code = b[16 + panel / 4 + lane];
            const unsigned bit = *(const unsigned *)(b + 80);
            const float d = __half2float(__ushort_as_half(bit & 65535u));
            const float m = __half2float(__ushort_as_half(bit >> 16));
            const unsigned *meta = (const unsigned *)(b + panel / 16);
            const unsigned packed = __builtin_amdgcn_perm(meta[1], meta[0], lane < 16 ? 0x06040200u : 0x07050301u);
            const unsigned mins = (packed >> 4) & 0x0f0f0f0fu;
            const unsigned vals = packed & 0x0f0f0f0fu;
            #pragma unroll
            for (unsigned j = 0; j < 4; j++) {
                const unsigned q = (code >> (2*j)) & 3u;
                const unsigned s = (vals >> (8*j)) & 255u;
                const unsigned minimum = (mins >> (8*j)) & 255u;
                const float val = d * s * q - m * minimum;
                #pragma unroll
                for (int r = 0; r < B; r++) acc[r] = __builtin_fmaf(val, ((const float *)&v[r])[j], acc[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < B; r++) {
        const float v = qwen4_rocm::sum(acc[r]);
        const unsigned column = UP ? (row / 128) * 128 + row % 32 * 4 + row / 32 % 4 : row;
        if (!lane) dst[tk[r] * N + column] = UP ? clamp_sqreluf(v, clamp) : v;
    }
}

template<bool UP>
__global__ __launch_bounds__(64) void flash_grouped_q2(float *dst, const float *src,
        const uint32_t *groups, const int *ids, const char *w, float clamp) {
    const unsigned p = blockIdx.y;
    const uint32_t word = groups[p];
    if (!word) return;
    constexpr unsigned K = UP ? 1536 : 7168;
    constexpr unsigned N = UP ? 7168 : 1536;
    const unsigned row = blockIdx.x * 2 + (threadIdx.x >> 5);
    const char *weights = w + ((uint64_t)ids[p] * N + row) * (K / 256 * 84);
    if (word < (1u << 8))       flash_q2_group_dot<UP, 1>(dst, src, weights, row, word, clamp);
    else if (word < (1u << 16)) flash_q2_group_dot<UP, 2>(dst, src, weights, row, word, clamp);
    else if (word < (1u << 24)) flash_q2_group_dot<UP, 3>(dst, src, weights, row, word, clamp);
    else                        flash_q2_group_dot<UP, 4>(dst, src, weights, row, word, clamp);
}

/* The down projection must accumulate contributions in router order. */
__global__ static void flash_grouped_reduce(float *out, const float *part,
        const int *ids, const float *weights) {
    const unsigned row = blockIdx.x * 128 + threadIdx.x, t = blockIdx.y;
    float acc = 0;
    #pragma unroll
    for (unsigned k = 0; k < 10; ++k) {
        const unsigned p = t * 10 + k;
        if (ids[p] >= 0) acc = __builtin_fmaf(weights[p], part[p * 1536 + row], acc);
    }
    out[t * 1536 + row] = acc;
}

/* Two waves per row compute independent expert dots. The first lane
 * combines them in the same route order as the serial down projection. */
__global__ static void flash_down_split_kernel(float *out, const float *h_in,
        const int32_t *top_idx, const float *top_w, const char *W_dn) {
    const unsigned tid = threadIdx.x, row = blockIdx.x * 4 + ((tid >> 5) & 3);
    const unsigned t = blockIdx.y;
    __shared__ float partial[4][10];
    const unsigned r = (tid >> 5) & 3;
    for (unsigned k = (tid >> 7) * 5; k < (tid >> 7) * 5 + 5; ++k) {
        const unsigned tk = t * 10 + k;
        const int e = top_idx[tk];
        float v = 0;
        if (e >= 0)
            v = expert_dot<10>(W_dn + ((uint64_t)e * 1536 + row) * 2352,
                               h_in + tk * 7168, 7168);
        if ((tid & 31) == 0) partial[r][k] = v;
    }
    __syncthreads();
    if (tid < 4) {
        float acc = 0;
        #pragma unroll
        for (unsigned k = 0; k < 10; ++k) {
            const unsigned tk = t * 10 + k;
            if (top_idx[tk] >= 0) acc = __builtin_fmaf(top_w[tk], partial[tid][k], acc);
        }
        out[t * 1536 + blockIdx.x * 4 + tid] = acc;
    }
}
#endif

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
        (hist_snap_t0 && !m5_gpu::has_bytes(hist_snap_t0, (uint64_t)(n_tokens - 1u) * ht * channels * sizeof(float)))) return 0;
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
        (S_snap_t0 && !m5_gpu::has_bytes(S_snap_t0, (uint64_t)(n_tokens - 1u) * v_heads * qk_head_dim * v_head_dim * sizeof(float)))) return 0;
    /* On CUDA the per-head kernel is already as fast for one or two
     * tokens. Keep its reduction order for those short calls. */
    if (
#ifndef __HIP_PLATFORM_AMD__
        n_tokens > 2 &&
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
    if (S_snap_t0 && n_tokens > 2u) return 0;
    m5_gpu::gdp_scan_kernel<<<v_heads, v_head_dim, 0, cuda_decode_stream()>>>(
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

static int m5_dsa_select(bool panel,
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
    if (!m5_gpu::g_m5_d_pos0 && n_tokens >= 8 && idx_head_dim == 128 && (idx_heads == 4 || idx_heads == 8)
#ifdef __HIP_PLATFORM_AMD__
        && !(panel && n_tokens == 8 && idx_heads == 8 && ds4_rocm_is_gfx1151())
#endif
        ) {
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
#ifdef __HIP_PLATFORM_AMD__
    } else if (n_tokens <= 8 && idx_heads == 8 && idx_head_dim == 128 &&
               (panel || (n_tokens == 1 && !m5_gpu::g_m5_d_pos0 && top_k == 2048u)) && ds4_rocm_is_gfx1151()) {
        const uint32_t span = m5_gpu::g_m5_d_pos0 ? stride : max_seq;
        auto launch = [&](auto n) {
            m5_gpu::dsa_scores_pair<decltype(n)::value><<<(span + 31u) / 32u, 256, 0, cuda_decode_stream()>>>(
                (float *)scores->ptr, (const float *)qi->ptr, (const float *)wi->ptr,
                (const float *)idx_k->ptr, pos0, m5_gpu::g_m5_d_pos0, top_k, stride);
        };
        if (n_tokens == 1) launch(std::integral_constant<unsigned, 1>{});
        else m5_gpu::flash_verify_rows(n_tokens, launch);
#endif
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

extern "C" int ds4_gpu_m5_dsa_select_tensor(
        ds4_gpu_tensor *sel, ds4_gpu_tensor *scores,
        const ds4_gpu_tensor *qi, const ds4_gpu_tensor *wi, const ds4_gpu_tensor *idx_k,
        uint32_t n_tokens, uint32_t pos0, uint32_t idx_heads, uint32_t idx_head_dim, uint32_t top_k) {
    return m5_dsa_select(false, sel, scores, qi, wi, idx_k, n_tokens, pos0, idx_heads, idx_head_dim, top_k);
}

#ifdef __HIP_PLATFORM_AMD__
extern "C" int ds4_gpu_m5_flash_select_panel(
        ds4_gpu_tensor *sel, ds4_gpu_tensor *scores,
        const ds4_gpu_tensor *qi, const ds4_gpu_tensor *wi, const ds4_gpu_tensor *idx_k,
        uint32_t n_tokens, uint32_t pos0, uint32_t idx_heads, uint32_t idx_head_dim, uint32_t top_k) {
    return m5_dsa_select(true, sel, scores, qi, wi, idx_k, n_tokens, pos0, idx_heads, idx_head_dim, top_k);
}
#endif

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
    const bool split = head_dim == 256 &&
#ifdef __HIP_PLATFORM_AMD__
        (n_tokens <= 2 || (n_tokens <= 8 && n_heads == 32 && n_kv_heads == 1 && ds4_rocm_is_gfx1151())) &&
#else
        n_tokens <= 2 &&
#endif
        m5_gpu::has_bytes(scratch, (uint64_t)n_tokens * n_heads * parts * 258 * sizeof(float));
    const dim3 grid(paired ? n_heads / 2 : n_heads, n_tokens, split ? parts : 1);
#define M5_ATTN(H) m5_gpu::attn_nope_mqa_kernel<H><<<grid, head_dim, 0, cuda_decode_stream()>>>( \
        (float *)(split ? scratch : out)->ptr, (const float *)q->ptr, (const float *)kv_k->ptr, (const float *)kv_v->ptr, \
        sel ? (const int32_t *)sel->ptr : NULL, \
        n_tokens, pos0, m5_gpu::g_m5_d_pos0, n_heads, n_kv_heads, head_dim, dsa_top_k)
    if (paired) M5_ATTN(2);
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

extern "C" int ds4_gpu_m5_expert_mm_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts,
        const ds4_gpu_tensor *ids, const ds4_gpu_tensor *pool,
        const void *map, uint64_t size, uint64_t offset, uint32_t type,
        uint32_t n_weights, uint32_t ne, uint32_t tokens, uint32_t top_k,
        uint32_t cols, uint32_t rows, bool up, float clamp) {
    const uint64_t stride = m5_gpu::row_bytes(type, cols);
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
#ifdef __HIP_PLATFORM_AMD__
    const bool q2_tiles = type == 10 && !pool && pairs >= 16u * ne && cols % 256 == 0;
    if ((type == 39 || q2_tiles) && ds4_rocm_is_gfx1151() && !g_quality_mode) {
        const dim3 tiles(rows / 64, ne, tokens >= 2048 ? 4 : tokens >= 512 ? 2 : 1);
        auto launch = [&](auto quant) {
            m5_gpu::expert_wmma<decltype(quant)::value><<<tiles, 128, 0, cuda_decode_stream()>>>(
                (float *)out->ptr, (const float *)x->ptr, (const int *)lists->ptr, (const int *)counts->ptr,
                pool ? (const int *)ids->ptr : NULL, w, tokens, top_k, cols, rows, stride, up, clamp);
        };
        if (q2_tiles) launch(std::integral_constant<unsigned, 10>{});
        else launch(std::integral_constant<unsigned, 39>{});
        return m5_gpu::ok_launch("Mistral 5 expert WMMA");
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

#ifdef __HIP_PLATFORM_AMD__
extern "C" int ds4_gpu_m5_flash_try_prefill_pair(
        ds4_gpu_tensor *part, ds4_gpu_tensor *hidden, const ds4_gpu_tensor *latent,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts,
        const void *map, uint64_t size, uint64_t up_off, uint64_t dn_off, uint32_t T, float clamp) {
    constexpr unsigned K = 1536, F = 7168, NE = 512, routes = 10;
    if (T < 820 || T > 6144 || g_quality_mode || !ds4_rocm_is_gfx1151()) return 0;
    const uint64_t pairs = (uint64_t)T * routes;
    if (!m5_gpu::has_bytes(part, pairs * K * sizeof(float)) ||
        !m5_gpu::has_bytes(hidden, pairs * F * sizeof(float)) ||
        !m5_gpu::has_bytes(latent, (uint64_t)T * K * sizeof(float)) ||
        !m5_gpu::has_bytes(lists, (uint64_t)T * NE * sizeof(int)) ||
        !m5_gpu::has_bytes(counts, NE * sizeof(int))) return -1;
    constexpr uint64_t bytes = (uint64_t)NE * K * F / 256 * 84;
    const char *up = m5_gpu::weight_ptr(map, size, up_off, bytes);
    const char *down = m5_gpu::weight_ptr(map, size, dn_off, bytes);
    if (!up || !down) return -1;
    if (((uintptr_t)latent->ptr | (uintptr_t)hidden->ptr) & 15u) return 0;
    if (((uintptr_t)up | (uintptr_t)down) & 3u) return 0;

    // Split the latent once for all experts. The up projection also
    // stores both terms directly where the down projection reads them.
    auto stream = cuda_decode_stream();
    const int *list = (const int *)lists->ptr, *count = (const int *)counts->ptr;
    const unsigned n = T * (K / 4);
    constexpr unsigned B = 5;
    const unsigned panels = NE + (T * routes) / (16 * B);
    auto *packed = (uint4 *)cuda_tmp_alloc(n * sizeof(uint4) + (panels + 1) * sizeof(unsigned), "Flash prefill scratch");
    if (!packed) return -1;
    auto *work = (unsigned *)(packed + n);
    m5_gpu::flash_prefill_jobs<B><<<1, 512, 0, stream>>>(work, count);
    if (!m5_gpu::ok_launch("Flash route tiles")) return -1;
    m5_gpu::flash_split_tokens<<<(n + 255) / 256, 256, 0, stream>>>(
            packed, (const float4 *)latent->ptr, n);
    if (!m5_gpu::ok_launch("Flash latent split")) return -1;
    m5_gpu::flash_prefill_q2<true><<<dim3(F / 128, panels), 256, 0, stream>>>(
            (float *)hidden->ptr, (const float *)packed, list, count, work, up, T, clamp);
    if (!m5_gpu::ok_launch("Flash prefill up")) return -1;
    m5_gpu::flash_prefill_q2<false><<<dim3(K / 128, panels), 256, 0, stream>>>(
            (float *)part->ptr, (const float *)hidden->ptr, list, count, work, down, T, 0.f);
    return m5_gpu::ok_launch("Flash prefill down") ? 1 : -1;
}

extern "C" int ds4_gpu_m5_flash_q2_group(
        ds4_gpu_tensor *out, ds4_gpu_tensor *h, ds4_gpu_tensor *part, ds4_gpu_tensor *groups,
        const ds4_gpu_tensor *latent, const ds4_gpu_tensor *idx, const ds4_gpu_tensor *wt,
        const void *map, uint64_t size, uint64_t up_off, uint64_t dn_off, uint32_t T, float clamp) {
    constexpr uint64_t bytes = 512ull * 7168 * 1536 / 256 * 84;
    if (T < 2 || T > 8 || !ds4_rocm_is_gfx1151()) return 0;
    if (!m5_gpu::has_bytes(out, T * 1536 * 4) || !m5_gpu::has_bytes(h, T * 10 * 7168 * 4) ||
        !m5_gpu::has_bytes(part, T * 10 * 1536 * 4) || !m5_gpu::has_bytes(groups, T * 10 * 4) ||
        !m5_gpu::has_bytes(latent, T * 1536 * 4) || !m5_gpu::has_bytes(idx, T * 10 * 4) ||
        !m5_gpu::has_bytes(wt, T * 10 * 4)) return 0;
    const char *up = m5_gpu::weight_ptr(map, size, up_off, bytes);
    const char *dn = m5_gpu::weight_ptr(map, size, dn_off, bytes);
    if (!up || !dn) return 0;
    if (((uintptr_t)up | (uintptr_t)dn) & 3u) return 0;
    if (((uintptr_t)part->ptr | (uintptr_t)h->ptr) & 15u) return 0;
    const int *ids = (const int *)idx->ptr;
    auto stream = cuda_decode_stream();
    auto *list = (uint32_t *)groups->ptr;
    m5_gpu::flash_route_groups<<<1, 128, 0, stream>>>(list, ids, T * 10);
    // The down scratch is free until the up projection completes.
    m5_gpu::flash_transpose<<<T * 3, 128, 0, stream>>>((float *)part->ptr, (const float *)latent->ptr);
    m5_gpu::flash_grouped_q2<true><<<dim3(3584, T * 10), 64, 0, stream>>>(
        (float *)h->ptr, (const float *)part->ptr, list, ids, up, clamp);
    m5_gpu::flash_grouped_q2<false><<<dim3(768, T * 10), 64, 0, stream>>>(
        (float *)part->ptr, (const float *)h->ptr, list, ids, dn, clamp);
    m5_gpu::flash_grouped_reduce<<<dim3(12, T), 128, 0, stream>>>(
        (float *)out->ptr, (const float *)part->ptr, ids, (const float *)wt->ptr);
    return m5_gpu::ok_launch("Mistral 5 Flash grouped Q2_K");
}
#endif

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
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 moe_up");
}

extern "C" int ds4_gpu_m5_moe_experts_up_sqrelu_buf_tensor(
        ds4_gpu_tensor *h_out, const ds4_gpu_tensor *latent, const ds4_gpu_tensor *slot_idx,
        const ds4_gpu_tensor *w_up_pool, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_slots, uint32_t top_k, uint32_t max_rows,
        uint32_t latent_dim, uint32_t ff_exp, float clamp_scale) {
    const uint64_t row_stride = m5_gpu::row_bytes(weight_type, latent_dim);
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
#ifdef __HIP_PLATFORM_AMD__
    if (weight_type == 10 && n_tokens <= 2 && top_k == 10 && ff_exp == 7168 &&
        latent_dim == 1536 && row_stride == 2352 && ds4_rocm_is_gfx1151()) {
        m5_gpu::flash_down_split_kernel<<<dim3(384, n_tokens), 256, 0, cuda_decode_stream()>>>(
            (float *)out->ptr, (const float *)h_in->ptr, (const int32_t *)top_idx->ptr,
            (const float *)top_w->ptr, W);
        return m5_gpu::ok_launch("Mistral 5 split expert down");
    }
#endif
    const m5_gpu::LaunchMoeDown fn{
        (float *)out->ptr, (const float *)h_in->ptr, (const int32_t *)top_idx->ptr,
        (const float *)top_w->ptr, W,
        n_tokens, top_k, ff_exp, latent_dim, row_stride, exp_stride,
        dim3((latent_dim + 3u) / 4u, n_tokens), cuda_decode_stream()
    };
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 moe_down");
}

extern "C" int ds4_gpu_m5_moe_experts_down_accum_buf_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *h_in,
        const ds4_gpu_tensor *slot_idx, const ds4_gpu_tensor *top_w,
        const ds4_gpu_tensor *w_dn_pool, uint32_t weight_type,
        uint32_t n_tokens, uint32_t n_slots, uint32_t top_k, uint32_t max_rows,
        uint32_t ff_exp, uint32_t latent_dim) {
    const uint64_t row_stride = m5_gpu::row_bytes(weight_type, ff_exp);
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
    return m5_gpu::dispatch_quant(weight_type, fn) && m5_gpu::ok_launch("Mistral 5 moe_down_buf");
}

#ifndef __HIP_PLATFORM_AMD__
extern "C" int ds4_gpu_m5_project_q8_tensor(
        ds4_gpu_tensor *const *out, const ds4_gpu_tensor *x,
        const void *map, uint64_t size, const uint64_t *offsets, const uint32_t *rows,
        uint32_t count, uint32_t tokens, uint32_t cols) {
    if (g_quality_mode || g_q8_dequant_gemm_enabled || tokens > 2 ||
        cols % 256 || !cuda_use_mxfp4_mmq()) return 0;
    if (count > 6 || !count || !cols || !tokens ||
        !m5_gpu::has_bytes(x, (uint64_t)tokens * cols * sizeof(float))) return -1;
    ds4_mmq_projection proj[6];
    for (unsigned i = 0; i < count; i++) {
        if (!m5_gpu::has_bytes(out[i], (uint64_t)tokens * rows[i] * sizeof(float))) return -1;
        proj[i].w = m5_gpu::weight_ptr(map, size, offsets[i], (uint64_t)rows[i] * (cols/32) * 34);
        if (!proj[i].w || !rows[i]) return -1;
        proj[i].out = (float *)out[i]->ptr;
        proj[i].rows = rows[i];
    }
    return ds4_mmq_q8_0_project(proj, count, (const float *)x->ptr, tokens, cols, cuda_decode_stream()) == 0 ? 1 : -1;
}
#endif

#ifdef __HIP_PLATFORM_AMD__
extern "C" int ds4_gpu_m5_flash_pair_norm_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *emb, const ds4_gpu_tensor *hidden,
        const ds4_gpu_tensor *previous, uint32_t previous_rows,
        const void *map, uint64_t size, uint64_t enorm, uint64_t hnorm,
        uint32_t rows, uint32_t dim, float eps) {
    const uint64_t stride = (uint64_t)dim * sizeof(float);
    if (!rows || dim != 5632 || !m5_gpu::has_bytes(out, 2u * stride * rows) ||
        !m5_gpu::has_bytes(emb, stride * rows) || !m5_gpu::has_bytes(hidden, stride * rows) ||
        (previous_rows && !m5_gpu::has_bytes(previous, stride * previous_rows))) return 0;
    const float *e = (const float *)m5_gpu::weight_ptr(map, size, enorm, stride);
    const float *h = (const float *)m5_gpu::weight_ptr(map, size, hnorm, stride);
    if (!e || !h) return 0;
    const float *prev = previous_rows ? (const float *)previous->ptr + (previous_rows - 1u) * dim : NULL;
    m5_gpu::flash_pair_norm_kernel<<<dim3(rows, 2), 256, 0, cuda_decode_stream()>>>(
        (float *)out->ptr, (const float *)emb->ptr, (const float *)hidden->ptr, prev, e, h, dim, eps);
    return m5_gpu::ok_launch("Mistral 5 Flash MTP input");
}

extern "C" int ds4_gpu_m5_flash_project_q8_tensor(
        ds4_gpu_tensor *const *out, const ds4_gpu_tensor *x, const void *map, uint64_t size,
        const uint64_t *offsets, const uint32_t *rows, uint32_t n, uint32_t T, uint32_t K) {
    if (!g_cublas_ready || g_quality_mode || !ds4_rocm_is_gfx1151() ||
        (T < 512 && (T < 2 || T > 8)) || T > INT_MAX ||
        K < 1536 || K > 22528 || K % 128 || !n || n > 6 || (n != 1 && K != 5632)) return 0;
    if (!out || !offsets || !rows || !m5_gpu::has_bytes(x, (uint64_t)T * K * 4)) return -1;
    if ((uintptr_t)x->ptr % 16) return 0;
    const uint64_t stride = (uint64_t)(K / 32) * 34;
    const char *weights[6];
    unsigned largest = 0;
    for (unsigned i = 0; i < n; i++) {
        const unsigned M = rows[i];
        // Flash index projections and the predictor's key/value rows
        // fit the same masked tile as the narrow mixer projections.
        if (M < 1536) {
            if (n == 1) {
                if (T < 512 || K != 5632 || (M != 8 && M != 128 && M != 256 && M != 1024)) return 0;
            } else if (M != 40 && M != 120 && M != 256) return 0;
        } else if (M > 22528 || M % 256) return 0;
        if (!m5_gpu::has_bytes(out[i], (uint64_t)T * M * 4)) return -1;
        weights[i] = m5_gpu::weight_ptr(map, size, offsets[i], M * stride);
        if (!weights[i]) return -1;
        if ((uintptr_t)weights[i] % 2) return 0;
        largest = std::max(largest, M);
    }

    if (T <= 8) {
        if (n != 3 && n != 6) return 0;
        const unsigned gdp[] = {5120, 15360, 7680, 40, 120, 2560};
        const unsigned mqa[] = {8192, 256, 256};
        m5_gpu::flash_mixer_q8_view v = {};
        for (unsigned i = 0; i < n; ++i) {
            if (rows[i] != (n == 6 ? gdp[i] : mqa[i])) return 0;
            v.out[i] = (float *)out[i]->ptr;
            v.weights[i] = weights[i];
        }
        auto *input = (const float *)x->ptr;
        m5_gpu::flash_verify_rows(T, [&](auto count) {
            constexpr unsigned R = decltype(count)::value;
            // More outputs share the same inputs on wide panels. At
            // seven or eight rows, limit unrolling to avoid VGPR spills.
            constexpr unsigned O = R <= 3 ? 1 : R == 4 ? 2 : 8;
            constexpr unsigned U = R == 4 || R >= 7 ? 1 : 2;
            if (n == 6) {
                m5_gpu::flash_mixer_q8<R, O, U, true><<<30880 / (4 * O), 128, 0, cuda_decode_stream()>>>(v, input);
            } else {
                m5_gpu::flash_mixer_q8<R, O, U, false><<<8704 / (4 * O), 128, 0, cuda_decode_stream()>>>(v, input);
            }
        });
        return m5_gpu::ok_launch("Flash Q8 mixer") ? 1 : -1;
    }

    // All of the mixer's input projections read the same normalized rows.
    const uint64_t bytes = (uint64_t)T * K * sizeof(__half);
    auto *xh = (__half *)cuda_tmp_alloc(bytes + ((uint64_t)T + largest) * sizeof(float), "Flash Q8 prefill");
    if (!xh) return -1;
    auto *xs = (float *)((char *)xh + bytes);
    auto *ws = xs + T;
    auto stream = cuda_decode_stream();
    auto pack = [&](auto width) {
        m5_gpu::flash_pack_half<decltype(width)::value><<<T, 256, 0, stream>>>(xs, xh, (const float *)x->ptr, K);
    };
    if (K <= 2048) pack(std::integral_constant<unsigned, 2>{});
    else if (K <= 6144) pack(std::integral_constant<unsigned, 6>{});
    else if (K <= 8192) pack(std::integral_constant<unsigned, 8>{});
    else if (K <= 12288) pack(std::integral_constant<unsigned, 12>{});
    else if (K <= 16384) pack(std::integral_constant<unsigned, 16>{});
    else pack(std::integral_constant<unsigned, 22>{});
    if (!m5_gpu::ok_launch("Flash Q8 activation scales")) return -1;

    // Keep the direct path's FP32 additions at every segment boundary.
    const unsigned segment = K > 4096 ? 1024 : K;
    for (unsigned i = 0; i < n; i++) {
        const unsigned M = rows[i];
        auto *y = (float *)out[i]->ptr;
        const char *w = weights[i];
        m5_gpu::flash_pack_scale<8><<<M, 256, 0, stream>>>(ws, w, K);
        if (!m5_gpu::ok_launch("Flash Q8 weight scales")) return -1;
        auto *q = (const unsigned char *)w;
        if (M < 1536) {
            for (unsigned begin = 0; begin < K; begin += segment) {
                unsigned length = std::min(segment, K - begin);
                m5_gpu::flash_q8_small<8, 32, 128, 8, 4>
                        <<<dim3((M + 127) / 128, (T + 31) / 32), 256, 0, stream>>>(
                                y, q, xh, xs, ws, T, K, M, begin, length);
            }
        } else {
            auto launch = [&](auto group) {
                m5_gpu::flash_dense_q8<decltype(group)::value><<<dim3(M / 256, (T + 95) / 96), 512, 0, stream>>>(
                        y, q, xh, xs, ws, T, K, M);
            };
            if (K <= 15360) launch(std::integral_constant<unsigned, 6>{});
            else launch(std::integral_constant<unsigned, 1>{});
        }
        if (!m5_gpu::ok_launch("Flash Q8 prefill")) return -1;
    }
    return 1;
}

extern "C" int ds4_gpu_m5_flash_mass_tensor(ds4_gpu_tensor *arg, const ds4_gpu_tensor *scores) {
    if (!m5_gpu::has_bytes(arg, 2 * sizeof(int32_t)) ||
        !m5_gpu::has_bytes(scores, 262144 * sizeof(float))) return 0;
    m5_gpu::flash_draft_mass_kernel<<<1, 512, 0, cuda_decode_stream()>>>(
        (int32_t *)arg->ptr, (const float *)scores->ptr);
    return m5_gpu::ok_launch("Mistral 5 Flash draft confidence");
}

extern "C" int ds4_gpu_m5_flash_draft_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t w_offset, int wide_mtp, int greedy) {
    constexpr unsigned V = 262144, E = 5632, stride = E / 32 * 34;
    if (!m5_gpu::has_bytes(out, V * sizeof(float)) ||
        !m5_gpu::has_bytes(x, E * sizeof(float)) || ((uintptr_t)x->ptr & 15u)) return 0;
    const char *w = m5_gpu::weight_ptr(model_map, model_size, w_offset, (uint64_t)V * stride);
    if (!w) return 0;
    const float *input = (const float *)x->ptr;
    float *scores = (float *)out->ptr;
    if (g_quality_mode || !ds4_rocm_is_gfx1151()) {
        qwen4_rocm::matvec_q8<1><<<V/4, 128, 0, cuda_decode_stream()>>>(scores, w, input, 1, E, V, stride);
    } else {
        /* The screen ranks draft candidates only. Each survivor still
         * consumes all E columns. The target always evaluates every ID. */
        const bool cascade = wide_mtp && greedy;
        const unsigned cut = !wide_mtp ? E / 4 : cascade ? 384u : 768u;
        auto stream = cuda_decode_stream();
        qwen4_rocm::matvec_q8<1><<<V/4, 128, 0, stream>>>(scores, w, input, 1, cut, V, stride);
        if (!m5_gpu::ok_launch("Mistral 5 draft screen")) return 0;
        if (cascade) {
            // Nested groups of four and 32 preserve the original IDs.
            // The final 8192 rows use all 5632 predictor channels.
            m5_gpu::flash_draft_finish_kernel<4><<<V/16, 128, 0, stream>>>(scores, w, input, cut, 768);
            if (!m5_gpu::ok_launch("Flash draft refinement")) return 0;
            m5_gpu::flash_draft_finish_kernel<32><<<V/128, 128, 0, stream>>>(scores, w, input, 768, E);
        } else {
            m5_gpu::flash_draft_finish_kernel<16><<<V/64, 128, 0, stream>>>(scores, w, input, cut, E);
        }
    }
    return m5_gpu::ok_launch("Mistral 5 draft head");
}
#endif

extern "C" int ds4_gpu_m5_dense_gemv_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size, uint64_t w_offset, uint32_t weight_type,
        uint32_t n_tokens, uint32_t in_dim, uint32_t out_dim) {
#ifdef __HIP_PLATFORM_AMD__
    if (weight_type == 0 && !ds4_rocm_is_gfx1151()) {
        return ds4_gpu_matmul_f32_tensor(out, model_map, model_size, w_offset,
                                          in_dim, out_dim, x, n_tokens);
    }
#else
    /* Fast Q8 products also quantize the input. For --quality keep it in
     * FP32 for every batch size, including one-token decode and MTP. */
    if (weight_type == 8 && !g_quality_mode && (in_dim & 31u) == 0u) {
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
#ifdef __HIP_PLATFORM_AMD__
    if (weight_type == 0 && in_dim == 5632 && out_dim == 512 &&
        n_tokens >= 820 && n_tokens <= 6144) {
        if (!g_cublas_ready || g_quality_mode ||
            (((uintptr_t)x->ptr | (uintptr_t)out->ptr | (uintptr_t)W) & 15u))
            return ds4_gpu_matmul_f32_tensor(out, model_map, model_size, w_offset,
                                             in_dim, out_dim, x, n_tokens);
        const dim3 grid(16, (n_tokens + 127) / 128);
        m5_gpu::flash_router_prefill<<<grid, 128, 0, cuda_decode_stream()>>>(
            (float *)out->ptr, (const float *)W, (const float *)x->ptr, n_tokens);
        return m5_gpu::ok_launch("Flash prefill router");
    }
    if (weight_type == 0 && in_dim == 5632 && out_dim == 512 && n_tokens >= 2 && n_tokens <= 8) {
        m5_gpu::flash_verify_rows(n_tokens, [&](auto n) {
            m5_gpu::flash_router_rows_kernel<decltype(n)::value><<<512, 256, 0, cuda_decode_stream()>>>(
                (float *)out->ptr, (const float *)W, (const float *)x->ptr);
        });
        return m5_gpu::ok_launch("Mistral 5 Flash router rows");
    }
    if (weight_type == 8 && n_tokens >= 2 && n_tokens <= 8 &&
        !(in_dim & 127u) && !(out_dim & 3u) && !((uintptr_t)x->ptr & 15u) && ds4_rocm_is_gfx1151()) {
        // Short projections have too few output waves to fill the GPU.
        if (in_dim == 5632 && out_dim <= 128) {
            m5_gpu::flash_panel_q8<1, 1, 8><<<dim3(out_dim / 4, n_tokens), 128, 0, cuda_decode_stream()>>>(
                (float *)out->ptr, W, (const float *)x->ptr, in_dim, out_dim, stride);
            return m5_gpu::ok_launch("Flash narrow Q8 projection");
        }
        m5_gpu::flash_verify_rows(n_tokens, [&](auto n) {
            constexpr unsigned T = decltype(n)::value;
            // The vocabulary provides enough rows to share the panel
            // between four outputs without starving the other waves.
            if constexpr (T >= 3) {
                if (in_dim == 5632 && out_dim == 262144) {
                    m5_gpu::flash_panel_q8<T, 4, 2><<<out_dim / 16, 128, 0, cuda_decode_stream()>>>(
                            (float *)out->ptr, W, (const float *)x->ptr, in_dim, out_dim, stride);
                    return;
                }
            }
            constexpr unsigned O = T <= 3 ? 1 : 2;
            constexpr unsigned U = T <= 3 || T == 8 ? 2 : T <= 5 ? 1 : 4;
            m5_gpu::flash_panel_q8<T, O, U><<<(out_dim / O + 3) / 4, 128, 0, cuda_decode_stream()>>>(
                (float *)out->ptr, W, (const float *)x->ptr, in_dim, out_dim, stride);
        });
        return m5_gpu::ok_launch("Mistral 5 Flash verifier Q8");
    }
#endif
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
