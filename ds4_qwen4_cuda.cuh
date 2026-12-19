/* Qwen3.8 Flash Next. Included by ds4_cuda.cu so model residency, streams
 * and temporary allocations have the same lifetime as the other CUDA paths. */

#include "ds4_qwen4_vision.h"

namespace qwen4_cuda {

__device__ __forceinline__ float sum(float x);
__device__ __forceinline__ float sigmoid(float x);
template<unsigned TYPE>
__device__ __forceinline__ float dot(const char *row, const float *x, unsigned n,
        const uint64_t *grid = NULL, const uint8_t *signs = NULL);
__device__ float injection(const float *inj, unsigned hc, unsigned stream);

struct rope_args { float freq[32], scale; unsigned nrot; };
static float rope_freq[32];
static float rope_scale = 1;
static bool rope_set;

static rope_args rope(unsigned nrot, float base) {
    rope_args r = {};
    r.nrot = nrot;
    r.scale = rope_set ? rope_scale : 1;
    for (unsigned i = 0; i < nrot / 2; i++)
        r.freq[i] = rope_set ? rope_freq[i] : powf(base, -2.0f * i / nrot);
    return r;
}

__device__ void apply_rope(float *row, const uint32_t *pos, rope_args r) {
    const unsigned i = threadIdx.x;
    if (i < r.nrot / 2) {
        const float theta = (float)pos[i % 3] * r.freq[i];
        const float c = cosf(theta) * r.scale, s = sinf(theta) * r.scale;
        const float a = row[i], b = row[i + r.nrot / 2];
        row[i] = a * c - b * s;
        row[i + r.nrot / 2] = a * s + b * c;
    }
    __syncwarp();
}

__global__ void attn_prep(float *qout, float *gate, __half *kc, __half *vc,
        float *iqout, float *ikc, const float *qg, const float *kp, const float *vp,
        const float *iq, const float *ik, const uint32_t *pos3,
        const float *gq, const float *gk, const float *giq,
        unsigned H, unsigned Hkv, unsigned D, unsigned Hi, unsigned Di,
        unsigned pos0, float eps, rope_args rp) {
    const unsigned slot = blockIdx.x, t = blockIdx.y, pos = pos0 + t, lane = threadIdx.x;
    __shared__ float row[256];
    if (slot == H + Hkv + Hi) {
        for (unsigned i = lane; i < Di; i += 32) ikc[(uint64_t)pos * Di + i] = ik[(uint64_t)t * Di + i];
        return;
    }
    const bool isq = slot < H, isk = !isq && slot < H + Hkv;
    const unsigned h = isq ? slot : isk ? slot - H : slot - H - Hkv;
    const unsigned dim = isq || isk ? D : Di;
    const float *src = isq ? qg + ((uint64_t)t * H + h) * 2 * D :
                      isk ? kp + ((uint64_t)t * Hkv + h) * D : iq + ((uint64_t)t * Hi + h) * Di;
    const float *gamma = isq ? gq : isk ? gk : giq;
    const unsigned npt = dim / 32;
    float ss = 0;
    for (unsigned i = 0; i < npt; i++) { const float v = src[lane * npt + i]; ss += v * v; }
    const float inv = rsqrtf(sum(ss) / dim + eps);
    for (unsigned i = lane; i < dim; i += 32) row[i] = src[i] * inv * gamma[i];
    __syncwarp();
    apply_rope(row, pos3 + (uint64_t)pos * 4, rp);
    for (unsigned i = lane; i < dim; i += 32) {
        if (isq) {
            qout[((uint64_t)t * H + h) * D + i] = row[i];
            gate[((uint64_t)t * H + h) * D + i] = src[D + i];
        } else if (isk) {
            kc[((uint64_t)pos * Hkv + h) * D + i] = __float2half_rn(row[i]);
            vc[((uint64_t)pos * Hkv + h) * D + i] = __float2half_rn(vp[((uint64_t)t * Hkv + h) * D + i]);
        } else iqout[((uint64_t)t * Hi + h) * Di + i] = row[i];
    }
}

__global__ void block_key(__half *out, const float *ik, const uint32_t *pos3,
        const float *gamma, unsigned block0, unsigned ratio, unsigned D, float eps, rope_args rp) {
    const unsigned b = block0 + blockIdx.x, lane = threadIdx.x, npt = D / 32;
    __shared__ float row[128];
    float ss = 0, v[4];
    for (unsigned i = 0; i < npt; i++) {
        float a = 0;
        for (unsigned t = 0; t < ratio; t++) a += ik[((uint64_t)b * ratio + t) * D + lane * npt + i];
        v[i] = a / ratio;
        ss += v[i] * v[i];
    }
    const float inv = rsqrtf(sum(ss) / D + eps);
    for (unsigned i = 0; i < npt; i++) row[lane * npt + i] = v[i] * inv * gamma[lane * npt + i];
    __syncwarp();
    apply_rope(row, pos3 + (uint64_t)b * ratio * 4, rp);
    for (unsigned i = lane; i < D; i += 32) out[(uint64_t)b * D + i] = __float2half_rn(row[i]);
}

__global__ void idx_score(float *out, const float *q, const __half *key,
        unsigned N, unsigned H, unsigned D, unsigned pos0, unsigned ratio) {
    const unsigned b = blockIdx.x * 4 + threadIdx.x / 32, t = blockIdx.y, lane = threadIdx.x & 31;
    if (b >= N) return;
    float score = 0;
    if (b >= (pos0 + t + 1) / ratio) score = -3e38f;
    else for (unsigned h = 0; h < H; h++) {
        float a = 0;
        for (unsigned i = lane; i < D; i += 32)
            a += q[((uint64_t)t * H + h) * D + i] * __half2float(key[(uint64_t)b * D + i]);
        score += fmaxf(sum(a), 0);
    }
    if (!lane) out[(uint64_t)t * N + b] = score;
}

__global__ void tile_max(unsigned *out, const float *scores, unsigned N, unsigned tiles) {
    const unsigned tile = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (tile >= tiles) return;
    unsigned v = 0;
    for (unsigned i = tile * 8; i < min(N, tile * 8 + 8); i++)
        v = max(v, __float_as_uint(fmaxf(scores[(uint64_t)t * N + i], 0)));
    out[(uint64_t)t * tiles + tile] = v;
}

#include "ds4_qwen4_index.cuh"

__global__ void idx_expand(int *out, unsigned *count, const int *blocks,
        unsigned K, unsigned ratio, unsigned pos0, unsigned stride) {
    const unsigned t = blockIdx.x, pos = pos0 + t, tail = (pos + 1) / ratio * ratio;
    for (unsigned i = threadIdx.x; i < K * ratio; i += blockDim.x)
        out[(uint64_t)t * stride + i] = blocks[(uint64_t)t * K + i / ratio] * ratio + i % ratio;
    for (unsigned i = tail + threadIdx.x; i <= pos; i += blockDim.x)
        out[(uint64_t)t * stride + K * ratio + i - tail] = i;
    if (!threadIdx.x) count[t] = K * ratio + pos + 1 - tail;
}

template<unsigned D>
__global__ void attention(float *out, float *partial, const float *q, const float *gate,
        const __half *kc, const __half *vc, const int *sel, const unsigned *counts,
        unsigned H, unsigned Hkv, unsigned pos0, unsigned stride, bool sparse,
        unsigned splits, unsigned per, float scale) {
    const unsigned h = blockIdx.x * 4 + threadIdx.x / 32, t = blockIdx.y, split = blockIdx.z;
    if (h >= H) return;
    const unsigned lane = threadIdx.x & 31, kh = h / (H / Hkv), n = sparse ? counts[t] : pos0 + t + 1;
    float qv[D / 32], acc[D / 32] = {}, m = -3e38f, denom = 0;
    for (unsigned i = 0; i < D / 32; i++) qv[i] = q[((uint64_t)t * H + h) * D + lane + 32 * i] * scale;
    for (unsigned j = split * per; j < min(n, (split + 1) * per); j++) {
        const unsigned p = sparse ? (unsigned)sel[(uint64_t)t * stride + j] : j;
        if (p > pos0 + t) continue;
        float score = 0;
        for (unsigned i = 0; i < D / 32; i++) score += qv[i] * __half2float(kc[((uint64_t)p * Hkv + kh) * D + lane + 32 * i]);
        score = sum(score);
        const float nm = fmaxf(m, score), correction = expf(m - nm), w = expf(score - nm);
        denom = denom * correction + w;
        for (unsigned i = 0; i < D / 32; i++) acc[i] = acc[i] * correction + w * __half2float(vc[((uint64_t)p * Hkv + kh) * D + lane + 32 * i]);
        m = nm;
    }
    if (splits == 1) {
        for (unsigned i = 0; i < D / 32; i++) {
            const uint64_t p = ((uint64_t)t * H + h) * D + lane + 32 * i;
            out[p] = (denom > 0 ? acc[i] / denom : 0) * sigmoid(gate[p]);
        }
    } else {
        float *dst = partial + (((uint64_t)t * H + h) * splits + split) * (D + 2);
        if (!lane) { dst[0] = m; dst[1] = denom; }
        for (unsigned i = 0; i < D / 32; i++) dst[2 + lane + 32 * i] = acc[i];
    }
}

__global__ void attn_merge(float *out, const float *partial, const float *gate,
        unsigned H, unsigned D, unsigned splits) {
    const unsigned h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    if (d >= D) return;
    const float *p = partial + ((uint64_t)t * H + h) * splits * (D + 2);
    float m = -3e38f, denom = 0, acc = 0;
    for (unsigned s = 0; s < splits; s++) m = fmaxf(m, p[s * (D + 2)]);
    for (unsigned s = 0; s < splits; s++) {
        const float *row = p + s * (D + 2);
        const float w = row[1] > 0 ? expf(row[0] - m) : 0;
        denom += row[1] * w; acc += row[2 + d] * w;
    }
    const uint64_t i = ((uint64_t)t * H + h) * D + d;
    out[i] = (denom > 0 ? acc / denom : 0) * sigmoid(gate[i]);
}

/* The heads in a KV group share the same selected keys. Keep their output
 * accumulators in registers and use tensor cores for both products. Scaled
 * residual components retain the fine part of the FP32 queries/probabilities;
 * K and V are already half, so neither requires further rounding. */
__global__ void attention_group(float *out, const float *q, const float *gate,
        const __half *kc, const __half *vc, const int *sel, const unsigned *counts,
        unsigned H, unsigned Hkv, unsigned pos0, unsigned stride, bool sparse, float scale) {
#if __CUDA_ARCH__ >= 800
    const unsigned D = 256, tid = threadIdx.x, lane = tid&31, warp = tid/32;
    const unsigned t = blockIdx.y, kh = blockIdx.x, group = H/Hkv;
    const unsigned qr = tid/16, col = tid%16, h = kh*group+qr;
    const unsigned n = sparse ? counts[t] : pos0+t+1;
    __shared__ __align__(32) __half qh[16][264], ql[16][264], kv[32][264];
    union Scores { float part[2][16][32]; __half prob[2][16][40]; };
    __shared__ __align__(32) Scores scores;
    __shared__ float qs[16], max_score[16], denom[16], correction[16];
    __shared__ unsigned positions[32];
    float mx = 0;
    for (unsigned d = col; d < D; d += 16)
        if (qr < group) mx = fmaxf(mx,fabsf(q[((uint64_t)t*H+h)*D+d]*scale));
    for (unsigned off = 8; off; off /= 2) mx = fmaxf(mx,__shfl_xor_sync(0xffffffff,mx,off,16));
    const int exp = mx > 0 ? max(-120,min(120,(int)((__float_as_uint(mx)>>23)&255)-127)) : 0;
    const float inv = ldexpf(1,-exp);
    if (!col) { qs[qr] = ldexpf(1,exp); max_score[qr] = -3e38f; denom[qr] = 0; }
    for (unsigned d = col; d < D; d += 16) {
        const float v = qr < group ? q[((uint64_t)t*H+h)*D+d]*scale*inv : 0;
        qh[qr][d] = __float2half_rn(v);
        ql[qr][d] = __float2half_rn((v-__half2float(qh[qr][d]))*4096);
    }
    float result[4][4] = {};
    __syncthreads();
    for (unsigned j0 = 0; j0 < n; j0 += 32) {
        if (tid < 32) {
            const unsigned j = j0+tid;
            const unsigned p = j < n ? (sparse ? (unsigned)sel[(uint64_t)t*stride+j] : j) : UINT_MAX;
            positions[tid] = p <= pos0+t ? p : UINT_MAX;
        }
        __syncthreads();
        for (unsigned i = tid*8; i < 32*D; i += 256*8) {
            const unsigned r = i/D, d = i%D, p = positions[r];
            tt_cp_async_16B(&kv[r][d],kc+((uint64_t)(p == UINT_MAX ? 0 : p)*Hkv+kh)*D+d,p != UINT_MAX);
        }
        tt_cp_async_commit();
        tt_cp_async_wait_group<0>();
        __syncthreads();
        float hi[4] = {}, lo[4] = {};
        const unsigned split = warp/4, key0 = (warp%4)*8;
        for (unsigned k = split*128; k < (split+1)*128; k += 16) {
            uint32_t ah[4], al[4], b[2];
            tt_ldmatrix_x4(ah,&qh[lane%16][k+(lane/16)*8]);
            tt_ldmatrix_x4(al,&ql[lane%16][k+(lane/16)*8]);
            tt_ldmatrix_x2(b,&kv[key0+lane%8][k+((lane%16)/8)*8]);
            tt_mma_m16n8k16_f16_f32(hi,ah,b);
            tt_mma_m16n8k16_f16_f32(lo,al,b);
        }
        #pragma unroll
        for (unsigned i = 0; i < 4; i++)
            scores.part[split][tt_mma_c_i(lane,i)][key0+tt_mma_c_j(lane,i)] = hi[i]+lo[i]*0x1p-12f;
        __syncthreads();
        float prob[2], peak = max_score[qr];
        #pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            const unsigned key = col+i*16;
            prob[i] = positions[key] != UINT_MAX ?
                (scores.part[0][qr][key]+scores.part[1][qr][key])*qs[qr] : -3e38f;
            peak = fmaxf(peak,prob[i]);
        }
        for (unsigned off = 8; off; off /= 2) peak = fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,off,16));
        const float old = expf(max_score[qr]-peak);
        float total = 0;
        #pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            prob[i] = positions[col+i*16] != UINT_MAX ? expf(prob[i]-peak) : 0;
            total += prob[i];
        }
        for (unsigned off = 8; off; off /= 2) total += __shfl_xor_sync(0xffffffff,total,off,16);
        __syncthreads();
        if (!col) {
            correction[qr] = old;
            max_score[qr] = peak;
            denom[qr] = denom[qr]*old+total;
        }
        #pragma unroll
        for (unsigned i = 0; i < 2; i++) {
            const __half p = __float2half_rn(prob[i]);
            scores.prob[0][qr][col+i*16] = p;
            scores.prob[1][qr][col+i*16] = __float2half_rn((prob[i]-__half2float(p))*4096);
        }
        for (unsigned i = tid*8; i < 32*D; i += 256*8) {
            const unsigned r = i/D, d = i%D, p = positions[r];
            tt_cp_async_16B(&kv[r][d],vc+((uint64_t)(p == UINT_MAX ? 0 : p)*Hkv+kh)*D+d,p != UINT_MAX);
        }
        tt_cp_async_commit();
        tt_cp_async_wait_group<0>();
        __syncthreads();
        #pragma unroll
        for (unsigned tile = 0; tile < 4; tile++) {
            float hi[4] = {}, lo[4] = {};
            #pragma unroll
            for (unsigned k = 0; k < 32; k += 16) {
                uint32_t ah[4], al[4], b[2];
                tt_ldmatrix_x4(ah,&scores.prob[0][lane%16][k+(lane/16)*8]);
                tt_ldmatrix_x4(al,&scores.prob[1][lane%16][k+(lane/16)*8]);
                tt_ldmatrix_x2_trans(b,&kv[k+lane%16][warp*32+tile*8]);
                tt_mma_m16n8k16_f16_f32(hi,ah,b);
                tt_mma_m16n8k16_f16_f32(lo,al,b);
            }
            #pragma unroll
            for (unsigned i = 0; i < 4; i++) result[tile][i] =
                result[tile][i]*correction[tt_mma_c_i(lane,i)]+(hi[i]+lo[i]*0x1p-12f);
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned tile = 0; tile < 4; tile++) {
        #pragma unroll
        for (unsigned i = 0; i < 4; i++) {
            const unsigned r = tt_mma_c_i(lane,i), d = warp*32+tile*8+tt_mma_c_j(lane,i);
            if (r < group) {
                const uint64_t dst = ((uint64_t)t*H+kh*group+r)*D+d;
                out[dst] = (denom[r] > 0 ? result[tile][i]/denom[r] : 0)*sigmoid(gate[dst]);
            }
        }
    }
#endif
}

static bool tensor(const ds4_gpu_tensor *t, uint64_t bytes) {
    return t && t->ptr && bytes <= t->bytes;
}

static uint64_t row_bytes(uint32_t type, uint64_t n) {
    switch (type) {
    case 0: return n * 4;
    case 1: case 30: return n * 2;
    case 2: return n % 32 ? 0 : n / 32 * 18;
    case 8: return n % 32 ? 0 : n / 32 * 34;
    case 39: return n % 32 ? 0 : n / 32 * 17;
    case 10: return n % 256 ? 0 : n / 256 * 84;
    case 12: return n % 256 ? 0 : n / 256 * 144;
    case 16: return n % 256 ? 0 : n / 256 * 66;
    default: return 0;
    }
}

static const char *weight(const void *map, uint64_t size, uint64_t off, uint64_t bytes) {
    if (!map || !bytes || off > size || bytes > size - off) return NULL;
    return cuda_resolve_weight_ptr(map, off, bytes, 0, "Qwen weights");
}

static int launched(void) { return cuda_ok(cudaGetLastError(), "Qwen kernel"); }

__device__ __forceinline__ float sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

__device__ __forceinline__ float block_sum(float x, float *shared) {
    x = sum(x);
    if (!(threadIdx.x & 31)) shared[threadIdx.x / 32] = x;
    __syncthreads();
    float result = 0;
    for (unsigned i = 0; i < blockDim.x / 32; i++) result += shared[i];
    __syncthreads();
    return result;
}

__device__ __forceinline__ float sigmoid(float x) {
    const float e = expf(-fabsf(x));
    return x >= 0 ? 1.0f / (1.0f + e) : e / (1.0f + e);
}

__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }
__device__ __forceinline__ float softplus(float x) {
    return x > 20 ? x : x < -20 ? expf(x) : log1pf(expf(x));
}

/* These readers preserve the GGUF values, including padded Q2_K down rows.
 * Templates remove unused formats from each matrix kernel. */
template<unsigned TYPE>
__device__ __forceinline__ float value(const char *row, unsigned i,
        const uint64_t *grid_table = NULL, const uint8_t *sign_table = NULL) {
    if (TYPE == 0) return ((const float *)row)[i];
    if (TYPE == 1) return __half2float(((const __half *)row)[i]);
    if (TYPE == 30) return __bfloat162float(((const __nv_bfloat16 *)row)[i]);
    if (TYPE == 8) {
        const char *b = row + (i / 32) * 34;
        return __half2float(*(const __half *)b) * (float)((const int8_t *)b)[2 + i % 32];
    }
    if (TYPE == 2) {
        const uint8_t *b = (const uint8_t *)row + (i / 32) * 18;
        return __half2float(*(const __half *)b) *
            (float)((int)((b[2 + i % 16] >> (4 * (i % 32 / 16))) & 15) - 8);
    }
    if (TYPE == 39) {
        const uint8_t *b = (const uint8_t *)row + (i / 32) * 17;
        const unsigned q = (b[1 + i % 16] >> (4 * (i % 32 / 16))) & 15;
        const float levels[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
        const float scale = b[0] == 0 ? 0x1p-127f : __uint_as_float((unsigned)b[0] << 23);
        return (q & 8 ? -levels[q & 7] : levels[q & 7]) * scale;
    }
    if (TYPE == 10) {
        const cuda_block_q2_K *b = (const cuda_block_q2_K *)row + i / 256;
        const unsigned j = i % 256, sc = b->scales[j / 16];
        const unsigned q = (b->qs[j / 128 * 32 + j % 32] >> (2 * (j % 128 / 32))) & 3;
        return dev_f16_to_f32(b->d) * (sc & 15) * q - dev_f16_to_f32(b->dmin) * (sc >> 4);
    }
    if (TYPE == 12) {
        const cuda_block_q4_K *b = (const cuda_block_q4_K *)row + i / 256;
        const unsigned j = i % 256, group = j / 32;
        unsigned sc, mn;
        if (group < 4) { sc = b->scales[group] & 63; mn = b->scales[group + 4] & 63; }
        else {
            sc = (b->scales[group + 4] & 15) | ((b->scales[group - 4] >> 6) << 4);
            mn = (b->scales[group + 4] >> 4) | ((b->scales[group] >> 6) << 4);
        }
        const unsigned q = (b->qs[j / 64 * 32 + j % 32] >> (4 * (group & 1))) & 15;
        return dev_f16_to_f32(b->d) * sc * q - dev_f16_to_f32(b->dmin) * mn;
    }
    if (TYPE == 16) {
        const cuda_block_iq2_xxs *b = (const cuda_block_iq2_xxs *)row + i / 256;
        const unsigned j = i % 256, group = j / 32, sub = j % 32 / 8;
        const uint16_t *p = b->qs + group * 4;
        const unsigned grid_ids = (unsigned)p[0] | ((unsigned)p[1] << 16);
        const unsigned signs_scale = (unsigned)p[2] | ((unsigned)p[3] << 16);
        const unsigned gi = (grid_ids >> (8 * sub)) & 255, si = (signs_scale >> (7 * sub)) & 127;
        const uint64_t grid = grid_table ? grid_table[gi] : cuda_iq2xxs_grid[gi];
        const unsigned signs = sign_table ? sign_table[si] : cuda_ksigns_iq2xs[si];
        float v = (float)((grid >> (8 * (j & 7))) & 255);
        if (signs & (1u << (j & 7))) v = -v;
        return dev_f16_to_f32(b->d) * (.5f + (signs_scale >> 28)) * .25f * v;
    }
    return 0;
}

__device__ __forceinline__ float scalar(const char *row, unsigned i, unsigned type) {
    switch (type) {
    case 0: return value<0>(row, i);
    case 1: return value<1>(row, i);
    case 2: return value<2>(row, i);
    case 8: return value<8>(row, i);
    case 30: return value<30>(row, i);
    case 39: return value<39>(row, i);
    default: return 0;
    }
}

template<unsigned TYPE>
__device__ __forceinline__ float4 value4(const char *row, unsigned i,
        const uint64_t *grid_table, const uint8_t *sign_table) {
    float4 out;
    float *v = (float *)&out;
    if (TYPE == 1) {
        const uint2 bits = *(const uint2 *)(row+i*2);
        const float2 a = __half22float2(*(__half2 *)&bits.x), b = __half22float2(*(__half2 *)&bits.y);
        out = make_float4(a.x,a.y,b.x,b.y);
    } else if (TYPE == 30) {
        const uint2 bits = *(const uint2 *)(row+i*2);
        out = make_float4(__uint_as_float(bits.x << 16), __uint_as_float(bits.x & 0xffff0000u),
                          __uint_as_float(bits.y << 16), __uint_as_float(bits.y & 0xffff0000u));
    } else if (TYPE == 0) {
        out = *(const float4 *)(row+i*4);
    } else if (TYPE == 8) {
        const char *b = row+(i/32)*34;
        const float scale = __half2float(*(const __half *)b);
        const uint16_t *q = (const uint16_t *)(b+2+i%32);
        out = make_float4((float)(int8_t)q[0]*scale,(float)(int8_t)(q[0]>>8)*scale,
                         (float)(int8_t)q[1]*scale,(float)(int8_t)(q[1]>>8)*scale);
    } else if (TYPE == 39) {
        const uint8_t *b = (const uint8_t *)row+(i/32)*17;
        const float scale = b[0] == 0 ? 0x1p-127f : __uint_as_float((unsigned)b[0]<<23);
        unsigned packed;
        memcpy(&packed,b+1+i%16,4);
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) {
            const unsigned q = (packed>>(k*8+(i%32/16)*4))&15, mag = q&7;
            const float level = mag < 2 ? .5f*mag : __uint_as_float(((mag/2+126)<<23)|((mag&1)<<22));
            v[k] = (q&8 ? -level : level)*scale;
        }
    } else if (TYPE == 16) {
        const cuda_block_iq2_xxs *b = (const cuda_block_iq2_xxs *)row+i/256;
        const unsigned j = i%256, sub = (j%32)/8;
        const uint16_t *p = b->qs+(j/32)*4;
        const unsigned ids = (unsigned)p[0]|((unsigned)p[1]<<16);
        const unsigned ss = (unsigned)p[2]|((unsigned)p[3]<<16);
        const uint64_t grid = grid_table[(ids>>(8*sub))&255];
        const unsigned signs = sign_table[(ss>>(7*sub))&127];
        const float scale = dev_f16_to_f32(b->d)*(.5f+(ss>>28))*.25f;
        /* Apply four signs before conversion. IQ2's nonzero magnitudes keep
         * the packed negations from carrying into neighboring bytes. */
        const unsigned offset = j&7;
        const unsigned bits = (((signs>>offset)&15)*0x00204081u)&0x01010101u;
        const unsigned packed = (((unsigned)(grid>>(8*offset)))^(bits*255u))+bits;
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) {
            v[k] = scale*(float)(int8_t)(packed>>(8*k));
        }
    } else if (TYPE == 10 || TYPE == 12) {
        const unsigned j = i%256;
        unsigned sc, mn, qs, shift;
        float d, dm;
        if (TYPE == 10) {
            const cuda_block_q2_K *b = (const cuda_block_q2_K *)row+i/256;
            const unsigned s = b->scales[j/16];
            sc = s&15; mn = s>>4;
            d = dev_f16_to_f32(b->d); dm = dev_f16_to_f32(b->dmin);
            qs = *(const unsigned *)(b->qs+(j/128)*32+j%32);
            shift = 2*((j%128)/32);
        } else {
            const cuda_block_q4_K *b = (const cuda_block_q4_K *)row+i/256;
            const unsigned group = j/32;
            if (group < 4) { sc = b->scales[group]&63; mn = b->scales[group+4]&63; }
            else {
                sc = (b->scales[group+4]&15)|((b->scales[group-4]>>6)<<4);
                mn = (b->scales[group+4]>>4)|((b->scales[group]>>6)<<4);
            }
            d = dev_f16_to_f32(b->d); dm = dev_f16_to_f32(b->dmin);
            qs = *(const unsigned *)(b->qs+(j/64)*32+j%32);
            shift = 4*(group&1);
        }
        const float scale = d*sc, offset = dm*mn;
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) v[k] = scale*((qs>>(8*k+shift))&(TYPE == 10 ? 3 : 15))-offset;
    } else {
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) v[k] = value<TYPE>(row,i+k,grid_table,sign_table);
    }
    return out;
}

static uint64_t expert_row_bytes(unsigned type, unsigned K) {
    if (type == 10 && K % 32) return 0;
    return row_bytes(type, type == 10 ? ((uint64_t)K + 255) / 256 * 256 : K);
}

__global__ void router(int *selected, float *weights, const float *logits,
        const float *x, const char *gate, float *shared_gate,
        unsigned NE, unsigned NS, unsigned K, unsigned type) {
    const unsigned t = blockIdx.x, tid = threadIdx.x;
    __shared__ float p[512], maxima[256], red[32];
    __shared__ unsigned ids[256];
    float mx = -FLT_MAX;
    for (unsigned e = tid; e < NE; e += 256) mx = fmaxf(mx, logits[(uint64_t)t * NE + e]);
    maxima[tid] = mx;
    __syncthreads();
    for (unsigned stride = 128; stride; stride /= 2) {
        if (tid < stride) maxima[tid] = fmaxf(maxima[tid], maxima[tid + stride]);
        __syncthreads();
    }
    mx = maxima[0];
    float ps = 0;
    for (unsigned e = tid; e < NE; e += 256) { p[e] = expf(logits[(uint64_t)t * NE + e] - mx); ps += p[e]; }
    const float total = block_sum(ps, red);
    for (unsigned e = tid; e < NE; e += 256) p[e] /= total;
    if (K) {
        float v = 0;
        for (unsigned i = tid; i < K; i += 256) v += scalar(gate, i, type) * x[(uint64_t)t * K + i];
        v = block_sum(v, red);
        if (!tid) shared_gate[t] = v;
    }
    __syncthreads();
    for (unsigned s = 0; s < NS; s++) {
        float best = -1;
        unsigned id = UINT_MAX;
        for (unsigned e = tid; e < NE; e += 256) if (p[e] > best) { best = p[e]; id = e; }
        maxima[tid] = best; ids[tid] = id;
        __syncthreads();
        for (unsigned stride = 128; stride; stride /= 2) {
            if (tid < stride && (maxima[tid + stride] > maxima[tid] ||
                (maxima[tid + stride] == maxima[tid] && ids[tid + stride] < ids[tid]))) {
                maxima[tid] = maxima[tid + stride]; ids[tid] = ids[tid + stride];
            }
            __syncthreads();
        }
        if (!tid) {
            selected[(uint64_t)t * NS + s] = ids[0];
            weights[(uint64_t)t * NS + s] = maxima[0];
            p[ids[0]] = -1;
        }
        __syncthreads();
    }
    if (tid < NS) {
        float denom = 0;
        for (unsigned s = 0; s < NS; s++) denom += weights[(uint64_t)t * NS + s];
        red[tid] = denom;
    }
    __syncthreads();
    if (tid < NS) weights[(uint64_t)t * NS + tid] /= red[tid];
}

template<unsigned TYPE, bool DOWN, bool BF16_SHARED = false>
__global__ void moe_mv(float *out, const float *x, const int *selected,
        const char *w0, const char *w1, const char *sh0, const char *sh1,
        unsigned shared_type, unsigned NE, unsigned NS, unsigned K, unsigned M,
        uint64_t rb, uint64_t srb) {
    if (BF16_SHARED) shared_type = 30;
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32, slot = blockIdx.y, t = blockIdx.z;
    __shared__ uint64_t grid_table[TYPE == 16 ? 256 : 1];
    __shared__ uint8_t sign_table[TYPE == 16 ? 128 : 1];
    if (TYPE == 16) {
        for (unsigned i = threadIdx.x; i < 256; i += blockDim.x) grid_table[i] = cuda_iq2xxs_grid[i];
        for (unsigned i = threadIdx.x; i < 128; i += blockDim.x) sign_table[i] = cuda_ksigns_iq2xs[i];
        __syncthreads();
    }
    if (row >= M) return;
    const bool shared = slot == NS;
    const unsigned stride = NS + (shared_type != UINT_MAX);
    const uint64_t pair = (uint64_t)t * stride + slot;
    const float *xt = x + (DOWN ? pair : t) * K;
    float a = 0, b = 0;
    if (shared) {
        for (unsigned i = threadIdx.x & 31; i < K; i += 32) {
            const float av = scalar(sh0 + row * srb, i, shared_type);
            /* The generic gate rounds the product before the add; its up
             * and down projections use fused multiply-add. */
            if (BF16_SHARED && !DOWN) a += __fmul_rn(av, xt[i]);
            else a += av * xt[i];
            if (!DOWN) b += scalar(sh1 + row * srb, i, shared_type) * xt[i];
        }
        a = sum(a); b = sum(b);
    } else {
        const int e = selected[(uint64_t)t * NS + slot];
        if (e >= 0 && (unsigned)e < NE) {
            const uint64_t off = ((uint64_t)e * M + row) * rb;
            if ((TYPE == 16 || TYPE == 10 || TYPE == 12 || TYPE == 39) && !((uintptr_t)xt&15)) {
                for (unsigned i = (threadIdx.x&31)*4; i < K; i += 128) {
                    const float4 xv = *(const float4 *)(xt+i);
                    const float4 av = value4<TYPE>(w0+off,i,grid_table,sign_table);
                    a += av.x*xv.x; a += av.y*xv.y; a += av.z*xv.z; a += av.w*xv.w;
                    if (!DOWN) {
                        const float4 bv = value4<TYPE>(w1+off,i,grid_table,sign_table);
                        b += bv.x*xv.x; b += bv.y*xv.y; b += bv.z*xv.z; b += bv.w*xv.w;
                    }
                }
                a = sum(a); b = sum(b);
            } else {
                a = dot<TYPE>(w0+off,xt,K,grid_table,sign_table);
                if (!DOWN) b = dot<TYPE>(w1+off,xt,K,grid_table,sign_table);
            }
        }
    }
    if (!(threadIdx.x & 31)) out[pair * M + row] = DOWN ? a : silu(a) * b;
}

static int moe_mv_dispatch(float *out, const float *x, const int *sel,
        const char *w0, const char *w1, const char *s0, const char *s1,
        unsigned type, unsigned st, unsigned NE, unsigned T, unsigned NS, unsigned K, unsigned M, bool down) {
    const uint64_t rb = expert_row_bytes(type, K), srb = row_bytes(st, K);
    const dim3 grid((M + 3) / 4, NS + (st != UINT_MAX), T);
#define QWEN_MOE_CALL(TYPE, BF16) \
    if (down) moe_mv<TYPE, true, BF16><<<grid,128,0,cuda_decode_stream()>>>(out,x,sel,w0,w1,s0,s1,st,NE,NS,K,M,rb,srb); \
    else moe_mv<TYPE, false, BF16><<<grid,128,0,cuda_decode_stream()>>>(out,x,sel,w0,w1,s0,s1,st,NE,NS,K,M,rb,srb)
#define QWEN_MOE(TYPE) case TYPE: QWEN_MOE_CALL(TYPE, false); break
    switch (type) {
    QWEN_MOE(0); QWEN_MOE(1); QWEN_MOE(2); QWEN_MOE(8); QWEN_MOE(10);
    case 12:
        /* Fold the shared expert's BF16 load into the matvec loop. */
        if (st == 30) { QWEN_MOE_CALL(12, true); }
        else { QWEN_MOE_CALL(12, false); }
        break;
    QWEN_MOE(16); QWEN_MOE(30); QWEN_MOE(39);
    default: return 0;
    }
#undef QWEN_MOE
#undef QWEN_MOE_CALL
    return launched();
}

__global__ void moe_reduce(float *out, float *R, const float *inj, const float *part,
        const float *weights, const float *gate, const float *shared,
        unsigned NS, unsigned stride, unsigned D, unsigned hc) {
    const unsigned d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    __shared__ float inject[4];
    if (threadIdx.x < hc) inject[threadIdx.x] = injection(inj + (uint64_t)t * hc * hc * 8, hc, threadIdx.x);
    __syncthreads();
    if (d >= D) return;
    float v = 0;
    for (unsigned s = 0; s < NS; s++) v += weights[(uint64_t)t * NS + s] * part[((uint64_t)t * stride + s) * D + d];
    if (gate) v += sigmoid(gate[t]) * (shared ? shared[(uint64_t)t * D + d] : part[((uint64_t)t * stride + NS) * D + d]);
    out[(uint64_t)t * D + d] = v;
    for (unsigned s = 0; s < hc; s++) R[((uint64_t)t * hc + s) * D + d] += inject[s] * v;
}

__global__ void expert_lists(int *lists, int *counts, const int *selected,
        unsigned pairs, unsigned NE, unsigned cap) {
    __shared__ unsigned counters[512];
    for (unsigned e = threadIdx.x; e < NE; e += blockDim.x) counters[e] = 0;
    __syncthreads();
    for (unsigned p = threadIdx.x; p < pairs; p += blockDim.x) {
        const unsigned e = (unsigned)selected[p];
        if (e < NE) {
            const unsigned i = atomicAdd(counters + e, 1u);
            if (i < cap) lists[(uint64_t)e * cap + i] = p;
        }
    }
    __syncthreads();
    for (unsigned e = threadIdx.x; e < NE; e += blockDim.x) counts[e] = min(counters[e], cap);
}

/* Tiles share dequantized weights across 16 tokens without requantizing the
 * activations. Expert counts determine the work; no expert list is truncated. */
template<unsigned TYPE, bool DOWN, bool EXPERT>
__global__ void matrix(float *out, const float *x, const char *w0, const char *w1,
        const int *lists, const int *counts, unsigned T, unsigned NS, unsigned NO,
        unsigned K, unsigned M, unsigned cap, uint64_t rb) {
    const unsigned r = threadIdx.x % 16, c = threadIdx.x / 16, e = blockIdx.y;
    const unsigned row = blockIdx.x * 16 + r;
    const unsigned count = EXPERT ? (unsigned)counts[e] : T;
    __shared__ float a[16][33], b[16][33], v[16][33];
    for (unsigned t0 = blockIdx.z * 16; t0 < count; t0 += gridDim.z * 16) {
        const unsigned item = t0 + c;
        const int pair = EXPERT && item < count ? lists[(uint64_t)e * cap + item] : (int)item;
        const unsigned tok = EXPERT ? pair / NS : item, slot = EXPERT ? pair % NS : 0;
        float acc = 0, up = 0;
        for (unsigned k0 = 0; k0 < K; k0 += 32) {
            for (unsigned j = threadIdx.x; j < 16 * 32; j += 256) {
                const unsigned rr = j / 32, kk = j % 32, global_row = blockIdx.x * 16 + rr;
                const unsigned logical = k0 + kk;
                const char *wr = w0 + ((uint64_t)(EXPERT ? e : 0) * M + global_row) * rb;
                a[rr][kk] = global_row < M && logical < K ? value<TYPE>(wr, logical) : 0;
                if (EXPERT && !DOWN) {
                    const char *ur = w1 + ((uint64_t)e * M + global_row) * rb;
                    b[rr][kk] = global_row < M && logical < K ? value<TYPE>(ur, logical) : 0;
                }
                const unsigned ti = t0 + rr;
                const int pp = EXPERT && ti < count ? lists[(uint64_t)e * cap + ti] : (int)ti;
                const unsigned tt = EXPERT ? pp / NS : ti, ss = EXPERT ? pp % NS : 0;
                const uint64_t xx = DOWN && EXPERT ? (uint64_t)tt * NO + ss : tt;
                v[rr][kk] = ti < count && logical < K ? x[xx * K + logical] : 0;
            }
            __syncthreads();
            #pragma unroll
            for (unsigned k = 0; k < 32; k++) {
                acc += a[r][k] * v[c][k];
                if (EXPERT && !DOWN) up += b[r][k] * v[c][k];
            }
            __syncthreads();
        }
        if (row < M && item < count) {
            const uint64_t op = EXPERT ? (uint64_t)tok * NO + slot : item;
            out[op * M + row] = EXPERT && !DOWN ? silu(acc) * up : acc;
        }
    }
}

__global__ void expert_tiles(unsigned *prefix, const int *counts, unsigned NE, unsigned nt) {
    unsigned n = 0;
    prefix[0] = 0;
    for (unsigned e = 0; e < NE; e++) {
        n += ((unsigned)counts[e]+nt-1)/nt;
        prefix[e+1] = n;
    }
}

/* Two TF32 components retain the fine part of each FP32 operand. Keep the
 * correction products in their own accumulator: repeatedly adding them to
 * the much larger leading product loses their precision on tensor cores. */
template<unsigned TYPE>
__global__ void matrix_tc(float *out, const float *x, const char *w0,
        unsigned T, unsigned K, unsigned M, uint64_t rb) {
#if __CUDA_ARCH__ >= 800
    namespace wm = nvcuda::wmma;
    const unsigned tid = threadIdx.x, warp = tid/32, r0 = blockIdx.x*64;
    /* Padding separates the banks of adjacent rows in the TF32 fragment
     * loads. The leading planes also hold the completed output tiles. */
    __shared__ __align__(32) float ah[64][36], al[64][36];
    __shared__ __align__(32) float bh[16][36], bl[16][36];
    for (unsigned t0 = blockIdx.z*16; t0 < T; t0 += gridDim.z*16) {
        wm::fragment<wm::accumulator,16,16,8,float> acc, corr, total;
        wm::fill_fragment(acc,0);
        wm::fill_fragment(corr,0);
        wm::fill_fragment(total,0);
        for (unsigned k0 = 0; k0 < K; k0 += 32) {
            for (unsigned j = tid; j < 64*32; j += 128) {
                const unsigned r = j/32, kk = j%32, row = r0+r, col = k0+kk;
                const uint64_t off = (uint64_t)row*rb;
                const float a = row < M && col < K ? value<TYPE>(w0+off,col) : 0;
                ah[r][kk] = wm::__float_to_tf32(a);
                al[r][kk] = wm::__float_to_tf32(a-ah[r][kk]);
            }
            for (unsigned j = tid; j < 16*32; j += 128) {
                const unsigned item = t0+j/32, kk = j%32, col = k0+kk;
                const float b = item < T && col < K ? x[(uint64_t)item*K+col] : 0;
                bh[j/32][kk] = wm::__float_to_tf32(b);
                bl[j/32][kk] = wm::__float_to_tf32(b-bh[j/32][kk]);
            }
            __syncthreads();
            #pragma unroll
            for (unsigned k = 0; k < 32; k += 8) {
                wm::fragment<wm::matrix_a,16,16,8,wm::precision::tf32,wm::row_major> a, alo;
                wm::fragment<wm::matrix_b,16,16,8,wm::precision::tf32,wm::col_major> b, blo;
                wm::load_matrix_sync(a,&ah[warp*16][k],36);
                wm::load_matrix_sync(alo,&al[warp*16][k],36);
                wm::load_matrix_sync(b,&bh[0][k],36);
                wm::load_matrix_sync(blo,&bl[0][k],36);
                wm::mma_sync(corr,alo,blo,corr);
                wm::mma_sync(corr,alo,b,corr);
                wm::mma_sync(corr,a,blo,corr);
                wm::mma_sync(acc,a,b,acc);
            }
            __syncthreads();
            /* Bound tensor-core accumulation depth. CUDA FP32 adds the
             * partial sums, avoiding drift on long HC projection rows. */
            if ((k0+32)%256 == 0 || k0+32 >= K) {
                for (unsigned i = 0; i < acc.num_elements; i++) {
                    total.x[i] += acc.x[i] + corr.x[i];
                }
                wm::fill_fragment(acc,0);
                wm::fill_fragment(corr,0);
            }
        }
        wm::store_matrix_sync(&ah[warp*16][0],total,36,wm::mem_row_major);
        __syncthreads();
        for (unsigned j = tid; j < 64*16; j += 128) {
            const unsigned row = r0+j/16, item = t0+j%16;
            if (row < M && item < T) out[(uint64_t)item*M+row] = ah[j/16][j%16];
        }
        __syncthreads();
    }
#endif
}

__device__ __forceinline__ void mma_tf32(float (&c)[4], const unsigned (&a)[4], const unsigned (&b)[2]) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

template<unsigned TYPE, bool DOWN, unsigned NC>
__global__ void matrix_reg(float *out, const float *x, const char *w0, const char *w1,
        const int *lists, const int *counts, const unsigned *tiles, unsigned NE,
        unsigned NS, unsigned NO, unsigned K, unsigned M, unsigned cap, uint64_t rb) {
#if __CUDA_ARCH__ >= 800
    const unsigned lane = threadIdx.x&31, warp = threadIdx.x/32;
    const unsigned row_tiles = (M+31)/32, job = blockIdx.x/row_tiles;
    if (job >= tiles[NE]) return;
    __shared__ uint64_t grid_table[TYPE == 16 ? 256 : 1];
    __shared__ uint8_t sign_table[TYPE == 16 ? 128 : 1];
    if (TYPE == 16) {
        for (unsigned i = threadIdx.x; i < 256; i += blockDim.x) grid_table[i] = cuda_iq2xxs_grid[i];
        for (unsigned i = threadIdx.x; i < 128; i += blockDim.x) sign_table[i] = cuda_ksigns_iq2xs[i];
        __syncthreads();
    }
    unsigned e = 0, end = NE;
    while (e < end) {
        const unsigned mid = (e+end)/2;
        if (tiles[mid+1] <= job) e = mid+1;
        else end = mid;
    }
    const unsigned count = counts[e], t0 = (job-tiles[e])*16*NC;
    const unsigned r0 = (blockIdx.x%row_tiles)*32+(warp%2)*16, c0 = t0+(warp/2)*8*NC;
    if (r0 >= M || c0 >= count) return;
    float acc[NC][4] = {}, corr[NC][4] = {}, total[NC][4] = {};
    float uacc[NC][4] = {}, ucorr[NC][4] = {}, utotal[NC][4] = {};
    const float *xp[NC];
    #pragma unroll
    for (unsigned nc = 0; nc < NC; nc++) {
        const unsigned item = c0+nc*8+lane/4;
        const unsigned pair = item < count ? lists[(uint64_t)e*cap+item] : 0;
        xp[nc] = x+(DOWN ? (uint64_t)(pair/NS)*NO+pair%NS : pair/NS)*K;
    }
    for (unsigned k0 = 0; k0 < K; k0 += 8) {
        unsigned a[4], al[4], u[4], ul[4], b[2], bl[2];
        #pragma unroll
        for (unsigned i = 0; i < 4; i++) {
            const unsigned r = r0+lane/4+(i%2)*8, k = k0+lane%4+(i/2)*4;
            const uint64_t off = ((uint64_t)e*M+r)*rb;
            const float v = r < M && k < K ? value<TYPE>(w0+off,k,grid_table,sign_table) : 0;
            const float hi = nvcuda::wmma::__float_to_tf32(v);
            a[i] = __float_as_uint(hi);
            al[i] = __float_as_uint(nvcuda::wmma::__float_to_tf32(v-hi));
            if (!DOWN) {
                const float v = r < M && k < K ? value<TYPE>(w1+off,k,grid_table,sign_table) : 0;
                const float hi = nvcuda::wmma::__float_to_tf32(v);
                u[i] = __float_as_uint(hi);
                ul[i] = __float_as_uint(nvcuda::wmma::__float_to_tf32(v-hi));
            }
        }
        #pragma unroll
        for (unsigned nc = 0; nc < NC; nc++) {
            if (c0+nc*8 >= count) continue;
            const unsigned item = c0+nc*8+lane/4;
            #pragma unroll
            for (unsigned i = 0; i < 2; i++) {
                const unsigned k = k0+lane%4+i*4;
                const float v = item < count && k < K ? xp[nc][k] : 0;
                const float hi = nvcuda::wmma::__float_to_tf32(v);
                b[i] = __float_as_uint(hi);
                bl[i] = __float_as_uint(nvcuda::wmma::__float_to_tf32(v-hi));
            }
            mma_tf32(corr[nc],al,bl);
            mma_tf32(corr[nc],al,b);
            mma_tf32(corr[nc],a,bl);
            mma_tf32(acc[nc],a,b);
            if (!DOWN) {
                mma_tf32(ucorr[nc],ul,bl);
                mma_tf32(ucorr[nc],ul,b);
                mma_tf32(ucorr[nc],u,bl);
                mma_tf32(uacc[nc],u,b);
            }
            if ((k0+8)%256 == 0 || k0+8 >= K) {
                #pragma unroll
                for (unsigned i = 0; i < 4; i++) {
                    total[nc][i] += acc[nc][i]+corr[nc][i];
                    acc[nc][i] = corr[nc][i] = 0;
                    if (!DOWN) { utotal[nc][i] += uacc[nc][i]+ucorr[nc][i]; uacc[nc][i] = ucorr[nc][i] = 0; }
                }
            }
        }
    }
    #pragma unroll
    for (unsigned nc = 0; nc < NC; nc++) {
        #pragma unroll
        for (unsigned i = 0; i < 4; i++) {
            const unsigned row = r0+lane/4+(i/2)*8, item = c0+nc*8+(lane%4)*2+(i%2);
            if (row < M && item < count) {
                const unsigned pair = lists[(uint64_t)e*cap+item];
                out[((uint64_t)(pair/NS)*NO+pair%NS)*M+row] = DOWN ? total[nc][i] : silu(total[nc][i])*utotal[nc][i];
            }
        }
    }
#endif
}

/* Match the half operands of the production Metal expert tiles. Products
 * accumulate in FP32; only the matrix operands are rounded to half. */
template<unsigned TYPE, bool DOWN, unsigned NT, unsigned NR = 64>
__global__ void matrix_half_tile(float *out, const float *x, const char *w0, const char *w1,
        const int *lists, const int *counts, const unsigned *tiles, unsigned NE,
        unsigned NS, unsigned NO, unsigned K, unsigned M, unsigned cap, uint64_t rb) {
#if __CUDA_ARCH__ >= 800
    namespace wm = nvcuda::wmma;
    const unsigned tid = threadIdx.x, warp = tid/32, nr = (M+NR-1)/NR, job = blockIdx.x/nr;
    if (job >= tiles[NE]) return;
    unsigned e = 0, end = NE;
    while (e < end) {
        const unsigned mid = (e+end)/2;
        if (tiles[mid+1] <= job) e = mid+1; else end = mid;
    }
    const unsigned count = counts[e], t0 = (job-tiles[e])*NT, r0 = (blockIdx.x%nr)*NR;
    const unsigned wr = warp%(NR/16), wc = warp/(NR/16);
    constexpr unsigned NC = NT/(8/(NR/16));
    union Tile {
        __half ab[(NR+(DOWN ? 0 : NR)+NT)*72];
        float c[NT][NR];
    };
    __shared__ __align__(32) Tile tile;
    __half (*a)[72] = (__half (*)[72])tile.ab;
    __half (*u)[72] = a+NR;
    __half (*b)[72] = a+NR+(DOWN ? 0 : NR);
    __shared__ uint64_t grid_table[TYPE == 16 ? 256 : 1];
    __shared__ uint8_t sign_table[TYPE == 16 ? 128 : 1];
    if (TYPE == 16) {
        for (unsigned i = tid; i < 256; i += 256) grid_table[i] = cuda_iq2xxs_grid[i];
        for (unsigned i = tid; i < 128; i += 256) sign_table[i] = cuda_ksigns_iq2xs[i];
        __syncthreads();
    }
    wm::fragment<wm::accumulator,16,16,16,float> acc[NC/16], up[NC/16];
    #pragma unroll
    for (unsigned j = 0; j < NC/16; j++) {
        wm::fill_fragment(acc[j],0);
        if (!DOWN) wm::fill_fragment(up[j],0);
    }
    for (unsigned k0 = 0; k0 < K; k0 += 64) {
        for (unsigned i = tid*4; i < NR*64; i += 256*4) {
            const unsigned row = r0+i/64, k = k0+i%64;
            const uint64_t off = ((uint64_t)e*M+row)*rb;
            const float4 av = row < M && k < K ? value4<TYPE>(w0+off,k,grid_table,sign_table) : make_float4(0,0,0,0);
            *(__half2 *)&a[i/64][i%64] = __floats2half2_rn(av.x,av.y);
            *(__half2 *)&a[i/64][i%64+2] = __floats2half2_rn(av.z,av.w);
            if (!DOWN) {
                const float4 uv = row < M && k < K ? value4<TYPE>(w1+off,k,grid_table,sign_table) : make_float4(0,0,0,0);
                *(__half2 *)&u[i/64][i%64] = __floats2half2_rn(uv.x,uv.y);
                *(__half2 *)&u[i/64][i%64+2] = __floats2half2_rn(uv.z,uv.w);
            }
        }
        /* Adjacent lanes gather four consecutive activations each. The two
         * half2 stores give WMMA the same rounded operands as scalar loads. */
        if (TYPE == 12 && !(K % 64) && !((uintptr_t)x & 15)) {
            for (unsigned i = tid * 4; i < NT * 64; i += 256 * 4) {
                const unsigned item = t0 + i / 64, k = k0 + i % 64;
                const unsigned pair = item < count ? lists[(uint64_t)e * cap + item] : 0;
                const uint64_t row = DOWN ? (uint64_t)(pair / NS) * NO + pair % NS : pair / NS;
                const float4 v = item < count ? *(const float4 *)(x + row * K + k) : make_float4(0,0,0,0);
                *(__half2 *)&b[i/64][i%64] = __floats2half2_rn(v.x,v.y);
                *(__half2 *)&b[i/64][i%64+2] = __floats2half2_rn(v.z,v.w);
            }
        } else for (unsigned i = tid; i < NT*64; i += 256) {
            const unsigned item = t0+i/64, k = k0+i%64;
            const unsigned pair = item < count ? lists[(uint64_t)e*cap+item] : 0;
            const uint64_t row = DOWN ? (uint64_t)(pair/NS)*NO+pair%NS : pair/NS;
            b[i/64][i%64] = __float2half_rn(item < count && k < K ? x[row*K+k] : 0);
        }
        __syncthreads();
        #pragma unroll
        for (unsigned k = 0; k < 64; k += 16) {
            wm::fragment<wm::matrix_a,16,16,16,__half,wm::row_major> af, uf;
            wm::load_matrix_sync(af,&a[wr*16][k],72);
            if (!DOWN) wm::load_matrix_sync(uf,&u[wr*16][k],72);
            #pragma unroll
            for (unsigned j = 0; j < NC/16; j++) {
                wm::fragment<wm::matrix_b,16,16,16,__half,wm::col_major> bf;
                wm::load_matrix_sync(bf,&b[wc*NC+j*16][k],72);
                wm::mma_sync(acc[j],af,bf,acc[j]);
                if (!DOWN) wm::mma_sync(up[j],uf,bf,up[j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned j = 0; j < NC/16; j++) {
        if (!DOWN) for (unsigned i = 0; i < acc[j].num_elements; i++)
            acc[j].x[i] = silu(acc[j].x[i])*up[j].x[i];
        /* Store each token's outputs together so a warp writes consecutive
         * features even when the expert list scatters tokens across the batch. */
        wm::store_matrix_sync(&tile.c[wc*NC+j*16][wr*16],acc[j],NR,wm::mem_col_major);
    }
    __syncthreads();
    for (unsigned i = tid; i < NR*NT; i += 256) {
        const unsigned row = r0+i%NR, item = t0+i/NR;
        if (row < M && item < count) {
            const unsigned pair = lists[(uint64_t)e*cap+item];
            out[((uint64_t)(pair/NS)*NO+pair%NS)*M+row] = tile.c[i/NR][i%NR];
        }
    }
#endif
}

/* Keep the packed Q4_K codes in the warp that consumes them. A 16x8
 * instruction computes eight gate rows and the matching up rows, or 16
 * down rows. Only the gathered activations use shared memory. */
template<bool DOWN, unsigned NT>
__global__ __launch_bounds__(256) void matrix_q4_register(float *out, const float *x,
        const char *w0, const char *w1, const int *lists, const int *counts,
        const unsigned *tiles, unsigned NE, unsigned cap) {
#if __CUDA_ARCH__ >= 800
    constexpr unsigned K = DOWN ? 512 : 2048, M = DOWN ? 2048 : 512;
    constexpr unsigned NR = DOWN ? 128 : 64, cols = M/NR;
    const unsigned tid = threadIdx.x, warp = tid/32, lane = tid%32;
    const unsigned job = blockIdx.x/cols;
    if (job >= tiles[NE]) return;
    unsigned e = 0, end = NE;
    while (e < end) {
        const unsigned mid = (e+end)/2;
        if (tiles[mid+1] <= job) e=mid+1; else end=mid;
    }
    const unsigned count = counts[e], t0 = (job-tiles[e])*NT;
    const int *list = lists + (uint64_t)e*cap;
    const unsigned r = blockIdx.x%cols*NR + warp*(NR/8) + lane/4;
    constexpr unsigned rb = (K/256)*sizeof(cuda_block_q4_K);
    const char *rows[2] = {w0 + ((uint64_t)e*M+r)*rb,
        (DOWN ? w0 : w1) + ((uint64_t)e*M+r+(DOWN?8:0))*rb};
    __shared__ __align__(32) __half act[NT][72];
    float acc[NT/8][4] = {};
    uint4 header[2];
    // Each group of four lanes shares one weight row. Together they
    // load 32 bytes and use both nibbles before moving to the next group.
    unsigned codes[2][4], pairs[NT/16];
    float4 vec[NT/16];
    #pragma unroll
    for (unsigned j = 0; j < NT/16; ++j) {
        const unsigned item = t0+j*16+tid/16;
        // Pad with a valid input row. Only real pairs are stored below.
        pairs[j] = item<count ? list[item] : 0;
    }
    auto fetch = [&](unsigned k) {
        #pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            const char *p = rows[i] + (k/256)*sizeof(cuda_block_q4_K);
            if (!(k%256)) header[i] = *(const uint4 *)p;
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j)
                codes[i][j] = *(const uint16_t *)(p+16+(k%256/64)*32+j*8+lane%4*2);
        }
        #pragma unroll
        for (unsigned j = 0; j < NT/16; ++j) {
            const unsigned p = DOWN ? pairs[j] : pairs[j]/8;
            vec[j] = *(const float4 *)(x+(uint64_t)p*K+k+tid%16*4);
        }
    };
    fetch(0);
    for (unsigned k = 0; k < K; k += 64) {
        uint4 h[2]={header[0],header[1]};
        unsigned q[2][4];
        memcpy(q,codes,sizeof(q));
        #pragma unroll
        for (unsigned j = 0; j < NT/16; ++j) {
            const float4 v=vec[j];
            __half *p=&act[j*16+tid/16][tid%16*4];
            *(__half2 *)p = __floats2half2_rn(v.x,v.y);
            *(__half2 *)(p+2) = __floats2half2_rn(v.z,v.w);
        }
        __syncthreads();
        if (k+64<K) fetch(k+64);
        #pragma unroll
        for (unsigned side=0;side<2;side++) {
            const unsigned shift = ((k/32+side)%4)*8;
            uint32_t av[2][4];
            #pragma unroll
            for (unsigned i = 0; i < 2; i++) {
                const unsigned low = h[i].y>>shift, high = h[i].z>>shift, packed = h[i].w>>shift;
                const unsigned sc = k%256<128 ? low&63 : (packed&15) | ((low>>6 & 3)<<4);
                const unsigned mn = k%256<128 ? high&63 : (packed>>4&15) | ((high>>6 & 3)<<4);
                const float scale = dev_f16_to_f32(h[i].x) * sc;
                const float offset = dev_f16_to_f32(h[i].x>>16) * mn;
                #pragma unroll
                for (unsigned j=0;j<4;j++) {
                    const unsigned bits = q[i][j]>>(side*4);
                    __half2 v = __floats2half2_rn(scale*(bits&15)-offset,scale*((bits>>8)&15)-offset);
                    memcpy(&av[j/2][(j%2)*2+i], &v, sizeof(v));
                }
            }
            #pragma unroll
            for (unsigned d=0;d<2;d++) {
                #pragma unroll
                for (unsigned j=0;j<NT/8;j++) {
                    uint32_t bv[2];
                    tt_ldmatrix_x2(bv, &act[j*8+lane%8][side*32+d*16+((lane%16)/8)*8]);
                    tt_mma_m16n8k16_f16_f32(acc[j],av[d],bv);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned i=0;i<NT/8;i++) {
        #pragma unroll
        for (unsigned j=0;j<2;j++) {
            const unsigned t=t0+i*8+lane%4*2+j;
            if (t<count) {
                float *o=out+(uint64_t)list[t]*M+r;
                if (DOWN) { o[0]=acc[i][j]; o[8]=acc[i][j+2]; }
                else o[0]=silu(acc[i][j])*acc[i][j+2];
            }
        }
    }
#endif
}


static int matrix_dispatch(float *out, const float *x, const char *w0, const char *w1,
        const int *lists, const int *counts, unsigned type, unsigned NE, unsigned T,
        unsigned NS, unsigned NO, unsigned K, unsigned M, unsigned cap, bool down) {
    const dim3 grid((M + 15) / 16, lists ? NE : 1, std::min(8u, (T + 15) / 16));
    const uint64_t rb = expert_row_bytes(type, K);
    if (ds4_cuda_attn_tokentile_arch_ok() && !getenv("DS4_CUDA_NO_TF32")) {
        if (lists && !g_quality_mode && (type == 16 || type == 10 || type == 12 || type == 39)) {
            /* The 35B routes eight slots over 256 experts. At 1536 tokens
             * and up, 64x64 tiles balance token padding and weight reuse. */
            const bool q4_35b = type == 12 && NE == 256 && NS == 8;
            const unsigned nt = q4_35b ? (T < 1536 ? 32 : 64) :
                                T < 2048 ? 32 : type == 12 ? 96 : 64;
            unsigned *tiles = (unsigned *)cuda_tmp_alloc(((uint64_t)NE+1)*4,"Qwen expert tiles");
            if (!tiles) return 0;
            expert_tiles<<<1,1,0,cuda_decode_stream()>>>(tiles,counts,NE,nt);
            if (!launched()) return 0;
            /* Wider rows reuse activations; Q2_K down is faster at 64 rows. */
            const bool reg = q4_35b && NO == 8 &&
                !(((uintptr_t)x | (uintptr_t)w0 | (uintptr_t)w1) & 15) &&
                (down ? K == 512 && M == 2048 : K == 2048 && M == 512);
            const unsigned nr = reg ? (down ? 128 : 64) :
                nt == 64 && type != 10 && type != 12 ? 128 : 64;
            const uint64_t blocks = (((uint64_t)T*NS+nt-1)/nt+NE)*((M+nr-1)/nr);
            if (blocks > INT_MAX) return 0;
            if (reg) {
#define QWEN_Q4(DOWN, NT) matrix_q4_register<DOWN,NT><<<blocks,256,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,tiles,NE,cap)
                if (down) {
                    if (nt == 64) QWEN_Q4(true,64);
                    else QWEN_Q4(true,32);
                } else {
                    if (nt == 64) QWEN_Q4(false,64);
                    else QWEN_Q4(false,32);
                }
#undef QWEN_Q4
                return launched();
            }
#define QWEN_HALF(TYPE, DOWN) \
            if (TYPE == 12 && nt == 96) matrix_half_tile<12,DOWN,96><<<blocks,256,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,tiles,NE,NS,NO,K,M,cap,rb); \
            else if (nt == 64) matrix_half_tile<TYPE,DOWN,64,(TYPE == 10 || TYPE == 12 ? 64 : 128)><<<blocks,256,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,tiles,NE,NS,NO,K,M,cap,rb); \
            else matrix_half_tile<TYPE,DOWN,32><<<blocks,256,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,tiles,NE,NS,NO,K,M,cap,rb)
#define QWEN_HALF_TYPE(TYPE) case TYPE: if (down) { QWEN_HALF(TYPE,true); } else { QWEN_HALF(TYPE,false); } break
            switch (type) { QWEN_HALF_TYPE(16); QWEN_HALF_TYPE(10); QWEN_HALF_TYPE(12); QWEN_HALF_TYPE(39); }
#undef QWEN_HALF_TYPE
#undef QWEN_HALF
            return launched();
        }
        unsigned *tiles = NULL;
        dim3 tcgrid((M+63)/64,1,std::min(8u,(T+15)/16));
        if (lists) {
            tiles = (unsigned *)cuda_tmp_alloc(((uint64_t)NE+1)*4,"Qwen expert tile schedule");
            if (!tiles) return 0;
            expert_tiles<<<1,1,0,cuda_decode_stream()>>>(tiles,counts,NE,32);
            if (!launched()) return 0;
            const uint64_t jobs = ((uint64_t)T*NS+31)/32+NE;
            const uint64_t blocks = jobs*((M+31)/32);
            if (blocks > INT_MAX) return 0;
            tcgrid = dim3((unsigned)blocks,1,1);
        }
#define QWEN_TC(TYPE) case TYPE: \
        if (!lists) matrix_tc<TYPE><<<tcgrid,128,0,cuda_decode_stream()>>>(out,x,w0,T,K,M,rb); \
        else if (down) matrix_reg<TYPE,true,2><<<tcgrid,128,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,tiles,NE,NS,NO,K,M,cap,rb); \
        else matrix_reg<TYPE,false,2><<<tcgrid,128,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,tiles,NE,NS,NO,K,M,cap,rb); break
        switch (type) {
        QWEN_TC(0); QWEN_TC(1); QWEN_TC(2); QWEN_TC(8); QWEN_TC(10);
        QWEN_TC(12); QWEN_TC(16); QWEN_TC(30); QWEN_TC(39);
        default: return 0;
        }
#undef QWEN_TC
        return launched();
    }
#define QWEN_MM(TYPE) case TYPE: \
    if (!lists) matrix<TYPE,false,false><<<grid,256,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,T,NS,NO,K,M,cap,rb); \
    else if (down) matrix<TYPE,true,true><<<grid,256,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,T,NS,NO,K,M,cap,rb); \
    else matrix<TYPE,false,true><<<grid,256,0,cuda_decode_stream()>>>(out,x,w0,w1,lists,counts,T,NS,NO,K,M,cap,rb); break
    switch (type) {
    QWEN_MM(0); QWEN_MM(1); QWEN_MM(2); QWEN_MM(8); QWEN_MM(10);
    QWEN_MM(12); QWEN_MM(16); QWEN_MM(30); QWEN_MM(39);
    default: return 0;
    }
#undef QWEN_MM
    return launched();
}

template<unsigned TYPE>
__device__ __forceinline__ float dot(const char *row, const float *x, unsigned n,
        const uint64_t *grid, const uint8_t *signs) {
    float acc = 0;
    if ((TYPE == 1 || TYPE == 30) && !(n%4) && !((uintptr_t)x&15) && !((uintptr_t)row&7)) {
        for (unsigned i = (threadIdx.x&31)*4; i < n; i += 128) {
            const float4 w = value4<TYPE>(row,i,grid,signs), v = *(const float4 *)(x+i);
            acc += w.x*v.x; acc += w.y*v.y; acc += w.z*v.z; acc += w.w*v.w;
        }
    } else {
        for (unsigned i = threadIdx.x & 31; i < n; i += 32) acc += value<TYPE>(row, i, grid, signs) * x[i];
    }
    return sum(acc);
}

template<unsigned TYPE>
__global__ void matvec(float *out, const char *w, const float *x,
                       unsigned K, unsigned M, uint64_t stride) {
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32, tok = blockIdx.y;
    if (row >= M) return;
    const float v = dot<TYPE>(w + row * stride, x + (uint64_t)tok * K, K);
    if (!(threadIdx.x & 31)) out[(uint64_t)tok * M + row] = v;
}

template<unsigned TYPE, unsigned ROWS>
__global__ void matvec_rows(float *out, const char *w, const float *x,
        unsigned T, unsigned K, unsigned M, uint64_t stride) {
    const unsigned row = blockIdx.x*4+threadIdx.x/32, lane = threadIdx.x&31;
    if (row >= M) return;
    float a[ROWS] = {};
    const char *wr = w+(uint64_t)row*stride;
    if ((TYPE == 1 || TYPE == 30) && !(K%4) && !((uintptr_t)x&15) && !((uintptr_t)wr&7)) {
        for (unsigned i = lane*4; i < K; i += 128) {
            const float4 v = value4<TYPE>(wr,i,NULL,NULL);
            #pragma unroll
            for (unsigned t = 0; t < ROWS; t++) if (t < T) {
                const float4 xv = *(const float4 *)(x+(uint64_t)t*K+i);
                a[t] += v.x*xv.x; a[t] += v.y*xv.y; a[t] += v.z*xv.z; a[t] += v.w*xv.w;
            }
        }
    } else {
        for (unsigned i = lane; i < K; i += 32) {
            const float v = value<TYPE>(wr,i);
            #pragma unroll
            for (unsigned t = 0; t < ROWS; t++) if (t < T) a[t] += v*x[(uint64_t)t*K+i];
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < ROWS; t++) if (t < T) {
        const float v = sum(a[t]);
        if (!lane) out[(uint64_t)t*M+row] = v;
    }
}

/* Qwen4-35B projections. Issue several independent BF16 loads together.
 * A two-token verification reads each weight once for both rows. */
template<unsigned K, unsigned T>
__global__ void matvec_bf16(float *out, const char *w, const float *x, unsigned M) {
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= M) return;
    const char *wr = w + (uint64_t)row * K * 2;
    float acc[T] = {};
    #pragma unroll 4
    for (unsigned i = (threadIdx.x & 31) * 4; i < K; i += 128) {
        const float4 b = value4<30>(wr, i, NULL, NULL);
        #pragma unroll
        for (unsigned t = 0; t < T; ++t) {
            const float4 v = *(const float4 *)(x + t * K + i);
            acc[t] += b.x*v.x; acc[t] += b.y*v.y; acc[t] += b.z*v.z; acc[t] += b.w*v.w;
        }
    }
    #pragma unroll
    for (unsigned t = 0; t < T; ++t) {
        const float v = sum(acc[t]);
        if (!(threadIdx.x & 31)) out[(uint64_t)t * M + row] = v;
    }
}

template<unsigned ROWS>
__global__ void matvec_q8(float *out, const char *w, const float *x,
        unsigned T, unsigned K, unsigned M, uint64_t stride) {
    const unsigned row = blockIdx.x*4+threadIdx.x/32, lane = threadIdx.x&31;
    if (row >= M) return;
    const char *wr = w+(uint64_t)row*stride;
    float acc[ROWS] = {};
    auto accumulate = [&](unsigned i) {
        const char *b = wr+(i/32)*34;
        const float scale = __half2float(*(const __half *)b);
        const uint16_t *q = (const uint16_t *)(b+2+i%32);
        const unsigned q01 = q[0], q23 = q[1];
        #pragma unroll
        for (unsigned t = 0; t < ROWS; t++) if (t < T) {
            const float4 v = *(const float4 *)(x+(uint64_t)t*K+i);
            float part = (float)(int8_t)q01*v.x;
            part += (float)(int8_t)(q01>>8)*v.y;
            part += (float)(int8_t)q23*v.z;
            part += (float)(int8_t)(q23>>8)*v.w;
            acc[t] += part*scale;
        }
    };
    if constexpr (ROWS == 1) {
        /* Issue independent weight loads ahead without reordering the sum. */
        #pragma unroll 4
        for (unsigned i = lane*4; i < K; i += 128) accumulate(i);
    } else {
        for (unsigned i = lane*4; i < K; i += 128) accumulate(i);
    }
    #pragma unroll
    for (unsigned t = 0; t < ROWS; t++) if (t < T) {
        const float v = sum(acc[t]);
        if (!lane) out[(uint64_t)t*M+row] = v;
    }
}

static int matvec_dispatch(float *out, const char *w, const float *x,
                           unsigned type, unsigned T, unsigned K, unsigned M) {
    const dim3 grid((M + 3) / 4, T);
    const uint64_t stride = row_bytes(type, K);
    if (!stride) return 0;
    if (type == 30 && T <= 2 && !((uintptr_t)x & 15) && !((uintptr_t)w & 7)) {
#define QWEN_BF16_WIDTH(N) case N: \
        if (T == 1) matvec_bf16<N,1><<<(M+3)/4,128,0,cuda_decode_stream()>>>(out, w, x, M); \
        else matvec_bf16<N,2><<<(M+3)/4,128,0,cuda_decode_stream()>>>(out, w, x, M); \
        return launched()
        switch (K) {
        QWEN_BF16_WIDTH(2048);
        QWEN_BF16_WIDTH(4096);
        QWEN_BF16_WIDTH(8192);
        }
#undef QWEN_BF16_WIDTH
    }
    if (type == 8 && T <= 8 && !((uintptr_t)x&15)) {
#define QWEN_Q8_ROWS(N) matvec_q8<N><<<(M+3)/4,128,0,cuda_decode_stream()>>>(out,w,x,T,K,M,stride)
        if (T == 1) { QWEN_Q8_ROWS(1); }
        else if (T == 2) { QWEN_Q8_ROWS(2); }
        else if (T <= 4) { QWEN_Q8_ROWS(4); }
        else { QWEN_Q8_ROWS(8); }
#undef QWEN_Q8_ROWS
        return launched();
    }
#define QWEN_MV(TYPE) case TYPE: \
    if (T == 2) matvec_rows<TYPE,2><<<(M+3)/4,128,0,cuda_decode_stream()>>>(out,w,x,T,K,M,stride); \
    else if (T > 2 && T <= 4) matvec_rows<TYPE,4><<<(M+3)/4,128,0,cuda_decode_stream()>>>(out,w,x,T,K,M,stride); \
    else if (T > 4 && T <= 8) matvec_rows<TYPE,8><<<(M+3)/4,128,0,cuda_decode_stream()>>>(out,w,x,T,K,M,stride); \
    else matvec<TYPE><<<grid,128,0,cuda_decode_stream()>>>(out,w,x,K,M,stride); break
    switch (type) {
    QWEN_MV(0); QWEN_MV(1); QWEN_MV(2); QWEN_MV(8); QWEN_MV(10);
    QWEN_MV(12); QWEN_MV(16); QWEN_MV(30); QWEN_MV(39);
    default: return 0;
    }
#undef QWEN_MV
    return launched();
}

template<unsigned TYPE>
__global__ void unpack(float *out, const char *w, unsigned K, unsigned M, uint64_t rb) {
    const uint64_t i = (uint64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (i < (uint64_t)K*M) out[i] = value<TYPE>(w+(i/K)*rb,i%K);
}

/* Power-of-two row scaling protects half range. Preserve the residual too,
 * so dense projections retain substantially more than half precision. */
template<unsigned TYPE>
__global__ void pack_half_components(float *scales, __half *hi, __half *lo,
        const char *x, unsigned K, uint64_t rb) {
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    __shared__ float maxima[256], inv;
    float mx = 0;
    for (unsigned k = tid; k < K; k += 256) mx = fmaxf(mx,fabsf(value<TYPE>(x+(uint64_t)row*rb,k)));
    maxima[tid] = mx;
    __syncthreads();
    for (unsigned d = 128; d; d /= 2) {
        if (tid < d) maxima[tid] = fmaxf(maxima[tid],maxima[tid+d]);
        __syncthreads();
    }
    if (!tid) {
        const int e = maxima[0] > 0 ? max(-120,min(120,(int)((__float_as_uint(maxima[0])>>23)&255)-127)) : 0;
        inv = ldexpf(1,-e); scales[row] = ldexpf(1,e);
    }
    __syncthreads();
    for (unsigned k = tid; k < K; k += 256) {
        const float v = value<TYPE>(x+(uint64_t)row*rb,k)*inv;
        const __half h = __float2half_rn(v);
        hi[(uint64_t)row*K+k] = h;
        lo[(uint64_t)row*K+k] = __float2half_rn((v-__half2float(h))*4096);
    }
}

__global__ void dense_rescale(float *out, const float *scales,
        unsigned M, unsigned N) {
    const uint64_t i = (uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if (i < (uint64_t)M*N) out[i] *= scales[i/M];
}

/* Short projections reuse the weights for both activation components.
 * Keep separate FP32 sums and the same scaled residual as the cuBLAS path. */
__global__ void dense_f16_components(float *out, const __half *xh, const __half *xl,
        const __half *w, const float *scales, unsigned T, unsigned K, unsigned M) {
#if __CUDA_ARCH__ >= 800
    namespace wm = nvcuda::wmma;
    const unsigned tid = threadIdx.x, warp = tid/32;
    const unsigned m0 = blockIdx.x*64, t0 = blockIdx.y*64;
    union Tile { __half data[3][64][72]; float result[64][64]; };
    __shared__ __align__(32) Tile tile;
    wm::fragment<wm::accumulator,16,16,16,float> hi[2], lo[2];
    for (unsigned j = 0; j < 2; j++) {
        wm::fill_fragment(hi[j],0);
        wm::fill_fragment(lo[j],0);
    }
    for (unsigned k0 = 0; k0 < K; k0 += 64) {
        for (unsigned i = tid*8; i < 4096; i += 2048) {
            const unsigned r = i/64, k = i%64;
            const bool valid_w = m0+r < M, valid_x = t0+r < T;
            tt_cp_async_16B(&tile.data[0][r][k],w+((uint64_t)(valid_w ? m0+r : 0))*K+k0+k,valid_w);
            tt_cp_async_16B(&tile.data[1][r][k],xh+((uint64_t)(valid_x ? t0+r : 0))*K+k0+k,valid_x);
            tt_cp_async_16B(&tile.data[2][r][k],xl+((uint64_t)(valid_x ? t0+r : 0))*K+k0+k,valid_x);
        }
        tt_cp_async_commit();
        tt_cp_async_wait_group<0>();
        __syncthreads();
        for (unsigned k = 0; k < 64; k += 16) {
            wm::fragment<wm::matrix_a,16,16,16,__half,wm::row_major> a;
            wm::load_matrix_sync(a,&tile.data[0][(warp%4)*16][k],72);
            for (unsigned j = 0; j < 2; j++) {
                wm::fragment<wm::matrix_b,16,16,16,__half,wm::col_major> b, c;
                wm::load_matrix_sync(b,&tile.data[1][(warp/4)*32+j*16][k],72);
                wm::load_matrix_sync(c,&tile.data[2][(warp/4)*32+j*16][k],72);
                wm::mma_sync(hi[j],a,b,hi[j]);
                wm::mma_sync(lo[j],a,c,lo[j]);
            }
        }
        __syncthreads();
    }
    for (unsigned j = 0; j < 2; j++) {
        for (unsigned i = 0; i < hi[j].num_elements; i++) hi[j].x[i] += lo[j].x[i]*0x1p-12f;
        wm::store_matrix_sync(&tile.result[(warp%4)*16][(warp/4)*32+j*16],hi[j],64,wm::mem_row_major);
    }
    __syncthreads();
    for (unsigned i = tid; i < 4096; i += 256) {
        const unsigned m = m0+i%64, t = t0+i/64;
        if (m < M && t < T) out[(uint64_t)t*M+m] = tile.result[i%64][i/64]*scales[t];
    }
#endif
}

/* Use the original BF16 weight matrix and split FP32 activations into two BF16 operands. Accumulate
 * the residual product first so it is only rounded once into the final sum. */
__global__ void split_bf16_activation(uint16_t *hi, uint16_t *lo, const float *x, uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t bits = __float_as_uint(x[i]);
    // Truncation keeps the leading operand finite for every finite input.
    hi[i] = (uint16_t)(bits >> 16);
    const uint32_t tail = __float_as_uint(x[i] - __uint_as_float(bits & 0xffff0000u));
    lo[i] = (uint16_t)((tail + 0x7fffu + ((tail >> 16) & 1u)) >> 16);
}

static int dense_bf16_blas(float *out, const float *x, const char *w,
                           unsigned T, unsigned K, unsigned M) {
    const uint64_t n = (uint64_t)T * K;
    uint16_t *hi = (uint16_t *)cuda_tmp_alloc(n * 2 * sizeof(*hi), "Qwen BF16 activation pair");
    if (!hi) return 0;
    uint16_t *lo = hi + n;
    split_bf16_activation<<<(n + 255) / 256, 256, 0, cuda_decode_stream()>>>(hi, lo, x, n);
    if (!launched()) return 0;
    const float one = 1.0f, zero = 0.0f;
    return cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0), CUBLAS_OP_T, CUBLAS_OP_N, M, T, K,
                &one, w, CUDA_R_16BF, K, lo, CUDA_R_16BF, K, &zero, out, CUDA_R_32F, M,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "Qwen BF16 residual projection") &&
           cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0), CUBLAS_OP_T, CUBLAS_OP_N, M, T, K,
                &one, w, CUDA_R_16BF, K, hi, CUDA_R_16BF, K, &one, out, CUDA_R_32F, M,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "Qwen BF16 leading projection");
}

static int dense_f16_blas(float *out, const float *x, const __half *w,
        unsigned T, unsigned K, unsigned M) {
    const uint64_t xn = (uint64_t)T*K;
    __half *hi = (__half *)cuda_tmp_alloc((xn+T)*4, "Qwen F16 projection scratch");
    if (!hi) return 0;
    __half *lo = hi+xn;
    float *scales = (float *)(lo+xn);
    pack_half_components<0><<<T,256,0,cuda_decode_stream()>>>(scales,hi,lo,(const char *)x,K,(uint64_t)K*4);
    if (!launched()) return 0;
    if (K <= 512 && K%64 == 0 && T >= 32 && ds4_cuda_attn_tokentile_arch_ok()) {
        dense_f16_components<<<dim3((M+63)/64,(T+63)/64),256,0,cuda_decode_stream()>>>(out,hi,lo,w,scales,T,K,M);
        return launched();
    }
    const float zero = 0, one = 1, low = 0x1p-12f;
    if (!cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0),CUBLAS_OP_T,CUBLAS_OP_N,
                M,T,K,&low,w,CUDA_R_16F,K,lo,CUDA_R_16F,K,&zero,out,CUDA_R_32F,M,
                CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT), "Qwen F16 residual projection") ||
        !cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0),CUBLAS_OP_T,CUBLAS_OP_N,
                M,T,K,&one,w,CUDA_R_16F,K,hi,CUDA_R_16F,K,&one,out,CUDA_R_32F,M,
                CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT), "Qwen F16 leading projection")) return 0;
    dense_rescale<<<((uint64_t)M*T+255)/256,256,0,cuda_decode_stream()>>>(out,scales,M,T);
    return launched();
}

__global__ void dense_rescale2(float *out, const float *xs, const float *ws,
        unsigned M, unsigned T, unsigned stride) {
    const uint64_t i = (uint64_t)blockIdx.x*blockDim.x+threadIdx.x;
    if (i < (uint64_t)M*T) {
        const uint64_t dst = (i/M)*stride+i%M;
        out[dst] = out[dst]*xs[i/M]*ws[i%M];
    }
}

static int dense_q8_blas(float *out, const float *x, const char *w,
        unsigned T, unsigned K, unsigned M) {
    const unsigned bound = (unsigned)std::max(UINT64_C(1),(UINT64_C(32)<<20)/((uint64_t)K*4));
    const unsigned tile = std::min(M,bound >= 64 ? bound/64*64 : bound);
    const uint64_t xn = (uint64_t)T*K, wn = (uint64_t)tile*K;
    __half *xh = (__half *)cuda_tmp_alloc((xn+wn+T+tile)*4,"Qwen Q8 projection scratch");
    if (!xh) return 0;
    __half *xl = xh+xn, *wh = xl+xn, *wl = wh+wn;
    float *xs = (float *)(wl+wn), *ws = xs+T;
    pack_half_components<0><<<T,256,0,cuda_decode_stream()>>>(xs,xh,xl,(const char *)x,K,(uint64_t)K*4);
    if (!launched()) return 0;
    const float zero = 0, one = 1, low = 0x1p-12f;
    const uint64_t rb = row_bytes(8,K);
    for (unsigned r = 0; r < M; r += tile) {
        const unsigned n = std::min(tile,M-r);
        pack_half_components<8><<<n,256,0,cuda_decode_stream()>>>(ws,wh,wl,w+(uint64_t)r*rb,K,rb);
        if (!launched()) return 0;
        if (!cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0),CUBLAS_OP_T,CUBLAS_OP_N,
                n,T,K,&low,wl,CUDA_R_16F,K,xh,CUDA_R_16F,K,&zero,out+r,CUDA_R_32F,M,
                CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),"Qwen Q8 weight residual") ||
            !cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0),CUBLAS_OP_T,CUBLAS_OP_N,
                n,T,K,&low,wh,CUDA_R_16F,K,xl,CUDA_R_16F,K,&one,out+r,CUDA_R_32F,M,
                CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),"Qwen Q8 input residual") ||
            !cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0),CUBLAS_OP_T,CUBLAS_OP_N,
                n,T,K,&one,wh,CUDA_R_16F,K,xh,CUDA_R_16F,K,&one,out+r,CUDA_R_32F,M,
                CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),"Qwen Q8 leading product")) return 0;
        dense_rescale2<<<((uint64_t)n*T+255)/256,256,0,cuda_decode_stream()>>>(out+r,xs,ws,n,T,M);
        if (!launched()) return 0;
    }
    return 1;
}

/* Bound the temporary weight expansion instead of retaining an FP32 copy
 * of each projection. cuBLAS uses FP32 math, including FP32 activations. */
static int dense_blas(float *out, const float *x, const char *w,
        unsigned type, unsigned T, unsigned K, unsigned M) {
    const unsigned tile = std::min(M, (unsigned)std::max(UINT64_C(1), (UINT64_C(64)*1024*1024)/((uint64_t)K*4)));
    float *scratch = type ? (float *)cuda_tmp_alloc((uint64_t)tile*K*4, "Qwen dense FP32 tile") : NULL;
    if (type && !scratch) return 0;
    const uint64_t rb = row_bytes(type,K);
    const float alpha = 1, beta = 0;
    for (unsigned r = 0; r < M; r += tile) {
        const unsigned n = std::min(tile,M-r);
        const float *wf = type ? scratch : (const float *)w+(uint64_t)r*K;
        if (type) {
#define QWEN_UNPACK(TYPE) case TYPE: unpack<TYPE><<<((uint64_t)n*K+255)/256,256,0,cuda_decode_stream()>>>(scratch,w+(uint64_t)r*rb,K,n,rb); break
            switch (type) {
            QWEN_UNPACK(1); QWEN_UNPACK(2); QWEN_UNPACK(8); QWEN_UNPACK(10);
            QWEN_UNPACK(12); QWEN_UNPACK(16); QWEN_UNPACK(30); QWEN_UNPACK(39);
            default: return 0;
            }
#undef QWEN_UNPACK
            if (!launched()) return 0;
        }
        if (!cublas_ok(cublasGemmEx(cuda_cublas_for_tier(0),CUBLAS_OP_T,CUBLAS_OP_N,
                n,T,K,&alpha,wf,CUDA_R_32F,K,x,CUDA_R_32F,K,&beta,out+r,CUDA_R_32F,M,
                CUBLAS_COMPUTE_32F_PEDANTIC,CUBLAS_GEMM_DEFAULT), "Qwen FP32 projection")) return 0;
    }
    return 1;
}

__global__ void mtp_stage(float *cat, const float *e, const float *R,
        const float *ge, const float *gh, unsigned E, unsigned hc, float eps) {
    const unsigned row = blockIdx.x, tid = threadIdx.x;
    const bool emb = row == 0;
    const unsigned n = emb ? E : E * hc;
    const float *rs = emb ? e : R;
    __shared__ float red[32];
    float ss = 0;
    for (unsigned i = tid; i < n; i += blockDim.x) ss += rs[i] * rs[i];
    const float inv = rsqrtf(block_sum(ss, red) / n + eps);
    const float *src = emb ? e : R + (uint64_t)(row - 1) * E;
    const float *g = emb ? ge : gh + (uint64_t)(row - 1) * E;
    float *o = cat + (uint64_t)row * 2 * E;
    for (unsigned i = tid; i < E; i += blockDim.x) {
        o[(emb ? 0 : E) + i] = src[i] * inv * g[i];
        o[(emb ? E : 0) + i] = 0;
    }
}

__global__ void mtp_combine(float *out, const float *proj, unsigned E, unsigned hc) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < E * hc) out[i] = proj[i % E] + proj[E + i];
}

struct max_pair { float value; int index; };
template<bool FINISH>
__global__ void argmax(int *out, max_pair *scratch, const float *logits, unsigned n) {
    const unsigned tid = threadIdx.x;
    __shared__ max_pair best[256];
    max_pair v = {-1e30f, 0};
    for (unsigned i = (FINISH ? 0 : blockIdx.x * 4096) + tid;
         i < (FINISH ? n : min(n, (blockIdx.x + 1) * 4096)); i += 256) {
        const max_pair p = FINISH ? scratch[i] : max_pair{logits[i], (int)i};
        if (p.value > v.value || (p.value == v.value && p.index < v.index)) v = p;
    }
    best[tid] = v;
    __syncthreads();
    for (unsigned s = 128; s; s /= 2) {
        if (tid < s) {
            const max_pair p = best[tid + s], q = best[tid];
            if (p.value > q.value || (p.value == q.value && p.index < q.index)) best[tid] = p;
        }
        __syncthreads();
    }
    if (!tid) { if (FINISH) *out = best[0].index; else scratch[blockIdx.x] = best[0]; }
}

__global__ void vis_patch(float *x, const float *a, const float *b, const float *bias,
        const float *pos, unsigned N, unsigned E) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (uint64_t)N * E) x[i] = a[i] + b[i] + bias[i % E] + pos[i];
}

__global__ void vis_norm(float *out, const float *x, const float *w, const float *b, unsigned E, float eps) {
    const unsigned tid = threadIdx.x;
    const uint64_t base = (uint64_t)blockIdx.x * E;
    __shared__ float red[32];
    float v = 0;
    for (unsigned i = tid; i < E; i += blockDim.x) v += x[base + i];
    const float mean = block_sum(v, red) / E;
    v = 0;
    for (unsigned i = tid; i < E; i += blockDim.x) { const float d = x[base + i] - mean; v += d*d; }
    const float inv = rsqrtf(block_sum(v, red) / E + eps);
    for (unsigned i = tid; i < E; i += blockDim.x) out[base + i] = (x[base + i] - mean) * inv * w[i] + b[i];
}

__global__ void vis_qkv(float *q, float *k, float *v, const float *qkv, const float *bias,
        unsigned H, unsigned D, unsigned grid_w) {
    const unsigned row = blockIdx.x, tid = threadIdx.x, E = H*D, hd = D/2, qd = D/4;
    const unsigned blk = row/4, within = row%4, w2 = grid_w/2;
    const float hp = (blk/w2)*2 + within/2, wp = (blk%w2)*2 + within%2;
    const float *src = qkv + (uint64_t)row*3*E;
    const uint64_t off = (uint64_t)row*E;
    for (unsigned idx = tid; idx < 2*H*hd; idx += blockDim.x) {
        const unsigned part = idx/(H*hd), rem = idx%(H*hd), h = rem/hd, i = rem%hd;
        const unsigned base = part*E + h*D;
        const float x0 = src[base+i] + bias[base+i], x1 = src[base+i+hd] + bias[base+i+hd];
        const unsigned j = i < qd ? i : i-qd;
        const float theta = (i < qd ? hp : wp) * powf(10000.0f, -2.0f*j/hd);
        float s, c; sincosf(theta, &s, &c);
        float *dst = part ? k : q;
        dst[off+h*D+i] = x0*c - x1*s;
        dst[off+h*D+i+hd] = x0*s + x1*c;
    }
    for (unsigned i = tid; i < E; i += blockDim.x) v[off+i] = src[2*E+i] + bias[2*E+i];
}

__global__ void vis_attention(float *out, const float *q, const float *k, const float *v,
        unsigned N, unsigned H, unsigned D) {
    const unsigned row = blockIdx.x, h = blockIdx.y, lane = threadIdx.x, E = H*D;
    const uint64_t qb = (uint64_t)row*E + h*D;
    float query[3] = {}, acc[3] = {};
    for (unsigned j = 0; j < 3; j++) if (lane+j*32 < D) query[j] = q[qb+lane+j*32];
    float mx = -INFINITY, denom = 0;
    for (unsigned p = 0; p < N; p++) {
        const uint64_t kb = (uint64_t)p*E + h*D;
        float score = 0;
        for (unsigned j = 0; j < 3; j++) if (lane+j*32 < D) score += query[j]*k[kb+lane+j*32];
        score = sum(score) * rsqrtf((float)D);
        const float nm = fmaxf(mx, score), old = expf(mx-nm), prob = expf(score-nm);
        denom = denom*old + prob;
        for (unsigned j = 0; j < 3; j++) if (lane+j*32 < D) acc[j] = acc[j]*old + prob*v[kb+lane+j*32];
        mx = nm;
    }
    for (unsigned j = 0; j < 3; j++) if (lane+j*32 < D) out[qb+lane+j*32] = acc[j]/denom;
}

__global__ void vis_add(float *x, const float *add, const float *bias, unsigned N, unsigned E, unsigned mode) {
    const uint64_t i = (uint64_t)blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= (uint64_t)N*E) return;
    if (add) { x[i] += add[i] + bias[i%E]; return; }
    float t = x[i] + bias[i%E];
    if (!mode) t *= .5f * (1 + tanhf(fminf(30, fmaxf(-30, .7978845608f*(t+.044715f*t*t*t)))));
    else if (mode == 1) t *= .5f * (1 + erff(t*.70710678f));
    x[i] = t;
}

__global__ void hc_norm(float *xn, float *inj, const float *R, const float *gamma,
                        const char *wi, unsigned type, unsigned E, unsigned hc,
                        unsigned ni, float eps) {
    const unsigned stream = blockIdx.x / 8, chunk = blockIdx.x % 8, tok = blockIdx.y;
    const unsigned tid = threadIdx.x, dim = E * hc;
    const uint64_t base = ((uint64_t)tok * hc + stream) * E;
    __shared__ float red[32];
    float ss = 0;
    for (unsigned i = tid; i < E; i += blockDim.x) ss += R[base + i] * R[base + i];
    const float inv = rsqrtf(block_sum(ss, red) / E + eps);
    float acc[4] = {};
    const unsigned per = (E + 7) / 8, end = min(E, (chunk + 1) * per);
    for (unsigned i = chunk * per + tid; i < end; i += blockDim.x) {
        const float v = R[base + i] * inv * gamma[stream * E + i];
        xn[base + i] = v;
        for (unsigned j = 0; j < ni; j++) acc[j] += scalar(wi, j * dim + stream * E + i, type) * v;
    }
    for (unsigned j = 0; j < ni; j++) {
        const float v = block_sum(acc[j], red);
        if (!tid) inj[((uint64_t)tok * hc * 8 + stream * 8 + chunk) * ni + j] = v;
    }
}

/* Prefill has enough tokens to share one normalization across all eight
 * injection chunks. Each warp preserves the four partial sums of the
 * decode kernel, including their order, without rereading R eight times. */
template<unsigned TYPE>
__global__ void hc_norm_prefill(float *xn, float *inj, const float *R,
        const float *gamma, const char *wi, unsigned E, unsigned hc,
        unsigned ni, float eps) {
    const unsigned stream = blockIdx.x, tok = blockIdx.y;
    const unsigned tid = threadIdx.x, lane = tid & 31, chunk = tid / 32;
    const unsigned dim = E * hc, per = (E + 7) / 8;
    const uint64_t base = ((uint64_t)tok * hc + stream) * E;
    __shared__ float red[32];
    float ss = 0;
    if (tid < 128) for (unsigned i = tid; i < E; i += 128)
        ss += R[base+i] * R[base+i];
    const float inv = rsqrtf(block_sum(ss,red) / E + eps);
    float acc[4][4] = {};
    const unsigned end = min(E,(chunk+1)*per);
    #pragma unroll
    for (unsigned part = 0; part < 4; part++) {
        for (unsigned i = chunk*per+lane+part*32; i < end; i += 128) {
            const float v = R[base+i] * inv * gamma[stream*E+i];
            xn[base+i] = v;
            #pragma unroll
            for (unsigned j = 0; j < 4; j++) if (j < ni)
                acc[j][part] += value<TYPE>(wi,j*dim+stream*E+i) * v;
        }
    }
    #pragma unroll
    for (unsigned j = 0; j < 4; j++) if (j < ni) {
        float v = 0;
        #pragma unroll
        for (unsigned part = 0; part < 4; part++) v += sum(acc[j][part]);
        if (!lane) inj[((uint64_t)tok*hc*8+stream*8+chunk)*ni+j] = v;
    }
}

template<unsigned TYPE>
__global__ void hc_mix(float *out, const float *xn, const float *lo,
                       const char *up, unsigned E, unsigned hc, unsigned rank, uint64_t rb) {
    const unsigned d = blockIdx.x * 4 + threadIdx.x / 32, tok = blockIdx.y;
    __shared__ __align__(16) float activated[512];
    if (rank <= 512) {
        for (unsigned r = threadIdx.x; r < rank; r += blockDim.x)
            activated[r] = silu(lo[(uint64_t)tok*rank+r]/hc);
        __syncthreads();
    }
    if (d >= E) return;
    const unsigned lane = threadIdx.x & 31, stream = lane / 8, l = lane % 8;
    float a = 0;
    if (stream < hc) {
        const char *row = up+((uint64_t)stream*E+d)*rb;
        if (!(rank%4) && rank <= 512 &&
            !(TYPE == 0 ? (uintptr_t)row&15 : TYPE == 1 ? (uintptr_t)row&7 : 0)) {
            for (unsigned r = l*4; r < rank; r += 32) {
                const float4 w = value4<TYPE>(row,r,NULL,NULL), v = *(const float4 *)(activated+r);
                a += w.x*v.x; a += w.y*v.y; a += w.z*v.z; a += w.w*v.w;
            }
        } else {
            for (unsigned r = l; r < rank; r += 8)
                a += value<TYPE>(row,r) *
                    (rank <= 512 ? activated[r] : silu(lo[(uint64_t)tok * rank + r] / hc));
        }
    }
    for (unsigned off = 1; off <= 4; off *= 2) a += __shfl_xor_sync(0xffffffff, a, off);
    float v = stream < hc ? sigmoid(a) * xn[((uint64_t)tok * hc + stream) * E + d] : 0;
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 16);
    if (!lane) out[(uint64_t)tok * E + d] = v / hc;
}

__device__ float injection(const float *inj, unsigned hc, unsigned stream) {
    float v = 0;
    for (unsigned i = 0; i < hc * 8; i++) v += inj[i * hc + stream];
    return 2 * sigmoid(v / hc);
}

__global__ void hc_combine(float *R, const float *out, const float *inj, unsigned E, unsigned hc) {
    const unsigned d = blockIdx.x * blockDim.x + threadIdx.x, tok = blockIdx.y;
    __shared__ float weights[4];
    if (threadIdx.x < hc) weights[threadIdx.x] = injection(inj + (uint64_t)tok * hc * hc * 8, hc, threadIdx.x);
    __syncthreads();
    if (d >= E) return;
    for (unsigned s = 0; s < hc; s++) R[((uint64_t)tok * hc + s) * E + d] += weights[s] * out[(uint64_t)tok * E + d];
}

__global__ void hc_lo(float *dst, const float *src, uint64_t n, unsigned hc) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = silu(src[i] / hc);
}

__global__ void hc_rows(float *dst, const float *up, const float *xn, unsigned E, unsigned hc) {
    const unsigned d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (d >= E) return;
    float v = 0;
    for (unsigned s = 0; s < hc; s++) {
        const uint64_t i = ((uint64_t)t * hc + s) * E + d;
        v += sigmoid(up[i]) * xn[i];
    }
    dst[(uint64_t)t * E + d] = v / hc;
}

} // namespace qwen4_cuda

namespace qwen4_cuda {

#include "ds4_qwen4_conv.cuh"

__global__ void gdn_prep(float *qkv, float *a, float *b, const float *A, const float *bias,
                         unsigned Hk, unsigned Hv, unsigned D) {
    const unsigned h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    const unsigned C = (2 * Hk + Hv) * D, npt = D / 32;
    float *q = qkv + (uint64_t)t * C + h * D + lane * npt, *k = q + Hk * D;
    float qs = 0, ks = 0;
    for (unsigned i = 0; i < npt; i++) { qs += q[i] * q[i]; ks += k[i] * k[i]; }
    qs = rsqrtf(sum(qs) + 1e-6f) * rsqrtf((float)D);
    ks = rsqrtf(sum(ks) + 1e-6f);
    for (unsigned i = 0; i < npt; i++) { q[i] *= qs; k[i] *= ks; }
    if (!h) for (unsigned j = lane; j < Hv; j += 32) {
        const uint64_t p = (uint64_t)t * Hv + j;
        a[p] = expf(A[j] * softplus(a[p] + bias[j]));
        b[p] = sigmoid(b[p]);
    }
}

/* One warp owns a state row across the whole chunk. In particular, MTP
 * snapshots contain the state after the requested token, not the final row. */
template<unsigned ROWS, unsigned D>
__global__ void gdn_scan(float *out, float *state, const float *qkv,
                         const float *a, const float *b, unsigned T, unsigned Hk,
                         unsigned Hv, float *snap, unsigned st,
                         float *snap2, unsigned st2) {
    const unsigned dv = (blockIdx.x * 4 + threadIdx.x / 32)*ROWS, h = blockIdx.y;
    if (dv >= D) return;
    const unsigned npt = D / 32, k0 = (threadIdx.x & 31) * npt, kh = h % Hk;
    const unsigned C = (2 * Hk + Hv) * D;
    const uint64_t idx = ((uint64_t)h * D + dv) * D + k0;
    float s[ROWS][4];
    #pragma unroll
    for (unsigned r = 0; r < ROWS; r++)
        #pragma unroll
        for (unsigned i = 0; i < npt; i++) s[r][i] = state[idx+(uint64_t)r*D+i];
    #pragma unroll 1
    for (unsigned t = 0; t < T; t++) {
        const float *q = qkv + (uint64_t)t * C + kh * D + k0, *k = q + Hk * D;
        /* Each lane needs four consecutive elements at D=128. Fetch them
         * together and reuse them across value rows. Views may be unaligned. */
        float qv[4], kv[4];
        if (D == 128 && ROWS == 2) {
            const float4 q4 = *(const float4 *)q, k4 = *(const float4 *)k;
            memcpy(qv, &q4, sizeof(q4));
            memcpy(kv, &k4, sizeof(k4));
        } else {
            #pragma unroll
            for (unsigned i = 0; i < npt; i++) { qv[i] = q[i]; kv[i] = k[i]; }
        }
        const float decay = a[(uint64_t)t * Hv + h], beta = b[(uint64_t)t * Hv + h];
        #pragma unroll
        for (unsigned r = 0; r < ROWS; r++) {
            const float v = qkv[(uint64_t)t*C+2*Hk*D+h*D+dv+r];
            float u = 0;
            #pragma unroll
            for (unsigned i = 0; i < npt; i++) { s[r][i] *= decay; u += s[r][i]*kv[i]; }
            const float delta = (v-sum(u))*beta;
            float o = 0;
            #pragma unroll
            for (unsigned i = 0; i < npt; i++) { s[r][i] += kv[i]*delta; o += s[r][i]*qv[i]; }
            o = sum(o);
            if (!(threadIdx.x&31)) out[((uint64_t)t*Hv+h)*D+dv+r] = o;
            if (snap && t == st) for (unsigned i = 0; i < npt; i++) snap[idx+(uint64_t)r*D+i] = s[r][i];
            if (snap2 && t == st2) for (unsigned i = 0; i < npt; i++) snap2[idx+(uint64_t)r*D+i] = s[r][i];
        }
    }
    #pragma unroll
    for (unsigned r = 0; r < ROWS; r++)
        #pragma unroll
        for (unsigned i = 0; i < npt; i++) state[idx+(uint64_t)r*D+i] = s[r][i];
}

__global__ void gdn_out(float *o, const float *z, const float *w, unsigned H, unsigned D, float eps) {
    const unsigned h = blockIdx.x, t = blockIdx.y, npt = D / 32, k0 = threadIdx.x * npt;
    const uint64_t idx = ((uint64_t)t * H + h) * D + k0;
    float ss = 0;
    for (unsigned i = 0; i < npt; i++) ss += o[idx + i] * o[idx + i];
    const float r = rsqrtf(sum(ss) / D + eps);
    for (unsigned i = 0; i < npt; i++) o[idx + i] = o[idx + i] * r * w[k0 + i] * sigmoid(z[idx + i]);
}

__global__ void ngram_gate(float *gated, float *normed, const float *R, const float *key,
                           const float *val, const float *gk, const float *gq, const float *gc,
                           unsigned E, unsigned hc, float eps) {
    const unsigned s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const uint64_t base = ((uint64_t)t * hc + s) * E;
    __shared__ float red[32];
    float sk = 0, sq = 0;
    for (unsigned i = tid; i < E; i += blockDim.x) { sk += key[base + i] * key[base + i]; sq += R[base + i] * R[base + i]; }
    const float ik = rsqrtf(block_sum(sk, red) / E + eps);
    const float iq = rsqrtf(block_sum(sq, red) / E + eps);
    float dot = 0;
    for (unsigned i = tid; i < E; i += blockDim.x)
        dot += (key[base + i] * ik * gk[s * E + i]) * (R[base + i] * iq * gq[s * E + i]);
    const float a = block_sum(dot, red) * rsqrtf((float)E);
    const float mag = sqrtf(fmaxf(fabsf(a), 1e-6f));
    const float gate = sigmoid(a > 0 ? mag : a < 0 ? -mag : 0);
    float ss = 0;
    for (unsigned i = tid; i < E; i += blockDim.x) {
        const float v = gate * val[(uint64_t)t * E + i];
        gated[base + i] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, red) / E + eps);
    for (unsigned i = tid; i < E; i += blockDim.x) normed[base + i] = gated[base + i] * inv * gc[s * E + i];
}

__global__ void ngram_conv(float *R, const float *gated, const float *normed, float *history,
                           const char *w, unsigned type, unsigned T, unsigned C, unsigned K,
                           unsigned dilation, float *snap, unsigned st, float *snap2, unsigned st2) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const unsigned H = (K - 1) * dilation;
    float hist[9], taps[4];
    for (unsigned i = 0; i < H; i++) hist[i] = history[(uint64_t)i * C + c];
    for (unsigned i = 0; i < K; i++) taps[i] = scalar(w, c * K + i, type);
    for (unsigned t = 0; t < T; t++) {
        const uint64_t p = (uint64_t)t * C + c;
        const float cur = normed[p];
        float v = taps[K - 1] * cur;
        for (unsigned i = 0; i < K - 1; i++) v += taps[i] * hist[i * dilation];
        for (unsigned i = 0; i + 1 < H; i++) hist[i] = hist[i + 1];
        hist[H - 1] = cur;
        R[p] += gated[p] + silu(v);
        if (snap && t == st) for (unsigned i = 0; i < H; i++) snap[(uint64_t)i * C + c] = hist[i];
        if (snap2 && t == st2) for (unsigned i = 0; i < H; i++) snap2[(uint64_t)i * C + c] = hist[i];
    }
    for (unsigned i = 0; i < H; i++) history[(uint64_t)i * C + c] = hist[i];
}

} // namespace qwen4_cuda

extern "C" int ds4_gpu_qwen4_conv_stream_tensor(ds4_gpu_tensor *x, ds4_gpu_tensor *history,
        const void *map, uint64_t size, uint64_t offset, uint32_t T, uint32_t C, uint32_t K, bool activate) {
    using namespace qwen4_cuda;
    if (!T || !C || K < 2 || K > 4 || !tensor(x, (uint64_t)T * C * 4) || !tensor(history, (uint64_t)(K - 1) * C * 4)) return 0;
    const char *w = weight(map, size, offset, (uint64_t)C * K * 4);
    if (!w) return 0;
    return launch_conv((float *)x->ptr, (float *)history->ptr,
        (const float *)w, T, C, K, activate, NULL, UINT_MAX, NULL, UINT_MAX);
}

extern "C" int ds4_gpu_qwen4_gdn_prep_tensor(ds4_gpu_tensor *qkv, ds4_gpu_tensor *a, ds4_gpu_tensor *b,
        const void *map, uint64_t size, uint64_t ao, uint64_t bo, uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t D) {
    using namespace qwen4_cuda;
    if (!T || !Hk || !Hv || D < 32 || D > 128 || D % 32 ||
        !tensor(qkv, (uint64_t)T * (2 * Hk + Hv) * D * 4) ||
        !tensor(a, (uint64_t)T * Hv * 4) || !tensor(b, (uint64_t)T * Hv * 4)) return 0;
    const char *A = weight(map, size, ao, (uint64_t)Hv * 4), *bias = weight(map, size, bo, (uint64_t)Hv * 4);
    if (!A || !bias) return 0;
    gdn_prep<<<dim3(Hk, T), 32, 0, cuda_decode_stream()>>>((float *)qkv->ptr,
        (float *)a->ptr, (float *)b->ptr, (const float *)A, (const float *)bias, Hk, Hv, D);
    return launched();
}

extern "C" void ds4_gpu_qwen4_set_verify_rows_exact(bool on) { (void)on; }

extern "C" int ds4_gpu_qwen4_gdn_scan_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *state,
        const ds4_gpu_tensor *qkv, const ds4_gpu_tensor *a, const ds4_gpu_tensor *b,
        uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t D,
        ds4_gpu_tensor *snap, uint32_t st, ds4_gpu_tensor *snap2, uint32_t st2) {
    using namespace qwen4_cuda;
    const uint64_t bytes = (uint64_t)Hv * D * D * 4;
    if (!T || !Hk || !Hv || Hv % Hk || D < 32 || D > 128 || D % 32 ||
        !tensor(out, (uint64_t)T * Hv * D * 4) || !tensor(state, bytes) ||
        !tensor(qkv, (uint64_t)T * (2 * Hk + Hv) * D * 4) ||
        !tensor(a, (uint64_t)T * Hv * 4) || !tensor(b, (uint64_t)T * Hv * 4) ||
        (snap && !tensor(snap, bytes)) || (snap2 && !tensor(snap2, bytes))) return 0;
#define QWEN_GDN(ROWS, DIM) gdn_scan<ROWS,DIM><<<dim3((DIM+4*ROWS-1)/(4*ROWS),Hv),128,0,cuda_decode_stream()>>>((float *)out->ptr, \
        (float *)state->ptr,(const float *)qkv->ptr,(const float *)a->ptr,(const float *)b->ptr, \
        T,Hk,Hv,snap ? (float *)snap->ptr : NULL,st,snap2 ? (float *)snap2->ptr : NULL,st2)
#define QWEN_GDN_DIM(DIM) case DIM: if (T > 8) { QWEN_GDN(4,DIM); } else { QWEN_GDN(1,DIM); } break
    /* Two rows per warp leave more independent warps to hide the latency
     * of the recurrent update. Each row still uses the same reduction. */
    if (D == 128 && T > 8 && !((uintptr_t)qkv->ptr & 15)) {
        QWEN_GDN(2,128);
    } else {
        switch (D) { QWEN_GDN_DIM(32); QWEN_GDN_DIM(64); QWEN_GDN_DIM(96); QWEN_GDN_DIM(128); }
    }
#undef QWEN_GDN_DIM
#undef QWEN_GDN
    return launched();
}

extern "C" int ds4_gpu_qwen4_gdn_out_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *z,
        const void *map, uint64_t size, uint64_t off, uint32_t T, uint32_t H, uint32_t D, float eps) {
    using namespace qwen4_cuda;
    const uint64_t n = (uint64_t)T * H * D;
    if (!n || D < 32 || D > 128 || D % 32 || !tensor(out, n * 4) || !tensor(z, n * 4)) return 0;
    const char *w = weight(map, size, off, (uint64_t)D * 4);
    if (!w) return 0;
    gdn_out<<<dim3(H, T), 32, 0, cuda_decode_stream()>>>((float *)out->ptr, (const float *)z->ptr, (const float *)w, H, D, eps);
    return launched();
}

extern "C" int ds4_gpu_qwen4_ple_gate_tensor(ds4_gpu_tensor *gated, ds4_gpu_tensor *normed,
        const ds4_gpu_tensor *R, const ds4_gpu_tensor *key, const ds4_gpu_tensor *val,
        const void *map, uint64_t size, uint64_t ko, uint64_t qo, uint64_t co,
        uint32_t T, uint32_t E, uint32_t hc, float eps) {
    using namespace qwen4_cuda;
    const uint64_t bytes = (uint64_t)T * E * hc * 4, wb = (uint64_t)E * hc * 4;
    if (!T || !E || !hc || hc > 4 || !tensor(gated, bytes) || !tensor(normed, bytes) ||
        !tensor(R, bytes) || !tensor(key, bytes) || !tensor(val, (uint64_t)T * E * 4)) return 0;
    const char *gk = weight(map, size, ko, wb), *gq = weight(map, size, qo, wb), *gc = weight(map, size, co, wb);
    if (!gk || !gq || !gc) return 0;
    ngram_gate<<<dim3(hc, T), 128, 0, cuda_decode_stream()>>>((float *)gated->ptr, (float *)normed->ptr,
        (const float *)R->ptr, (const float *)key->ptr, (const float *)val->ptr,
        (const float *)gk, (const float *)gq, (const float *)gc, E, hc, eps);
    return launched();
}

extern "C" int ds4_gpu_qwen4_ple_conv_tensor(ds4_gpu_tensor *R, const ds4_gpu_tensor *gated,
        const ds4_gpu_tensor *normed, ds4_gpu_tensor *history, const void *map, uint64_t size,
        uint64_t off, uint32_t type, uint32_t T, uint32_t C, uint32_t K, uint32_t dilation,
        ds4_gpu_tensor *snap, uint32_t st, ds4_gpu_tensor *snap2, uint32_t st2) {
    using namespace qwen4_cuda;
    const uint64_t n = (uint64_t)T * C * 4, hb = (uint64_t)(K - 1) * dilation * C * 4;
    if (!T || !C || K < 2 || K > 4 || !dilation || dilation > 3 ||
        (type != 0 && type != 1 && type != 30) || !tensor(R, n) || !tensor(gated, n) || !tensor(normed, n) ||
        !tensor(history, hb) || (snap && !tensor(snap, hb)) || (snap2 && !tensor(snap2, hb))) return 0;
    const char *w = weight(map, size, off, row_bytes(type, (uint64_t)C * K));
    if (!w) return 0;
    ngram_conv<<<(C + 255) / 256, 256, 0, cuda_decode_stream()>>>((float *)R->ptr,
        (const float *)gated->ptr, (const float *)normed->ptr, (float *)history->ptr, w, type, T, C, K,
        dilation, snap ? (float *)snap->ptr : NULL, st, snap2 ? (float *)snap2->ptr : NULL, st2);
    return launched();
}

extern "C" int ds4_gpu_qwen4_hc_norm_tensor(ds4_gpu_tensor *xn, ds4_gpu_tensor *inj,
        const ds4_gpu_tensor *R, const void *map, uint64_t size, uint64_t go, uint64_t io,
        uint32_t type, uint32_t T, uint32_t E, uint32_t hc, uint32_t ni, float eps) {
    using namespace qwen4_cuda;
    const uint64_t n = (uint64_t)T * E * hc;
    if (!T || !E || !hc || hc > 8 || ni > 4 ||
        !tensor(xn, n * 4) || !tensor(R, n * 4) ||
        (ni && !tensor(inj, (uint64_t)T * hc * 8 * ni * 4))) return 0;
    const char *gamma = weight(map, size, go, (uint64_t)E * hc * 4);
    const char *wi = ni ? weight(map, size, io, row_bytes(type, (uint64_t)E * hc) * ni) : gamma;
    if (!gamma || !wi || (type != 0 && type != 1 && type != 8 && type != 30)) return 0;
    if (T > 8) {
#define QWEN_HC_NORM(TYPE) hc_norm_prefill<TYPE><<<dim3(hc,T),256,0,cuda_decode_stream()>>>((float *)xn->ptr, \
        ni ? (float *)inj->ptr : NULL,(const float *)R->ptr,(const float *)gamma,wi,E,hc,ni,eps)
        if (type == 0) { QWEN_HC_NORM(0); }
        else if (type == 1) { QWEN_HC_NORM(1); }
        else if (type == 30) { QWEN_HC_NORM(30); }
        else { QWEN_HC_NORM(8); }
#undef QWEN_HC_NORM
        return launched();
    }
    hc_norm<<<dim3(hc * 8, T), 128, 0, cuda_decode_stream()>>>((float *)xn->ptr,
        ni ? (float *)inj->ptr : NULL, (const float *)R->ptr, (const float *)gamma, wi, type, E, hc, ni, eps);
    return launched();
}

extern "C" int ds4_gpu_qwen4_hc_gate_mix_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *xn, const ds4_gpu_tensor *lo, const void *map, uint64_t size,
        uint64_t offset, uint32_t type, uint32_t T, uint32_t E, uint32_t hc, uint32_t rank) {
    using namespace qwen4_cuda;
    if (!T || !E || !hc || hc > 4 || !rank || !tensor(out, (uint64_t)T * E * 4) ||
        !tensor(xn, (uint64_t)T * E * hc * 4) || !tensor(lo, (uint64_t)T * rank * 4)) return 0;
    const char *w = weight(map, size, offset, row_bytes(type, rank) * E * hc);
    if (!w || (type != 0 && type != 1 && type != 8 && type != 30)) return 0;
#define QWEN_HC(TYPE) hc_mix<TYPE><<<dim3((E + 3) / 4, T),128,0,cuda_decode_stream()>>>((float *)out->ptr, \
        (const float *)xn->ptr,(const float *)lo->ptr,w,E,hc,rank,row_bytes(TYPE,rank))
    if (type == 0) { QWEN_HC(0); }
    else if (type == 1) { QWEN_HC(1); }
    else if (type == 30) { QWEN_HC(30); }
    else { QWEN_HC(8); }
#undef QWEN_HC
    return launched();
}

extern "C" int ds4_gpu_qwen4_hc_combine_tensor(ds4_gpu_tensor *R,
        const ds4_gpu_tensor *out, const ds4_gpu_tensor *inj, uint32_t T, uint32_t E, uint32_t hc) {
    using namespace qwen4_cuda;
    if (!T || !E || !hc || hc > 4 || !tensor(R, (uint64_t)T * E * hc * 4) ||
        !tensor(out, (uint64_t)T * E * 4) || !tensor(inj, (uint64_t)T * hc * hc * 8 * 4)) return 0;
    hc_combine<<<dim3((E + 255) / 256, T), 256, 0, cuda_decode_stream()>>>(
        (float *)R->ptr, (const float *)out->ptr, (const float *)inj->ptr, E, hc);
    return launched();
}

extern "C" int ds4_gpu_qwen4_hc_lo_act_tensor(ds4_gpu_tensor *dst,
        const ds4_gpu_tensor *src, uint32_t T, uint32_t hc, uint32_t rank) {
    using namespace qwen4_cuda;
    const uint64_t n = (uint64_t)T * rank;
    if (!n || !hc || !tensor(dst, n * 4) || !tensor(src, n * 4)) return 0;
    hc_lo<<<(n + 255) / 256, 256, 0, cuda_decode_stream()>>>((float *)dst->ptr, (const float *)src->ptr, n, hc);
    return launched();
}

extern "C" int ds4_gpu_qwen4_hc_mix_rows_tensor(ds4_gpu_tensor *dst,
        const ds4_gpu_tensor *up, const ds4_gpu_tensor *xn, uint32_t T, uint32_t E, uint32_t hc) {
    using namespace qwen4_cuda;
    if (!T || !E || !hc || hc > 4 || !tensor(dst, (uint64_t)T * E * 4) ||
        !tensor(up, (uint64_t)T * hc * E * 4) || !tensor(xn, (uint64_t)T * hc * E * 4)) return 0;
    hc_rows<<<dim3((E + 255) / 256, T), 256, 0, cuda_decode_stream()>>>(
        (float *)dst->ptr, (const float *)up->ptr, (const float *)xn->ptr, E, hc);
    return launched();
}

extern "C" void ds4_gpu_qwen4_set_rope(const float *freq, uint32_t n, float scale) {
    qwen4_cuda::rope_set = freq != NULL;
    qwen4_cuda::rope_scale = freq ? scale : 1;
    memset(qwen4_cuda::rope_freq, 0, sizeof(qwen4_cuda::rope_freq));
    if (freq) memcpy(qwen4_cuda::rope_freq, freq, std::min(n, 32u) * sizeof(float));
}

extern "C" int ds4_gpu_qwen4_attn_prep_tensor(ds4_gpu_tensor *q, ds4_gpu_tensor *gate,
        ds4_gpu_tensor *kc, ds4_gpu_tensor *vc, ds4_gpu_tensor *iqout, ds4_gpu_tensor *ikc,
        const ds4_gpu_tensor *qg, const ds4_gpu_tensor *kp, const ds4_gpu_tensor *vp,
        const ds4_gpu_tensor *iq, const ds4_gpu_tensor *ik, const ds4_gpu_tensor *pos3,
        const void *map, uint64_t size, uint64_t qo, uint64_t ko, uint64_t io,
        uint32_t T, uint32_t H, uint32_t Hkv, uint32_t D, uint32_t nrot,
        uint32_t Hi, uint32_t Di, uint32_t pos0, uint32_t cap, float base, float eps) {
    using namespace qwen4_cuda;
    const uint64_t qb = (uint64_t)T * H * D * 4, kb = (uint64_t)T * Hkv * D * 4, ib = (uint64_t)T * Hi * Di * 4;
    if (!T || !H || !Hkv || H % Hkv || !Hi || D < 32 || D > 256 || D % 32 ||
        Di < 32 || Di > 128 || Di % 32 || nrot > 64 || nrot > D || nrot > Di || nrot % 2 ||
        (uint64_t)pos0 + T > cap || !tensor(q, qb) || !tensor(gate, qb) || !tensor(qg, qb * 2) ||
        !tensor(kp, kb) || !tensor(vp, kb) || !tensor(iq, ib) || !tensor(iqout, ib) ||
        !tensor(ik, (uint64_t)T * Di * 4) || !tensor(ikc, (uint64_t)cap * Di * 4) ||
        !tensor(kc, (uint64_t)cap * Hkv * D * 2) || !tensor(vc, (uint64_t)cap * Hkv * D * 2) ||
        !tensor(pos3, (uint64_t)cap * 16)) return 0;
    const char *gq = weight(map, size, qo, D * 4), *gk = weight(map, size, ko, D * 4), *giq = weight(map, size, io, Di * 4);
    if (!gq || !gk || !giq) return 0;
    attn_prep<<<dim3(H + Hkv + Hi + 1, T), 32, 0, cuda_decode_stream()>>>((float *)q->ptr,
        (float *)gate->ptr, (__half *)kc->ptr, (__half *)vc->ptr, (float *)iqout->ptr, (float *)ikc->ptr,
        (const float *)qg->ptr, (const float *)kp->ptr, (const float *)vp->ptr, (const float *)iq->ptr,
        (const float *)ik->ptr, (const uint32_t *)pos3->ptr, (const float *)gq, (const float *)gk, (const float *)giq,
        H, Hkv, D, Hi, Di, pos0, eps, rope(nrot, base));
    return launched();
}

extern "C" int ds4_gpu_qwen4_idx_block_key_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *ik, const ds4_gpu_tensor *pos3, const void *map, uint64_t size,
        uint64_t off, uint32_t b0, uint32_t N, uint32_t ratio, uint32_t D, uint32_t nrot,
        float base, float eps) {
    using namespace qwen4_cuda;
    const uint64_t rows = (uint64_t)b0 + N;
    if (!N || !ratio || D < 32 || D > 128 || D % 32 || nrot > D || nrot > 64 || nrot % 2 ||
        !tensor(out, rows * D * 2) || !tensor(ik, rows * ratio * D * 4) || !tensor(pos3, rows * ratio * 16)) return 0;
    const char *w = weight(map, size, off, D * 4);
    if (!w) return 0;
    block_key<<<N, 32, 0, cuda_decode_stream()>>>((__half *)out->ptr, (const float *)ik->ptr,
        (const uint32_t *)pos3->ptr, (const float *)w, b0, ratio, D, eps, rope(nrot, base));
    return launched();
}

extern "C" int ds4_gpu_qwen4_idx_score_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *tiles,
        const ds4_gpu_tensor *q, const ds4_gpu_tensor *key, uint32_t T, uint32_t N,
        uint32_t H, uint32_t D, uint32_t pos0, uint32_t ratio) {
    using namespace qwen4_cuda;
    const unsigned nt = (N + 7) / 8;
    if (!T || !N || !H || !D || !ratio || !tensor(out, (uint64_t)T * N * 4) ||
        !tensor(q, (uint64_t)T * H * D * 4) || !tensor(key, (uint64_t)N * D * 2) ||
        (tiles && !tensor(tiles, (uint64_t)T * nt * 4))) return 0;
    idx_score<<<dim3((N + 3) / 4, T), 128, 0, cuda_decode_stream()>>>((float *)out->ptr,
        (const float *)q->ptr, (const __half *)key->ptr, N, H, D, pos0, ratio);
    if (!launched()) return 0;
    if (tiles) tile_max<<<dim3((nt + 255) / 256, T), 256, 0, cuda_decode_stream()>>>(
        (unsigned *)tiles->ptr, (const float *)out->ptr, N, nt);
    return launched();
}

extern "C" int ds4_gpu_qwen4_idx_select_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *score,
        const ds4_gpu_tensor *tiles, uint32_t N, uint32_t T, uint32_t K) {
    using namespace qwen4_cuda;
    (void)tiles;
    if (!T || !K || K > N || !tensor(out, (uint64_t)T * K * 4) || !tensor(score, (uint64_t)T * N * 4)) return 0;
    idx_select<<<T, 256, 0, cuda_decode_stream()>>>((int *)out->ptr, (const float *)score->ptr, N, K);
    return launched();
}

extern "C" int ds4_gpu_qwen4_idx_expand_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *count,
        const ds4_gpu_tensor *blocks, uint32_t T, uint32_t K, uint32_t ratio, uint32_t pos0, uint32_t stride) {
    using namespace qwen4_cuda;
    if (!T || !K || !ratio || (uint64_t)K * ratio + ratio - 1 > stride ||
        !tensor(out, (uint64_t)T * stride * 4) || !tensor(count, (uint64_t)T * 4) || !tensor(blocks, (uint64_t)T * K * 4)) return 0;
    idx_expand<<<T, 256, 0, cuda_decode_stream()>>>((int *)out->ptr, (unsigned *)count->ptr,
        (const int *)blocks->ptr, K, ratio, pos0, stride);
    return launched();
}

extern "C" uint64_t ds4_gpu_qwen4_attn_part_floats(uint32_t T, uint32_t H, uint32_t D) {
    return (uint64_t)T * H * 64 * (D + 2);
}

extern "C" int ds4_gpu_qwen4_dense_mm_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *map, uint64_t size, uint64_t off, uint32_t type, uint32_t T, uint32_t K, uint32_t M) {
    using namespace qwen4_cuda;
    if (!T || !K || !M || !tensor(x, (uint64_t)T*K*4) || !tensor(out, (uint64_t)T*M*4)) return 0;
    const uint64_t rb = row_bytes(type,K);
    if (!rb) return 0;
    const char *w = weight(map, size, off, rb*M);
    if (!w) return 0;
    if (T <= 8) return matvec_dispatch((float *)out->ptr, w, (const float *)x->ptr, type, T, K, M);
    /* Two native BF16 products avoid unpacking the full weight matrix. For
     * narrow, long products the extra activation and result traffic dominates. */
    const bool bf16_tiles = (T < 32 || M > 64) && (T < 1024 || (K > 256 && M > 256));
    if (type == 30 && bf16_tiles && T <= INT_MAX && K <= INT_MAX && M <= INT_MAX &&
        g_cublas_ready && !g_quality_mode && ds4_cuda_attn_tokentile_arch_ok() && !getenv("DS4_CUDA_NO_TF32"))
        return dense_bf16_blas((float *)out->ptr, (const float *)x->ptr, w, T, K, M);
    if (type == 1 && T >= 32 && T <= INT_MAX && K <= INT_MAX && M <= INT_MAX &&
        g_cublas_ready && !g_quality_mode && !getenv("DS4_CUDA_NO_TF32"))
        return dense_f16_blas((float *)out->ptr,(const float *)x->ptr,(const __half *)w,T,K,M);
    if (type == 8 && T >= 32 && T <= INT_MAX && K <= INT_MAX && M <= INT_MAX &&
        g_cublas_ready && !g_quality_mode && !getenv("DS4_CUDA_NO_TF32"))
        return dense_q8_blas((float *)out->ptr,(const float *)x->ptr,w,T,K,M);
    if (g_cublas_ready && T >= 32 && K <= INT_MAX && M <= INT_MAX && T <= INT_MAX)
        return dense_blas((float *)out->ptr,(const float *)x->ptr,w,type,T,K,M);
    return matrix_dispatch((float *)out->ptr, (const float *)x->ptr, w, NULL, NULL, NULL,
                           type, 1, T, 1, 1, K, M, 0, false);
}

extern "C" int ds4_gpu_qwen4_dense_mm_prefill_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *map, uint64_t size, uint64_t off, uint32_t type, uint32_t T, uint32_t K, uint32_t M) {
    return ds4_gpu_qwen4_dense_mm_tensor(out, x, map, size, off, type, T, K, M);
}

extern "C" int ds4_gpu_qwen4_matmul_q8_0_tensor(ds4_gpu_tensor *out, const void *map,
        uint64_t size, uint64_t off, uint64_t K, uint64_t M, const ds4_gpu_tensor *x, uint64_t T) {
    if (K > UINT_MAX || M > UINT_MAX || T > UINT_MAX) return 0;
    return ds4_gpu_qwen4_dense_mm_tensor(out, x, map, size, off, 8, T, K, M);
}

extern "C" int ds4_gpu_qwen4_matmul_q8_0_weights_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *w,
        uint32_t K, uint32_t M, const ds4_gpu_tensor *x) {
    using namespace qwen4_cuda;
    const uint64_t rb = row_bytes(8, K);
    if (!K || !M || !rb || !tensor(w, rb*M) || !tensor(x, (uint64_t)K*4) || !tensor(out, (uint64_t)M*4)) return 0;
    return matvec_dispatch((float *)out->ptr, (const char *)w->ptr, (const float *)x->ptr, 8, 1, K, M);
}

extern "C" int ds4_gpu_qwen4_multi_gemv_tensor(const ds4_gpu_tensor *x, uint32_t T,
        uint32_t K, uint32_t N, ds4_gpu_tensor *const *outs, const void *map, uint64_t size,
        const uint64_t *offsets, const uint32_t *types, const uint32_t *rows) {
    if (!N || N > 4 || !outs || !offsets || !types || !rows) return 0;
    for (unsigned i = 0; i < N; i++)
        if (!ds4_gpu_qwen4_dense_mm_tensor(outs[i], x, map, size, offsets[i], types[i], T, K, rows[i])) return 0;
    return 1;
}

extern "C" int ds4_gpu_qwen4_q8_pair_tensor(ds4_gpu_tensor *o0, ds4_gpu_tensor *o1,
        const void *map, uint64_t size, uint64_t w0, uint64_t w1, uint64_t K,
        uint64_t M0, uint64_t M1, const ds4_gpu_tensor *x, uint64_t T) {
    if ((M0 & 1) || (M1 & 1)) return 0;
    return ds4_gpu_qwen4_matmul_q8_0_tensor(o0, map, size, w0, K, M0, x, T) &&
           ds4_gpu_qwen4_matmul_q8_0_tensor(o1, map, size, w1, K, M1, x, T);
}

extern "C" int ds4_gpu_qwen4_router_topk_tensor(ds4_gpu_tensor *sel, ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *logits, const ds4_gpu_tensor *x, const void *map, uint64_t size,
        uint64_t off, uint32_t type, uint32_t K, ds4_gpu_tensor *sg, uint32_t T, uint32_t NE, uint32_t NS) {
    using namespace qwen4_cuda;
    if (!T || !NE || NE > 512 || !NS || NS > NE || NS > 32 ||
        !tensor(sel, (uint64_t)T*NS*4) || !tensor(weights, (uint64_t)T*NS*4) || !tensor(logits, (uint64_t)T*NE*4)) return 0;
    const char *wg = K ? weight(map, size, off, row_bytes(type, K)) : NULL;
    if (K && (!wg || !tensor(x, (uint64_t)T*K*4) || !tensor(sg, (uint64_t)T*4))) return 0;
    router<<<T,256,0,cuda_decode_stream()>>>((int *)sel->ptr, (float *)weights->ptr, (const float *)logits->ptr,
        K ? (const float *)x->ptr : NULL, wg, K ? (float *)sg->ptr : NULL, NE, NS, K, type);
    return launched();
}

extern "C" int ds4_gpu_qwen4_moe_mid_tensor(ds4_gpu_tensor *mid, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *sel, const void *map, uint64_t size, uint64_t go, uint64_t uo,
        uint32_t type, uint32_t NE, uint32_t T, uint32_t NS, uint32_t K, uint32_t M,
        uint64_t sgo, uint64_t suo, uint32_t st) {
    using namespace qwen4_cuda;
    const unsigned NO = NS + (st != UINT_MAX);
    if (!T || !NE || !NS || !K || !M || !tensor(mid, (uint64_t)T*NO*M*4) ||
        !tensor(x, (uint64_t)T*K*4) || !tensor(sel, (uint64_t)T*NS*4)) return 0;
    const uint64_t bytes = expert_row_bytes(type, K)*M*NE, sb = row_bytes(st, K)*M;
    const char *g = weight(map,size,go,bytes), *u = weight(map,size,uo,bytes);
    const char *sg = st != UINT_MAX ? weight(map,size,sgo,sb) : NULL;
    const char *su = st != UINT_MAX ? weight(map,size,suo,sb) : NULL;
    if (!g || !u || (st != UINT_MAX && (!sg || !su))) return 0;
    return moe_mv_dispatch((float *)mid->ptr,(const float *)x->ptr,(const int *)sel->ptr,
                           g,u,sg,su,type,st,NE,T,NS,K,M,false);
}

extern "C" int ds4_gpu_qwen4_moe_down_tensor(ds4_gpu_tensor *part, const ds4_gpu_tensor *mid,
        const ds4_gpu_tensor *sel, const void *map, uint64_t size, uint64_t off,
        uint32_t type, uint32_t NE, uint32_t T, uint32_t NS, uint32_t K, uint32_t M,
        uint64_t so, uint32_t st) {
    using namespace qwen4_cuda;
    const unsigned NO = NS + (st != UINT_MAX);
    if (!T || !NE || !NS || !K || !M || !tensor(part,(uint64_t)T*NO*M*4) ||
        !tensor(mid,(uint64_t)T*NO*K*4) || !tensor(sel,(uint64_t)T*NS*4)) return 0;
    const char *w = weight(map,size,off,expert_row_bytes(type,K)*M*NE);
    const char *sw = st != UINT_MAX ? weight(map,size,so,row_bytes(st,K)*M) : NULL;
    if (!w || (st != UINT_MAX && !sw)) return 0;
    return moe_mv_dispatch((float *)part->ptr,(const float *)mid->ptr,(const int *)sel->ptr,
                           w,NULL,sw,NULL,type,st,NE,T,NS,K,M,true);
}

extern "C" int ds4_gpu_qwen4_moe_reduce_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *part,
        const ds4_gpu_tensor *weights, const ds4_gpu_tensor *sg, const ds4_gpu_tensor *sh,
        ds4_gpu_tensor *R, const ds4_gpu_tensor *inj, uint32_t T, uint32_t NS, uint32_t stride,
        uint32_t D, uint32_t hc) {
    using namespace qwen4_cuda;
    if (!T || !NS || !D || stride < NS + (sg && !sh) || hc > 4 ||
        !tensor(out,(uint64_t)T*D*4) || !tensor(part,(uint64_t)T*stride*D*4) ||
        !tensor(weights,(uint64_t)T*NS*4) || (sg && !tensor(sg,(uint64_t)T*4)) ||
        (sh && !tensor(sh,(uint64_t)T*D*4)) ||
        (hc && (!tensor(R,(uint64_t)T*hc*D*4) || !tensor(inj,(uint64_t)T*hc*hc*8*4)))) return 0;
    moe_reduce<<<dim3((D+255)/256,T),256,0,cuda_decode_stream()>>>((float *)out->ptr,
        hc ? (float *)R->ptr : NULL, hc ? (const float *)inj->ptr : NULL, (const float *)part->ptr,
        (const float *)weights->ptr, sg ? (const float *)sg->ptr : NULL, sh ? (const float *)sh->ptr : NULL,
        NS,stride,D,hc);
    return launched();
}

extern "C" int ds4_gpu_qwen4_moe_build_lists_tensor(ds4_gpu_tensor *lists, ds4_gpu_tensor *counts,
        const ds4_gpu_tensor *sel, uint32_t T, uint32_t NS, uint32_t NE, uint32_t cap) {
    using namespace qwen4_cuda;
    if (!T || !NS || NS > NE || !NE || NE > 512 || cap < T || (uint64_t)T*NS > INT_MAX ||
        !tensor(lists,(uint64_t)NE*cap*4) || !tensor(counts,(uint64_t)NE*4) || !tensor(sel,(uint64_t)T*NS*4)) return 0;
    expert_lists<<<1,256,0,cuda_decode_stream()>>>((int *)lists->ptr,(int *)counts->ptr,(const int *)sel->ptr,T*NS,NE,cap);
    return launched();
}

static int qwen4_moe_mm(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts, const void *map, uint64_t size,
        uint64_t o0, uint64_t o1, uint32_t type, uint32_t NE, uint32_t T, uint32_t NS,
        uint32_t NO, uint32_t K, uint32_t M, uint32_t cap, bool down) {
    using namespace qwen4_cuda;
    if (!T || !NE || !NS || NS > NE || NO < NS || !K || !M || cap < T ||
        !tensor(out,(uint64_t)T*NO*M*4) || !tensor(x,(uint64_t)T*(down ? NO : 1)*K*4) ||
        !tensor(lists,(uint64_t)NE*cap*4) || !tensor(counts,(uint64_t)NE*4)) return 0;
    const uint64_t bytes = expert_row_bytes(type,K)*M*NE;
    const char *w0 = weight(map,size,o0,bytes), *w1 = down ? NULL : weight(map,size,o1,bytes);
    if (!w0 || (!down && !w1)) return 0;
    return matrix_dispatch((float *)out->ptr,(const float *)x->ptr,w0,w1,(const int *)lists->ptr,
        (const int *)counts->ptr,type,NE,T,NS,NO,K,M,cap,down);
}

extern "C" int ds4_gpu_qwen4_moe_mm_mid_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts, const void *map, uint64_t size,
        uint64_t go, uint64_t uo, uint32_t type, uint32_t NE, uint32_t T, uint32_t NS,
        uint32_t NO, uint32_t K, uint32_t M, uint32_t cap) {
    return qwen4_moe_mm(out,x,lists,counts,map,size,go,uo,type,NE,T,NS,NO,K,M,cap,false);
}

extern "C" int ds4_gpu_qwen4_moe_mm_down_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts, const void *map, uint64_t size,
        uint64_t off, uint32_t type, uint32_t NE, uint32_t T, uint32_t NS,
        uint32_t NO, uint32_t K, uint32_t M, uint32_t cap) {
    return qwen4_moe_mm(out,x,lists,counts,map,size,off,0,type,NE,T,NS,NO,K,M,cap,true);
}

extern "C" int ds4_gpu_qwen4_gdn_front_tensor(ds4_gpu_tensor *qkv, ds4_gpu_tensor *state,
        const ds4_gpu_tensor *mixed, ds4_gpu_tensor *ga, ds4_gpu_tensor *gb,
        const void *map, uint64_t size, uint64_t co, uint64_t ao, uint64_t bo, uint64_t so, uint64_t dto,
        uint32_t type, uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t D, uint32_t CK, uint32_t K,
        ds4_gpu_tensor *snap, uint32_t st, ds4_gpu_tensor *snap2, uint32_t st2) {
    using namespace qwen4_cuda;
    const uint64_t C = ((uint64_t)2*Hk+Hv)*D, hb = (CK-1)*C*4;
    if (!T || !Hk || !Hv || !D || !K || C > UINT_MAX || CK < 2 || CK > 4 ||
        !tensor(qkv,(uint64_t)T*C*4) || !tensor(state,hb) ||
        (snap && (st >= T || !tensor(snap,hb))) || (snap2 && (st2 >= T || !tensor(snap2,hb)))) return 0;
    const char *w = weight(map,size,co,C*CK*4);
    if (!w || !ds4_gpu_qwen4_dense_mm_tensor(ga,mixed,map,size,ao,type,T,K,Hv) ||
              !ds4_gpu_qwen4_dense_mm_tensor(gb,mixed,map,size,bo,type,T,K,Hv)) return 0;
    return launch_conv((float *)qkv->ptr,(float *)state->ptr,(const float *)w,
        T,C,CK,true,snap ? (float *)snap->ptr : NULL,st,snap2 ? (float *)snap2->ptr : NULL,st2) &&
        ds4_gpu_qwen4_gdn_prep_tensor(qkv,ga,gb,map,size,so,dto,T,Hk,Hv,D);
}

extern "C" int ds4_gpu_qwen4_decode_fusions_enabled(void) { return 1; }

extern "C" int ds4_gpu_qwen4_hc_combine_norm_tensor(ds4_gpu_tensor *next, const ds4_gpu_tensor *blk,
        const ds4_gpu_tensor *oldinj, ds4_gpu_tensor *xn, ds4_gpu_tensor *inj, const ds4_gpu_tensor *R,
        const void *map, uint64_t size, uint64_t go, uint64_t io, uint32_t type,
        uint32_t T, uint32_t E, uint32_t hc, uint32_t ni, float eps) {
    const uint64_t bytes = (uint64_t)T*E*hc*4;
    if (!qwen4_cuda::tensor(next,bytes) || !qwen4_cuda::tensor(R,bytes) || next->ptr == R->ptr ||
        !inj || !oldinj || inj->ptr == oldinj->ptr) return 0;
    if (!cuda_ok(cudaMemcpyAsync(next->ptr,R->ptr,bytes,cudaMemcpyDeviceToDevice,cuda_decode_stream()),"Qwen HC copy")) return 0;
    return ds4_gpu_qwen4_hc_combine_tensor(next,blk,oldinj,T,E,hc) &&
           ds4_gpu_qwen4_hc_norm_tensor(xn,inj,next,map,size,go,io,type,T,E,hc,ni,eps);
}

extern "C" int ds4_gpu_qwen4_mtp_stage_tensor(ds4_gpu_tensor *cat, const ds4_gpu_tensor *e,
        const ds4_gpu_tensor *R, const void *map, uint64_t size, uint64_t eo, uint64_t ho,
        uint32_t E, uint32_t hc, float eps) {
    using namespace qwen4_cuda;
    if (!E || !hc || hc > 4 || !tensor(cat,(uint64_t)(hc+1)*2*E*4) ||
        !tensor(e,(uint64_t)E*4) || !tensor(R,(uint64_t)hc*E*4)) return 0;
    const char *ge = weight(map,size,eo,(uint64_t)E*4), *gh = weight(map,size,ho,(uint64_t)hc*E*4);
    if (!ge || !gh) return 0;
    mtp_stage<<<hc+1,256,0,cuda_decode_stream()>>>((float *)cat->ptr,(const float *)e->ptr,
        (const float *)R->ptr,(const float *)ge,(const float *)gh,E,hc,eps);
    return launched();
}

extern "C" int ds4_gpu_qwen4_mtp_combine_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *proj,
        uint32_t E, uint32_t hc) {
    using namespace qwen4_cuda;
    if (!E || !hc || hc > 4 || !tensor(out,(uint64_t)hc*E*4) || !tensor(proj,(uint64_t)(hc+1)*E*4)) return 0;
    mtp_combine<<<((uint64_t)E*hc+255)/256,256,0,cuda_decode_stream()>>>((float *)out->ptr,(const float *)proj->ptr,E,hc);
    return launched();
}

extern "C" int ds4_gpu_qwen4_argmax_tensor(ds4_gpu_tensor *out, ds4_gpu_tensor *scratch,
        const ds4_gpu_tensor *logits, uint32_t N) {
    using namespace qwen4_cuda;
    const uint64_t blocks = ((uint64_t)N+4095)/4096;
    if (!N || !tensor(out,4) || !tensor(logits,(uint64_t)N*4) || !tensor(scratch,blocks*sizeof(max_pair))) return 0;
    argmax<false><<<blocks,256,0,cuda_decode_stream()>>>((int *)out->ptr,(max_pair *)scratch->ptr,(const float *)logits->ptr,N);
    argmax<true><<<1,256,0,cuda_decode_stream()>>>((int *)out->ptr,(max_pair *)scratch->ptr,NULL,blocks);
    return launched();
}

extern "C" int ds4_gpu_qwen4_vision_encode(float *out, const float *patches, const float *pos_embed,
        uint32_t N, uint32_t grid_w, const void *map, uint64_t size, const ds4_qwen4_vision_weights *w) {
    using namespace qwen4_cuda;
    if (!out || !patches || !pos_embed || !w || !map || !N || N > 65535 || ds4_gpu_commands_active()) return 0;
    const unsigned E = w->n_embd, FF = w->n_ff, H = w->n_head, D = H ? E/H : 0;
    const unsigned P = w->n_patch, M = w->n_merge, O = w->n_out;
    if (M != 2 || !grid_w || grid_w%M || N%grid_w || (N/grid_w)%M ||
        (D != 64 && D != 72) || H*D != E || !FF || !O || !P || P > 32 || E%32) return 0;
    const unsigned IP = 3*P*P, ME = E*M*M, merged = N/(M*M);
    std::vector<ds4_gpu_tensor *> buffers;
    auto alloc = [&](uint64_t n) {
        ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(n*4);
        buffers.push_back(t);
        return t;
    };
    ds4_gpu_tensor *patch = alloc((uint64_t)N*IP), *a0 = alloc((uint64_t)N*E), *a1 = alloc((uint64_t)N*E);
    ds4_gpu_tensor *pos = alloc((uint64_t)N*E), *x = alloc((uint64_t)N*E), *tmp = alloc((uint64_t)N*E);
    ds4_gpu_tensor *qkv = alloc((uint64_t)N*3*E), *q = alloc((uint64_t)N*E), *k = alloc((uint64_t)N*E);
    ds4_gpu_tensor *v = alloc((uint64_t)N*E), *attn = alloc((uint64_t)N*E), *ffn = alloc((uint64_t)N*FF);
    ds4_gpu_tensor *m0 = alloc((uint64_t)merged*ME), *res = alloc((uint64_t)merged*O);
    bool ok = true, active = false;
    for (const auto b : buffers) if (!b) ok = false;
    auto ptr = [](ds4_gpu_tensor *t) { return (float *)t->ptr; };
    auto wf = [&](uint64_t off, unsigned n) { return (const float *)weight(map,size,off,(uint64_t)n*4); };
    auto mm = [&](ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint64_t off, unsigned type,
                  unsigned rows, unsigned K, unsigned M) {
        return ds4_gpu_qwen4_dense_mm_tensor(dst,src,map,size,off,type,rows,K,M);
    };
    auto norm = [&](ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint64_t wo, uint64_t bo) {
        const float *wgt = wf(wo,E), *bias = wf(bo,E);
        if (!wgt || !bias) return 0;
        vis_norm<<<N,256,0,cuda_decode_stream()>>>(ptr(dst),(const float *)src->ptr,wgt,bias,E,w->eps);
        return launched();
    };
    auto add = [&](ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint64_t bo, unsigned rows,
                   unsigned width, unsigned mode) {
        const float *bias = wf(bo,width);
        if (!bias) return 0;
        vis_add<<<((uint64_t)rows*width+255)/256,256,0,cuda_decode_stream()>>>(ptr(dst),
            src ? (const float *)src->ptr : NULL,bias,rows,width,mode);
        return launched();
    };
    do {
        if (!ok) break;
        ok = ds4_gpu_tensor_write(patch,0,patches,(uint64_t)N*IP*4) &&
             ds4_gpu_tensor_write(pos,0,pos_embed,(uint64_t)N*E*4);
        if (!ok || !(active = ds4_gpu_begin_commands())) { ok = false; break; }
        ok = mm(a0,patch,w->patch_w0,w->patch_type,N,IP,E) && mm(a1,patch,w->patch_w1,w->patch_type,N,IP,E);
        const float *pb = wf(w->patch_b,E);
        if (!ok || !pb) { ok = false; break; }
        vis_patch<<<((uint64_t)N*E+255)/256,256,0,cuda_decode_stream()>>>(ptr(x),ptr(a0),ptr(a1),pb,ptr(pos),N,E);
        ok = launched();
        for (unsigned l = 0; ok && l < DS4_QWEN4_VISION_LAYERS; l++) {
            const auto &lw = w->layer[l];
            ok = norm(tmp,x,lw.ln1_w,lw.ln1_b) && mm(qkv,tmp,lw.qkv_w,lw.qkv_type,N,E,3*E);
            const float *qb = wf(lw.qkv_b,3*E);
            if (!ok || !qb) { ok = false; break; }
            vis_qkv<<<N,256,0,cuda_decode_stream()>>>(ptr(q),ptr(k),ptr(v),ptr(qkv),qb,H,D,grid_w);
            vis_attention<<<dim3(N,H),32,0,cuda_decode_stream()>>>(ptr(attn),ptr(q),ptr(k),ptr(v),N,H,D);
            ok = launched() && mm(tmp,attn,lw.out_w,lw.out_type,N,E,E) && add(x,tmp,lw.out_b,N,E,2) &&
                 norm(tmp,x,lw.ln2_w,lw.ln2_b) && mm(ffn,tmp,lw.up_w,lw.up_type,N,E,FF) &&
                 add(ffn,NULL,lw.up_b,N,FF,0) && mm(tmp,ffn,lw.down_w,lw.down_type,N,FF,E) &&
                 add(x,tmp,lw.down_b,N,E,2);
        }
        ok = ok && norm(tmp,x,w->post_ln_w,w->post_ln_b) && mm(m0,tmp,w->mm0_w,w->mm0_type,merged,ME,ME) &&
             add(m0,NULL,w->mm0_b,merged,ME,1) && mm(res,m0,w->mm2_w,w->mm2_type,merged,ME,O) &&
             add(res,NULL,w->mm2_b,merged,O,2);
    } while (false);
    if (active && !ds4_gpu_end_commands()) ok = false;
    if (ok) ok = ds4_gpu_tensor_read(res,0,out,(uint64_t)merged*O*4);
    for (auto it = buffers.rbegin(); it != buffers.rend(); ++it) ds4_gpu_tensor_free(*it);
    return ok;
}

extern "C" int ds4_gpu_qwen4_attn_decode_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *gate, const ds4_gpu_tensor *kc, const ds4_gpu_tensor *vc,
        const ds4_gpu_tensor *sel, const ds4_gpu_tensor *count, ds4_gpu_tensor *partial,
        uint32_t T, uint32_t H, uint32_t Hkv, uint32_t D, uint32_t pos0, bool sparse, uint32_t stride, float scale) {
    using namespace qwen4_cuda;
    const uint64_t n = (uint64_t)T * H * D * 4, cb = ((uint64_t)pos0 + T) * Hkv * D * 2;
    if (!T || !H || !Hkv || H % Hkv || (D != 32 && D != 128 && D != 256) ||
        !tensor(out, n) || !tensor(q, n) || !tensor(gate, n) || !tensor(kc, cb) || !tensor(vc, cb) ||
        (sparse && (!stride || !tensor(sel, (uint64_t)T * stride * 4) || !tensor(count, (uint64_t)T * 4)))) return 0;
    const unsigned keys = sparse ? stride : pos0 + T;
    if (!partial && T >= 32 && D == 256 && H/Hkv <= 16 &&
        !((uintptr_t)kc->ptr&15) && !((uintptr_t)vc->ptr&15) &&
        ds4_cuda_attn_tokentile_arch_ok() && !g_quality_mode && !getenv("DS4_QWEN4_NO_ATTN_MM")) {
        attention_group<<<dim3(Hkv,T),256,0,cuda_decode_stream()>>>((float *)out->ptr,
            (const float *)q->ptr,(const float *)gate->ptr,(const __half *)kc->ptr,(const __half *)vc->ptr,
            sparse ? (const int *)sel->ptr : NULL,sparse ? (const unsigned *)count->ptr : NULL,
            H,Hkv,pos0,stride,sparse,scale);
        return launched();
    }
    const unsigned splits = partial ? std::min(64u, (keys + 31) / 32) : 1;
    if (partial && !tensor(partial, (uint64_t)T * H * splits * (D + 2) * 4)) return 0;
    const dim3 grid((H + 3) / 4, T, splits);
#define QWEN_ATTN(DIM) attention<DIM><<<grid, 128, 0, cuda_decode_stream()>>>((float *)out->ptr, \
        partial ? (float *)partial->ptr : NULL, (const float *)q->ptr, (const float *)gate->ptr, \
        (const __half *)kc->ptr, (const __half *)vc->ptr, sparse ? (const int *)sel->ptr : NULL, \
        sparse ? (const unsigned *)count->ptr : NULL, H, Hkv, pos0, stride, sparse, splits, (keys + splits - 1) / splits, scale)
    if (D == 32) { QWEN_ATTN(32); }
    else if (D == 128) { QWEN_ATTN(128); }
    else { QWEN_ATTN(256); }
#undef QWEN_ATTN
    if (!launched()) return 0;
    if (splits > 1) attn_merge<<<dim3(H, T), D, 0, cuda_decode_stream()>>>((float *)out->ptr,
        (const float *)partial->ptr, (const float *)gate->ptr, H, D, splits);
    return launched();
}
#include <algorithm>

/* ------------------------------------------------------------------------
 * Qwen4 SSD streaming of routed experts on CUDA: the CUDA counterpart of the
 * Metal ds4_gpu_qwen4_moe_stream_tensor, used with --ssd-streaming when the
 * routed experts do not fit in VRAM.
 *
 * Non-routed weights are loaded at startup through the SSD streaming static
 * spans.  Routed experts live in a VRAM cache of three contiguous arenas
 * (gate, up, down) indexed by slot.  The routed expert tensors of each layer
 * are page-locked in place (cudaHostRegister, read-only) on first use, so a
 * miss is a single DMA from the model mapping, i.e. from the Linux page cache.
 *
 * Decode, zero-copy (default; DS4_QWEN4_ZC=0 falls back to the path below):
 * a VRAM table holds, for every (layer, expert), the address of its weights:
 * a cache slot when resident, else the device-mapped model, which the kernel
 * reads over PCIe.  One kernel resolves the router's choice through the table
 * and counts uses, so a layer needs no host work and no synchronization.
 * Once per token, after the last layer is queued, the host reads the counters
 * and promotes the hottest non-resident experts into slots on a side stream.
 *
 * Decode, host path: the router selection is read back by polling mapped
 * memory, misses are copied into slots (frequency + LRU eviction), and the
 * unchanged resident moe_mv kernels run with the arenas as expert tensors.
 * Prefill keeps a compact copy of the distinct experts of each call, since its
 * expert lists are bounded to 512 entries.
 *
 * Every (token, expert) row reads the same weight bytes with the same
 * arithmetic as the resident path, so greedy output is unchanged.
 * ---------------------------------------------------------------------- */
#if !defined(DS4_ROCM_BUILD)
#include <unordered_map>
#include <vector>
#include <atomic>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <climits>
#include <unistd.h>
#include <sys/mman.h>
#include <cstdio>

namespace qwen4_stream_cuda {
static uint64_t g_gb = 0, g_db = 0, g_sb = 0;          /* gate/up, down, slot bytes */
static uint32_t g_n = 0;                                /* slots in VRAM */
static char *g_ag = NULL, *g_au = NULL, *g_ad = NULL;   /* arenas */
static bool g_init = false;
static std::vector<int64_t> g_key;
static std::vector<uint64_t> g_tick;
static std::unordered_map<int64_t, uint32_t> g_map;
static uint64_t g_clock = 0;
enum { RING = 16 };
static char *g_pin[RING];
static cudaEvent_t g_ev[RING];
static bool g_ev_used[RING];
static int g_ring = 0;
static bool g_ring_ok = false;
static char *g_cg = NULL, *g_cu = NULL, *g_cd = NULL;   /* compact (prefill / fallback) */
static uint32_t g_ccap = 0;
static int *g_dsel = NULL; static uint64_t g_dsel_n = 0;
static int *g_dlists = NULL; static uint64_t g_dlists_n = 0;
static int *g_dcounts = NULL; static uint64_t g_dcounts_n = 0;
static uint64_t g_hits = 0, g_misses = 0, g_direct = 0, g_calls = 0;
static int g_stats = -1;
/* Frequency-aware eviction.  g_freq counts accesses per expert key
 * (cached or not), halved every g_n * 8 accesses so old popularity fades.
 * The victim is the unprotected slot with the lowest count, oldest first.
 * DS4_QWEN4_CACHE_POLICY=lru restores plain LRU. */
static std::vector<uint32_t> g_freq;
static uint64_t g_since_age = 0;
static int g_lfu = -1;
/* Pinned host buffers for the selection read-back and the remapped upload. */
static int *g_hsel = NULL; static uint64_t g_hsel_n = 0;
static int *g_hsel2 = NULL; static uint64_t g_hsel2_n = 0;
/* Host-side timing (microseconds), printed with the stats. */
static double g_t_sync = 0, g_t_load = 0, g_t_total = 0;
/* Flat key -> slot table for keys below TBL (layer * 512 + expert), so
 * the hot path does no hashing; the hash map keeps any larger key. */
enum { TBL = 128 * 512, MAXIDS = 64, SAMPLE = 96 };
static std::vector<int32_t> g_flat;
/* The host path reads the router selection through mapped memory: a one-block
 * kernel copies it there and raises a sequence number, and the host spins on
 * it.  This avoids the wake-up latency of cudaStreamSynchronize. */
struct alignas(64) Pub { volatile uint32_t seq; uint32_t pad[15]; int ids[MAXIDS]; };
static Pub *g_pub = NULL, *g_dpub = NULL;
static uint32_t g_pub_seq = 0;
static int g_pub_ok = -1;
static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static uint64_t g_flushes = 0;
static cudaStream_t g_ps = NULL;       /* side stream for promotions */
/* Zero-copy decode state (see the header). */
struct ZEnt { const char *p[3]; };
struct ZUpd { int32_t key; int32_t pad; ZEnt v; };
static int g_zc = -1;
static ZEnt *g_dtab = NULL;               /* TBL entries, VRAM */
static uint32_t *g_dcnt = NULL;           /* TBL use counters, VRAM */
static uint32_t *g_hcnt = NULL;           /* pinned snapshot */
static std::vector<uint32_t> g_prevcnt;
static const char **g_dA = NULL, **g_dB = NULL;   /* per-call pointer lists */
static std::vector<uint8_t> g_zlayer;     /* table filled for layer */
static std::vector<ZEnt> g_zhost;         /* per layer: device-mapped address of expert 0 */
static std::vector<ZUpd> g_upd_s, g_upd_p;     /* pending table writes: main / side stream */
enum { UPD_CAP = 8192 };
static ZUpd *g_hupd[4] = { NULL, NULL, NULL, NULL };
static ZUpd *g_dupd[4] = { NULL, NULL, NULL, NULL };
static cudaEvent_t g_upd_ev[4];
static bool g_upd_used[4] = { false, false, false, false };
static int g_upd_ring = 0;
static cudaEvent_t g_cnt_ev = NULL, g_zv_ev = NULL, g_zd_ev = NULL;
static bool g_cnt_pending = false, g_zd_pending = false;
static uint32_t g_last_layer = UINT32_MAX;
static int g_zlate = -1;            /* maintenance right after the last layer is queued */
static bool g_zlate_on = false;
static uint32_t g_zmaxl = 0;
static int g_zpromote = 48;
static uint64_t g_ztokens = 0, g_zprom = 0, g_zhit = 0, g_zmiss = 0, g_zcalls = 0;
static inline double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3;
}

static bool grow_pinned(int **p, uint64_t *have, uint64_t n) {
    if (*have >= n) return true;
    if (*p) (void)cudaFreeHost(*p);
    *p = NULL; *have = 0;
    const uint64_t cap = n < 4096 ? 4096 : n;
    if (cudaHostAlloc((void **)p, cap * sizeof(int), cudaHostAllocDefault) != cudaSuccess) {
        (void)cudaGetLastError(); *p = NULL; return false;
    }
    *have = cap;
    return true;
}

static inline void touch_freq(int64_t key) {
    if ((uint64_t)key >= g_freq.size()) g_freq.resize(((uint64_t)key / 512 + 1) * 512, 0);
    if (g_freq[key] < UINT32_MAX) g_freq[key]++;
    if (g_n && ++g_since_age >= (uint64_t)g_n * 8) {
        g_since_age = 0;
        for (auto &f : g_freq) f >>= 1;
    }
}

static bool grow_buf(void **p, uint64_t *have, uint64_t need) {
    if (*have >= need) return true;
    if (*p) (void)cudaFree(*p);
    *p = NULL; *have = 0;
    if (cudaMalloc(p, need) != cudaSuccess) { (void)cudaGetLastError(); *p = NULL; return false; }
    *have = need;
    return true;
}

static void release_all(void) {
    if (g_ag) (void)cudaFree(g_ag);
    if (g_au) (void)cudaFree(g_au);
    if (g_ad) (void)cudaFree(g_ad);
    g_ag = g_au = g_ad = NULL; g_n = 0;
    g_key.clear(); g_tick.clear(); g_map.clear(); g_flat.clear();
    for (int r = 0; r < RING; r++) {
        if (g_ev_used[r]) (void)cudaEventSynchronize(g_ev[r]);
        if (g_ring_ok) { (void)cudaFreeHost(g_pin[r]); (void)cudaEventDestroy(g_ev[r]); }
        g_pin[r] = NULL; g_ev_used[r] = false;
    }
    g_ring_ok = false; g_init = false;
}

static void init(uint64_t gb, uint64_t db) {
    g_gb = gb; g_db = db; g_sb = 2 * gb + db;
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) { (void)cudaGetLastError(); f = 0; }
    /* Leave room for prefill's compact copy (up to a full layer) and slack. */
    uint64_t reserve = (uint64_t)768 << 20;   /* 0.75 GiB: prefill's compact copy is at most ~0.43 GiB */
    {
        const char *r = getenv("DS4_QWEN4_CUDA_RESERVE_GB");
        if (r && r[0]) reserve = (uint64_t)(strtod(r, NULL) * 1073741824.0);
    }
    uint64_t n = f > reserve ? (f - reserve) / g_sb : 0;
    const char *cap_env = getenv("DS4_QWEN4_CUDA_CACHE_GB");
    if (cap_env && cap_env[0]) {
        const uint64_t cap = (uint64_t)(strtod(cap_env, NULL) * 1073741824.0) / g_sb;
        if (cap < n) n = cap;
    }
    while (n >= 64) {
        void *a = NULL, *b = NULL, *c = NULL;
        if (cudaMalloc(&a, n * gb) == cudaSuccess && cudaMalloc(&b, n * gb) == cudaSuccess &&
            cudaMalloc(&c, n * db) == cudaSuccess) {
            g_ag = (char *)a; g_au = (char *)b; g_ad = (char *)c;
            break;
        }
        (void)cudaGetLastError();
        if (a) (void)cudaFree(a);
        if (b) (void)cudaFree(b);
        if (c) (void)cudaFree(c);
        n = n * 7 / 8;
    }
    g_n = g_ag ? (uint32_t)n : 0;
    g_key.assign(g_n, -1);
    g_tick.assign(g_n, 0);
    g_ring_ok = true;
    for (int r = 0; r < RING && g_ring_ok; r++) {
        g_ev_used[r] = false;
        if (cudaHostAlloc((void **)&g_pin[r], g_sb, cudaHostAllocDefault) != cudaSuccess ||
            cudaEventCreateWithFlags(&g_ev[r], cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            for (int q = 0; q < r; q++) { (void)cudaFreeHost(g_pin[q]); (void)cudaEventDestroy(g_ev[q]); }
            g_ring_ok = false;
        }
    }
    g_init = true;
    fprintf(stderr, "ds4: Qwen CUDA SSD streaming: %u experts cached in VRAM (%.2f GiB, %.2f MiB each), "
                    "%s staging\n", g_n, (double)g_n * g_sb / 1073741824.0, (double)g_sb / 1048576.0,
            g_ring_ok ? "pinned" : "pageable");
}

/* Staged miss copy, used when a range cannot be page-locked: parallel and pipelined.  An expert is cut into pieces of at
 * most PIECE bytes; the calling thread and DS4_QWEN4_COPY_THREADS - 1
 * helpers (default 4 in total) copy pieces from the model mapping into
 * pinned staging, and the calling thread queues each piece's H2D copy as
 * soon as it is ready, so the DMA overlaps the remaining host copies.
 * Only the calling thread uses CUDA.  Helpers spin briefly between jobs,
 * then sleep. */
namespace pool {
enum { MAXP = 64 };
static const uint64_t PIECE = 256 * 1024;
struct Piece { char *pin; const char *src; char *dst; uint64_t n; };
static Piece g_p[MAXP];
static std::atomic<int> g_np{0};
static std::atomic<int> g_next{INT_MAX / 2};
static std::atomic<int> g_done[MAXP];
static std::atomic<uint64_t> g_gen{0};
static std::atomic<int> g_sleepers{0};
/* Never destroyed: detached helpers may still wait on them at exit. */
static std::mutex &g_mu = *new std::mutex;
static std::condition_variable &g_cv = *new std::condition_variable;
static int g_nth = -1;   /* total copying threads, caller included */

static inline void cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

static void run_pieces(void) {
    for (;;) {
        const int i = g_next.fetch_add(1);
        if (i >= g_np.load()) return;
        memcpy(g_p[i].pin, g_p[i].src, g_p[i].n);
        g_done[i].store(1);
    }
}

static void worker(void) {
    uint64_t seen = 0;
    for (;;) {
        const double start = now_us();
        unsigned spins = 0;
        while (g_gen.load() == seen) {
            cpu_relax();
            if ((++spins & 255) == 0 && now_us() - start > 300.0) {
                std::unique_lock<std::mutex> lk(g_mu);
                g_sleepers.fetch_add(1);
                g_cv.wait(lk, [&] { return g_gen.load() != seen; });
                g_sleepers.fetch_sub(1);
                break;
            }
        }
        seen = g_gen.load();
        run_pieces();
    }
}

static int threads(void) {
    if (g_nth < 0) {
        const char *e = getenv("DS4_QWEN4_COPY_THREADS");
        int n = e && e[0] ? atoi(e) : 4;
        if (n < 1) n = 1;
        if (n > 16) n = 16;
        int started = 1;
        for (int k = 1; k < n; k++) {
            try { std::thread(worker).detach(); started++; } catch (...) { break; }
        }
        g_nth = started;
        fprintf(stderr, "ds4: Qwen CUDA streaming: %d copy threads for staged misses\n", g_nth);
    }
    return g_nth;
}

/* Publish the pieces already stored in g_p[0..np) and wake the helpers. */
static void start(int np) {
    for (int i = 0; i < np; i++) g_done[i].store(0);
    g_np.store(np);
    g_next.store(0);
    g_gen.fetch_add(1);
    if (g_sleepers.load() > 0) {
        { std::lock_guard<std::mutex> lk(g_mu); }
        g_cv.notify_all();
    }
}

/* Wait for piece i, copying pending pieces meanwhile. */
static void wait_piece(int i) {
    while (!g_done[i].load()) {
        const int k = g_next.fetch_add(1);
        if (k < g_np.load()) {
            memcpy(g_p[k].pin, g_p[k].src, g_p[k].n);
            g_done[k].store(1);
        } else {
            cpu_relax();
        }
    }
}

/* Close the job: every piece done, stragglers locked out. */
static void finish(int np) {
    for (int i = 0; i < np; i++) wait_piece(i);
    g_next.store(INT_MAX / 2);
}
} // namespace pool

/* The routed expert tensors of each layer (gate, up, down) are page-locked
 * in place with cudaHostRegister on first use, so a miss is one DMA straight
 * from the model mapping, with no host copy.  Only whole pages inside each
 * tensor are registered; an expert touching an unregistered edge, or a layer
 * whose registration failed, uses the staged copy.  DS4_QWEN4_REGISTER=0
 * disables it. */
struct LReg { const char *b[3]; const char *e[3]; bool tried; const char *d[3]; };   /* d: device address */
static std::vector<LReg> g_reg;
static int g_reg_on = -1;
static uint32_t g_cur_layer = 0;
static double g_reg_us = 0;
static uint64_t g_reg_bytes = 0, g_dma = 0;
static uint32_t g_reg_fail = 0;

static void ensure_reg(uint32_t layer, const char *const base[3], const uint64_t len[3]) {
    if (g_reg_on < 0) {
        const char *e = getenv("DS4_QWEN4_REGISTER");
        g_reg_on = (e && !strcmp(e, "0")) ? 0 : 1;
        fprintf(stderr, "ds4: Qwen CUDA streaming: direct DMA from the page-locked model %s\n",
                g_reg_on ? "enabled" : "disabled");
    }
    if (layer >= g_reg.size()) g_reg.resize(layer + 1, LReg{ { NULL, NULL, NULL }, { NULL, NULL, NULL }, false, { NULL, NULL, NULL } });
    LReg &r = g_reg[layer];
    if (r.tried) return;
    r.tried = true;
    if (!g_reg_on) return;
    long ps = sysconf(_SC_PAGESIZE);
    const uintptr_t pg = ps > 0 ? (uintptr_t)ps : 4096;
    const double t0 = now_us();
    for (int m = 0; m < 3; m++) {
        const uintptr_t a = ((uintptr_t)base[m] + pg - 1) & ~(pg - 1);
        const uintptr_t z = ((uintptr_t)base[m] + len[m]) & ~(pg - 1);
        if (z <= a) continue;
        if (cudaHostRegister((void *)a, (size_t)(z - a), cudaHostRegisterReadOnly | cudaHostRegisterMapped) == cudaSuccess) {
            r.b[m] = (const char *)a; r.e[m] = (const char *)z;
            g_reg_bytes += z - a;
            /* Device address of the same pages, for zero-copy reads. */
            void *dp = NULL;
            if (cudaHostGetDevicePointer(&dp, (void *)a, 0) == cudaSuccess) r.d[m] = (const char *)dp;
            else (void)cudaGetLastError();
        } else {
            (void)cudaGetLastError();
            g_reg_fail++;
        }
    }
    g_reg_us += now_us() - t0;
}

static inline bool covered(int m, const char *p, uint64_t n) {
    if (g_cur_layer >= g_reg.size()) return false;
    const LReg &r = g_reg[g_cur_layer];
    return r.b[m] && p >= r.b[m] && p + n <= r.e[m];
}

/* Copy one expert from the model mapping into gate/up/down destinations. */
static bool load(char *dg, char *du, char *dd, const char *sg, const char *su, const char *sd, cudaStream_t s) {
    if (covered(0, sg, g_gb) && covered(1, su, g_gb) && covered(2, sd, g_db)) {
        if (cudaMemcpyAsync(dg, sg, g_gb, cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemcpyAsync(du, su, g_gb, cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemcpyAsync(dd, sd, g_db, cudaMemcpyHostToDevice, s) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        g_dma++;
        return true;
    }
    if (g_ring_ok) {
        const int r = g_ring;
        g_ring = (g_ring + 1) % RING;
        if (g_ev_used[r] && cudaEventSynchronize(g_ev[r]) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        char *p = g_pin[r];
        if (pool::threads() > 1) {
            const char *src[3] = { sg, su, sd };
            char *dst[3] = { dg, du, dd };
            const uint64_t len[3] = { g_gb, g_gb, g_db };
            const uint64_t poff[3] = { 0, g_gb, 2 * g_gb };
            uint64_t piece = pool::PIECE;
            while ((g_sb + piece - 1) / piece + 3 > pool::MAXP) piece *= 2;
            int np = 0;
            for (int m = 0; m < 3; m++) {
                for (uint64_t off = 0; off < len[m]; off += piece) {
                    const uint64_t n = len[m] - off < piece ? len[m] - off : piece;
                    pool::g_p[np++] = { p + poff[m] + off, src[m] + off, dst[m] + off, n };
                }
            }
            pool::start(np);
            bool good = true;
            for (int i = 0; i < np; i++) {
                pool::wait_piece(i);
                if (good && cudaMemcpyAsync(pool::g_p[i].dst, pool::g_p[i].pin, pool::g_p[i].n,
                                            cudaMemcpyHostToDevice, s) != cudaSuccess) good = false;
            }
            pool::finish(np);
            if (!good || cudaEventRecord(g_ev[r], s) != cudaSuccess) { (void)cudaGetLastError(); return false; }
            g_ev_used[r] = true;
            return true;
        }
        memcpy(p, sg, g_gb);
        memcpy(p + g_gb, su, g_gb);
        memcpy(p + 2 * g_gb, sd, g_db);
        if (cudaMemcpyAsync(dg, p, g_gb, cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemcpyAsync(du, p + g_gb, g_gb, cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaMemcpyAsync(dd, p + 2 * g_gb, g_db, cudaMemcpyHostToDevice, s) != cudaSuccess ||
            cudaEventRecord(g_ev[r], s) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        g_ev_used[r] = true;
        return true;
    }
    if (cudaMemcpyAsync(dg, sg, g_gb, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(du, su, g_gb, cudaMemcpyHostToDevice, s) != cudaSuccess ||
        cudaMemcpyAsync(dd, sd, g_db, cudaMemcpyHostToDevice, s) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    return true;
}

/* Slot of `key`, loading it on a miss.  With `protect`, slots used since
 * `call_start` (this call) are never evicted.  UINT32_MAX: no slot. */
static inline int64_t find_slot(int64_t key) {
    if (key >= 0 && key < TBL) return g_flat.empty() ? -1 : g_flat[key];
    auto it = g_map.find(key);
    return it == g_map.end() ? -1 : (int64_t)it->second;
}
static inline void zc_note(int64_t key, int32_t v);
static std::vector<uint8_t> g_zpin;   /* slots that must stay: expert not readable in place */
static inline bool zc_pinned(uint32_t i) { return i < g_zpin.size() && g_zpin[i]; }
static inline void set_slot(int64_t key, int32_t v) {
    if (key >= 0 && key < TBL) {
        if (g_flat.empty()) g_flat.assign(TBL, -1);
        g_flat[key] = v;
        zc_note(key, v);
    } else if (v < 0) {
        g_map.erase(key);
    } else {
        g_map[key] = (uint32_t)v;
    }
}

static uint32_t slot_for(int64_t key, const char *sg, const char *su, const char *sd,
                         cudaStream_t s, uint64_t call_start, bool protect, bool *ok) {
    if (g_lfu) touch_freq(key);
    {
        const int64_t f = find_slot(key);
        if (f >= 0) {
            g_tick[f] = ++g_clock; g_hits++;
            return (uint32_t)f;
        }
    }
    if (!g_n) return UINT32_MAX;
    uint32_t v = UINT32_MAX;
    if (g_lfu && protect && g_n > 4u * SAMPLE) {
        /* Approximate LFU: best of SAMPLE random unprotected slots
         * (empty slots first); a full scan only if the sample finds none. */
        uint32_t bf = UINT32_MAX;
        uint64_t bt = UINT64_MAX;
        for (int k = 0; k < SAMPLE; k++) {
            g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
            const uint32_t i = (uint32_t)(g_rng % g_n);
            if (g_tick[i] >= call_start || zc_pinned(i)) continue;
            const int64_t kk = g_key[i];
            if (kk < 0) { v = i; break; }
            const uint32_t f = (uint64_t)kk < g_freq.size() ? g_freq[kk] : 0;
            if (f < bf || (f == bf && g_tick[i] < bt)) { bf = f; bt = g_tick[i]; v = i; }
        }
    }
    if (v != UINT32_MAX) {
        /* found by sampling */
    } else if (g_lfu) {
        /* Lowest frequency first, then least recently used.  Empty slots win. */
        uint32_t bf = UINT32_MAX;
        uint64_t bt = UINT64_MAX;
        for (uint32_t i = 0; i < g_n; i++) {
            if ((protect && g_tick[i] >= call_start) || zc_pinned(i)) continue;
            const int64_t k = g_key[i];
            if (k < 0) { v = i; break; }
            const uint32_t f = (uint64_t)k < g_freq.size() ? g_freq[k] : 0;
            if (f < bf || (f == bf && g_tick[i] < bt)) { bf = f; bt = g_tick[i]; v = i; }
        }
    } else {
        uint64_t best = UINT64_MAX;
        for (uint32_t i = 0; i < g_n; i++) {
            if ((protect && g_tick[i] >= call_start) || zc_pinned(i)) continue;
            if (g_tick[i] < best) { best = g_tick[i]; v = i; if (!best) break; }
        }
    }
    if (v == UINT32_MAX) return UINT32_MAX;
    if (g_key[v] >= 0) set_slot(g_key[v], -1);
    g_key[v] = -1;
    const double t0 = g_stats ? now_us() : 0;
    const bool loaded = load(g_ag + (uint64_t)v * g_gb, g_au + (uint64_t)v * g_gb, g_ad + (uint64_t)v * g_db, sg, su, sd, s);
    if (g_stats) g_t_load += now_us() - t0;
    if (!loaded) {
        *ok = false;
        return UINT32_MAX;
    }
    g_key[v] = key; g_tick[v] = ++g_clock; set_slot(key, (int32_t)v); g_misses++;
    return v;
}
__global__ void publish_sel(const int *selected, int n, Pub *pub, uint32_t seq) {
    const int i = threadIdx.x;
    if (i < n) pub->ids[i] = selected[i];
    __threadfence_system();
    __syncthreads();
    if (i == 0) pub->seq = seq;
}

/* Victim for a promotion: same policy as slot_for, never a slot used since `thr`. */
static uint32_t sampled_victim(uint64_t thr) {
    uint32_t v = UINT32_MAX, bf = UINT32_MAX;
    uint64_t bt = UINT64_MAX;
    for (int k = 0; k < SAMPLE; k++) {
        g_rng ^= g_rng << 13; g_rng ^= g_rng >> 7; g_rng ^= g_rng << 17;
        const uint32_t i = (uint32_t)(g_rng % g_n);
        if (g_tick[i] >= thr || zc_pinned(i)) continue;
        const int64_t kk = g_key[i];
        if (kk < 0) return i;
        const uint32_t f = (uint64_t)kk < g_freq.size() ? g_freq[kk] : 0;
        if (f < bf || (f == bf && g_tick[i] < bt)) { bf = f; bt = g_tick[i]; v = i; }
    }
    return v;
}

/* ---- zero-copy decode ---- */
static inline ZEnt zc_value(int64_t key, int32_t v) {
    ZEnt z;
    if (v >= 0) {
        z.p[0] = g_ag + (uint64_t)v * g_gb; z.p[1] = g_au + (uint64_t)v * g_gb; z.p[2] = g_ad + (uint64_t)v * g_db;
    } else {
        const uint64_t l = (uint64_t)key / 512, e = (uint64_t)key % 512;
        const ZEnt &h = g_zhost[l];
        z.p[0] = h.p[0] + e * g_gb; z.p[1] = h.p[1] + e * g_gb; z.p[2] = h.p[2] + e * g_db;
    }
    return z;
}
static bool g_zc_side = false;   /* set while choosing promotions: their writes go to the side stream */
static inline void zc_note(int64_t key, int32_t v) {
    if (g_zc != 1) return;
    const uint64_t l = (uint64_t)key / 512;
    if (l >= g_zlayer.size() || !g_zlayer[l]) return;
    ZUpd u; u.key = (int32_t)key; u.pad = 0; u.v = zc_value(key, v);
    if (g_zc_side && v >= 0) g_upd_p.push_back(u); else g_upd_s.push_back(u);
}

__global__ void zc_scatter(const ZUpd *u, int n, ZEnt *tab) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) tab[u[i].key] = u[i].v;
}

__global__ void zc_resolve(const int *sel, int n, int layer_key, const ZEnt *tab, uint32_t *cnt,
                           const char **A, const char **B) {
    const int i = threadIdx.x;
    if (i >= n) return;
    const int k = layer_key + sel[i];
    atomicAdd(&cnt[k], 1u);
    const ZEnt z = tab[k];
    A[2 * i] = z.p[0]; A[2 * i + 1] = z.p[1];
    B[2 * i] = z.p[2]; B[2 * i + 1] = NULL;
}

static bool zc_flush(std::vector<ZUpd> &q, cudaStream_t st) {
    /* A prefill call may load an expert into a slot and evict it again, so
     * one batch can hold several writes for the same key.  zc_scatter writes
     * in parallel: keep only the last write of each key. */
    if (q.size() > 1) {
        static std::vector<uint32_t> seen;
        static uint32_t gen = 0;
        if (seen.size() != (size_t)TBL) seen.assign(TBL, 0);
        if (++gen == 0) { std::fill(seen.begin(), seen.end(), 0u); gen = 1; }
        size_t w = q.size();
        for (size_t i = q.size(); i-- > 0;) {
            const uint32_t k = (uint32_t)q[i].key;
            if (seen[k] == gen) continue;
            seen[k] = gen;
            q[--w] = q[i];
        }
        q.erase(q.begin(), q.begin() + (std::ptrdiff_t)w);
    }
    size_t off = 0;
    while (off < q.size()) {
        const int r = g_upd_ring;
        g_upd_ring = (g_upd_ring + 1) & 3;
        if (g_upd_used[r] && cudaEventSynchronize(g_upd_ev[r]) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        const size_t n = q.size() - off < (size_t)UPD_CAP ? q.size() - off : (size_t)UPD_CAP;
        memcpy(g_hupd[r], q.data() + off, n * sizeof(ZUpd));
        if (cudaMemcpyAsync(g_dupd[r], g_hupd[r], n * sizeof(ZUpd), cudaMemcpyHostToDevice, st) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        zc_scatter<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(g_dupd[r], (int)n, g_dtab);
        if (cudaGetLastError() != cudaSuccess || cudaEventRecord(g_upd_ev[r], st) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        g_upd_used[r] = true;
        off += n;
    }
    q.clear();
    return true;
}

static bool zc_init(void) {
    if (g_zc >= 0) return g_zc == 1;
    const char *e = getenv("DS4_QWEN4_ZC");
    g_zc = (e && e[0] == '0') ? 0 : 1;   /* DS4_QWEN4_ZC=0 disables */
    const char *p = getenv("DS4_QWEN4_ZC_PROMOTE");
    if (p && p[0]) g_zpromote = atoi(p);
    if (g_zc) {
        bool ok = cudaMalloc((void **)&g_dtab, (size_t)TBL * sizeof(ZEnt)) == cudaSuccess &&
                  cudaMalloc((void **)&g_dcnt, (size_t)TBL * sizeof(uint32_t)) == cudaSuccess &&
                  cudaMemset(g_dcnt, 0, (size_t)TBL * sizeof(uint32_t)) == cudaSuccess &&
                  cudaHostAlloc((void **)&g_hcnt, (size_t)TBL * sizeof(uint32_t), cudaHostAllocDefault) == cudaSuccess &&
                  cudaMalloc((void **)&g_dA, 2 * MAXIDS * sizeof(char *)) == cudaSuccess &&
                  cudaMalloc((void **)&g_dB, 2 * MAXIDS * sizeof(char *)) == cudaSuccess &&
                  cudaEventCreateWithFlags(&g_cnt_ev, cudaEventDisableTiming) == cudaSuccess &&
                  cudaEventCreateWithFlags(&g_zv_ev, cudaEventDisableTiming) == cudaSuccess &&
                  cudaEventCreateWithFlags(&g_zd_ev, cudaEventDisableTiming) == cudaSuccess;
        for (int r = 0; ok && r < 4; r++)
            ok = cudaHostAlloc((void **)&g_hupd[r], UPD_CAP * sizeof(ZUpd), cudaHostAllocDefault) == cudaSuccess &&
                 cudaMalloc((void **)&g_dupd[r], UPD_CAP * sizeof(ZUpd)) == cudaSuccess &&
                 cudaEventCreateWithFlags(&g_upd_ev[r], cudaEventDisableTiming) == cudaSuccess;
        if (ok && !g_ps) ok = cudaStreamCreateWithFlags(&g_ps, cudaStreamNonBlocking) == cudaSuccess;
        if (!ok) { (void)cudaGetLastError(); g_zc = 0; }
        g_prevcnt.assign(TBL, 0);
    }
    fprintf(stderr, "ds4: Qwen CUDA streaming: zero-copy decode %s (promote up to %d experts per token)\n",
            g_zc ? "on" : "off", g_zpromote);
    return g_zc == 1;
}

/* Fill the table for one layer: slot address if resident, else the mapped model. */
static bool zc_layer(uint32_t layer, uint64_t NE, cudaStream_t st) {
    if (layer < g_zlayer.size() && g_zlayer[layer]) return true;
    if (layer >= g_reg.size()) return false;
    const LReg &r = g_reg[layer];
    if (!r.d[0] || !r.d[1] || !r.d[2] || (uint64_t)(layer + 1) * 512 > TBL) return false;
    if (g_zlayer.size() <= layer) { g_zlayer.resize(layer + 1, 0); g_zhost.resize(layer + 1); }
    (void)NE;
    g_zlayer[layer] = 1;
    return true;
}
static bool zc_layer_fill(uint32_t layer, const char *const base[3], uint64_t NE, cudaStream_t st) {
    const LReg &r = g_reg[layer];
    ZEnt &h = g_zhost[layer];
    for (int m = 0; m < 3; m++) h.p[m] = r.d[m] + (base[m] - r.b[m]);
    if (g_zpin.size() != g_n) g_zpin.assign(g_n, 0);
    /* Experts that straddle the registered page range cannot be read in place:
     * keep them resident for good. */
    for (uint64_t e = 0; e < NE; e++) {
        const char *pg = base[0] + e * g_gb, *pu = base[1] + e * g_gb, *pd = base[2] + e * g_db;
        const bool in = pg >= r.b[0] && pg + g_gb <= r.e[0] && pu >= r.b[1] && pu + g_gb <= r.e[1] &&
                        pd >= r.b[2] && pd + g_db <= r.e[2];
        if (in) continue;
        bool ok = true;
        g_cur_layer = layer;
        const uint32_t v = slot_for((int64_t)layer * 512 + (int64_t)e, pg, pu, pd, st, g_clock + 1, true, &ok);
        if (!ok || v == UINT32_MAX) { g_zlayer[layer] = 0; return false; }
        g_zpin[v] = 1;
    }
    for (uint64_t e = 0; e < NE; e++) {
        const int64_t key = (int64_t)layer * 512 + (int64_t)e;
        const int64_t v = find_slot(key);
        ZUpd u; u.key = (int32_t)key; u.pad = 0; u.v = zc_value(key, (int32_t)v);
        g_upd_s.push_back(u);
    }
    if (!zc_flush(g_upd_s, st)) { g_zlayer[layer] = 0; return false; }
    return true;
}

/* Once per token, off the critical path: counters -> frequencies -> promotions. */
static bool zc_maintain(cudaStream_t s) {
    if (g_cnt_pending && cudaEventQuery(g_cnt_ev) == cudaSuccess) {
        g_cnt_pending = false;
        static std::vector<int64_t> cand;
        cand.clear();
        const size_t nk = g_zlayer.size() * 512;
        for (size_t k = 0; k < nk; k++) {
            if (!g_zlayer[k / 512]) continue;
            const uint32_t d = g_hcnt[k] - g_prevcnt[k];
            if (!d) continue;
            g_prevcnt[k] = g_hcnt[k];
            for (uint32_t j = 0; j < d; j++) touch_freq((int64_t)k);
            const int64_t v = find_slot((int64_t)k);
            if (v >= 0) { g_tick[v] = ++g_clock; g_zhit += d; }
            else { g_zmiss += d; cand.push_back((int64_t)k); }
        }
        g_ztokens++;
        if (!cand.empty() && g_zpromote > 0 && (!g_zd_pending || cudaEventQuery(g_zd_ev) == cudaSuccess)) {
            g_zd_pending = false;
            std::sort(cand.begin(), cand.end(), [](int64_t a, int64_t b) {
                const uint32_t fa = (uint64_t)a < g_freq.size() ? g_freq[a] : 0, fb = (uint64_t)b < g_freq.size() ? g_freq[b] : 0;
                return fa > fb;
            });
            const uint64_t thr = g_clock + 1;
            struct Cp { uint32_t v; int64_t key; };
            static std::vector<Cp> cps;
            cps.clear();
            g_zc_side = true;
            for (size_t i = 0; i < cand.size() && (int)cps.size() < g_zpromote; i++) {
                const int64_t key = cand[i];
                const uint32_t fk = (uint64_t)key < g_freq.size() ? g_freq[key] : 0;
                const uint32_t v = sampled_victim(thr);
                if (v == UINT32_MAX) break;
                if (g_key[v] >= 0) {
                    const int64_t ok2 = g_key[v];
                    const uint32_t fv = (uint64_t)ok2 < g_freq.size() ? g_freq[ok2] : 0;
                    if (fv >= fk) continue;          /* the resident one is hotter */
                    set_slot(ok2, -1);               /* table -> mapped model, on the main stream */
                }
                g_key[v] = key; g_tick[v] = ++g_clock;
                cps.push_back({ v, key });
            }
            g_zc_side = false;
            if (!cps.empty()) {
                /* Victims leave the table on the main stream first: once that is
                 * done no later kernel can read their slots. */
                if (!zc_flush(g_upd_s, s) || cudaEventRecord(g_zv_ev, s) != cudaSuccess ||
                    cudaStreamWaitEvent(g_ps, g_zv_ev, 0) != cudaSuccess) { (void)cudaGetLastError(); return false; }
                for (const Cp &c : cps) {
                    const uint64_t l = (uint64_t)c.key / 512, e = (uint64_t)c.key % 512;
                    const LReg &r = g_reg[l];
                    const ZEnt &h = g_zhost[l];
                    /* Host address of the expert: the device-mapped base translated back. */
                    const char *sg = r.b[0] + (h.p[0] - r.d[0]) + e * g_gb;
                    const char *su = r.b[1] + (h.p[1] - r.d[1]) + e * g_gb;
                    const char *sd = r.b[2] + (h.p[2] - r.d[2]) + e * g_db;
                    if (cudaMemcpyAsync(g_ag + (uint64_t)c.v * g_gb, sg, g_gb, cudaMemcpyHostToDevice, g_ps) != cudaSuccess ||
                        cudaMemcpyAsync(g_au + (uint64_t)c.v * g_gb, su, g_gb, cudaMemcpyHostToDevice, g_ps) != cudaSuccess ||
                        cudaMemcpyAsync(g_ad + (uint64_t)c.v * g_db, sd, g_db, cudaMemcpyHostToDevice, g_ps) != cudaSuccess) {
                        (void)cudaGetLastError(); return false;
                    }
                    g_zc_side = true;
                    set_slot(c.key, (int32_t)c.v);   /* table -> slot, on the side stream after the copy */
                    g_zc_side = false;
                }
                if (!zc_flush(g_upd_p, g_ps) || cudaEventRecord(g_zd_ev, g_ps) != cudaSuccess) { (void)cudaGetLastError(); return false; }
                (void)cudaStreamQuery(g_ps);
                g_zd_pending = true;
                g_zprom += cps.size();
            }
        }
    }
    if (!g_upd_s.empty() && !zc_flush(g_upd_s, s)) return false;
    if (!g_cnt_pending) {
        if (cudaMemcpyAsync(g_hcnt, g_dcnt, g_zlayer.size() * 512 * sizeof(uint32_t), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
            cudaEventRecord(g_cnt_ev, s) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        g_cnt_pending = true;
    }
    return true;
}

static bool pub_init(void) {
    if (g_pub_ok >= 0) return g_pub_ok == 1;
    g_pub_ok = 0;
    const char *e = getenv("DS4_QWEN4_POLL");
    if (e && e[0] == '0') { fprintf(stderr, "ds4: Qwen CUDA streaming: selection polling disabled\n"); return false; }
    if (cudaHostAlloc((void **)&g_pub, sizeof(Pub), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void **)&g_dpub, g_pub, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        fprintf(stderr, "ds4: Qwen CUDA streaming: no mapped memory, using stream synchronization\n");
        return false;
    }
    memset((void *)g_pub, 0, sizeof(Pub));
    g_pub_ok = 1;
    fprintf(stderr, "ds4: Qwen CUDA streaming: the host path reads the router selection by polling mapped memory\n");
    return true;
}
} // namespace qwen4_stream_cuda

namespace qwen4_cuda {
/* moe_mv with the routed expert's weights taken from a per-slot pointer
 * list (VRAM slot or device-mapped host memory).  Same arithmetic as moe_mv. */
template<unsigned TYPE, bool DOWN, bool BF16_SHARED = false>
__global__ void moe_mvp(float *out, const float *x, const char *const *P,
        const char *sh0, const char *sh1, unsigned shared_type, unsigned NS, unsigned K, unsigned M,
        uint64_t rb, uint64_t srb) {
    if (BF16_SHARED) shared_type = 30;
    const unsigned row = blockIdx.x * 4 + threadIdx.x / 32, slot = blockIdx.y, t = blockIdx.z;
    __shared__ uint64_t grid_table[TYPE == 16 ? 256 : 1];
    __shared__ uint8_t sign_table[TYPE == 16 ? 128 : 1];
    if (TYPE == 16) {
        for (unsigned i = threadIdx.x; i < 256; i += blockDim.x) grid_table[i] = cuda_iq2xxs_grid[i];
        for (unsigned i = threadIdx.x; i < 128; i += blockDim.x) sign_table[i] = cuda_ksigns_iq2xs[i];
        __syncthreads();
    }
    if (row >= M) return;
    const bool shared = slot == NS;
    const unsigned stride = NS + (shared_type != UINT_MAX);
    const uint64_t pair = (uint64_t)t * stride + slot;
    const float *xt = x + (DOWN ? pair : t) * K;
    float a = 0, b = 0;
    if (shared) {
        for (unsigned i = threadIdx.x & 31; i < K; i += 32) {
            const float av = scalar(sh0 + row * srb, i, shared_type);
            if (BF16_SHARED && !DOWN) a += __fmul_rn(av, xt[i]);
            else a += av * xt[i];
            if (!DOWN) b += scalar(sh1 + row * srb, i, shared_type) * xt[i];
        }
        a = sum(a); b = sum(b);
    } else {
        const uint64_t idx = (uint64_t)t * NS + slot;
        const char *w0 = P[2 * idx], *w1 = P[2 * idx + 1];
        if (w0) {
            const uint64_t off = (uint64_t)row * rb;
            if ((TYPE == 16 || TYPE == 10 || TYPE == 12 || TYPE == 39) && !((uintptr_t)xt&15)) {
                for (unsigned i = (threadIdx.x&31)*4; i < K; i += 128) {
                    const float4 xv = *(const float4 *)(xt+i);
                    const float4 av = value4<TYPE>(w0+off,i,grid_table,sign_table);
                    a += av.x*xv.x; a += av.y*xv.y; a += av.z*xv.z; a += av.w*xv.w;
                    if (!DOWN) {
                        const float4 bv = value4<TYPE>(w1+off,i,grid_table,sign_table);
                        b += bv.x*xv.x; b += bv.y*xv.y; b += bv.z*xv.z; b += bv.w*xv.w;
                    }
                }
                a = sum(a); b = sum(b);
            } else {
                a = dot<TYPE>(w0+off,xt,K,grid_table,sign_table);
                if (!DOWN) b = dot<TYPE>(w1+off,xt,K,grid_table,sign_table);
            }
        }
    }
    if (!(threadIdx.x & 31)) out[pair * M + row] = DOWN ? a : silu(a) * b;
}

static int moe_mvp_dispatch(float *out, const float *x, const char *const *P,
        const char *s0, const char *s1, unsigned type, unsigned st, unsigned T, unsigned NS, unsigned K, unsigned M,
        bool down, cudaStream_t cs) {
    const uint64_t rb = expert_row_bytes(type, K), srb = row_bytes(st, K);
    const dim3 grid((M + 3) / 4, NS + (st != UINT_MAX), T);
#define QWEN_MOEP_CALL(TYPE, BF16) \
    if (down) moe_mvp<TYPE, true, BF16><<<grid,128,0,cs>>>(out,x,P,s0,s1,st,NS,K,M,rb,srb); \
    else moe_mvp<TYPE, false, BF16><<<grid,128,0,cs>>>(out,x,P,s0,s1,st,NS,K,M,rb,srb)
#define QWEN_MOEP(TYPE) case TYPE: QWEN_MOEP_CALL(TYPE, false); break
    switch (type) {
    QWEN_MOEP(0); QWEN_MOEP(1); QWEN_MOEP(2); QWEN_MOEP(8); QWEN_MOEP(10);
    case 12:
        if (st == 30) { QWEN_MOEP_CALL(12, true); }
        else { QWEN_MOEP_CALL(12, false); }
        break;
    QWEN_MOEP(16); QWEN_MOEP(30); QWEN_MOEP(39);
    default: return 0;
    }
#undef QWEN_MOEP
#undef QWEN_MOEP_CALL
    return cuda_ok(cudaGetLastError(), "Qwen zero-copy expert matvec");
}
} // namespace qwen4_cuda

extern "C" int ds4_gpu_qwen4_cuda_vram_info(uint64_t *free_bytes, uint64_t *total_bytes) {
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
    if (free_bytes) *free_bytes = (uint64_t)f;
    if (total_bytes) *total_bytes = (uint64_t)t;
    return 1;
}

extern "C" int ds4_gpu_qwen4_moe_stream_tensor(
        ds4_gpu_tensor *mid, ds4_gpu_tensor *part, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *selected, const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts,
        const ds4_gpu_stream_expert_table *table,
        uint32_t gate_type, uint32_t down_type, uint32_t n_tokens, uint32_t n_slots,
        uint32_t in_dim, uint32_t ff_dim, uint32_t list_cap,
        uint64_t shared_gate_offset, uint64_t shared_up_offset, uint64_t shared_down_offset,
        uint32_t shared_type, uint32_t shared_down_type) {
    using namespace qwen4_cuda;
    namespace qs = qwen4_stream_cuda;
    const bool mm = lists != NULL;
    const bool shared = shared_type != UINT32_MAX;
    const unsigned T = n_tokens, NS = n_slots, K = in_dim, M = ff_dim;
    if (!table || !table->model_map || !T || !NS || !K || !M ||
        table->n_total_expert == 0 || table->n_total_expert > 512 || NS > table->n_total_expert ||
        mm != (counts != NULL) || (mm && (shared || list_cap < T)) ||
        shared != (shared_down_type != UINT32_MAX) || (uint64_t)T * NS > INT_MAX) return 0;
    const unsigned NO = NS + (shared ? 1u : 0u);
    if (!tensor(mid, (uint64_t)T * NO * M * 4) || !tensor(part, (uint64_t)T * NO * K * 4) ||
        !tensor(x, (uint64_t)T * K * 4) || !tensor(selected, (uint64_t)T * NS * 4)) return 0;
    const uint64_t gb = expert_row_bytes(gate_type, K) * M;
    const uint64_t db = expert_row_bytes(down_type, M) * K;
    if (!gb || !db || gb != table->gate_expert_bytes || db != table->down_expert_bytes) {
        fprintf(stderr, "ds4: Qwen CUDA streaming: expert size mismatch (gate %llu/%llu, down %llu/%llu)\n",
                (unsigned long long)gb, (unsigned long long)table->gate_expert_bytes,
                (unsigned long long)db, (unsigned long long)table->down_expert_bytes);
        return 0;
    }
    const uint64_t NE = table->n_total_expert;
    const uint64_t msize = table->model_size;
    if (table->gate_offset > msize || gb * NE > msize - table->gate_offset ||
        table->up_offset > msize || gb * NE > msize - table->up_offset ||
        table->down_offset > msize || db * NE > msize - table->down_offset) return 0;
    if (qs::g_stats < 0) qs::g_stats = getenv("DS4_QWEN4_STREAM_STATS") ? 1 : 0;
    if (qs::g_lfu < 0) {
        const char *p = getenv("DS4_QWEN4_CACHE_POLICY");
        qs::g_lfu = (p && !strcmp(p, "lru")) ? 0 : 1;
    }
    const double t_enter = qs::g_stats ? qs::now_us() : 0;

    cudaStream_t s = cuda_decode_stream();
    if (!qs::g_init || qs::g_gb != gb || qs::g_db != db) {
        /* One slot size per model: Qwen routed layers share one expert shape. */
        if (!cuda_ok(cudaStreamSynchronize(s), "Qwen stream init sync")) return 0;
        if (qs::g_init) qs::release_all();
        qs::init(gb, db);
        fprintf(stderr, "ds4: Qwen CUDA streaming: cache policy %s\n", qs::g_lfu ? "frequency + LRU (sampled)" : "LRU");
    }
    const uint64_t n_ids = (uint64_t)T * NS;
    if (T == 1 && !mm && n_ids <= qs::MAXIDS && qs::g_n > 0 && qs::zc_init()) {
        const char *zmap = (const char *)table->model_map;
        const char *const zbase[3] = { zmap + table->gate_offset, zmap + table->up_offset, zmap + table->down_offset };
        const uint64_t zlen[3] = { gb * NE, gb * NE, db * NE };
        qs::ensure_reg(table->layer, zbase, zlen);
        const bool fresh = !(table->layer < qs::g_zlayer.size() && qs::g_zlayer[table->layer]);
        if (qs::zc_layer(table->layer, NE, s) && (!fresh || qs::zc_layer_fill(table->layer, zbase, NE, s))) {
            /* New token: maintenance for the previous one, off the critical path. */
            if (qs::g_zlate < 0) {
                const char *zl = getenv("DS4_QWEN4_ZC_LATE");
                qs::g_zlate = (zl && zl[0] == '0') ? 0 : 1;
                fprintf(stderr, "ds4: Qwen CUDA streaming: zero-copy maintenance after the last layer %s\n", qs::g_zlate ? "on" : "off");
            }
            if (table->layer <= qs::g_last_layer) {
                const bool was = qs::g_zlate_on;
                if (!was && qs::g_zlate && qs::g_last_layer != UINT32_MAX) { qs::g_zmaxl = qs::g_last_layer; qs::g_zlate_on = true; }
                if (!was && !qs::zc_maintain(s)) return 0;
            }
            qs::g_last_layer = table->layer;
            const char *sg = NULL, *su = NULL, *sw = NULL;
            if (shared) {
                sg = weight(table->model_map, msize, shared_gate_offset, row_bytes(shared_type, K) * M);
                su = weight(table->model_map, msize, shared_up_offset, row_bytes(shared_type, K) * M);
                sw = weight(table->model_map, msize, shared_down_offset, row_bytes(shared_down_type, M) * K);
                if (!sg || !su || !sw) return 0;
            }
            qs::zc_resolve<<<1, qs::MAXIDS, 0, s>>>((const int *)selected->ptr, (int)n_ids, (int)(table->layer * 512),
                                                    qs::g_dtab, qs::g_dcnt, qs::g_dA, qs::g_dB);
            if (!launched()) return 0;
            const int zret = moe_mvp_dispatch((float *)mid->ptr, (const float *)x->ptr, qs::g_dA, sg, su, gate_type,
                                              shared ? shared_type : UINT_MAX, T, NS, K, M, false, s) &&
                             moe_mvp_dispatch((float *)part->ptr, (const float *)mid->ptr, qs::g_dB, sw, NULL, down_type,
                                              shared ? shared_down_type : UINT_MAX, T, NS, M, K, true, s);
            /* Last layer queued: counters -> frequencies -> promotions now, while
             * the GPU still has this layer and the output head to run. */
            if (zret && qs::g_zlate_on && table->layer == qs::g_zmaxl && !qs::zc_maintain(s)) return 0;
            qs::g_zcalls++;
            qs::g_calls++;
            if (qs::g_stats) qs::g_t_total += qs::now_us() - t_enter;
            if (qs::g_stats && qs::g_zcalls % 4000 == 0) {
                const uint64_t zt = qs::g_zhit + qs::g_zmiss;
                fprintf(stderr, "\nds4: Qwen CUDA streaming (zero-copy): %u experts in VRAM, hit %.1f%% (%llu hit, %llu read over PCIe)"
                                " | host per layer %.1f us | promoted %llu over %llu tokens\n",
                        qs::g_n, zt ? 100.0 * qs::g_zhit / zt : 0.0, (unsigned long long)qs::g_zhit,
                        (unsigned long long)qs::g_zmiss, qs::g_t_total / (double)qs::g_calls,
                        (unsigned long long)qs::g_zprom, (unsigned long long)qs::g_ztokens);
            }
            return zret;
        }
    }
    /* The host path below changes slots on this stream; promotions in
     * flight on the side stream must land first, and table writes follow. */
    if (qs::g_zc == 1 && qs::g_zd_pending && !cuda_ok(cudaStreamWaitEvent(s, qs::g_zd_ev, 0), "Qwen zero-copy promotion wait")) return 0;
    /* The selection is queued behind the router on the stream and read into
     * pinned memory: one synchronization covers both. */
    const bool pin_ok = qs::grow_pinned(&qs::g_hsel, &qs::g_hsel_n, n_ids) &&
                        qs::grow_pinned(&qs::g_hsel2, &qs::g_hsel2_n, n_ids);
    std::vector<int> ids_v;
    int *ids;
    if (pin_ok && n_ids <= qs::MAXIDS && qs::pub_init()) {
        /* Everything queued before (router included) has run once the
         * kernel raised seq, so this is the same point a stream sync gives. */
        const uint32_t seq = ++qs::g_pub_seq;
        qs::publish_sel<<<1, qs::MAXIDS, 0, s>>>((const int *)selected->ptr, (int)n_ids, qs::g_dpub, seq);
        if (!launched()) return 0;
        const double t0 = qs::g_stats ? qs::now_us() : 0;
        double flush_at = 0;
        unsigned spins = 0;
        while (qs::g_pub->seq != seq) {
            qs::pool::cpu_relax();
            if ((++spins & 1023) == 0) {
                /* Make sure the launch was submitted, then fall back to a sync. */
                const double now = qs::now_us();
                if (!flush_at) flush_at = now;
                if (now - flush_at > 20000.0) {
                    qs::g_flushes++;
                    if (!cuda_ok(cudaStreamSynchronize(s), "Qwen stream router sync")) return 0;
                    break;
                }
                (void)cudaStreamQuery(s);
            }
        }
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
        if (qs::g_stats) qs::g_t_sync += qs::now_us() - t0;
        if (qs::g_pub->seq != seq) {
            fprintf(stderr, "ds4: Qwen CUDA streaming: selection publish lost\n");
            return 0;
        }
        ids = qs::g_hsel;
        for (uint64_t i = 0; i < n_ids; i++) ids[i] = qs::g_pub->ids[i];
    } else if (pin_ok) {
        ids = qs::g_hsel;
        if (!cuda_ok(cudaMemcpyAsync(ids, selected->ptr, n_ids * sizeof(int), cudaMemcpyDeviceToHost, s),
                     "Qwen stream read selection")) return 0;
        const double t0 = qs::g_stats ? qs::now_us() : 0;
        if (!cuda_ok(cudaStreamSynchronize(s), "Qwen stream router sync")) return 0;
        if (qs::g_stats) qs::g_t_sync += qs::now_us() - t0;
    } else {
        ids_v.resize(n_ids);
        ids = ids_v.data();
        const double t0 = qs::g_stats ? qs::now_us() : 0;
        if (!cuda_ok(cudaStreamSynchronize(s), "Qwen stream router sync")) return 0;
        if (qs::g_stats) qs::g_t_sync += qs::now_us() - t0;
        if (!cuda_ok(cudaMemcpy(ids, selected->ptr, n_ids * sizeof(int), cudaMemcpyDeviceToHost),
                     "Qwen stream read selection")) return 0;
    }
    int remap[512];
    for (int i = 0; i < 512; i++) remap[i] = -1;
    static std::vector<int> uniq;
    uniq.clear();
    for (uint64_t i = 0; i < n_ids; i++) {
        const int e = ids[i];
        if (e < 0 || (uint64_t)e >= NE) {
            fprintf(stderr, "ds4: Qwen CUDA streaming: invalid expert id %d\n", e);
            return 0;
        }
        if (remap[e] < 0) { remap[e] = (int)uniq.size(); uniq.push_back(e); }
    }
    const uint32_t U = (uint32_t)uniq.size();
    const char *map = (const char *)table->model_map;
    const int64_t layer_key = (int64_t)table->layer * 512;
    {
        const char *const base[3] = { map + table->gate_offset, map + table->up_offset, map + table->down_offset };
        const uint64_t len[3] = { gb * NE, gb * NE, db * NE };
        qs::g_cur_layer = table->layer;
        qs::ensure_reg(table->layer, base, len);
    }
    const uint64_t call_start = qs::g_clock + 1;
    bool ok = true;
    /* Pinned when possible: the async upload then really runs async.  The
     * next call synchronizes the stream before reusing the buffer. */
    std::vector<int> sel2_v;
    int *sel2 = qs::g_hsel2;
    if (!pin_ok) { sel2_v.resize(n_ids); sel2 = sel2_v.data(); }
    int ret = 0;

    /* Decode: kernels read the cache arenas in place. */
    bool in_place = !mm && qs::g_n >= U;
    if (in_place) {
        static std::vector<uint32_t> slot;
        slot.resize(U);
        for (uint32_t k = 0; ok && in_place && k < U; k++) {
            const uint64_t e = (uint64_t)uniq[k];
            slot[k] = qs::slot_for(layer_key + (int64_t)e, map + table->gate_offset + e * gb,
                                   map + table->up_offset + e * gb, map + table->down_offset + e * db,
                                   s, call_start, true, &ok);
            if (slot[k] == UINT32_MAX) in_place = false;
        }
        if (!ok) return 0;
        if (in_place) {
            for (uint64_t i = 0; i < n_ids; i++) sel2[i] = (int)slot[remap[ids[i]]];
            if (!qs::grow_buf((void **)&qs::g_dsel, &qs::g_dsel_n, n_ids * sizeof(int)) ||
                !cuda_ok(cudaMemcpyAsync(qs::g_dsel, sel2, n_ids * sizeof(int), cudaMemcpyHostToDevice, s),
                         "Qwen stream remapped selection")) return 0;
            const char *sg = NULL, *su = NULL, *sw = NULL;
            if (shared) {
                sg = weight(table->model_map, msize, shared_gate_offset, row_bytes(shared_type, K) * M);
                su = weight(table->model_map, msize, shared_up_offset, row_bytes(shared_type, K) * M);
                sw = weight(table->model_map, msize, shared_down_offset, row_bytes(shared_down_type, M) * K);
                if (!sg || !su || !sw) return 0;
            }
            ret = moe_mv_dispatch((float *)mid->ptr, (const float *)x->ptr, qs::g_dsel, qs::g_ag, qs::g_au,
                                  sg, su, gate_type, shared ? shared_type : UINT_MAX, qs::g_n, T, NS, K, M, false) &&
                  moe_mv_dispatch((float *)part->ptr, (const float *)mid->ptr, qs::g_dsel, qs::g_ad, NULL,
                                  sw, NULL, down_type, shared ? shared_down_type : UINT_MAX, qs::g_n, T, NS, M, K, true);
            goto done;
        }
    }
    /* Prefill (expert lists) or no room: compact copy of the U experts. */
    {
        if (U > qs::g_ccap) {
            if (qs::g_cg) { (void)cudaFree(qs::g_cg); (void)cudaFree(qs::g_cu); (void)cudaFree(qs::g_cd); }
            qs::g_cg = qs::g_cu = qs::g_cd = NULL; qs::g_ccap = 0;
            const uint32_t cap = U < 16u ? 16u : U;
            uint64_t hg = 0, hu = 0, hd = 0;
            if (!qs::grow_buf((void **)&qs::g_cg, &hg, gb * cap) || !qs::grow_buf((void **)&qs::g_cu, &hu, gb * cap) ||
                !qs::grow_buf((void **)&qs::g_cd, &hd, db * cap)) {
                fprintf(stderr, "ds4: Qwen CUDA streaming: cannot allocate %.2f GiB expert staging\n",
                        (double)(2 * gb + db) * cap / 1073741824.0);
                return 0;
            }
            qs::g_ccap = cap;
        }
        for (uint32_t k = 0; ok && k < U; k++) {
            const uint64_t e = (uint64_t)uniq[k];
            const char *src_g = map + table->gate_offset + e * gb;
            const char *src_u = map + table->up_offset + e * gb;
            const char *src_d = map + table->down_offset + e * db;
            /* Copies into the compact buffer are queued before any later
             * overwrite of the same slot, so eviction inside the call is safe. */
            const uint32_t v = qs::slot_for(layer_key + (int64_t)e, src_g, src_u, src_d, s, call_start, false, &ok);
            if (!ok) break;
            cudaError_t err;
            if (v != UINT32_MAX) {
                err = cudaMemcpyAsync(qs::g_cg + k * gb, qs::g_ag + (uint64_t)v * gb, gb, cudaMemcpyDeviceToDevice, s);
                if (err == cudaSuccess) err = cudaMemcpyAsync(qs::g_cu + k * gb, qs::g_au + (uint64_t)v * gb, gb, cudaMemcpyDeviceToDevice, s);
                if (err == cudaSuccess) err = cudaMemcpyAsync(qs::g_cd + k * db, qs::g_ad + (uint64_t)v * db, db, cudaMemcpyDeviceToDevice, s);
            } else {
                qs::g_direct++;
                err = qs::load(qs::g_cg + k * gb, qs::g_cu + k * gb, qs::g_cd + k * db, src_g, src_u, src_d, s)
                      ? cudaSuccess : cudaErrorUnknown;
            }
            ok = cuda_ok(err, "Qwen stream expert copy");
        }
        if (!ok) return 0;
        for (uint64_t i = 0; i < n_ids; i++) sel2[i] = remap[ids[i]];
        if (!qs::grow_buf((void **)&qs::g_dsel, &qs::g_dsel_n, n_ids * sizeof(int)) ||
            !cuda_ok(cudaMemcpyAsync(qs::g_dsel, sel2, n_ids * sizeof(int), cudaMemcpyHostToDevice, s),
                     "Qwen stream remapped selection")) return 0;
        if (mm) {
            if (!qs::grow_buf((void **)&qs::g_dlists, &qs::g_dlists_n, (uint64_t)U * list_cap * sizeof(int)) ||
                !qs::grow_buf((void **)&qs::g_dcounts, &qs::g_dcounts_n, (uint64_t)U * sizeof(int))) return 0;
            expert_lists<<<1, 256, 0, s>>>(qs::g_dlists, qs::g_dcounts, qs::g_dsel, T * NS, U, list_cap);
            if (!launched()) return 0;
            ret = matrix_dispatch((float *)mid->ptr, (const float *)x->ptr, qs::g_cg, qs::g_cu,
                                  qs::g_dlists, qs::g_dcounts, gate_type, U, T, NS, NS, K, M, list_cap, false) &&
                  matrix_dispatch((float *)part->ptr, (const float *)mid->ptr, qs::g_cd, NULL,
                                  qs::g_dlists, qs::g_dcounts, down_type, U, T, NS, NS, M, K, list_cap, true);
        } else {
            const char *sg = NULL, *su = NULL, *sw = NULL;
            if (shared) {
                sg = weight(table->model_map, msize, shared_gate_offset, row_bytes(shared_type, K) * M);
                su = weight(table->model_map, msize, shared_up_offset, row_bytes(shared_type, K) * M);
                sw = weight(table->model_map, msize, shared_down_offset, row_bytes(shared_down_type, M) * K);
                if (!sg || !su || !sw) return 0;
            }
            ret = moe_mv_dispatch((float *)mid->ptr, (const float *)x->ptr, qs::g_dsel, qs::g_cg, qs::g_cu,
                                  sg, su, gate_type, shared ? shared_type : UINT_MAX, U, T, NS, K, M, false) &&
                  moe_mv_dispatch((float *)part->ptr, (const float *)mid->ptr, qs::g_dsel, qs::g_cd, NULL,
                                  sw, NULL, down_type, shared ? shared_down_type : UINT_MAX, U, T, NS, M, K, true);
        }
    }
done:
    if (qs::g_zc == 1 && !qs::g_upd_s.empty() && !qs::zc_flush(qs::g_upd_s, s)) return 0;
    qs::g_calls++;
    if (qs::g_stats) qs::g_t_total += qs::now_us() - t_enter;
    if (qs::g_stats && qs::g_calls % 4000 == 0) {
        const uint64_t tot = qs::g_hits + qs::g_misses;
        const double c = (double)qs::g_calls;
        fprintf(stderr, "\nds4: Qwen CUDA stream: %u experts in VRAM, hit %.1f%% (%llu hit, %llu miss, %llu direct)"
                        " | per layer: total %.0f us, GPU wait %.0f us, miss copy %.0f us"
                        " | DMA %llu, locked %.2f GiB in %.1f s, %u failed, %llu poll fallbacks\n",
                qs::g_n, tot ? 100.0 * qs::g_hits / tot : 0.0,
                (unsigned long long)qs::g_hits, (unsigned long long)qs::g_misses,
                (unsigned long long)qs::g_direct,
                qs::g_t_total / c, qs::g_t_sync / c, qs::g_t_load / c,
                (unsigned long long)qs::g_dma, (double)qs::g_reg_bytes / 1073741824.0,
                qs::g_reg_us / 1e6, qs::g_reg_fail, (unsigned long long)qs::g_flushes);
    }
    return ret;
}
#endif /* !DS4_ROCM_BUILD */
