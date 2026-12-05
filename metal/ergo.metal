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

#ifndef __METAL_VERSION__
ERGO_INLINE unsigned ergo_iq2_signs(unsigned s7) {
#ifdef __HIPCC__
    return s7 | ((__popc(s7) & 1u) << 7);
#else
    return s7 | ((__popc(s7) & 1u) << 7);
#endif
}

template <unsigned TYPE>
struct ergo_iq2_shmem {
    struct storage_t {};
    static __device__ __forceinline__ void load(storage_t &) {}
    static __device__ __forceinline__ const uint32_t *lo(const storage_t &) { return nullptr; }
    static __device__ __forceinline__ const uint32_t *hi(const storage_t &) { return nullptr; }
};

template <>
struct ergo_iq2_shmem<16> {
    struct storage_t {
        uint32_t lo[256];
        uint32_t hi[256];
    };
    static __device__ __forceinline__ void load(storage_t &s) {
        for (unsigned i = threadIdx.x; i < 256u; i += blockDim.x) {
            uint64_t g = cuda_iq2xxs_grid[i];
            s.lo[i] = (uint32_t)g;
            s.hi[i] = (uint32_t)(g >> 32);
        }
        __syncthreads();
    }
    static __device__ __forceinline__ const uint32_t *lo(const storage_t &s) { return s.lo; }
    static __device__ __forceinline__ const uint32_t *hi(const storage_t &s) { return s.hi; }
};

template <unsigned TYPE, unsigned STRIDE>
ERGO_INLINE void ergo_unpack_eight_cuda(float *dst, const unsigned char *block, unsigned lane,
                                        const uint32_t *s_grid_lo, const uint32_t *s_grid_hi) {
    if (TYPE == 8) {
        float d = ERGO_HALF(*(const unsigned short *)block);
        unsigned off = 2 + (lane % 4) * 8;
        for (unsigned j = 0; j < 8; j++)
            dst[j * STRIDE] = d * (float)(signed char)block[off + j];
    } else if (TYPE == 12) {
        unsigned j = lane / 4, l0 = (lane % 4) * 8;
        unsigned qbase = 16 + (j >> 1) * 32 + l0;
        unsigned shift = (j & 1) * 4;
        const unsigned char *sc_ptr = block + 4;
        unsigned sc = j < 4 ? (sc_ptr[j] & 63u) : ((sc_ptr[j + 4] & 0xFu) | ((sc_ptr[j - 4] >> 6) << 4));
        unsigned mn =
            j < 4 ? (sc_ptr[j + 4] & 63u) : ((unsigned)(sc_ptr[j + 4] >> 4) | ((unsigned)(sc_ptr[j] >> 6) << 4));
        float scale = ERGO_HALF(*(const unsigned short *)block) * (float)sc;
        float bias = ERGO_HALF(*(const unsigned short *)(block + 2)) * (float)mn;
        for (unsigned m = 0; m < 8; m++)
            dst[m * STRIDE] = scale * (float)((block[qbase + m] >> shift) & 15) - bias;
    } else if (TYPE == 16) {
        unsigned sub = lane / 4, entry = lane % 4;
        const unsigned short *q = (const unsigned short *)(block + 2 + 8 * sub);
        unsigned fields = q[2] | ((unsigned)q[3] << 16);
        unsigned gi = block[2 + 8 * sub + entry];
        uint32_t lo = s_grid_lo[gi];
        uint32_t hi = s_grid_hi[gi];
        unsigned signs = ergo_iq2_signs((fields >> (7 * entry)) & 127u);
        float scale = ERGO_HALF(*(const unsigned short *)block) * ((fields >> 28) + 0.5f) * 0.25f;
        for (unsigned j = 0; j < 4; j++) {
            float v = scale * ((lo >> (8 * j)) & 255u);
            dst[j * STRIDE] = (signs & (1u << j)) ? -v : v;
        }
        for (unsigned j = 0; j < 4; j++) {
            float v = scale * ((hi >> (8 * j)) & 255u);
            dst[(j + 4) * STRIDE] = (signs & (16u << j)) ? -v : v;
        }
    } else {
        unsigned g = lane / 2, start = 16 + 32 * (g / 8) + 16 * (g % 2) + 8 * (lane % 2);
        unsigned shift = 2 * ((g / 2) % 4);
        float scale = ERGO_HALF(*(const unsigned short *)(block + 80)) * (block[g] & 15);
        float bias = ERGO_HALF(*(const unsigned short *)(block + 82)) * (block[g] >> 4);
        for (unsigned j = 0; j < 8; j++)
            dst[j * STRIDE] = scale * ((block[start + j] >> shift) & 3) - bias;
    }
}
#endif

/* One codebook lookup produces eight adjacent coefficients. Metal matrix
 * tiles are row-major. CUDA and HIP transpose into padded shared memory
 * so each group of lanes can read neighboring output rows together. */
template <unsigned STRIDE>
ERGO_INLINE void ergo_unpack_eight(ERGO_SHARED float *dst, ERGO_DEVICE const unsigned char *block,
                                   unsigned type, unsigned lane) {
    if (type == 8) {
        float d = ERGO_HALF(*(ERGO_DEVICE const unsigned short *)block);
        unsigned off = 2 + (lane % 4) * 8;
        for (unsigned j = 0; j < 8; j++)
            dst[j * STRIDE] = d * (float)(signed char)block[off + j];
    } else if (type == 12) {
        unsigned j = lane / 4, l0 = (lane % 4) * 8;
        unsigned qbase = 16 + (j >> 1) * 32 + l0;
        unsigned shift = (j & 1) * 4;
        ERGO_DEVICE const unsigned char *sc_ptr = block + 4;
        unsigned sc = j < 4 ? (sc_ptr[j] & 63u) : ((sc_ptr[j + 4] & 0xFu) | ((sc_ptr[j - 4] >> 6) << 4));
        unsigned mn =
            j < 4 ? (sc_ptr[j + 4] & 63u) : ((unsigned)(sc_ptr[j + 4] >> 4) | ((unsigned)(sc_ptr[j] >> 6) << 4));
        float scale = ERGO_HALF(*(ERGO_DEVICE const unsigned short *)block) * (float)sc;
        float bias = ERGO_HALF(*(ERGO_DEVICE const unsigned short *)(block + 2)) * (float)mn;
        for (unsigned m = 0; m < 8; m++)
            dst[m * STRIDE] = scale * (float)((block[qbase + m] >> shift) & 15) - bias;
    } else if (type == 16) {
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

template <unsigned T>
ERGO_INLINE void ergo_dot(ERGO_DEVICE float *out, ERGO_DEVICE const unsigned char *row,
                          ERGO_DEVICE const float *x, unsigned type, unsigned width, unsigned rows,
                          unsigned lane) {
    float sum[T] = {};
    if (type == 30) {
        ERGO_DEVICE const unsigned short *w = (ERGO_DEVICE const unsigned short *)row;
        for (unsigned i = lane; i < width; i += 32)
            sum[0] += ERGO_FLOAT((unsigned)w[i] << 16) * x[i];
    } else if (type == 8) {
        for (unsigned base = 0; base < width; base += 32, row += 34) {
            float d = ERGO_HALF(*(ERGO_DEVICE const unsigned short *)row);
            float v = d * (float)(signed char)row[2 + lane];
            for (unsigned t = 0; t < T; t++)
                sum[t] += v * x[(size_t)t * width + base + lane];
        }
    } else if (type == 12) {
        unsigned j = lane / 4, l0 = (lane % 4) * 8;
        unsigned qbase = 16 + (j >> 1) * 32 + l0, shift = (j & 1) * 4;
        for (unsigned base = 0; base < width; base += 256, row += 144) {
            ERGO_DEVICE const unsigned char *sc_ptr = row + 4;
            unsigned sc =
                j < 4 ? (sc_ptr[j] & 63u) : ((sc_ptr[j + 4] & 0xFu) | ((sc_ptr[j - 4] >> 6) << 4));
            unsigned mn =
                j < 4 ? (sc_ptr[j + 4] & 63u) : ((unsigned)(sc_ptr[j + 4] >> 4) | ((unsigned)(sc_ptr[j] >> 6) << 4));
            float scale = ERGO_HALF(*(ERGO_DEVICE const unsigned short *)row) * (float)sc;
            float minval = ERGO_HALF(*(ERGO_DEVICE const unsigned short *)(row + 2)) * (float)mn;
            for (unsigned k = 0; k < 8; k++) {
                float v = scale * (float)((row[qbase + k] >> shift) & 15) - minval;
                for (unsigned t = 0; t < T; t++)
                    sum[t] += v * x[(size_t)t * width + base + lane * 8 + k];
            }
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
                float v = (float)((grid >> (8 * k)) & 255);
                if (signs & (1u << k))
                    v = -v;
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
            out[t * rows] = value;
    }
}

#ifndef __METAL_VERSION__
ERGO_INLINE float ergo_bf_inline(float x) {
    unsigned int bits = __float_as_uint(x);
    return __uint_as_float((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}

ERGO_INLINE float ergo_bf_relu2(float v) {
    float a = fmaxf(ergo_bf_inline(v), 0.f);
    return ergo_bf_inline(a * a);
}

template <unsigned TYPE, unsigned T, bool RELU2 = false>
ERGO_INLINE void ergo_dot_cuda(float *out, const unsigned char *row, const float *x, unsigned width,
                               unsigned rows, unsigned lane, const uint32_t *s_grid_lo,
                               const uint32_t *s_grid_hi) {
    float sum[T] = {};
    if (TYPE == 30) {
        const unsigned short *w = (const unsigned short *)row;
        for (unsigned i = lane; i < width; i += 32)
            sum[0] += ERGO_FLOAT((unsigned)w[i] << 16) * x[i];
    } else if (TYPE == 8) {
        unsigned base = 0;
        unsigned blk = lane >> 2, sub = lane & 3u;
        for (; base + 256u <= width; base += 256u, row += 8u * 34u) {
            const unsigned char *b = row + blk * 34u;
            float d = ERGO_HALF(*(const unsigned short *)b);
            const unsigned short *wp = (const unsigned short *)(b + 2u + sub * 8u);
            unsigned short u0 = wp[0], u1 = wp[1], u2 = wp[2], u3 = wp[3];
            float w0 = (float)(signed char)(u0 & 0xffu);
            float w1 = (float)(signed char)(u0 >> 8);
            float w2 = (float)(signed char)(u1 & 0xffu);
            float w3 = (float)(signed char)(u1 >> 8);
            float w4 = (float)(signed char)(u2 & 0xffu);
            float w5 = (float)(signed char)(u2 >> 8);
            float w6 = (float)(signed char)(u3 & 0xffu);
            float w7 = (float)(signed char)(u3 >> 8);
            for (unsigned t = 0; t < T; t++) {
                const float *xp = x + (size_t)t * width + base + lane * 8u;
                float4 x0 = reinterpret_cast<const float4 *>(xp)[0];
                float4 x1 = reinterpret_cast<const float4 *>(xp)[1];
                float partial = w0 * x0.x + w1 * x0.y + w2 * x0.z + w3 * x0.w +
                                w4 * x1.x + w5 * x1.y + w6 * x1.z + w7 * x1.w;
                sum[t] += d * partial;
            }
        }
        for (; base < width; base += 32u, row += 34u) {
            float d = ERGO_HALF(*(const unsigned short *)row);
            float v = d * (float)(signed char)row[2u + lane];
            for (unsigned t = 0; t < T; t++)
                sum[t] += v * x[(size_t)t * width + base + lane];
        }
    } else if (TYPE == 12) {
        unsigned j = lane / 4, l0 = (lane % 4) * 8;
        unsigned qbase = 16 + (j >> 1) * 32 + l0, shift = (j & 1) * 4;
        for (unsigned base = 0; base < width; base += 256, row += 144) {
            const unsigned char *sc_ptr = row + 4;
            unsigned sc =
                j < 4 ? (sc_ptr[j] & 63u) : ((sc_ptr[j + 4] & 0xFu) | ((sc_ptr[j - 4] >> 6) << 4));
            unsigned mn =
                j < 4 ? (sc_ptr[j + 4] & 63u) : ((unsigned)(sc_ptr[j + 4] >> 4) | ((unsigned)(sc_ptr[j] >> 6) << 4));
            float scale = ERGO_HALF(*(const unsigned short *)row) * (float)sc;
            float minval = ERGO_HALF(*(const unsigned short *)(row + 2)) * (float)mn;
            float v0 = scale * (float)((row[qbase + 0] >> shift) & 15u) - minval;
            float v1 = scale * (float)((row[qbase + 1] >> shift) & 15u) - minval;
            float v2 = scale * (float)((row[qbase + 2] >> shift) & 15u) - minval;
            float v3 = scale * (float)((row[qbase + 3] >> shift) & 15u) - minval;
            float v4 = scale * (float)((row[qbase + 4] >> shift) & 15u) - minval;
            float v5 = scale * (float)((row[qbase + 5] >> shift) & 15u) - minval;
            float v6 = scale * (float)((row[qbase + 6] >> shift) & 15u) - minval;
            float v7 = scale * (float)((row[qbase + 7] >> shift) & 15u) - minval;
            for (unsigned t = 0; t < T; t++) {
                const float *xp = x + (size_t)t * width + base + lane * 8u;
                float4 x0 = reinterpret_cast<const float4 *>(xp)[0];
                float4 x1 = reinterpret_cast<const float4 *>(xp)[1];
                sum[t] += v0 * x0.x + v1 * x0.y + v2 * x0.z + v3 * x0.w +
                          v4 * x1.x + v5 * x1.y + v6 * x1.z + v7 * x1.w;
            }
        }
    } else if (TYPE == 16) {
        unsigned sub = lane / 4, entry = lane % 4;
        for (unsigned base = 0; base < width; base += 256, row += 66) {
            const unsigned short *words = (const unsigned short *)(row + 2 + 8 * sub);
            unsigned fields = words[2] | ((unsigned)words[3] << 16);
            unsigned signs = ergo_iq2_signs((fields >> (7 * entry)) & 127u);
            unsigned gi = row[2 + 8 * sub + entry];
            uint32_t lo = s_grid_lo[gi];
            uint32_t hi = s_grid_hi[gi];
            float v0 = (float)(lo & 255u);         if (signs & 1u)   v0 = -v0;
            float v1 = (float)((lo >> 8) & 255u);  if (signs & 2u)   v1 = -v1;
            float v2 = (float)((lo >> 16) & 255u); if (signs & 4u)   v2 = -v2;
            float v3 = (float)((lo >> 24) & 255u); if (signs & 8u)   v3 = -v3;
            float v4 = (float)(hi & 255u);         if (signs & 16u)  v4 = -v4;
            float v5 = (float)((hi >> 8) & 255u);  if (signs & 32u)  v5 = -v5;
            float v6 = (float)((hi >> 16) & 255u); if (signs & 64u)  v6 = -v6;
            float v7 = (float)((hi >> 24) & 255u); if (signs & 128u) v7 = -v7;
            float d = ERGO_HALF(*(const unsigned short *)row) * (0.5f + (float)(fields >> 28)) * 0.25f;
            for (unsigned t = 0; t < T; t++) {
                const float *xp = x + (size_t)t * width + base + lane * 8u;
                float4 x0 = reinterpret_cast<const float4 *>(xp)[0];
                float4 x1 = reinterpret_cast<const float4 *>(xp)[1];
                float partial = v0 * x0.x + v1 * x0.y + v2 * x0.z + v3 * x0.w +
                                v4 * x1.x + v5 * x1.y + v6 * x1.z + v7 * x1.w;
                sum[t] += partial * d;
            }
        }
    } else {
        unsigned group = lane / 2, offset = (lane % 2) * 8;
        unsigned q = 16 + 32 * (group / 8) + 16 * (group % 2) + offset;
        unsigned shift = 2 * ((group / 2) % 4);
        for (unsigned base = 0; base < width; base += 256, row += 84) {
            float scale = ERGO_HALF(*(const unsigned short *)(row + 80)) * (row[group] & 15);
            float minval = ERGO_HALF(*(const unsigned short *)(row + 82)) * (row[group] >> 4);
            float v0 = scale * (float)((row[q + 0] >> shift) & 3u) - minval;
            float v1 = scale * (float)((row[q + 1] >> shift) & 3u) - minval;
            float v2 = scale * (float)((row[q + 2] >> shift) & 3u) - minval;
            float v3 = scale * (float)((row[q + 3] >> shift) & 3u) - minval;
            float v4 = scale * (float)((row[q + 4] >> shift) & 3u) - minval;
            float v5 = scale * (float)((row[q + 5] >> shift) & 3u) - minval;
            float v6 = scale * (float)((row[q + 6] >> shift) & 3u) - minval;
            float v7 = scale * (float)((row[q + 7] >> shift) & 3u) - minval;
            for (unsigned t = 0; t < T; t++) {
                const float *xp = x + (size_t)t * width + base + lane * 8u;
                float4 x0 = reinterpret_cast<const float4 *>(xp)[0];
                float4 x1 = reinterpret_cast<const float4 *>(xp)[1];
                sum[t] += v0 * x0.x + v1 * x0.y + v2 * x0.z + v3 * x0.w +
                          v4 * x1.x + v5 * x1.y + v6 * x1.z + v7 * x1.w;
            }
        }
    }
    for (unsigned t = 0; t < T; t++) {
        float value = ergo_dot_reduce(sum[t]);
        if (!lane) {
            if (RELU2)
                value = ergo_bf_relu2(value);
            out[(size_t)t * rows] = value;
        }
    }
}
#endif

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
template <unsigned TYPE>
static __global__ void kernel_ergo_project_t(float *out, const unsigned char *weight, const float *x,
                                             unsigned width, unsigned rows, unsigned stride) {
    __shared__ typename ergo_iq2_shmem<TYPE>::storage_t smem;
    ergo_iq2_shmem<TYPE>::load(smem);
    unsigned lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row < rows)
        ergo_dot_cuda<TYPE, 1>(out + (size_t)blockIdx.y * rows + row, weight + (size_t)row * stride,
                               x + (size_t)blockIdx.y * width, width, rows, lane,
                               ergo_iq2_shmem<TYPE>::lo(smem), ergo_iq2_shmem<TYPE>::hi(smem));
}
template <unsigned TYPE, bool RELU2>
static __global__ void kernel_ergo_project_t_act(float *out, const unsigned char *weight, const float *x,
                                                 unsigned width, unsigned rows, unsigned stride) {
    __shared__ typename ergo_iq2_shmem<TYPE>::storage_t smem;
    ergo_iq2_shmem<TYPE>::load(smem);
    unsigned lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row < rows)
        ergo_dot_cuda<TYPE, 1, RELU2>(out + (size_t)blockIdx.y * rows + row, weight + (size_t)row * stride,
                                      x + (size_t)blockIdx.y * width, width, rows, lane,
                                      ergo_iq2_shmem<TYPE>::lo(smem), ergo_iq2_shmem<TYPE>::hi(smem));
}
#ifndef __HIPCC__
template <unsigned TYPE>
static __global__ void kernel_ergo_project4_t(float *out, const unsigned char *weight, const float *x,
                                              unsigned width, unsigned rows, unsigned stride,
                                              unsigned quads) {
    __shared__ typename ergo_iq2_shmem<TYPE>::storage_t smem;
    ergo_iq2_shmem<TYPE>::load(smem);
    unsigned lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows)
        return;
    unsigned token = blockIdx.y < quads ? blockIdx.y * 4 : blockIdx.y + 3 * quads;
    if (blockIdx.y < quads)
        ergo_dot_cuda<TYPE, 4>(out + (size_t)token * rows + row, weight + (size_t)row * stride,
                               x + (size_t)token * width, width, rows, lane,
                               ergo_iq2_shmem<TYPE>::lo(smem), ergo_iq2_shmem<TYPE>::hi(smem));
    else
        ergo_dot_cuda<TYPE, 1>(out + (size_t)token * rows + row, weight + (size_t)row * stride,
                               x + (size_t)token * width, width, rows, lane,
                               ergo_iq2_shmem<TYPE>::lo(smem), ergo_iq2_shmem<TYPE>::hi(smem));
}
#endif
/* Each block shares a 32-row weight tile across 16 or 32 routed tokens.
 * Decode directly to F32. Only the valid token tail is written. */
template <unsigned TYPE, unsigned T>
static __global__ void ergo_tiled_projection(float *out, const unsigned char *weights, const float *x,
                                             unsigned width, unsigned rows, unsigned batch) {
    constexpr unsigned R = 32, K = 32;
    constexpr unsigned BLOCK_ELEMS = (TYPE == 8) ? 32 : 256;
    constexpr unsigned BLOCK_BYTES = (TYPE == 8) ? 34 : (TYPE == 12) ? 144 : (TYPE == 16) ? 66 : 84;
    __shared__ typename ergo_iq2_shmem<TYPE>::storage_t smem;
    ergo_iq2_shmem<TYPE>::load(smem);
    __shared__ float wtile[K * (R + 1)], xtile[T][K];
    float sum[T / 8][2] = {};
    unsigned tid = threadIdx.x, r = tid / 4, entry = tid % 4;
    unsigned row_base = blockIdx.x * R, token_base = blockIdx.y * T;
    const unsigned stride = (width / BLOCK_ELEMS) * BLOCK_BYTES;
    const unsigned char *row = weights + (size_t)(row_base + r) * stride;
    for (unsigned k = 0; k < width; k += K) {
        const unsigned char *block = row + (k / BLOCK_ELEMS) * BLOCK_BYTES;
        ergo_unpack_eight_cuda<TYPE, R + 1>(wtile + entry * 8 * (R + 1) + r, block,
                                            (k % BLOCK_ELEMS) / 8 + entry,
                                            ergo_iq2_shmem<TYPE>::lo(smem), ergo_iq2_shmem<TYPE>::hi(smem));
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

ERGO_INLINE float ergo_iq2_step(const unsigned char *rp, unsigned sub, unsigned entry,
                                const uint32_t *s_grid_lo, const uint32_t *s_grid_hi,
                                float4 x0, float4 x1) {
    const unsigned short *q = (const unsigned short *)(rp + 2 + 8 * sub);
    unsigned fields = q[2] | ((unsigned)q[3] << 16);
    unsigned signs = ergo_iq2_signs((fields >> (7 * entry)) & 127u);
    unsigned gi = rp[2 + 8 * sub + entry];
    uint32_t lo = s_grid_lo[gi];
    uint32_t hi = s_grid_hi[gi];
    float v0 = (float)(lo & 255u);         if (signs & 1u)   v0 = -v0;
    float v1 = (float)((lo >> 8) & 255u);  if (signs & 2u)   v1 = -v1;
    float v2 = (float)((lo >> 16) & 255u); if (signs & 4u)   v2 = -v2;
    float v3 = (float)((lo >> 24) & 255u); if (signs & 8u)   v3 = -v3;
    float v4 = (float)(hi & 255u);         if (signs & 16u)  v4 = -v4;
    float v5 = (float)((hi >> 8) & 255u);  if (signs & 32u)  v5 = -v5;
    float v6 = (float)((hi >> 16) & 255u); if (signs & 64u)  v6 = -v6;
    float v7 = (float)((hi >> 24) & 255u); if (signs & 128u) v7 = -v7;
    float d = ERGO_HALF(*(const unsigned short *)rp) * (0.5f + (float)(fields >> 28)) * 0.25f;
    float partial = v0 * x0.x + v1 * x0.y + v2 * x0.z + v3 * x0.w +
                    v4 * x1.x + v5 * x1.y + v6 * x1.z + v7 * x1.w;
    return partial * d;
}

ERGO_INLINE float ergo_q4k_step(const unsigned char *rp, unsigned j, unsigned qbase, unsigned shift,
                                float4 x0, float4 x1) {
    const unsigned char *sc_ptr = rp + 4;
    unsigned sc = j < 4 ? (sc_ptr[j] & 63u) : ((sc_ptr[j + 4] & 0xFu) | ((sc_ptr[j - 4] >> 6) << 4));
    unsigned mn =
        j < 4 ? (sc_ptr[j + 4] & 63u) : ((unsigned)(sc_ptr[j + 4] >> 4) | ((unsigned)(sc_ptr[j] >> 6) << 4));
    float scale = ERGO_HALF(*(const unsigned short *)rp) * (float)sc;
    float minval = ERGO_HALF(*(const unsigned short *)(rp + 2)) * (float)mn;
    float v0 = scale * (float)((rp[qbase + 0] >> shift) & 15u) - minval;
    float v1 = scale * (float)((rp[qbase + 1] >> shift) & 15u) - minval;
    float v2 = scale * (float)((rp[qbase + 2] >> shift) & 15u) - minval;
    float v3 = scale * (float)((rp[qbase + 3] >> shift) & 15u) - minval;
    float v4 = scale * (float)((rp[qbase + 4] >> shift) & 15u) - minval;
    float v5 = scale * (float)((rp[qbase + 5] >> shift) & 15u) - minval;
    float v6 = scale * (float)((rp[qbase + 6] >> shift) & 15u) - minval;
    float v7 = scale * (float)((rp[qbase + 7] >> shift) & 15u) - minval;
    return v0 * x0.x + v1 * x0.y + v2 * x0.z + v3 * x0.w +
           v4 * x1.x + v5 * x1.y + v6 * x1.z + v7 * x1.w;
}

ERGO_INLINE float ergo_q8_step(const unsigned char *rp, unsigned blk, unsigned sub,
                               float4 x0, float4 x1) {
    const unsigned char *b = rp + blk * 34u;
    float d = ERGO_HALF(*(const unsigned short *)b);
    const unsigned short *wp = (const unsigned short *)(b + 2u + sub * 8u);
    unsigned short u0 = wp[0], u1 = wp[1], u2 = wp[2], u3 = wp[3];
    float w0 = (float)(signed char)(u0 & 0xffu);
    float w1 = (float)(signed char)(u0 >> 8);
    float w2 = (float)(signed char)(u1 & 0xffu);
    float w3 = (float)(signed char)(u1 >> 8);
    float w4 = (float)(signed char)(u2 & 0xffu);
    float w5 = (float)(signed char)(u2 >> 8);
    float w6 = (float)(signed char)(u3 & 0xffu);
    float w7 = (float)(signed char)(u3 >> 8);
    float partial = w0 * x0.x + w1 * x0.y + w2 * x0.z + w3 * x0.w +
                    w4 * x1.x + w5 * x1.y + w6 * x1.z + w7 * x1.w;
    return d * partial;
}

ERGO_INLINE float ergo_q2k_step(const unsigned char *rp, unsigned group, unsigned q, unsigned shift,
                                float4 x0, float4 x1) {
    float scale = ERGO_HALF(*(const unsigned short *)(rp + 80)) * (rp[group] & 15);
    float minval = ERGO_HALF(*(const unsigned short *)(rp + 82)) * (rp[group] >> 4);
    float v0 = scale * (float)((rp[q + 0] >> shift) & 3u) - minval;
    float v1 = scale * (float)((rp[q + 1] >> shift) & 3u) - minval;
    float v2 = scale * (float)((rp[q + 2] >> shift) & 3u) - minval;
    float v3 = scale * (float)((rp[q + 3] >> shift) & 3u) - minval;
    float v4 = scale * (float)((rp[q + 4] >> shift) & 3u) - minval;
    float v5 = scale * (float)((rp[q + 5] >> shift) & 3u) - minval;
    float v6 = scale * (float)((rp[q + 6] >> shift) & 3u) - minval;
    float v7 = scale * (float)((rp[q + 7] >> shift) & 3u) - minval;
    return v0 * x0.x + v1 * x0.y + v2 * x0.z + v3 * x0.w +
           v4 * x1.x + v5 * x1.y + v6 * x1.z + v7 * x1.w;
}

template <unsigned TYPE, bool RELU2>
ERGO_INLINE void ergo_project_b1_4r_impl(float *out, const unsigned char *weight, const float *x,
                                         unsigned width, unsigned rows, unsigned stride,
                                         const uint32_t *s_grid_lo, const uint32_t *s_grid_hi) {
    unsigned warp = threadIdx.x >> 5;
    unsigned lane = threadIdx.x & 31u;
    unsigned row0 = blockIdx.x * 32u + warp * 4u;
    if (row0 >= rows)
        return;
    const unsigned char *r0 = weight + (size_t)row0 * stride;
    const unsigned char *r1 = r0 + stride;
    const unsigned char *r2 = r1 + stride;
    const unsigned char *r3 = r2 + stride;
    float sum0 = 0.f, sum1 = 0.f, sum2 = 0.f, sum3 = 0.f;
    if (TYPE == 16) {
        unsigned sub = lane >> 2, entry = lane & 3u;
        for (unsigned base = 0; base < width; base += 256u, r0 += 66, r1 += 66, r2 += 66, r3 += 66) {
            const float *xp = x + base + lane * 8u;
            float4 x0 = reinterpret_cast<const float4 *>(xp)[0];
            float4 x1 = reinterpret_cast<const float4 *>(xp)[1];
            sum0 += ergo_iq2_step(r0, sub, entry, s_grid_lo, s_grid_hi, x0, x1);
            sum1 += ergo_iq2_step(r1, sub, entry, s_grid_lo, s_grid_hi, x0, x1);
            sum2 += ergo_iq2_step(r2, sub, entry, s_grid_lo, s_grid_hi, x0, x1);
            sum3 += ergo_iq2_step(r3, sub, entry, s_grid_lo, s_grid_hi, x0, x1);
        }
    } else if (TYPE == 12) {
        unsigned j = lane >> 2, l0 = (lane & 3u) * 8u;
        unsigned qbase = 16 + (j >> 1) * 32 + l0, shift = (j & 1u) * 4u;
        for (unsigned base = 0; base < width; base += 256u, r0 += 144, r1 += 144, r2 += 144, r3 += 144) {
            const float *xp = x + base + lane * 8u;
            float4 x0 = reinterpret_cast<const float4 *>(xp)[0];
            float4 x1 = reinterpret_cast<const float4 *>(xp)[1];
            sum0 += ergo_q4k_step(r0, j, qbase, shift, x0, x1);
            sum1 += ergo_q4k_step(r1, j, qbase, shift, x0, x1);
            sum2 += ergo_q4k_step(r2, j, qbase, shift, x0, x1);
            sum3 += ergo_q4k_step(r3, j, qbase, shift, x0, x1);
        }
    } else if (TYPE == 8) {
        unsigned base = 0;
        unsigned blk = lane >> 2, sub = lane & 3u;
        for (; base + 256u <= width; base += 256u, r0 += 8u * 34u, r1 += 8u * 34u, r2 += 8u * 34u, r3 += 8u * 34u) {
            const float *xp = x + base + lane * 8u;
            float4 x0 = reinterpret_cast<const float4 *>(xp)[0];
            float4 x1 = reinterpret_cast<const float4 *>(xp)[1];
            sum0 += ergo_q8_step(r0, blk, sub, x0, x1);
            sum1 += ergo_q8_step(r1, blk, sub, x0, x1);
            sum2 += ergo_q8_step(r2, blk, sub, x0, x1);
            sum3 += ergo_q8_step(r3, blk, sub, x0, x1);
        }
        for (; base < width; base += 32u, r0 += 34u, r1 += 34u, r2 += 34u, r3 += 34u) {
            float xv = x[base + lane];
            sum0 += ERGO_HALF(*(const unsigned short *)r0) * (float)(signed char)r0[2u + lane] * xv;
            sum1 += ERGO_HALF(*(const unsigned short *)r1) * (float)(signed char)r1[2u + lane] * xv;
            sum2 += ERGO_HALF(*(const unsigned short *)r2) * (float)(signed char)r2[2u + lane] * xv;
            sum3 += ERGO_HALF(*(const unsigned short *)r3) * (float)(signed char)r3[2u + lane] * xv;
        }
    } else {
        unsigned group = lane >> 1, offset = (lane & 1u) * 8u;
        unsigned q = 16 + 32 * (group >> 3) + 16 * (group & 1u) + offset;
        unsigned shift = 2u * ((group >> 1) & 3u);
        for (unsigned base = 0; base < width; base += 256u, r0 += 84, r1 += 84, r2 += 84, r3 += 84) {
            const float *xp = x + base + lane * 8u;
            float4 x0 = reinterpret_cast<const float4 *>(xp)[0];
            float4 x1 = reinterpret_cast<const float4 *>(xp)[1];
            sum0 += ergo_q2k_step(r0, group, q, shift, x0, x1);
            sum1 += ergo_q2k_step(r1, group, q, shift, x0, x1);
            sum2 += ergo_q2k_step(r2, group, q, shift, x0, x1);
            sum3 += ergo_q2k_step(r3, group, q, shift, x0, x1);
        }
    }
    float v0 = ergo_dot_reduce(sum0);
    float v1 = ergo_dot_reduce(sum1);
    float v2 = ergo_dot_reduce(sum2);
    float v3 = ergo_dot_reduce(sum3);
    if (!lane) {
        if (RELU2) {
            v0 = ergo_bf_relu2(v0);
            v1 = ergo_bf_relu2(v1);
            v2 = ergo_bf_relu2(v2);
            v3 = ergo_bf_relu2(v3);
        }
        out[row0 + 0] = v0;
        out[row0 + 1] = v1;
        out[row0 + 2] = v2;
        out[row0 + 3] = v3;
    }
}

template <unsigned TYPE, bool RELU2>
static __global__ void kernel_ergo_project_b1_4r(float *out, const unsigned char *weight, const float *x,
                                                 unsigned width, unsigned rows, unsigned stride) {
    __shared__ typename ergo_iq2_shmem<TYPE>::storage_t smem;
    ergo_iq2_shmem<TYPE>::load(smem);
    ergo_project_b1_4r_impl<TYPE, RELU2>(out, weight, x, width, rows, stride,
                                         ergo_iq2_shmem<TYPE>::lo(smem), ergo_iq2_shmem<TYPE>::hi(smem));
}

struct ergo_multi_b1_ptrs {
    float *out[DS4_ERGO_MULTI_MAX];
    const unsigned char *w[DS4_ERGO_MULTI_MAX];
    const float *x[DS4_ERGO_MULTI_MAX];
};

template <unsigned TYPE, bool RELU2>
static __global__ void kernel_ergo_project_multi_b1_1r(ergo_multi_b1_ptrs ptrs, unsigned width,
                                                       unsigned rows, unsigned stride) {
    __shared__ typename ergo_iq2_shmem<TYPE>::storage_t smem;
    ergo_iq2_shmem<TYPE>::load(smem);
    unsigned e = blockIdx.y;
    unsigned lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row < rows)
        ergo_dot_cuda<TYPE, 1, RELU2>(ptrs.out[e] + row, ptrs.w[e] + (size_t)row * stride,
                                      ptrs.x[e], width, rows, lane,
                                      ergo_iq2_shmem<TYPE>::lo(smem), ergo_iq2_shmem<TYPE>::hi(smem));
}

template <unsigned TYPE, bool RELU2>
static __global__ void kernel_ergo_project_multi_b1_4r(ergo_multi_b1_ptrs ptrs, unsigned width,
                                                       unsigned rows, unsigned stride) {
    __shared__ typename ergo_iq2_shmem<TYPE>::storage_t smem;
    ergo_iq2_shmem<TYPE>::load(smem);
    unsigned e = blockIdx.y;
    ergo_project_b1_4r_impl<TYPE, RELU2>(ptrs.out[e], ptrs.w[e], ptrs.x[e], width, rows, stride,
                                         ergo_iq2_shmem<TYPE>::lo(smem), ergo_iq2_shmem<TYPE>::hi(smem));
}
#endif
#undef ERGO_DEVICE
#undef ERGO_SHARED
#undef ERGO_INLINE
#undef ERGO_GRID
#undef ERGO_SIGNS
#undef ERGO_HALF
#undef ERGO_FLOAT

#ifdef __METAL_VERSION__
/* Keep these values in the same order as ds4_ergo_op in ds4_ergo_gpu.h. */
enum ds4_ergo_op { ERGO_NORM, ERGO_MIX, ERGO_RELU2, ERGO_GATHER, ERGO_ROUTE, ERGO_SUM, ERGO_PREP, ERGO_ATTN };
struct ds4_ergo_args {
    uint op, dim, rows, heads, kv_heads, head_dim, pos, cap, window, used, expert;
    float eps, theta;
};
#define ERGO_PTR device
#define ERGO_FN inline
#define ERGO_REDUCE(x) simd_sum(x)
#define ERGO_BF(x)                                                                                           \
    as_type<float>((as_type<uint>(x) + 0x7fffu + ((as_type<uint>(x) >> 16) & 1u)) & 0xffff0000u)
#define ERGO_RSQRT(x) rsqrt(x)
#define ERGO_ROW_PARAMS                                                                                      \
    constant ds4_ergo_args &p, device float *out, device float *aux, device const float *x,                  \
        device const float *w, device const float *v, device const int *map
#else
#define ERGO_PTR
#define ERGO_FN static __device__ __forceinline__
#define ERGO_BF(x)                                                                                           \
    __uint_as_float((__float_as_uint(x) + 0x7fffu + ((__float_as_uint(x) >> 16) & 1u)) & 0xffff0000u)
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

ERGO_FN float ergo_bf(float x) { return ERGO_BF(x); }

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
        if (value) {
            for (unsigned i = lane; i < d; i += 32)
                aux[cached + i] = ergo_bf(x[src + i]);
            return;
        }
        float sum = 0;
        for (unsigned i = lane; i < d; i += 32) {
            float a = ergo_bf(x[src + i]);
            sum += a * a;
        }
        float inv = ERGO_RSQRT(ERGO_REDUCE(sum) / d + p.eps);
        ERGO_PTR const float *scale = key ? v : w;
        ERGO_PTR float *dest = key ? aux + cached : out + ((size_t)token * p.heads + h) * d;
        for (unsigned i = lane; i < d / 2; i += 32) {
            float a = ergo_bf(ergo_bf(x[src + 2 * i]) * inv * scale[2 * i]);
            float b = ergo_bf(ergo_bf(x[src + 2 * i + 1]) * inv * scale[2 * i + 1]);
            if (p.window) {
                ERGO_PTR const float *cs = (ERGO_PTR const float *)map + (size_t)token * d + 2 * i;
                float c = cs[0], s = cs[1];
                dest[2 * i] = ergo_bf(a * c - b * s);
                dest[2 * i + 1] = ergo_bf(b * c + a * s);
            } else {
                dest[2 * i] = a;
                dest[2 * i + 1] = b;
            }
        }
    } else {
        unsigned token = row / p.heads, h = row % p.heads, d = p.head_dim, pos = p.pos + token;
        unsigned kh = h / (p.heads / p.kv_heads),
                 first = p.window && pos + 1 > p.window ? pos + 1 - p.window : 0;
        size_t qoff = (size_t)row * d, span = (size_t)p.cap * p.kv_heads * d;
        float acc[4] = {0, 0, 0, 0}, q[4] = {0, 0, 0, 0}, denom = 0, maximum = -1.e30f;
        for (unsigned i = lane; i < d; i += 32)
            q[i / 32] = x[qoff + i];
        for (unsigned j = first; j <= pos; j++) {
            size_t k = ((size_t)(j % p.cap) * p.kv_heads + kh) * d;
            float dot = 0;
            for (unsigned i = lane; i < d; i += 32)
                dot += q[i / 32] * aux[k + i];
            float score = ERGO_REDUCE(dot) * ERGO_RSQRT((float)d);
            float next = fmax(maximum, score), a = exp(maximum - next), b = exp(score - next);
            denom = denom * a + b;
            for (unsigned i = lane; i < d; i += 32)
                acc[i / 32] = acc[i / 32] * a + b * aux[span + k + i];
            maximum = next;
        }
        for (unsigned i = lane; i < d; i += 32)
            out[qoff + i] = ergo_bf(acc[i / 32] / denom);
    }
}

#ifdef __METAL_VERSION__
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

static __global__ void kernel_ergo_rows_reduce_fast(ds4_ergo_args p, float *out, float *aux,
                                                    const float *x, const float *w,
                                                    const float *v, const int *map) {
    unsigned row = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    unsigned dim = p.dim, dim4 = dim >> 2;
    size_t off = (size_t)row * dim;
    bool bf_in = (p.op == ERGO_MIX || p.op == ERGO_ROUTE || p.used);

    float sum = 0.f;
    for (unsigned i4 = tid; i4 < dim4; i4 += 512u) {
        float4 a4 = ((const float4 *)(x + off))[i4];
        if (bf_in) {
            a4.x = ergo_bf(a4.x);
            a4.y = ergo_bf(a4.y);
            a4.z = ergo_bf(a4.z);
            a4.w = ergo_bf(a4.w);
        }
        sum += a4.x * a4.x + a4.y * a4.y + a4.z * a4.z + a4.w * a4.w;
    }
    sum = ergo_sum32(sum);

    __shared__ float ws[16];
    if (lane == 0)
        ws[warp] = sum;
    __syncthreads();

    __shared__ float s_inv;
    if (warp == 0) {
        float t = lane < 16u ? ws[lane] : 0.f;
        t = ergo_sum32(t);
        if (lane == 0)
            s_inv = ERGO_RSQRT(t / (float)dim + p.eps);
    }
    __syncthreads();

    float inv = s_inv;
    size_t scale = p.op == ERGO_ROUTE ? (size_t)p.expert * dim : 0;
    unsigned route = p.op == ERGO_ROUTE ? (unsigned)map[2 * row + 1] : 0u;
    float prob = p.op == ERGO_ROUTE ? v[route] : 0.f;

    for (unsigned i4 = tid; i4 < dim4; i4 += 512u) {
        float4 a4 = ((const float4 *)(x + off))[i4];
        float4 w4 = ((const float4 *)(w + scale))[i4];
        if (bf_in) {
            a4.x = ergo_bf(a4.x);
            a4.y = ergo_bf(a4.y);
            a4.z = ergo_bf(a4.z);
            a4.w = ergo_bf(a4.w);
        }
        float n0 = a4.x * inv * w4.x;
        float n1 = a4.y * inv * w4.y;
        float n2 = a4.z * inv * w4.z;
        float n3 = a4.w * inv * w4.w;
        if (p.op == ERGO_MIX) {
            float4 g4 = ((const float4 *)v)[i4];
            float4 aux4 = ((const float4 *)(aux + off))[i4];
            float b0 = 1.f / (1.f + expf(-g4.x));
            float b1 = 1.f / (1.f + expf(-g4.y));
            float b2 = 1.f / (1.f + expf(-g4.z));
            float b3 = 1.f / (1.f + expf(-g4.w));
            float4 res4 = {
                n0 * b0 + aux4.x * sqrtf((1.f + b0) / (1.f + expf(g4.x))),
                n1 * b1 + aux4.y * sqrtf((1.f + b1) / (1.f + expf(g4.y))),
                n2 * b2 + aux4.z * sqrtf((1.f + b2) / (1.f + expf(g4.z))),
                n3 * b3 + aux4.w * sqrtf((1.f + b3) / (1.f + expf(g4.w))),
            };
            ((float4 *)(out + off))[i4] = res4;
        } else if (p.op == ERGO_ROUTE) {
            float4 res4 = {
                ergo_bf(n0) * prob,
                ergo_bf(n1) * prob,
                ergo_bf(n2) * prob,
                ergo_bf(n3) * prob,
            };
            ((float4 *)(out + (size_t)route * dim))[i4] = res4;
        } else {
            float4 res4 = { ergo_bf(n0), ergo_bf(n1), ergo_bf(n2), ergo_bf(n3) };
            ((float4 *)(out + off))[i4] = res4;
        }
    }
}

static __global__ void kernel_ergo_rows_elem_fast(ds4_ergo_args p, float *out, float *aux,
                                                  const float *x, const float *w,
                                                  const float *v, const int *map) {
    (void)aux;
    (void)w;
    unsigned i4 = blockIdx.x * 256u + threadIdx.x;
    unsigned row = blockIdx.y;
    unsigned dim = p.dim;
    if (i4 >= (dim >> 2) || row >= p.rows)
        return;
    size_t off4 = ((size_t)row * dim) >> 2;
    if (p.op == ERGO_RELU2) {
        float4 a4 = ((const float4 *)x)[off4 + i4];
        float a0 = fmaxf(ergo_bf(a4.x), 0.f);
        float a1 = fmaxf(ergo_bf(a4.y), 0.f);
        float a2 = fmaxf(ergo_bf(a4.z), 0.f);
        float a3 = fmaxf(ergo_bf(a4.w), 0.f);
        float4 res4 = {
            ergo_bf(a0 * a0),
            ergo_bf(a1 * a1),
            ergo_bf(a2 * a2),
            ergo_bf(a3 * a3),
        };
        ((float4 *)out)[off4 + i4] = res4;
    } else if (p.op == ERGO_GATHER) {
        size_t src4 = ((size_t)map[2 * row] * dim) >> 2;
        ((float4 *)out)[off4 + i4] = ((const float4 *)x)[src4 + i4];
    } else {
        float4 s4 = {0.f, 0.f, 0.f, 0.f};
        for (unsigned s = 0; s < p.used; s++) {
            float4 x4 = ((const float4 *)x)[(off4 * p.used) + (((size_t)s * dim) >> 2) + i4];
            s4.x += x4.x;
            s4.y += x4.y;
            s4.z += x4.z;
            s4.w += x4.w;
        }
        float4 v4 = ((const float4 *)v)[off4 + i4];
        float4 res4 = {
            ergo_bf(ergo_bf(s4.x) + v4.x),
            ergo_bf(ergo_bf(s4.y) + v4.y),
            ergo_bf(ergo_bf(s4.z) + v4.z),
            ergo_bf(ergo_bf(s4.w) + v4.w),
        };
        ((float4 *)out)[off4 + i4] = res4;
    }
}

static __global__ void kernel_ergo_attn_split(ds4_ergo_args p, float *scratch,
                                              const float *kv, const float *q_in,
                                              unsigned splits) {
    unsigned h = blockIdx.x, s = blockIdx.y, lane = threadIdx.x, d = p.head_dim, pos = p.pos;
    unsigned kh = h / (p.heads / p.kv_heads);
    unsigned first = p.window && pos + 1u > p.window ? pos + 1u - p.window : 0u;
    unsigned total_len = pos + 1u - first;
    unsigned j0 = first + (unsigned)((uint64_t)total_len * s / splits);
    unsigned j1 = first + (unsigned)((uint64_t)total_len * (s + 1u) / splits);
    size_t qoff = (size_t)h * d, span = (size_t)p.cap * p.kv_heads * d;
    float inv_sqrt_d = ERGO_RSQRT((float)d);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, q[4] = {0.f, 0.f, 0.f, 0.f};
    float denom = 0.f, maximum = -1.e30f;
    for (unsigned i = lane; i < d; i += 32)
        q[i / 32] = q_in[qoff + i];
    for (unsigned j = j0; j < j1; j++) {
        size_t k = ((size_t)(j % p.cap) * p.kv_heads + kh) * d;
        float dot = 0.f;
        for (unsigned i = lane; i < d; i += 32)
            dot += q[i / 32] * kv[k + i];
        float score = ERGO_REDUCE(dot) * inv_sqrt_d;
        float next = fmaxf(maximum, score), a = expf(maximum - next), b = expf(score - next);
        denom = denom * a + b;
        for (unsigned i = lane; i < d; i += 32)
            acc[i / 32] = acc[i / 32] * a + b * kv[span + k + i];
        maximum = next;
    }
    float *entry = scratch + ((size_t)h * splits + s) * 132u;
    if (lane == 0) {
        entry[0] = maximum;
        entry[1] = denom;
    }
    for (unsigned i = lane; i < d; i += 32)
        entry[2u + i] = acc[i / 32];
}

static __global__ void kernel_ergo_attn_reduce(ds4_ergo_args p, float *out,
                                               const float *scratch, unsigned splits) {
    unsigned h = blockIdx.x, lane = threadIdx.x, d = p.head_dim;
    const float *base = scratch + (size_t)h * splits * 132u;
    float gmax = -1.e30f;
    for (unsigned s = 0; s < splits; s++) {
        const float *entry = base + (size_t)s * 132u;
        if (entry[1] > 0.f)
            gmax = fmaxf(gmax, entry[0]);
    }
    float gdenom = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (unsigned s = 0; s < splits; s++) {
        const float *entry = base + (size_t)s * 132u;
        float m = entry[0], l = entry[1];
        if (l > 0.f) {
            float scale = expf(m - gmax);
            gdenom += l * scale;
            for (unsigned i = lane; i < d; i += 32)
                acc[i / 32] += entry[2u + i] * scale;
        }
    }
    for (unsigned i = lane; i < d; i += 32)
        out[(size_t)h * d + i] = ergo_bf(acc[i / 32] / gdenom);
}

static __global__ void kernel_ergo_attn_split_gqa(ds4_ergo_args p, float *scratch,
                                                  const float *kv, const float *q_in,
                                                  unsigned splits) {
    unsigned kh = blockIdx.x, s = blockIdx.y;
    unsigned warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    unsigned group = p.heads / p.kv_heads;
    unsigned h = kh * group + warp;
    unsigned d = p.head_dim, pos = p.pos;
    unsigned first = p.window && pos + 1u > p.window ? pos + 1u - p.window : 0u;
    unsigned total_len = pos + 1u - first;
    unsigned j0 = first + (unsigned)((uint64_t)total_len * s / splits);
    unsigned j1 = first + (unsigned)((uint64_t)total_len * (s + 1u) / splits);
    size_t qoff = (size_t)h * d, span = (size_t)p.cap * p.kv_heads * d;
    float inv_sqrt_d = ERGO_RSQRT((float)d);
    float acc[4] = {0.f, 0.f, 0.f, 0.f}, q[4] = {0.f, 0.f, 0.f, 0.f};
    float denom = 0.f, maximum = -1.e30f;
    for (unsigned i = lane; i < d; i += 32)
        q[i / 32] = q_in[qoff + i];

    __shared__ __align__(16) float sk[4][128], sv[4][128];
    unsigned nthreads = group * 32u;
    for (unsigned jb = j0; jb < j1; jb += 4u) {
        unsigned cnt = (j1 - jb < 4u) ? (j1 - jb) : 4u;
        if ((d & 3u) == 0u) {
            unsigned d4 = d >> 2;
            unsigned total_f4 = cnt * d4;
            for (unsigned idx = threadIdx.x; idx < total_f4; idx += nthreads) {
                unsigned t = idx / d4;
                unsigned i4 = idx % d4;
                size_t k4 = (((size_t)((jb + t) % p.cap) * p.kv_heads + kh) * d) >> 2;
                ((float4 *)sk[t])[i4] = ((const float4 *)kv)[k4 + i4];
                ((float4 *)sv[t])[i4] = ((const float4 *)(kv + span))[k4 + i4];
            }
        } else {
            unsigned total_elems = cnt * d;
            for (unsigned idx = threadIdx.x; idx < total_elems; idx += nthreads) {
                unsigned t = idx / d;
                unsigned i = idx % d;
                size_t k = ((size_t)((jb + t) % p.cap) * p.kv_heads + kh) * d;
                sk[t][i] = kv[k + i];
                sv[t][i] = kv[span + k + i];
            }
        }
        __syncthreads();
        for (unsigned t = 0; t < cnt; t++) {
            float dot = 0.f;
            for (unsigned i = lane; i < d; i += 32)
                dot += q[i / 32] * sk[t][i];
            float score = ERGO_REDUCE(dot) * inv_sqrt_d;
            float next = fmaxf(maximum, score), a = expf(maximum - next), b = expf(score - next);
            denom = denom * a + b;
            for (unsigned i = lane; i < d; i += 32)
                acc[i / 32] = acc[i / 32] * a + b * sv[t][i];
            maximum = next;
        }
        __syncthreads();
    }

    float *entry = scratch + ((size_t)h * splits + s) * 132u;
    if (lane == 0) {
        entry[0] = maximum;
        entry[1] = denom;
    }
    for (unsigned i = lane; i < d; i += 32)
        entry[2u + i] = acc[i / 32];
}

static __global__ void kernel_ergo_mix_norm_fast(float *state, float *norm_out,
                                                 const float *branch, const float *w_post,
                                                 const float *w_res, const float *w_next_norm,
                                                 uint32_t dim, float eps) {
    unsigned row = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    unsigned dim4 = dim >> 2;
    size_t off4 = ((size_t)row * dim) >> 2;

    float sum1 = 0.f;
    for (unsigned i4 = tid; i4 < dim4; i4 += 512u) {
        float4 a4 = ((const float4 *)branch)[off4 + i4];
        a4.x = ergo_bf(a4.x);
        a4.y = ergo_bf(a4.y);
        a4.z = ergo_bf(a4.z);
        a4.w = ergo_bf(a4.w);
        sum1 += a4.x * a4.x + a4.y * a4.y + a4.z * a4.z + a4.w * a4.w;
    }
    sum1 = ergo_sum32(sum1);

    __shared__ float ws[16];
    if (lane == 0)
        ws[warp] = sum1;
    __syncthreads();

    __shared__ float s_inv;
    if (warp == 0) {
        float t = lane < 16u ? ws[lane] : 0.f;
        t = ergo_sum32(t);
        if (lane == 0)
            s_inv = ERGO_RSQRT(t / (float)dim + eps);
    }
    __syncthreads();
    float inv1 = s_inv;

    float4 saved[4];
    float sum2 = 0.f;
    unsigned iter = 0;
    for (unsigned i4 = tid; i4 < dim4; i4 += 512u, iter++) {
        float4 a4 = ((const float4 *)branch)[off4 + i4];
        float4 wp4 = ((const float4 *)w_post)[i4];
        float4 g4 = ((const float4 *)w_res)[i4];
        float4 st4 = ((const float4 *)state)[off4 + i4];
        a4.x = ergo_bf(a4.x);
        a4.y = ergo_bf(a4.y);
        a4.z = ergo_bf(a4.z);
        a4.w = ergo_bf(a4.w);
        float n0 = a4.x * inv1 * wp4.x;
        float n1 = a4.y * inv1 * wp4.y;
        float n2 = a4.z * inv1 * wp4.z;
        float n3 = a4.w * inv1 * wp4.w;
        float b0 = 1.f / (1.f + expf(-g4.x));
        float b1 = 1.f / (1.f + expf(-g4.y));
        float b2 = 1.f / (1.f + expf(-g4.z));
        float b3 = 1.f / (1.f + expf(-g4.w));
        float4 res4 = {
            n0 * b0 + st4.x * sqrtf((1.f + b0) / (1.f + expf(g4.x))),
            n1 * b1 + st4.y * sqrtf((1.f + b1) / (1.f + expf(g4.y))),
            n2 * b2 + st4.z * sqrtf((1.f + b2) / (1.f + expf(g4.z))),
            n3 * b3 + st4.w * sqrtf((1.f + b3) / (1.f + expf(g4.w))),
        };
        ((float4 *)state)[off4 + i4] = res4;
        saved[iter] = res4;
        sum2 += res4.x * res4.x + res4.y * res4.y + res4.z * res4.z + res4.w * res4.w;
    }
    sum2 = ergo_sum32(sum2);

    if (lane == 0)
        ws[warp] = sum2;
    __syncthreads();

    if (warp == 0) {
        float t = lane < 16u ? ws[lane] : 0.f;
        t = ergo_sum32(t);
        if (lane == 0)
            s_inv = ERGO_RSQRT(t / (float)dim + eps);
    }
    __syncthreads();
    float inv2 = s_inv;

    iter = 0;
    for (unsigned i4 = tid; i4 < dim4; i4 += 512u, iter++) {
        float4 wn4 = ((const float4 *)w_next_norm)[i4];
        float4 res4 = saved[iter];
        float4 out4 = {
            ergo_bf(res4.x * inv2 * wn4.x),
            ergo_bf(res4.y * inv2 * wn4.y),
            ergo_bf(res4.z * inv2 * wn4.z),
            ergo_bf(res4.w * inv2 * wn4.w),
        };
        ((float4 *)norm_out)[off4 + i4] = out4;
    }
}

static __global__ void kernel_ergo_sum_mix_norm_b1(float *state, float *norm_out,
                                                     const float *routes, const float *shared,
                                                     const float *w_post, const float *w_res,
                                                     const float *w_next_norm, uint32_t dim,
                                                     uint32_t used, float eps) {
    unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    unsigned dim4 = dim >> 2;

    float4 br_saved[4];
    float sum1 = 0.f;
    unsigned iter = 0;
    for (unsigned i4 = tid; i4 < dim4; i4 += 512u, iter++) {
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        for (unsigned s = 0; s < used; s++) {
            float4 r4 = ((const float4 *)routes)[((size_t)s * dim4) + i4];
            s0 += r4.x;
            s1 += r4.y;
            s2 += r4.z;
            s3 += r4.w;
        }
        float4 sh4 = ((const float4 *)shared)[i4];
        float4 a4 = {
            ergo_bf(ergo_bf(s0) + sh4.x),
            ergo_bf(ergo_bf(s1) + sh4.y),
            ergo_bf(ergo_bf(s2) + sh4.z),
            ergo_bf(ergo_bf(s3) + sh4.w),
        };
        br_saved[iter] = a4;
        sum1 += a4.x * a4.x + a4.y * a4.y + a4.z * a4.z + a4.w * a4.w;
    }
    sum1 = ergo_sum32(sum1);

    __shared__ float ws[16];
    if (lane == 0)
        ws[warp] = sum1;
    __syncthreads();

    __shared__ float s_inv;
    if (warp == 0) {
        float t = lane < 16u ? ws[lane] : 0.f;
        t = ergo_sum32(t);
        if (lane == 0)
            s_inv = ERGO_RSQRT(t / (float)dim + eps);
    }
    __syncthreads();
    float inv1 = s_inv;

    float4 saved[4];
    float sum2 = 0.f;
    iter = 0;
    for (unsigned i4 = tid; i4 < dim4; i4 += 512u, iter++) {
        float4 a4 = br_saved[iter];
        float4 wp4 = ((const float4 *)w_post)[i4];
        float4 g4 = ((const float4 *)w_res)[i4];
        float4 st4 = ((const float4 *)state)[i4];
        float n0 = a4.x * inv1 * wp4.x;
        float n1 = a4.y * inv1 * wp4.y;
        float n2 = a4.z * inv1 * wp4.z;
        float n3 = a4.w * inv1 * wp4.w;
        float b0 = 1.f / (1.f + expf(-g4.x));
        float b1 = 1.f / (1.f + expf(-g4.y));
        float b2 = 1.f / (1.f + expf(-g4.z));
        float b3 = 1.f / (1.f + expf(-g4.w));
        float4 res4 = {
            n0 * b0 + st4.x * sqrtf((1.f + b0) / (1.f + expf(g4.x))),
            n1 * b1 + st4.y * sqrtf((1.f + b1) / (1.f + expf(g4.y))),
            n2 * b2 + st4.z * sqrtf((1.f + b2) / (1.f + expf(g4.z))),
            n3 * b3 + st4.w * sqrtf((1.f + b3) / (1.f + expf(g4.w))),
        };
        ((float4 *)state)[i4] = res4;
        saved[iter] = res4;
        sum2 += res4.x * res4.x + res4.y * res4.y + res4.z * res4.z + res4.w * res4.w;
    }
    sum2 = ergo_sum32(sum2);

    if (lane == 0)
        ws[warp] = sum2;
    __syncthreads();

    if (warp == 0) {
        float t = lane < 16u ? ws[lane] : 0.f;
        t = ergo_sum32(t);
        if (lane == 0)
            s_inv = ERGO_RSQRT(t / (float)dim + eps);
    }
    __syncthreads();
    float inv2 = s_inv;

    iter = 0;
    for (unsigned i4 = tid; i4 < dim4; i4 += 512u, iter++) {
        float4 wn4 = ((const float4 *)w_next_norm)[i4];
        float4 res4 = saved[iter];
        float4 out4 = {
            ergo_bf(res4.x * inv2 * wn4.x),
            ergo_bf(res4.y * inv2 * wn4.y),
            ergo_bf(res4.z * inv2 * wn4.z),
            ergo_bf(res4.w * inv2 * wn4.w),
        };
        ((float4 *)norm_out)[i4] = out4;
    }
}

static __global__ void kernel_ergo_route_batch_b1(float *routes, const float *w_expn,
                                                  const float *prob, const uint32_t *route_exps,
                                                  uint32_t dim, uint32_t used, float eps) {
    unsigned slot = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5;
    if (slot >= used)
        return;
    unsigned dim4 = dim >> 2;
    size_t off4 = ((size_t)slot * dim) >> 2;
    unsigned expert = route_exps[slot];
    float pr = prob[slot];
    size_t scale4 = ((size_t)expert * dim) >> 2;

    float sum = 0.f;
    for (unsigned i4 = tid; i4 < dim4; i4 += 512u) {
        float4 a4 = ((const float4 *)routes)[off4 + i4];
        a4.x = ergo_bf(a4.x);
        a4.y = ergo_bf(a4.y);
        a4.z = ergo_bf(a4.z);
        a4.w = ergo_bf(a4.w);
        sum += a4.x * a4.x + a4.y * a4.y + a4.z * a4.z + a4.w * a4.w;
    }
    sum = ergo_sum32(sum);

    __shared__ float ws[16];
    if (lane == 0)
        ws[warp] = sum;
    __syncthreads();

    __shared__ float s_inv;
    if (warp == 0) {
        float t = lane < 16u ? ws[lane] : 0.f;
        t = ergo_sum32(t);
        if (lane == 0)
            s_inv = ERGO_RSQRT(t / (float)dim + eps);
    }
    __syncthreads();
    float inv = s_inv;

    for (unsigned i4 = tid; i4 < dim4; i4 += 512u) {
        float4 a4 = ((const float4 *)routes)[off4 + i4];
        float4 w4 = ((const float4 *)w_expn)[scale4 + i4];
        a4.x = ergo_bf(a4.x);
        a4.y = ergo_bf(a4.y);
        a4.z = ergo_bf(a4.z);
        a4.w = ergo_bf(a4.w);
        float n0 = a4.x * inv * w4.x;
        float n1 = a4.y * inv * w4.y;
        float n2 = a4.z * inv * w4.z;
        float n3 = a4.w * inv * w4.w;
        float4 res4 = {
            ergo_bf(n0) * pr,
            ergo_bf(n1) * pr,
            ergo_bf(n2) * pr,
            ergo_bf(n3) * pr,
        };
        ((float4 *)routes)[off4 + i4] = res4;
    }
}

static __global__ void kernel_ergo_prep_b1_fast(ds4_ergo_args p, float *out, float *aux,
                                                const float *x, const float *w,
                                                const float *v, const float *map) {
    unsigned h = blockIdx.x, lane = threadIdx.x;
    if (h >= p.rows)
        return;
    unsigned d = p.head_dim, d4 = d >> 2, pos = p.pos;
    size_t src4 = ((size_t)h * d) >> 2;
    bool key = h >= p.heads && h < p.heads + p.kv_heads;
    bool value = h >= p.heads + p.kv_heads;
    unsigned kh = h < p.heads ? 0u : (h - p.heads) % p.kv_heads;
    size_t cached = (((size_t)value * p.cap + (pos % p.cap)) * p.kv_heads + kh) * d;
    if (value) {
        size_t cached4 = cached >> 2;
        for (unsigned i4 = lane; i4 < d4; i4 += 32u) {
            float4 a4 = ((const float4 *)x)[src4 + i4];
            float4 res4 = { ergo_bf(a4.x), ergo_bf(a4.y), ergo_bf(a4.z), ergo_bf(a4.w) };
            ((float4 *)aux)[cached4 + i4] = res4;
        }
        return;
    }
    float sum = 0.f;
    for (unsigned i4 = lane; i4 < d4; i4 += 32u) {
        float4 a4 = ((const float4 *)x)[src4 + i4];
        a4.x = ergo_bf(a4.x);
        a4.y = ergo_bf(a4.y);
        a4.z = ergo_bf(a4.z);
        a4.w = ergo_bf(a4.w);
        sum += a4.x * a4.x + a4.y * a4.y + a4.z * a4.z + a4.w * a4.w;
    }
    float inv = ERGO_RSQRT(ergo_sum32(sum) / (float)d + p.eps);
    const float *scale = key ? v : w;
    float *dest = key ? aux + cached : out + (size_t)h * d;
    for (unsigned i4 = lane; i4 < d4; i4 += 32u) {
        float4 a4 = ((const float4 *)x)[src4 + i4];
        float4 w4 = ((const float4 *)scale)[i4];
        float a0 = ergo_bf(ergo_bf(a4.x) * inv * w4.x);
        float b0 = ergo_bf(ergo_bf(a4.y) * inv * w4.y);
        float a1 = ergo_bf(ergo_bf(a4.z) * inv * w4.z);
        float b1 = ergo_bf(ergo_bf(a4.w) * inv * w4.w);
        if (p.window) {
            float4 cs4 = ((const float4 *)map)[i4];
            float4 res4 = {
                ergo_bf(a0 * cs4.x - b0 * cs4.y),
                ergo_bf(b0 * cs4.x + a0 * cs4.y),
                ergo_bf(a1 * cs4.z - b1 * cs4.w),
                ergo_bf(b1 * cs4.z + a1 * cs4.w),
            };
            ((float4 *)dest)[i4] = res4;
        } else {
            float4 res4 = { a0, b0, a1, b1 };
            ((float4 *)dest)[i4] = res4;
        }
    }
}
#endif
#undef ERGO_PTR
#undef ERGO_FN
#undef ERGO_REDUCE
#undef ERGO_BF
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
        unsigned block_elems = p[0] == 8 ? 32 : 256;
        unsigned block_size = p[0] == 8 ? 34 : p[0] == 12 ? 144 : p[0] == 16 ? 66 : 84;
        for (unsigned at = tid; at < M * K / 8; at += 128) {
            unsigned r = at / (K / 8), col = k + (at % (K / 8)) * 8, lane = (col / 8) % (block_elems / 8);
            device const uchar *packed = weights + (size_t)(row + r) * stride;
            ergo_unpack_eight<1>(tile + at * 8, packed + (col / block_elems) * block_size, p[0], lane);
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
