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
#ifdef __HIPCC__
#define ERGO_LDG(ptr) (*(ptr))
#define ERGO_SHFL(val, src) __shfl((val), (src), 32)
#define ERGO_SHFL_DOWN(val, delta) __shfl_down((val), (delta), 32)
#else
#define ERGO_LDG(ptr) __ldg(ptr)
#define ERGO_SHFL(val, src) __shfl_sync(0xffffffffu, (val), (src))
#define ERGO_SHFL_DOWN(val, delta) __shfl_down_sync(0xffffffffu, (val), (delta))
#endif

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

template <>
struct ergo_iq2_shmem<17> {
    struct storage_t {
        uint32_t lo[512];
        uint32_t hi[512];
    };
    static __device__ __forceinline__ void load(storage_t &s) {
        for (unsigned i = threadIdx.x; i < 512u; i += blockDim.x) {
            uint64_t g = cuda_iq2xs_grid[i];
            s.lo[i] = (uint32_t)g;
            s.hi[i] = (uint32_t)(g >> 32);
        }
        __syncthreads();
    }
    static __device__ __forceinline__ const uint32_t *lo(const storage_t &s) { return s.lo; }
    static __device__ __forceinline__ const uint32_t *hi(const storage_t &s) { return s.hi; }
};

template <>
struct ergo_iq2_shmem<19> {
    struct storage_t {
        uint32_t grid[2048];
    };
    static __device__ __forceinline__ void load(storage_t &s) {
        for (unsigned i = threadIdx.x; i < 2048u; i += blockDim.x)
            s.grid[i] = cuda_iq1s_grid_gpu[i];
        __syncthreads();
    }
    static __device__ __forceinline__ const uint32_t *lo(const storage_t &s) { return s.grid; }
    static __device__ __forceinline__ const uint32_t *hi(const storage_t &) { return nullptr; }
};

template <>
struct ergo_iq2_shmem<29> {
    struct storage_t {
        uint32_t grid[2048];
    };
    static __device__ __forceinline__ void load(storage_t &s) {
        for (unsigned i = threadIdx.x; i < 2048u; i += blockDim.x)
            s.grid[i] = cuda_iq1s_grid_gpu[i];
        __syncthreads();
    }
    static __device__ __forceinline__ const uint32_t *lo(const storage_t &s) { return s.grid; }
    static __device__ __forceinline__ const uint32_t *hi(const storage_t &) { return nullptr; }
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

ERGO_INLINE float ergo_iq2_step(const unsigned char *rp, unsigned sub, unsigned entry,
                                const uint32_t *s_grid_lo, const uint32_t *s_grid_hi, float d_blk,
                                float4 x0, float4 x1);
ERGO_INLINE float ergo_q4k_eval(uint4 hdr, uint2 qv, unsigned j, unsigned shift,
                                float4 x0, float4 x1, float x_sum);
ERGO_INLINE float ergo_q4k_step(const unsigned char *rp, unsigned j, unsigned qbase, unsigned shift,
                                float4 x0, float4 x1, float x_sum);
ERGO_INLINE float ergo_q8_eval(float d, uint32_t u0, uint32_t u1, float4 x0, float4 x1);
ERGO_INLINE float ergo_q8_step(const unsigned char *rp, unsigned blk, unsigned sub,
                               float4 x0, float4 x1);
ERGO_INLINE void ergo_q8_load_aligned(const unsigned char *rp, unsigned pair, unsigned idx0,
                                      uint32_t &v0, uint32_t &v1, uint32_t &mid);
ERGO_INLINE float ergo_q8_decode_aligned(uint32_t v0, uint32_t v1, uint32_t mid,
                                         unsigned lane, unsigned pl, float4 x0, float4 x1);
ERGO_INLINE float ergo_q2k_step(const unsigned char *rp, unsigned group, unsigned q, unsigned shift,
                                float4 x0, float4 x1, float x_sum);
ERGO_INLINE float ergo_q3k_step(const unsigned char *rp, unsigned isc, unsigned qbase, unsigned hmbase,
                                unsigned qshift, unsigned hshift, float4 x0, float4 x1);
ERGO_INLINE float ergo_iq2xs_step(const unsigned char *rp, unsigned lane, unsigned ib32, unsigned sub16,
                                  const uint32_t *s_grid_lo, const uint32_t *s_grid_hi, float d_blk,
                                  float4 x0, float4 x1);
ERGO_INLINE float ergo_iq1s_step(const unsigned char *rp, unsigned lane, unsigned sub, unsigned entry,
                                 const uint32_t *s_iq1s, float4 x0, float4 x1);
ERGO_INLINE float ergo_iq1m_step(const unsigned char *rp, unsigned lane, unsigned sc_idx, unsigned sc_shift,
                                 const uint32_t *s_iq1s, float4 x0, float4 x1);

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
        if (((uintptr_t)row & 3u) == 0u && (width & 63u) == 0u) {
            unsigned pair = lane >> 3, pl = lane & 7u;
            unsigned idx0 = (pl < 4u) ? (2u * pl) : (2u * pl + 1u);
            for (; base + 256u <= width; base += 256u, row += 8u * 34u) {
                uint32_t v0, v1, mid;
                ergo_q8_load_aligned(row, pair, idx0, v0, v1, mid);
                for (unsigned t = 0; t < T; t++) {
                    const float *xp = x + (size_t)t * width + base + lane * 8u;
                    float4 x0 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[0]);
                    float4 x1 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[1]);
                    sum[t] += ergo_q8_decode_aligned(v0, v1, mid, lane, pl, x0, x1);
                }
            }
        } else {
            unsigned blk = lane >> 2, sub = lane & 3u;
            for (; base + 256u <= width; base += 256u, row += 8u * 34u) {
                for (unsigned t = 0; t < T; t++) {
                    const float *xp = x + (size_t)t * width + base + lane * 8u;
                    float4 x0 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[0]);
                    float4 x1 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[1]);
                    sum[t] += ergo_q8_step(row, blk, sub, x0, x1);
                }
            }
        }
        for (; base < width; base += 32u, row += 34u) {
            float d = ERGO_HALF(*(const unsigned short *)row);
            float v = d * (float)(signed char)row[2u + lane];
            for (unsigned t = 0; t < T; t++)
                sum[t] += v * ERGO_LDG(x + (size_t)t * width + base + lane);
        }
    } else if (TYPE == 12) {
        unsigned j = lane >> 2, l0 = (lane & 3u) * 8u;
        unsigned qbase = 16 + (j >> 1) * 32 + l0, shift = (j & 1u) * 4u;
        for (unsigned base = 0; base < width; base += 256u, row += 144) {
            for (unsigned t = 0; t < T; t++) {
                const float *xp = x + (size_t)t * width + base + lane * 8u;
                float4 x0 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[0]);
                float4 x1 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[1]);
                float x_sum = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
                sum[t] += ergo_q4k_step(row, j, qbase, shift, x0, x1, x_sum);
            }
        }
    } else if (TYPE == 16) {
        unsigned sub = lane >> 2, entry = lane & 3u;
        for (unsigned base = 0; base < width; base += 256u, row += 66) {
            const float d_blk = ERGO_HALF(*(const unsigned short *)row) * 0.25f;
            for (unsigned t = 0; t < T; t++) {
                const float *xp = x + (size_t)t * width + base + lane * 8u;
                float4 x0 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[0]);
                float4 x1 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[1]);
                sum[t] += ergo_iq2_step(row, sub, entry, s_grid_lo, s_grid_hi, d_blk, x0, x1);
            }
        }
    } else if (TYPE == 17) {
        unsigned ib32 = lane >> 2, sub16 = (lane >> 1) & 1u;
        for (unsigned base = 0; base < width; base += 256u, row += 74) {
            const float d_blk = ERGO_HALF(*(const unsigned short *)row) * 0.25f;
            for (unsigned t = 0; t < T; t++) {
                const float *xp = x + (size_t)t * width + base + lane * 8u;
                float4 x0 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[0]);
                float4 x1 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[1]);
                sum[t] += ergo_iq2xs_step(row, lane, ib32, sub16, s_grid_lo, s_grid_hi, d_blk, x0, x1);
            }
        }
    } else if (TYPE == 19) {
        unsigned sub = lane >> 2, entry = lane & 3u;
        for (unsigned base = 0; base < width; base += 256u, row += 50) {
            for (unsigned t = 0; t < T; t++) {
                const float *xp = x + (size_t)t * width + base + lane * 8u;
                float4 x0 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[0]);
                float4 x1 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[1]);
                sum[t] += ergo_iq1s_step(row, lane, sub, entry, s_grid_lo, x0, x1);
            }
        }
    } else if (TYPE == 29) {
        unsigned sc_idx = lane >> 3, sc_shift = 6u * ((lane >> 2) & 1u) + 3u * ((lane >> 1) & 1u);
        for (unsigned base = 0; base < width; base += 256u, row += 56) {
            for (unsigned t = 0; t < T; t++) {
                const float *xp = x + (size_t)t * width + base + lane * 8u;
                float4 x0 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[0]);
                float4 x1 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[1]);
                sum[t] += ergo_iq1m_step(row, lane, sc_idx, sc_shift, s_grid_lo, x0, x1);
            }
        }
    } else if (TYPE == 11) {
        unsigned n = lane >> 4, l = (lane >> 2) & 3u, m = (lane & 3u) * 8u;
        unsigned qbase = 32u + n * 32u + m, hmbase = m;
        unsigned qshift = 2u * l, hshift = 4u * n + l, isc = lane >> 1;
        for (unsigned base = 0; base < width; base += 256u, row += 110) {
            for (unsigned t = 0; t < T; t++) {
                const float *xp = x + (size_t)t * width + base + lane * 8u;
                float4 x0 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[0]);
                float4 x1 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[1]);
                sum[t] += ergo_q3k_step(row, isc, qbase, hmbase, qshift, hshift, x0, x1);
            }
        }
    } else {
        unsigned group = lane >> 1, offset = (lane & 1u) * 8u;
        unsigned q = 16 + 32 * (group >> 3) + 16 * (group & 1u) + offset;
        unsigned shift = 2u * ((group >> 1) & 3u);
        for (unsigned base = 0; base < width; base += 256u, row += 84) {
            for (unsigned t = 0; t < T; t++) {
                const float *xp = x + (size_t)t * width + base + lane * 8u;
                float4 x0 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[0]);
                float4 x1 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[1]);
                float x_sum = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
                sum[t] += ergo_q2k_step(row, group, q, shift, x0, x1, x_sum);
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
static __global__ void kernel_ergo_project_bf16_b1(float *out, const unsigned char *weight, const float *x,
                                                   unsigned width, unsigned rows, unsigned stride) {
    unsigned row = blockIdx.x;
    if (row >= rows)
        return;
    unsigned lane = threadIdx.x & 31u;
    const uint4 *w4 = reinterpret_cast<const uint4 *>(weight + (size_t)row * stride);
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    unsigned n8 = width >> 3;
    float sum = 0.f;
    for (unsigned i = lane; i < n8; i += 32u) {
        uint4 wv = ERGO_LDG(&w4[i]);
        float4 x0 = ERGO_LDG(&x4[2u * i]);
        float4 x1 = ERGO_LDG(&x4[2u * i + 1u]);
        sum += ERGO_FLOAT((wv.x & 0xffffu) << 16) * x0.x + ERGO_FLOAT(wv.x & 0xffff0000u) * x0.y +
               ERGO_FLOAT((wv.y & 0xffffu) << 16) * x0.z + ERGO_FLOAT(wv.y & 0xffff0000u) * x0.w +
               ERGO_FLOAT((wv.z & 0xffffu) << 16) * x1.x + ERGO_FLOAT(wv.z & 0xffff0000u) * x1.y +
               ERGO_FLOAT((wv.w & 0xffffu) << 16) * x1.z + ERGO_FLOAT(wv.w & 0xffff0000u) * x1.w;
    }
    float value = ergo_dot_reduce(sum);
    if (!lane)
        out[row] = value;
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
                                const uint32_t *s_grid_lo, const uint32_t *s_grid_hi, float d_blk,
                                float4 x0, float4 x1) {
    const unsigned short *q = (const unsigned short *)(rp + 2 + 8 * sub);
    unsigned fields = q[2] | ((unsigned)q[3] << 16);
    unsigned signs = ergo_iq2_signs((fields >> (7 * entry)) & 127u);
    unsigned gi = ((const unsigned char *)q)[entry];
    uint32_t lo = s_grid_lo[gi];
    uint32_t hi = s_grid_hi[gi];
    float v0 = (float)(lo & 255u);
    if (signs & 1u) v0 = -v0;
    float v1 = (float)((lo >> 8) & 255u);
    if (signs & 2u) v1 = -v1;
    float v2 = (float)((lo >> 16) & 255u);
    if (signs & 4u) v2 = -v2;
    float v3 = (float)((lo >> 24) & 255u);
    if (signs & 8u) v3 = -v3;
    float v4 = (float)(hi & 255u);
    if (signs & 16u) v4 = -v4;
    float v5 = (float)((hi >> 8) & 255u);
    if (signs & 32u) v5 = -v5;
    float v6 = (float)((hi >> 16) & 255u);
    if (signs & 64u) v6 = -v6;
    float v7 = (float)((hi >> 24) & 255u);
    if (signs & 128u) v7 = -v7;
    float d = d_blk * (0.5f + (float)(fields >> 28));
    float partial = fmaf(v0, x0.x, fmaf(v1, x0.y, fmaf(v2, x0.z, v3 * x0.w))) +
                    fmaf(v4, x1.x, fmaf(v5, x1.y, fmaf(v6, x1.z, v7 * x1.w)));
    return partial * d;
}

ERGO_INLINE float ergo_q4k_eval(uint4 hdr, uint2 qv, unsigned j, unsigned shift,
                                float4 x0, float4 x1, float x_sum) {
    unsigned sc_sh = (j & 3u) * 8u;
    unsigned b_y = (hdr.y >> sc_sh) & 0xFFu;
    unsigned b_z = (hdr.z >> sc_sh) & 0xFFu;
    unsigned b_w = (hdr.w >> sc_sh) & 0xFFu;
    unsigned sc = (j < 4u) ? (b_y & 63u) : ((b_w & 0xFu) | ((b_y >> 6) << 4));
    unsigned mn = (j < 4u) ? (b_z & 63u) : ((b_w >> 4) | ((b_z >> 6) << 4));
    float scale = ERGO_HALF(hdr.x & 0xFFFFu) * (float)sc;
    float minval = ERGO_HALF(hdr.x >> 16) * (float)mn;
    uint32_t q0 = qv.x >> shift;
    uint32_t q1 = qv.y >> shift;
    float qsum = fmaf((float)(q0 & 15u), x0.x,
                 fmaf((float)((q0 >> 8) & 15u), x0.y,
                 fmaf((float)((q0 >> 16) & 15u), x0.z,
                 fmaf((float)((q0 >> 24) & 15u), x0.w,
                 fmaf((float)(q1 & 15u), x1.x,
                 fmaf((float)((q1 >> 8) & 15u), x1.y,
                 fmaf((float)((q1 >> 16) & 15u), x1.z,
                      (float)((q1 >> 24) & 15u) * x1.w)))))));
    return fmaf(scale, qsum, -minval * x_sum);
}

ERGO_INLINE float ergo_q4k_step(const unsigned char *rp, unsigned j, unsigned qbase, unsigned shift,
                                float4 x0, float4 x1, float x_sum) {
    uint4 hdr = ERGO_LDG((const uint4 *)rp);
    uint2 qv = ERGO_LDG((const uint2 *)(rp + qbase));
    return ergo_q4k_eval(hdr, qv, j, shift, x0, x1, x_sum);
}

ERGO_INLINE float ergo_q8_eval(float d, uint32_t u0, uint32_t u1, float4 x0, float4 x1) {
    float w0 = (float)(signed char)(u0 & 0xffu);
    float w1 = (float)(signed char)((u0 >> 8) & 0xffu);
    float w2 = (float)(signed char)((u0 >> 16) & 0xffu);
    float w3 = (float)(signed char)(u0 >> 24);
    float w4 = (float)(signed char)(u1 & 0xffu);
    float w5 = (float)(signed char)((u1 >> 8) & 0xffu);
    float w6 = (float)(signed char)((u1 >> 16) & 0xffu);
    float w7 = (float)(signed char)(u1 >> 24);
    float partial = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, w3 * x0.w))) +
                    fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, w7 * x1.w)));
    return d * partial;
}

ERGO_INLINE float ergo_q8_step(const unsigned char *rp, unsigned blk, unsigned sub,
                               float4 x0, float4 x1) {
    const unsigned char *b = rp + blk * 34u;
    float d = ERGO_HALF(ERGO_LDG((const unsigned short *)b));
    uint32_t u0, u1;
    memcpy(&u0, b + 2u + sub * 8u, 4);
    memcpy(&u1, b + 6u + sub * 8u, 4);
    return ergo_q8_eval(d, u0, u1, x0, x1);
}

ERGO_INLINE void ergo_q8_load_aligned(const unsigned char *rp, unsigned pair, unsigned idx0,
                                      uint32_t &v0, uint32_t &v1, uint32_t &mid) {
    const uint32_t *p = (const uint32_t *)(rp + pair * 68u);
    v0 = ERGO_LDG(p + idx0);
    v1 = ERGO_LDG(p + idx0 + 1u);
    mid = ERGO_LDG(p + 8u);
}

ERGO_INLINE float ergo_q8_decode_aligned(uint32_t v0, uint32_t v1, uint32_t mid,
                                         unsigned lane, unsigned pl, float4 x0, float4 x1) {
    uint32_t p0 = ERGO_SHFL(v0, lane & ~7u);
    uint32_t next_v0 = ERGO_SHFL_DOWN(v0, 1u);
    uint32_t d_bits = (pl < 4u) ? (p0 & 0xFFFFu) : (mid >> 16);
    uint32_t v2 = (pl == 3u) ? mid : next_v0;
    uint32_t u0 = (pl < 4u) ? ((v0 >> 16) | (v1 << 16)) : v0;
    uint32_t u1 = (pl < 4u) ? ((v1 >> 16) | (v2 << 16)) : v1;
    return ergo_q8_eval(ERGO_HALF((unsigned short)d_bits), u0, u1, x0, x1);
}

ERGO_INLINE float ergo_q2k_step(const unsigned char *rp, unsigned group, unsigned q, unsigned shift,
                                float4 x0, float4 x1, float x_sum) {
    float scale = ERGO_HALF(*(const unsigned short *)(rp + 80)) * (rp[group] & 15);
    float minval = ERGO_HALF(*(const unsigned short *)(rp + 82)) * (rp[group] >> 4);
    const uint32_t *qp = (const uint32_t *)(rp + q);
    uint32_t q0 = qp[0], q1 = qp[1];
    float qsum = fmaf((float)((q0 >> shift) & 3u), x0.x,
                 fmaf((float)((q0 >> (shift + 8u)) & 3u), x0.y,
                 fmaf((float)((q0 >> (shift + 16u)) & 3u), x0.z,
                 fmaf((float)((q0 >> (shift + 24u)) & 3u), x0.w,
                 fmaf((float)((q1 >> shift) & 3u), x1.x,
                 fmaf((float)((q1 >> (shift + 8u)) & 3u), x1.y,
                 fmaf((float)((q1 >> (shift + 16u)) & 3u), x1.z,
                      (float)((q1 >> (shift + 24u)) & 3u) * x1.w)))))));
    return fmaf(scale, qsum, -minval * x_sum);
}

ERGO_INLINE float ergo_q3k_step(const unsigned char *rp, unsigned isc, unsigned qbase, unsigned hmbase,
                                unsigned qshift, unsigned hshift, float4 x0, float4 x1) {
    const unsigned char *scales = rp + 96;
    unsigned sc_low = (scales[isc & 7u] >> (4u * (isc >> 3))) & 0xFu;
    unsigned sc_high = ((scales[8u + (isc & 3u)] >> (2u * (isc >> 2))) & 3u) << 4;
    int sc = (int)(sc_low | sc_high) - 32;
    float scale = ERGO_HALF(*(const unsigned short *)(rp + 108)) * (float)sc;
    uint32_t q0, q1, h0, h1;
    memcpy(&q0, rp + qbase, 4);
    memcpy(&q1, rp + qbase + 4, 4);
    memcpy(&h0, rp + hmbase, 4);
    memcpy(&h1, rp + hmbase + 4, 4);
    float v0 = (float)((int)((q0 >> qshift) & 3u) - (((h0 >> hshift) & 1u) ? 0 : 4));
    float v1 = (float)((int)((q0 >> (qshift + 8u)) & 3u) - (((h0 >> (hshift + 8u)) & 1u) ? 0 : 4));
    float v2 = (float)((int)((q0 >> (qshift + 16u)) & 3u) - (((h0 >> (hshift + 16u)) & 1u) ? 0 : 4));
    float v3 = (float)((int)((q0 >> (qshift + 24u)) & 3u) - (((h0 >> (hshift + 24u)) & 1u) ? 0 : 4));
    float v4 = (float)((int)((q1 >> qshift) & 3u) - (((h1 >> hshift) & 1u) ? 0 : 4));
    float v5 = (float)((int)((q1 >> (qshift + 8u)) & 3u) - (((h1 >> (hshift + 8u)) & 1u) ? 0 : 4));
    float v6 = (float)((int)((q1 >> (qshift + 16u)) & 3u) - (((h1 >> (hshift + 16u)) & 1u) ? 0 : 4));
    float v7 = (float)((int)((q1 >> (qshift + 24u)) & 3u) - (((h1 >> (hshift + 24u)) & 1u) ? 0 : 4));
    float partial = fmaf(v0, x0.x, fmaf(v1, x0.y, fmaf(v2, x0.z, v3 * x0.w))) +
                    fmaf(v4, x1.x, fmaf(v5, x1.y, fmaf(v6, x1.z, v7 * x1.w)));
    return scale * partial;
}

ERGO_INLINE float ergo_iq2xs_step(const unsigned char *rp, unsigned lane, unsigned ib32, unsigned sub16,
                                  const uint32_t *s_grid_lo, const uint32_t *s_grid_hi, float d_blk,
                                  float4 x0, float4 x1) {
    uint16_t q2;
    memcpy(&q2, rp + 2u + lane * 2u, 2);
    unsigned gi = q2 & 0x1FFu;
    unsigned signs = ergo_iq2_signs((q2 >> 9) & 127u);
    unsigned sc_byte = rp[66u + ib32];
    unsigned ls = sub16 ? (sc_byte >> 4) : (sc_byte & 0x0Fu);
    uint32_t lo = s_grid_lo[gi];
    uint32_t hi = s_grid_hi[gi];
    float v0 = (float)(lo & 255u);
    if (signs & 1u) v0 = -v0;
    float v1 = (float)((lo >> 8) & 255u);
    if (signs & 2u) v1 = -v1;
    float v2 = (float)((lo >> 16) & 255u);
    if (signs & 4u) v2 = -v2;
    float v3 = (float)((lo >> 24) & 255u);
    if (signs & 8u) v3 = -v3;
    float v4 = (float)(hi & 255u);
    if (signs & 16u) v4 = -v4;
    float v5 = (float)((hi >> 8) & 255u);
    if (signs & 32u) v5 = -v5;
    float v6 = (float)((hi >> 16) & 255u);
    if (signs & 64u) v6 = -v6;
    float v7 = (float)((hi >> 24) & 255u);
    if (signs & 128u) v7 = -v7;
    float d = d_blk * (0.5f + (float)ls);
    float partial = fmaf(v0, x0.x, fmaf(v1, x0.y, fmaf(v2, x0.z, v3 * x0.w))) +
                    fmaf(v4, x1.x, fmaf(v5, x1.y, fmaf(v6, x1.z, v7 * x1.w)));
    return partial * d;
}

ERGO_INLINE float ergo_iq1s_step(const unsigned char *rp, unsigned lane, unsigned sub, unsigned entry,
                                 const uint32_t *s_iq1s, float4 x0, float4 x1) {
    uint16_t qh;
    memcpy(&qh, rp + 34u + sub * 2u, 2);
    unsigned idx = (unsigned)rp[2u + lane] | (((unsigned)(qh >> (3u * entry)) & 7u) << 8);
    uint32_t g = s_iq1s[idx];
    float d1q = ERGO_HALF(*(const unsigned short *)rp) * (float)(((qh >> 11) & 0x0Eu) + 1u);
    float delta = (qh & 0x8000u) ? -1.125f : -0.875f;
    float gsum = fmaf((float)(g & 0xFu), x0.x,
                 fmaf((float)((g >> 8) & 0xFu), x0.y,
                 fmaf((float)((g >> 16) & 0xFu), x0.z,
                 fmaf((float)((g >> 24) & 0xFu), x0.w,
                 fmaf((float)((g >> 4) & 0xFu), x1.x,
                 fmaf((float)((g >> 12) & 0xFu), x1.y,
                 fmaf((float)((g >> 20) & 0xFu), x1.z,
                      (float)((g >> 28) & 0xFu) * x1.w)))))));
    float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
    return d1q * fmaf(delta, xsum, gsum);
}

ERGO_INLINE float ergo_iq1m_step(const unsigned char *rp, unsigned lane, unsigned sc_idx, unsigned sc_shift,
                                 const uint32_t *s_iq1s, float4 x0, float4 x1) {
    unsigned qh_byte = rp[32u + (lane >> 1)];
    unsigned qhl = (lane & 1u) ? (qh_byte >> 4) : (qh_byte & 0x0Fu);
    unsigned idx = (unsigned)rp[lane] | ((qhl & 7u) << 8);
    uint32_t g = s_iq1s[idx];
    const uint16_t *sc = (const uint16_t *)(rp + 48u);
    uint16_t d16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u);
    unsigned sc_val = 2u * ((sc[sc_idx] >> sc_shift) & 7u) + 1u;
    float scale = ERGO_HALF(d16) * (float)sc_val;
    float delta = (qhl & 8u) ? -1.125f : -0.875f;
    float gsum = fmaf((float)(g & 0xFu), x0.x,
                 fmaf((float)((g >> 8) & 0xFu), x0.y,
                 fmaf((float)((g >> 16) & 0xFu), x0.z,
                 fmaf((float)((g >> 24) & 0xFu), x0.w,
                 fmaf((float)((g >> 4) & 0xFu), x1.x,
                 fmaf((float)((g >> 12) & 0xFu), x1.y,
                 fmaf((float)((g >> 20) & 0xFu), x1.z,
                      (float)((g >> 28) & 0xFu) * x1.w)))))));
    float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);
    return scale * fmaf(delta, xsum, gsum);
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
            float4 x0 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[0]);
            float4 x1 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[1]);
            sum0 += ergo_iq2_step(r0, sub, entry, s_grid_lo, s_grid_hi, ERGO_HALF(*(const unsigned short *)r0) * 0.25f, x0, x1);
            sum1 += ergo_iq2_step(r1, sub, entry, s_grid_lo, s_grid_hi, ERGO_HALF(*(const unsigned short *)r1) * 0.25f, x0, x1);
            sum2 += ergo_iq2_step(r2, sub, entry, s_grid_lo, s_grid_hi, ERGO_HALF(*(const unsigned short *)r2) * 0.25f, x0, x1);
            sum3 += ergo_iq2_step(r3, sub, entry, s_grid_lo, s_grid_hi, ERGO_HALF(*(const unsigned short *)r3) * 0.25f, x0, x1);
        }
    } else if (TYPE == 17) {
        unsigned ib32 = lane >> 2, sub16 = (lane >> 1) & 1u;
        for (unsigned base = 0; base < width; base += 256u, r0 += 74, r1 += 74, r2 += 74, r3 += 74) {
            const float *xp = x + base + lane * 8u;
            float4 x0 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[0]);
            float4 x1 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[1]);
            const float d0 = ERGO_HALF(*(const unsigned short *)r0) * 0.25f;
            const float d1 = ERGO_HALF(*(const unsigned short *)r1) * 0.25f;
            const float d2 = ERGO_HALF(*(const unsigned short *)r2) * 0.25f;
            const float d3 = ERGO_HALF(*(const unsigned short *)r3) * 0.25f;
            sum0 += ergo_iq2xs_step(r0, lane, ib32, sub16, s_grid_lo, s_grid_hi, d0, x0, x1);
            sum1 += ergo_iq2xs_step(r1, lane, ib32, sub16, s_grid_lo, s_grid_hi, d1, x0, x1);
            sum2 += ergo_iq2xs_step(r2, lane, ib32, sub16, s_grid_lo, s_grid_hi, d2, x0, x1);
            sum3 += ergo_iq2xs_step(r3, lane, ib32, sub16, s_grid_lo, s_grid_hi, d3, x0, x1);
        }
    } else if (TYPE == 19) {
        unsigned sub = lane >> 2, entry = lane & 3u;
        for (unsigned base = 0; base < width; base += 256u, r0 += 50, r1 += 50, r2 += 50, r3 += 50) {
            const float *xp = x + base + lane * 8u;
            float4 x0 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[0]);
            float4 x1 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[1]);
            sum0 += ergo_iq1s_step(r0, lane, sub, entry, s_grid_lo, x0, x1);
            sum1 += ergo_iq1s_step(r1, lane, sub, entry, s_grid_lo, x0, x1);
            sum2 += ergo_iq1s_step(r2, lane, sub, entry, s_grid_lo, x0, x1);
            sum3 += ergo_iq1s_step(r3, lane, sub, entry, s_grid_lo, x0, x1);
        }
    } else if (TYPE == 29) {
        unsigned sc_idx = lane >> 3, sc_shift = 6u * ((lane >> 2) & 1u) + 3u * ((lane >> 1) & 1u);
        for (unsigned base = 0; base < width; base += 256u, r0 += 56, r1 += 56, r2 += 56, r3 += 56) {
            const float *xp = x + base + lane * 8u;
            float4 x0 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[0]);
            float4 x1 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[1]);
            sum0 += ergo_iq1m_step(r0, lane, sc_idx, sc_shift, s_grid_lo, x0, x1);
            sum1 += ergo_iq1m_step(r1, lane, sc_idx, sc_shift, s_grid_lo, x0, x1);
            sum2 += ergo_iq1m_step(r2, lane, sc_idx, sc_shift, s_grid_lo, x0, x1);
            sum3 += ergo_iq1m_step(r3, lane, sc_idx, sc_shift, s_grid_lo, x0, x1);
        }
    } else if (TYPE == 11) {
        unsigned n = lane >> 4, l = (lane >> 2) & 3u, m = (lane & 3u) * 8u;
        unsigned qbase = 32u + n * 32u + m, hmbase = m;
        unsigned qshift = 2u * l, hshift = 4u * n + l, isc = lane >> 1;
        for (unsigned base = 0; base < width; base += 256u, r0 += 110, r1 += 110, r2 += 110, r3 += 110) {
            const float *xp = x + base + lane * 8u;
            float4 x0 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[0]);
            float4 x1 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[1]);
            sum0 += ergo_q3k_step(r0, isc, qbase, hmbase, qshift, hshift, x0, x1);
            sum1 += ergo_q3k_step(r1, isc, qbase, hmbase, qshift, hshift, x0, x1);
            sum2 += ergo_q3k_step(r2, isc, qbase, hmbase, qshift, hshift, x0, x1);
            sum3 += ergo_q3k_step(r3, isc, qbase, hmbase, qshift, hshift, x0, x1);
        }
    } else if (TYPE == 12) {
        unsigned j = lane >> 2, l0 = (lane & 3u) * 8u;
        unsigned qbase = 16 + (j >> 1) * 32 + l0, shift = (j & 1u) * 4u;
#pragma unroll 2
        for (unsigned base = 0; base < width; base += 256u, r0 += 144, r1 += 144, r2 += 144, r3 += 144) {
            const float *xp = x + base + lane * 8u;
            float4 x0 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[0]);
            float4 x1 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[1]);
            float x_sum = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
            uint4 hdr0 = ERGO_LDG((const uint4 *)r0);
            uint2 qv0 = ERGO_LDG((const uint2 *)(r0 + qbase));
            uint4 hdr1 = ERGO_LDG((const uint4 *)r1);
            uint2 qv1 = ERGO_LDG((const uint2 *)(r1 + qbase));
            uint4 hdr2 = ERGO_LDG((const uint4 *)r2);
            uint2 qv2 = ERGO_LDG((const uint2 *)(r2 + qbase));
            uint4 hdr3 = ERGO_LDG((const uint4 *)r3);
            uint2 qv3 = ERGO_LDG((const uint2 *)(r3 + qbase));
            sum0 += ergo_q4k_eval(hdr0, qv0, j, shift, x0, x1, x_sum);
            sum1 += ergo_q4k_eval(hdr1, qv1, j, shift, x0, x1, x_sum);
            sum2 += ergo_q4k_eval(hdr2, qv2, j, shift, x0, x1, x_sum);
            sum3 += ergo_q4k_eval(hdr3, qv3, j, shift, x0, x1, x_sum);
        }
    } else if (TYPE == 8) {
        unsigned base = 0;
        if ((((uintptr_t)r0 | (uintptr_t)r1 | (uintptr_t)r2 | (uintptr_t)r3) & 3u) == 0u) {
            unsigned pair = lane >> 3, pl = lane & 7u;
            unsigned idx0 = (pl < 4u) ? (2u * pl) : (2u * pl + 1u);
#pragma unroll 2
            for (; base + 256u <= width; base += 256u, r0 += 8u * 34u, r1 += 8u * 34u, r2 += 8u * 34u, r3 += 8u * 34u) {
                const float *xp = x + base + lane * 8u;
                float4 x0 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[0]);
                float4 x1 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[1]);
                uint32_t v0_0, v1_0, mid0, v0_1, v1_1, mid1, v0_2, v1_2, mid2, v0_3, v1_3, mid3;
                ergo_q8_load_aligned(r0, pair, idx0, v0_0, v1_0, mid0);
                ergo_q8_load_aligned(r1, pair, idx0, v0_1, v1_1, mid1);
                ergo_q8_load_aligned(r2, pair, idx0, v0_2, v1_2, mid2);
                ergo_q8_load_aligned(r3, pair, idx0, v0_3, v1_3, mid3);
                sum0 += ergo_q8_decode_aligned(v0_0, v1_0, mid0, lane, pl, x0, x1);
                sum1 += ergo_q8_decode_aligned(v0_1, v1_1, mid1, lane, pl, x0, x1);
                sum2 += ergo_q8_decode_aligned(v0_2, v1_2, mid2, lane, pl, x0, x1);
                sum3 += ergo_q8_decode_aligned(v0_3, v1_3, mid3, lane, pl, x0, x1);
            }
        } else {
            unsigned blk = lane >> 2, sub = lane & 3u;
#pragma unroll 2
            for (; base + 256u <= width; base += 256u, r0 += 8u * 34u, r1 += 8u * 34u, r2 += 8u * 34u, r3 += 8u * 34u) {
                const float *xp = x + base + lane * 8u;
                float4 x0 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[0]);
                float4 x1 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[1]);
                sum0 += ergo_q8_step(r0, blk, sub, x0, x1);
                sum1 += ergo_q8_step(r1, blk, sub, x0, x1);
                sum2 += ergo_q8_step(r2, blk, sub, x0, x1);
                sum3 += ergo_q8_step(r3, blk, sub, x0, x1);
            }
        }
        for (; base < width; base += 32u, r0 += 34u, r1 += 34u, r2 += 34u, r3 += 34u) {
            float xv = ERGO_LDG(x + base + lane);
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
            float4 x0 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[0]);
            float4 x1 = ERGO_LDG(&reinterpret_cast<const float4 *>(xp)[1]);
            float x_sum = (x0.x + x0.y) + (x0.z + x0.w) + (x1.x + x1.y) + (x1.z + x1.w);
            sum0 += ergo_q2k_step(r0, group, q, shift, x0, x1, x_sum);
            sum1 += ergo_q2k_step(r1, group, q, shift, x0, x1, x_sum);
            sum2 += ergo_q2k_step(r2, group, q, shift, x0, x1, x_sum);
            sum3 += ergo_q2k_step(r3, group, q, shift, x0, x1, x_sum);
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
#undef ERGO_LDG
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
    uint kv_dtype;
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
ERGO_FN float ergo_max32(float x) {
    for (unsigned d = 16; d; d /= 2) {
#ifdef __HIPCC__
        x = fmaxf(x, __shfl_xor(x, d, 32));
#else
        x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, d));
#endif
    }
    return x;
}
ERGO_FN size_t ergo_kv_scale_off(unsigned cap, unsigned kv_heads, unsigned head_dim) {
    return ((size_t)2 * cap * kv_heads * head_dim + 15u) & ~15ull;
}
ERGO_FN uint16_t ergo_f32_to_bf16_bits(float v) {
    return (uint16_t)(__float_as_uint(ERGO_BF(v)) >> 16);
}
ERGO_FN float ergo_bf16_bits_to_f32(uint16_t u) {
    return __uint_as_float((uint32_t)u << 16);
}
ERGO_FN uint8_t ergo_f32_to_e4m3(float x) {
    uint32_t bits = __float_as_uint(x);
    uint32_t sign = (bits >> 24) & 0x80u;
    uint32_t abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u)
        return (uint8_t)(sign | 0x7fu);
    if (abs_bits >= 0x43e00000u)
        return (uint8_t)(sign | 0x7eu);
    uint32_t exp_f32 = abs_bits >> 23;
    uint32_t mant_f32 = abs_bits & 0x7fffffu;
    if (exp_f32 >= 121u) {
        uint32_t exp_e4m3 = exp_f32 - 120u;
        uint32_t m3 = mant_f32 >> 20;
        uint32_t rem = mant_f32 & 0xfffffu;
        if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
            m3++;
            if (m3 == 8u) {
                m3 = 0u;
                exp_e4m3++;
            }
        }
        return (uint8_t)(sign | (exp_e4m3 << 3) | m3);
    }
    if (exp_f32 < 117u || (exp_f32 == 117u && mant_f32 == 0u))
        return (uint8_t)sign;
    uint32_t sig = 0x800000u | mant_f32;
    uint32_t shift = 141u - exp_f32;
    uint32_t m3 = sig >> shift;
    uint32_t rem = sig & ((1u << shift) - 1u);
    uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (m3 & 1u)))
        m3++;
    return (uint8_t)(sign | m3);
}
ERGO_FN float ergo_e4m3_to_f32(uint8_t u) {
    uint32_t sign = ((uint32_t)(u & 0x80u)) << 24;
    uint32_t exp = (u >> 3) & 0xfu;
    uint32_t mant = u & 0x7u;
    if (exp == 0u) {
        if (mant == 0u)
            return __uint_as_float(sign);
        uint32_t e = 120u;
        while (!(mant & 4u)) {
            mant <<= 1;
            e--;
        }
        return __uint_as_float(sign | (e << 23) | ((mant & 3u) << 21));
    }
    if (exp == 15u && mant == 7u)
        return __uint_as_float(sign | 0x7fc00000u);
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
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
#ifndef __METAL_VERSION__
            if (p.kv_dtype == 1u) {
                uint16_t *dst16 = (uint16_t *)aux + cached;
                for (unsigned i = lane; i < d; i += 32)
                    dst16[i] = ergo_f32_to_bf16_bits(x[src + i]);
                return;
            }
            if (p.kv_dtype == 2u) {
                float vbuf[4] = {0.f, 0.f, 0.f, 0.f};
                float local_amax = 0.f;
                for (unsigned i = lane; i < d; i += 32) {
                    float val = ergo_bf(x[src + i]);
                    vbuf[i / 32] = val;
                    local_amax = fmaxf(local_amax, fabsf(val));
                }
                float amax = ergo_max32(local_amax);
                float q_scale = (amax > 0.f) ? (amax / 448.f) : 1.f;
                float inv_scale = (amax > 0.f) ? (448.f / amax) : 0.f;
                if (lane == 0) {
                    float *scales = (float *)((uint8_t *)aux + ergo_kv_scale_off(p.cap, p.kv_heads, d));
                    scales[(size_t)p.cap * p.kv_heads + (size_t)(pos % p.cap) * p.kv_heads + kh] = q_scale;
                }
                uint8_t *dst8 = (uint8_t *)aux + cached;
                for (unsigned i = lane; i < d; i += 32)
                    dst8[i] = ergo_f32_to_e4m3(vbuf[i / 32] * inv_scale);
                return;
            }
#endif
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
#ifndef __METAL_VERSION__
        if (key && p.kv_dtype == 1u) {
            uint16_t *dst16 = (uint16_t *)aux + cached;
            for (unsigned i = lane; i < d / 2; i += 32) {
                float a = ergo_bf(ergo_bf(x[src + 2 * i]) * inv * scale[2 * i]);
                float b = ergo_bf(ergo_bf(x[src + 2 * i + 1]) * inv * scale[2 * i + 1]);
                if (p.window) {
                    const float *cs = (const float *)map + (size_t)token * d + 2 * i;
                    float c = cs[0], s = cs[1];
                    dst16[2 * i] = ergo_f32_to_bf16_bits(a * c - b * s);
                    dst16[2 * i + 1] = ergo_f32_to_bf16_bits(b * c + a * s);
                } else {
                    dst16[2 * i] = ergo_f32_to_bf16_bits(a);
                    dst16[2 * i + 1] = ergo_f32_to_bf16_bits(b);
                }
            }
            return;
        }
        if (key && p.kv_dtype == 2u) {
            float kbuf[4] = {0.f, 0.f, 0.f, 0.f};
            float local_amax = 0.f;
            for (unsigned i = lane; i < d / 2; i += 32) {
                float a = ergo_bf(ergo_bf(x[src + 2 * i]) * inv * scale[2 * i]);
                float b = ergo_bf(ergo_bf(x[src + 2 * i + 1]) * inv * scale[2 * i + 1]);
                float r0 = a, r1 = b;
                if (p.window) {
                    const float *cs = (const float *)map + (size_t)token * d + 2 * i;
                    float c = cs[0], s = cs[1];
                    r0 = ergo_bf(a * c - b * s);
                    r1 = ergo_bf(b * c + a * s);
                }
                unsigned t = i / 32;
                kbuf[2 * t] = r0;
                kbuf[2 * t + 1] = r1;
                local_amax = fmaxf(local_amax, fmaxf(fabsf(r0), fabsf(r1)));
            }
            float amax = ergo_max32(local_amax);
            float q_scale = (amax > 0.f) ? (amax / 448.f) : 1.f;
            float inv_scale = (amax > 0.f) ? (448.f / amax) : 0.f;
            if (lane == 0) {
                float *scales = (float *)((uint8_t *)aux + ergo_kv_scale_off(p.cap, p.kv_heads, d));
                scales[(size_t)(pos % p.cap) * p.kv_heads + kh] = q_scale;
            }
            uint8_t *dst8 = (uint8_t *)aux + cached;
            for (unsigned i = lane; i < d / 2; i += 32) {
                unsigned t = i / 32;
                dst8[2 * i] = ergo_f32_to_e4m3(kbuf[2 * t] * inv_scale);
                dst8[2 * i + 1] = ergo_f32_to_e4m3(kbuf[2 * t + 1] * inv_scale);
            }
            return;
        }
#endif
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
#ifndef __METAL_VERSION__
            if (p.kv_dtype == 1u) {
                const uint16_t *kv16 = (const uint16_t *)aux;
                for (unsigned i = lane; i < d; i += 32)
                    dot += q[i / 32] * ergo_bf16_bits_to_f32(kv16[k + i]);
                float score = ERGO_REDUCE(dot) * ERGO_RSQRT((float)d);
                float next = fmaxf(maximum, score), a = expf(maximum - next), b = expf(score - next);
                denom = denom * a + b;
                for (unsigned i = lane; i < d; i += 32)
                    acc[i / 32] = acc[i / 32] * a + b * ergo_bf16_bits_to_f32(kv16[span + k + i]);
                maximum = next;
                continue;
            }
            if (p.kv_dtype == 2u) {
                const uint8_t *kv8 = (const uint8_t *)aux;
                const float *scales =
                    (const float *)((const uint8_t *)aux + ergo_kv_scale_off(p.cap, p.kv_heads, d));
                size_t sidx = (size_t)(j % p.cap) * p.kv_heads + kh;
                float ks = scales[sidx], vs = scales[(size_t)p.cap * p.kv_heads + sidx];
                for (unsigned i = lane; i < d; i += 32)
                    dot += q[i / 32] * (ergo_e4m3_to_f32(kv8[k + i]) * ks);
                float score = ERGO_REDUCE(dot) * ERGO_RSQRT((float)d);
                float next = fmaxf(maximum, score), a = expf(maximum - next), b = expf(score - next);
                denom = denom * a + b;
                for (unsigned i = lane; i < d; i += 32)
                    acc[i / 32] = acc[i / 32] * a + b * (ergo_e4m3_to_f32(kv8[span + k + i]) * vs);
                maximum = next;
                continue;
            }
#endif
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
        if (p.kv_dtype == 1u) {
            const uint16_t *kv16 = (const uint16_t *)kv;
            for (unsigned i = lane; i < d; i += 32)
                dot += q[i / 32] * ergo_bf16_bits_to_f32(kv16[k + i]);
            float score = ERGO_REDUCE(dot) * inv_sqrt_d;
            float next = fmaxf(maximum, score), a = expf(maximum - next), b = expf(score - next);
            denom = denom * a + b;
            for (unsigned i = lane; i < d; i += 32)
                acc[i / 32] = acc[i / 32] * a + b * ergo_bf16_bits_to_f32(kv16[span + k + i]);
            maximum = next;
        } else if (p.kv_dtype == 2u) {
            const uint8_t *kv8 = (const uint8_t *)kv;
            const float *scales =
                (const float *)((const uint8_t *)kv + ergo_kv_scale_off(p.cap, p.kv_heads, d));
            size_t sidx = (size_t)(j % p.cap) * p.kv_heads + kh;
            float ks = scales[sidx], vs = scales[(size_t)p.cap * p.kv_heads + sidx];
            for (unsigned i = lane; i < d; i += 32)
                dot += q[i / 32] * (ergo_e4m3_to_f32(kv8[k + i]) * ks);
            float score = ERGO_REDUCE(dot) * inv_sqrt_d;
            float next = fmaxf(maximum, score), a = expf(maximum - next), b = expf(score - next);
            denom = denom * a + b;
            for (unsigned i = lane; i < d; i += 32)
                acc[i / 32] = acc[i / 32] * a + b * (ergo_e4m3_to_f32(kv8[span + k + i]) * vs);
            maximum = next;
        } else {
            for (unsigned i = lane; i < d; i += 32)
                dot += q[i / 32] * kv[k + i];
            float score = ERGO_REDUCE(dot) * inv_sqrt_d;
            float next = fmaxf(maximum, score), a = expf(maximum - next), b = expf(score - next);
            denom = denom * a + b;
            for (unsigned i = lane; i < d; i += 32)
                acc[i / 32] = acc[i / 32] * a + b * kv[span + k + i];
            maximum = next;
        }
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
        if (entry[1] > 0.f && entry[0] > -1.e29f)
            gmax = fmaxf(gmax, entry[0]);
    }
    float gdenom = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (unsigned s = 0; s < splits; s++) {
        const float *entry = base + (size_t)s * 132u;
        float m = entry[0], l = entry[1];
        if (l > 0.f && m > -1.e29f) {
            float scale = expf(m - gmax);
            gdenom += l * scale;
            for (unsigned i = lane; i < d; i += 32)
                acc[i / 32] += entry[2u + i] * scale;
        }
    }
    for (unsigned i = lane; i < d; i += 32)
        out[(size_t)h * d + i] = ergo_bf(acc[i / 32] / gdenom);
}

static __device__ __forceinline__ void ergo_attn_split_gqa_impl(ds4_ergo_args p, float *scratch,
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
        if (p.kv_dtype == 1u) {
            if ((d & 3u) == 0u) {
                unsigned d4 = d >> 2;
                unsigned total_f4 = cnt * d4;
                size_t span4 = span >> 2;
                for (unsigned idx = threadIdx.x; idx < total_f4; idx += nthreads) {
                    unsigned t = idx / d4;
                    unsigned i4 = idx % d4;
                    size_t k4 = (((size_t)((jb + t) % p.cap) * p.kv_heads + kh) * d) >> 2;
                    uint2 pk = ((const uint2 *)kv)[k4 + i4];
                    uint2 pv = ((const uint2 *)kv)[span4 + k4 + i4];
                    float4 fk = {
                        ergo_bf16_bits_to_f32((uint16_t)(pk.x & 0xffffu)),
                        ergo_bf16_bits_to_f32((uint16_t)(pk.x >> 16)),
                        ergo_bf16_bits_to_f32((uint16_t)(pk.y & 0xffffu)),
                        ergo_bf16_bits_to_f32((uint16_t)(pk.y >> 16)),
                    };
                    float4 fv = {
                        ergo_bf16_bits_to_f32((uint16_t)(pv.x & 0xffffu)),
                        ergo_bf16_bits_to_f32((uint16_t)(pv.x >> 16)),
                        ergo_bf16_bits_to_f32((uint16_t)(pv.y & 0xffffu)),
                        ergo_bf16_bits_to_f32((uint16_t)(pv.y >> 16)),
                    };
                    ((float4 *)sk[t])[i4] = fk;
                    ((float4 *)sv[t])[i4] = fv;
                }
            } else {
                const uint16_t *kv16 = (const uint16_t *)kv;
                unsigned total_elems = cnt * d;
                for (unsigned idx = threadIdx.x; idx < total_elems; idx += nthreads) {
                    unsigned t = idx / d;
                    unsigned i = idx % d;
                    size_t k = ((size_t)((jb + t) % p.cap) * p.kv_heads + kh) * d;
                    sk[t][i] = ergo_bf16_bits_to_f32(kv16[k + i]);
                    sv[t][i] = ergo_bf16_bits_to_f32(kv16[span + k + i]);
                }
            }
        } else if (p.kv_dtype == 2u) {
            const float *scales =
                (const float *)((const uint8_t *)kv + ergo_kv_scale_off(p.cap, p.kv_heads, d));
            size_t kv_plane_scales = (size_t)p.cap * p.kv_heads;
            if ((d & 3u) == 0u) {
                unsigned d4 = d >> 2;
                unsigned total_f4 = cnt * d4;
                size_t span4 = span >> 2;
                for (unsigned idx = threadIdx.x; idx < total_f4; idx += nthreads) {
                    unsigned t = idx / d4;
                    unsigned i4 = idx % d4;
                    size_t sidx = (size_t)((jb + t) % p.cap) * p.kv_heads + kh;
                    float ks = scales[sidx], vs = scales[kv_plane_scales + sidx];
                    size_t k4 = (sidx * d) >> 2;
                    uint32_t pk = ((const uint32_t *)kv)[k4 + i4];
                    uint32_t pv = ((const uint32_t *)kv)[span4 + k4 + i4];
                    float4 fk = {
                        ergo_e4m3_to_f32((uint8_t)(pk & 0xffu)) * ks,
                        ergo_e4m3_to_f32((uint8_t)((pk >> 8) & 0xffu)) * ks,
                        ergo_e4m3_to_f32((uint8_t)((pk >> 16) & 0xffu)) * ks,
                        ergo_e4m3_to_f32((uint8_t)((pk >> 24) & 0xffu)) * ks,
                    };
                    float4 fv = {
                        ergo_e4m3_to_f32((uint8_t)(pv & 0xffu)) * vs,
                        ergo_e4m3_to_f32((uint8_t)((pv >> 8) & 0xffu)) * vs,
                        ergo_e4m3_to_f32((uint8_t)((pv >> 16) & 0xffu)) * vs,
                        ergo_e4m3_to_f32((uint8_t)((pv >> 24) & 0xffu)) * vs,
                    };
                    ((float4 *)sk[t])[i4] = fk;
                    ((float4 *)sv[t])[i4] = fv;
                }
            } else {
                const uint8_t *kv8 = (const uint8_t *)kv;
                unsigned total_elems = cnt * d;
                for (unsigned idx = threadIdx.x; idx < total_elems; idx += nthreads) {
                    unsigned t = idx / d;
                    unsigned i = idx % d;
                    size_t sidx = (size_t)((jb + t) % p.cap) * p.kv_heads + kh;
                    float ks = scales[sidx], vs = scales[kv_plane_scales + sidx];
                    size_t k = sidx * d;
                    sk[t][i] = ergo_e4m3_to_f32(kv8[k + i]) * ks;
                    sv[t][i] = ergo_e4m3_to_f32(kv8[span + k + i]) * vs;
                }
            }
        } else if ((d & 3u) == 0u) {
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

static __global__ void kernel_ergo_attn_split_gqa(ds4_ergo_args p, float *scratch,
                                                  const float *kv, const float *q_in,
                                                  unsigned splits) {
    ergo_attn_split_gqa_impl(p, scratch, kv, q_in, splits);
}

static __global__ void kernel_ergo_attn_split_gqa_dpos(ds4_ergo_args p, float *scratch,
                                                       const float *kv, const float *q_in,
                                                       unsigned splits, const uint32_t *d_pos) {
    p.pos = *d_pos;
    ergo_attn_split_gqa_impl(p, scratch, kv, q_in, splits);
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

static __device__ __forceinline__ void ergo_prep_b1_impl(ds4_ergo_args p, float *out, float *aux,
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
        if (p.kv_dtype == 1u) {
            for (unsigned i4 = lane; i4 < d4; i4 += 32u) {
                float4 a4 = ((const float4 *)x)[src4 + i4];
                uint32_t b0 = (uint32_t)ergo_f32_to_bf16_bits(a4.x) |
                              ((uint32_t)ergo_f32_to_bf16_bits(a4.y) << 16);
                uint32_t b1 = (uint32_t)ergo_f32_to_bf16_bits(a4.z) |
                              ((uint32_t)ergo_f32_to_bf16_bits(a4.w) << 16);
                ((uint2 *)aux)[cached4 + i4] = make_uint2(b0, b1);
            }
            return;
        }
        if (p.kv_dtype == 2u) {
            float4 r4 = {0.f, 0.f, 0.f, 0.f};
            float local_amax = 0.f;
            if (lane < d4) {
                float4 a4 = ((const float4 *)x)[src4 + lane];
                r4.x = ergo_bf(a4.x);
                r4.y = ergo_bf(a4.y);
                r4.z = ergo_bf(a4.z);
                r4.w = ergo_bf(a4.w);
                local_amax = fmaxf(fmaxf(fabsf(r4.x), fabsf(r4.y)), fmaxf(fabsf(r4.z), fabsf(r4.w)));
            }
            float amax = ergo_max32(local_amax);
            float q_scale = (amax > 0.f) ? (amax / 448.f) : 1.f;
            float inv_scale = (amax > 0.f) ? (448.f / amax) : 0.f;
            if (lane == 0) {
                float *scales = (float *)((uint8_t *)aux + ergo_kv_scale_off(p.cap, p.kv_heads, d));
                scales[(size_t)p.cap * p.kv_heads + (size_t)(pos % p.cap) * p.kv_heads + kh] = q_scale;
            }
            if (lane < d4) {
                uint32_t packed = (uint32_t)ergo_f32_to_e4m3(r4.x * inv_scale) |
                                  ((uint32_t)ergo_f32_to_e4m3(r4.y * inv_scale) << 8) |
                                  ((uint32_t)ergo_f32_to_e4m3(r4.z * inv_scale) << 16) |
                                  ((uint32_t)ergo_f32_to_e4m3(r4.w * inv_scale) << 24);
                ((uint32_t *)aux)[cached4 + lane] = packed;
            }
            return;
        }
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
    if (key && p.kv_dtype == 1u) {
        size_t cached4 = cached >> 2;
        for (unsigned i4 = lane; i4 < d4; i4 += 32u) {
            float4 a4 = ((const float4 *)x)[src4 + i4];
            float4 w4 = ((const float4 *)scale)[i4];
            float a0 = ergo_bf(ergo_bf(a4.x) * inv * w4.x);
            float b0 = ergo_bf(ergo_bf(a4.y) * inv * w4.y);
            float a1 = ergo_bf(ergo_bf(a4.z) * inv * w4.z);
            float b1 = ergo_bf(ergo_bf(a4.w) * inv * w4.w);
            float r0 = a0, r1 = b0, r2 = a1, r3 = b1;
            if (p.window) {
                float4 cs4 = ((const float4 *)map)[i4];
                r0 = a0 * cs4.x - b0 * cs4.y;
                r1 = b0 * cs4.x + a0 * cs4.y;
                r2 = a1 * cs4.z - b1 * cs4.w;
                r3 = b1 * cs4.z + a1 * cs4.w;
            }
            uint32_t p0 = (uint32_t)ergo_f32_to_bf16_bits(r0) |
                          ((uint32_t)ergo_f32_to_bf16_bits(r1) << 16);
            uint32_t p1 = (uint32_t)ergo_f32_to_bf16_bits(r2) |
                          ((uint32_t)ergo_f32_to_bf16_bits(r3) << 16);
            ((uint2 *)aux)[cached4 + i4] = make_uint2(p0, p1);
        }
        return;
    }
    if (key && p.kv_dtype == 2u) {
        size_t cached4 = cached >> 2;
        float4 r4 = {0.f, 0.f, 0.f, 0.f};
        float local_amax = 0.f;
        if (lane < d4) {
            float4 a4 = ((const float4 *)x)[src4 + lane];
            float4 w4 = ((const float4 *)scale)[lane];
            float a0 = ergo_bf(ergo_bf(a4.x) * inv * w4.x);
            float b0 = ergo_bf(ergo_bf(a4.y) * inv * w4.y);
            float a1 = ergo_bf(ergo_bf(a4.z) * inv * w4.z);
            float b1 = ergo_bf(ergo_bf(a4.w) * inv * w4.w);
            if (p.window) {
                float4 cs4 = ((const float4 *)map)[lane];
                r4.x = ergo_bf(a0 * cs4.x - b0 * cs4.y);
                r4.y = ergo_bf(b0 * cs4.x + a0 * cs4.y);
                r4.z = ergo_bf(a1 * cs4.z - b1 * cs4.w);
                r4.w = ergo_bf(b1 * cs4.z + a1 * cs4.w);
            } else {
                r4.x = a0;
                r4.y = b0;
                r4.z = a1;
                r4.w = b1;
            }
            local_amax = fmaxf(fmaxf(fabsf(r4.x), fabsf(r4.y)), fmaxf(fabsf(r4.z), fabsf(r4.w)));
        }
        float amax = ergo_max32(local_amax);
        float q_scale = (amax > 0.f) ? (amax / 448.f) : 1.f;
        float inv_scale = (amax > 0.f) ? (448.f / amax) : 0.f;
        if (lane == 0) {
            float *scales = (float *)((uint8_t *)aux + ergo_kv_scale_off(p.cap, p.kv_heads, d));
            scales[(size_t)(pos % p.cap) * p.kv_heads + kh] = q_scale;
        }
        if (lane < d4) {
            uint32_t packed = (uint32_t)ergo_f32_to_e4m3(r4.x * inv_scale) |
                              ((uint32_t)ergo_f32_to_e4m3(r4.y * inv_scale) << 8) |
                              ((uint32_t)ergo_f32_to_e4m3(r4.z * inv_scale) << 16) |
                              ((uint32_t)ergo_f32_to_e4m3(r4.w * inv_scale) << 24);
            ((uint32_t *)aux)[cached4 + lane] = packed;
        }
        return;
    }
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

static __global__ void kernel_ergo_prep_b1_fast(ds4_ergo_args p, float *out, float *aux,
                                                const float *x, const float *w,
                                                const float *v, const float *map) {
    ergo_prep_b1_impl(p, out, aux, x, w, v, map);
}

static __global__ void kernel_ergo_prep_b1_dpos(ds4_ergo_args p, float *out, float *aux,
                                                const float *x, const float *w,
                                                const float *v, const float *map,
                                                const uint32_t *d_pos) {
    p.pos = *d_pos;
    ergo_prep_b1_impl(p, out, aux, x, w, v, map);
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
