#ifndef DS4_ERGO_ROUTER_CUDA_CUH
#define DS4_ERGO_ROUTER_CUDA_CUH

#if !defined(__OBJC__) && !defined(__HIPCC__)

#include <stdint.h>
#include <float.h>
#include <math.h>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#include <immintrin.h>
#endif

static inline void ergo_router_cpu_pause(void) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#endif
}

typedef struct {
    volatile uint64_t done_seq;
    uint32_t top8[8];
    uint32_t spec_top8[8];
} ds4_ergo_router_signal;

__device__ __forceinline__ float ergo_bf_dev(float x) {
    unsigned int bits = __float_as_uint(x);
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    return __uint_as_float(bits);
}

static __global__ void kernel_ergo_router_topk_b1(
    const float *scores, const float *bias,
    float *prob_out, uint32_t *route_exps_out,
    uint32_t n_experts, uint32_t used, float weight_scale,
    const float *spec_scores, const float *spec_bias,
    uint32_t spec_n_experts, uint32_t spec_k,
    ds4_ergo_router_signal *sig_host, uint64_t seq) {
    __shared__ float sh_sig[256];
    __shared__ float sh_val[256];
    __shared__ uint8_t sh_used[256];
    __shared__ float red_val[256];
    __shared__ uint32_t red_idx[256];
    __shared__ uint32_t sh_sel[8];

    unsigned tid = threadIdx.x;
    if (tid < n_experts) {
        float s = 1.0f / (1.0f + expf(-scores[tid]));
        sh_sig[tid] = s;
        sh_val[tid] = s + bias[tid];
        sh_used[tid] = 0;
    } else {
        sh_sig[tid] = 0.0f;
        sh_val[tid] = -FLT_MAX;
        sh_used[tid] = 1;
    }
    __syncthreads();

    for (unsigned k = 0; k < used; k++) {
        red_val[tid] = sh_used[tid] ? -FLT_MAX : sh_val[tid];
        red_idx[tid] = tid;
        __syncthreads();
        for (unsigned stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float va = red_val[tid];
                uint32_t ia = red_idx[tid];
                float vb = red_val[tid + stride];
                uint32_t ib = red_idx[tid + stride];
                if (vb > va || (vb == va && ib < ia)) {
                    red_val[tid] = vb;
                    red_idx[tid] = ib;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            uint32_t best = red_idx[0];
            sh_sel[k] = best;
            sh_used[best] = 1;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum = 0.0f;
        for (unsigned k = 0; k < used; k++) {
            uint32_t idx = sh_sel[k];
            sum += sh_sig[idx];
            route_exps_out[k] = idx;
            if (sig_host)
                sig_host->top8[k] = idx;
        }
        for (unsigned k = 0; k < used; k++) {
            uint32_t idx = sh_sel[k];
            prob_out[k] = ergo_bf_dev((sh_sig[idx] / (sum + 1e-20f)) * weight_scale);
        }
    }

    if (spec_scores && spec_bias && spec_k > 0 && sig_host) {
        __syncthreads();
        if (tid < spec_n_experts) {
            float s = 1.0f / (1.0f + expf(-spec_scores[tid]));
            sh_val[tid] = s + spec_bias[tid];
            sh_used[tid] = 0;
        } else {
            sh_val[tid] = -FLT_MAX;
            sh_used[tid] = 1;
        }
        __syncthreads();

        for (unsigned k = 0; k < spec_k; k++) {
            red_val[tid] = sh_used[tid] ? -FLT_MAX : sh_val[tid];
            red_idx[tid] = tid;
            __syncthreads();
            for (unsigned stride = 128; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    float va = red_val[tid];
                    uint32_t ia = red_idx[tid];
                    float vb = red_val[tid + stride];
                    uint32_t ib = red_idx[tid + stride];
                    if (vb > va || (vb == va && ib < ia)) {
                        red_val[tid] = vb;
                        red_idx[tid] = ib;
                    }
                }
                __syncthreads();
            }
            if (tid == 0) {
                uint32_t best = red_idx[0];
                sh_sel[k] = best;
                sh_used[best] = 1;
            }
            __syncthreads();
        }
        if (tid == 0) {
            for (unsigned k = 0; k < spec_k; k++)
                sig_host->spec_top8[k] = sh_sel[k];
        }
    }

    if (tid == 0 && sig_host && seq > 0) {
        __threadfence_system();
        sig_host->done_seq = seq;
    }
}

static __global__ void kernel_ergo_fill_pinned_ptrs(
    ergo_multi_b1_ptrs *up_ptrs, ergo_multi_b1_ptrs *dn_ptrs,
    const unsigned char *const *layer_up_base, const unsigned char *const *layer_dn_base,
    const uint32_t *route_exps, float *const *mid_ptrs, float *const *route_ptrs,
    const float *norm_ptr, uint32_t count) {
    unsigned i = threadIdx.x;
    if (i < count) {
        uint32_t e = route_exps[i];
        up_ptrs->out[i] = mid_ptrs[i];
        up_ptrs->w[i] = layer_up_base[e];
        up_ptrs->x[i] = norm_ptr;
        dn_ptrs->out[i] = route_ptrs[i];
        dn_ptrs->w[i] = layer_dn_base[e];
        dn_ptrs->x[i] = mid_ptrs[i];
    }
}

template <unsigned TYPE, bool RELU2>
static __global__ void kernel_ergo_project_multi_b1_indirect_1r(
    const ergo_multi_b1_ptrs *d_ptrs, unsigned width, unsigned rows, unsigned stride) {
    __shared__ typename ergo_iq2_shmem<TYPE>::storage_t smem;
    ergo_iq2_shmem<TYPE>::load(smem);
    unsigned e = blockIdx.y;
    unsigned lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
    if (row < rows)
        ergo_dot_cuda<TYPE, 1, RELU2>(d_ptrs->out[e] + row, d_ptrs->w[e] + (size_t)row * stride,
                                      d_ptrs->x[e], width, rows, lane,
                                      ergo_iq2_shmem<TYPE>::lo(smem), ergo_iq2_shmem<TYPE>::hi(smem));
}

template <unsigned TYPE, bool RELU2>
static __global__ void kernel_ergo_project_multi_b1_indirect_4r(
    const ergo_multi_b1_ptrs *d_ptrs, unsigned width, unsigned rows, unsigned stride) {
    __shared__ typename ergo_iq2_shmem<TYPE>::storage_t smem;
    ergo_iq2_shmem<TYPE>::load(smem);
    unsigned e = blockIdx.y;
    ergo_project_b1_4r_impl<TYPE, RELU2>(d_ptrs->out[e], d_ptrs->w[e], d_ptrs->x[e], width, rows, stride,
                                         ergo_iq2_shmem<TYPE>::lo(smem), ergo_iq2_shmem<TYPE>::hi(smem));
}

template <bool RELU2>
static inline int ergo_launch_multi_b1_indirect(const ergo_multi_b1_ptrs *d_ptrs, uint32_t count,
                                                uint32_t type, uint32_t width, uint32_t rows,
                                                uint32_t stride, cudaStream_t stream) {
    if (rows >= ergo_b1_4r_min_rows() && (rows & 3u) == 0) {
        dim3 grid((unsigned)(((uint64_t)rows + 31u) / 32u), count);
        if (type == 8)
            kernel_ergo_project_multi_b1_indirect_4r<8, RELU2><<<grid, 256, 0, stream>>>(d_ptrs, width, rows, stride);
        else if (type == 10)
            kernel_ergo_project_multi_b1_indirect_4r<10, RELU2><<<grid, 256, 0, stream>>>(d_ptrs, width, rows, stride);
        else if (type == 11)
            kernel_ergo_project_multi_b1_indirect_4r<11, RELU2><<<grid, 256, 0, stream>>>(d_ptrs, width, rows, stride);
        else if (type == 12)
            kernel_ergo_project_multi_b1_indirect_4r<12, RELU2><<<grid, 256, 0, stream>>>(d_ptrs, width, rows, stride);
        else if (type == 16)
            kernel_ergo_project_multi_b1_indirect_4r<16, RELU2><<<grid, 256, 0, stream>>>(d_ptrs, width, rows, stride);
        else if (type == 17)
            kernel_ergo_project_multi_b1_indirect_4r<17, RELU2><<<grid, 256, 0, stream>>>(d_ptrs, width, rows, stride);
        else if (type == 19)
            kernel_ergo_project_multi_b1_indirect_4r<19, RELU2><<<grid, 256, 0, stream>>>(d_ptrs, width, rows, stride);
        else
            kernel_ergo_project_multi_b1_indirect_4r<29, RELU2><<<grid, 256, 0, stream>>>(d_ptrs, width, rows, stride);
    } else {
        dim3 grid((unsigned)(((uint64_t)rows + 7u) / 8u), count);
        if (type == 8)
            kernel_ergo_project_multi_b1_indirect_1r<8, RELU2><<<grid, 256, 0, stream>>>(d_ptrs, width, rows, stride);
        else if (type == 10)
            kernel_ergo_project_multi_b1_indirect_1r<10, RELU2><<<grid, 256, 0, stream>>>(d_ptrs, width, rows, stride);
        else if (type == 11)
            kernel_ergo_project_multi_b1_indirect_1r<11, RELU2><<<grid, 256, 0, stream>>>(d_ptrs, width, rows, stride);
        else if (type == 12)
            kernel_ergo_project_multi_b1_indirect_1r<12, RELU2><<<grid, 256, 0, stream>>>(d_ptrs, width, rows, stride);
        else if (type == 16)
            kernel_ergo_project_multi_b1_indirect_1r<16, RELU2><<<grid, 256, 0, stream>>>(d_ptrs, width, rows, stride);
        else if (type == 17)
            kernel_ergo_project_multi_b1_indirect_1r<17, RELU2><<<grid, 256, 0, stream>>>(d_ptrs, width, rows, stride);
        else if (type == 19)
            kernel_ergo_project_multi_b1_indirect_1r<19, RELU2><<<grid, 256, 0, stream>>>(d_ptrs, width, rows, stride);
        else
            kernel_ergo_project_multi_b1_indirect_1r<29, RELU2><<<grid, 256, 0, stream>>>(d_ptrs, width, rows, stride);
    }
    return cuda_ok(cudaGetLastError(), "Ergo indirect multi_b1");
}

#endif /* !__OBJC__ && !__HIPCC__ */
#endif /* DS4_ERGO_ROUTER_CUDA_CUH */
