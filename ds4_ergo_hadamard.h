#ifndef DS4_ERGO_HADAMARD_H
#define DS4_ERGO_HADAMARD_H

#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

/* Orthonormal Sylvester Walsh-Hadamard transform of block size 128:
 *   H_{2n} = [[H_n, H_n], [H_n, -H_n]],  H_1 = [1]
 *   scale  = 1 / sqrt(128) = 0.08838834764831845f
 */
#define ERGO_FWHT128_BLOCK_SIZE 128
#define ERGO_FWHT128_INV_SQRT128 0.08838834764831845f

static inline float ergo_bf16_to_f32_cpu(uint16_t h) {
    uint32_t bits = ((uint32_t)h) << 16;
    float f = 0.0f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static inline uint16_t ergo_f32_to_bf16_cpu(float x) {
    uint32_t u = 0;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

static inline void ergo_fwht128_block_inplace_f32_cpu(float *x) {
    for (int stride = 1; stride < ERGO_FWHT128_BLOCK_SIZE; stride <<= 1) {
        for (int base = 0; base < ERGO_FWHT128_BLOCK_SIZE; base += 2 * stride) {
            for (int i = 0; i < stride; i++) {
                const float a = x[base + i];
                const float b = x[base + stride + i];
                x[base + i] = a + b;
                x[base + stride + i] = a - b;
            }
        }
    }
    for (int i = 0; i < ERGO_FWHT128_BLOCK_SIZE; i++) {
        x[i] *= ERGO_FWHT128_INV_SQRT128;
    }
}

/* CPU reference: orthonormal Block-128 FWHT (f32 -> f32).
 * Supports in-place (in == out) and out-of-place. Returns 0 on success, -1 on error. */
static inline int ergo_fwht128_f32_cpu(const float *in, float *out, int n_elems) {
    if (!in || !out || n_elems < 0 || (n_elems % ERGO_FWHT128_BLOCK_SIZE) != 0) {
        return -1;
    }
    for (int off = 0; off < n_elems; off += ERGO_FWHT128_BLOCK_SIZE) {
        float buf[ERGO_FWHT128_BLOCK_SIZE];
        memcpy(buf, in + off, sizeof(buf));
        ergo_fwht128_block_inplace_f32_cpu(buf);
        memcpy(out + off, buf, sizeof(buf));
    }
    return 0;
}

/* CPU reference: orthonormal Block-128 FWHT (bf16 -> f32). */
static inline int ergo_fwht128_bf16_to_f32_cpu(const uint16_t *in, float *out, int n_elems) {
    if (!in || !out || n_elems < 0 || (n_elems % ERGO_FWHT128_BLOCK_SIZE) != 0) {
        return -1;
    }
    for (int off = 0; off < n_elems; off += ERGO_FWHT128_BLOCK_SIZE) {
        float buf[ERGO_FWHT128_BLOCK_SIZE];
        for (int i = 0; i < ERGO_FWHT128_BLOCK_SIZE; i++) {
            buf[i] = ergo_bf16_to_f32_cpu(in[off + i]);
        }
        ergo_fwht128_block_inplace_f32_cpu(buf);
        memcpy(out + off, buf, sizeof(buf));
    }
    return 0;
}

/* CPU reference: orthonormal Block-128 FWHT (f32 -> bf16). */
static inline int ergo_fwht128_f32_to_bf16_cpu(const float *in, uint16_t *out, int n_elems) {
    if (!in || !out || n_elems < 0 || (n_elems % ERGO_FWHT128_BLOCK_SIZE) != 0) {
        return -1;
    }
    for (int off = 0; off < n_elems; off += ERGO_FWHT128_BLOCK_SIZE) {
        float buf[ERGO_FWHT128_BLOCK_SIZE];
        memcpy(buf, in + off, sizeof(buf));
        ergo_fwht128_block_inplace_f32_cpu(buf);
        for (int i = 0; i < ERGO_FWHT128_BLOCK_SIZE; i++) {
            out[off + i] = ergo_f32_to_bf16_cpu(buf[i]);
        }
    }
    return 0;
}

/* CPU reference: orthonormal Block-128 FWHT (bf16 -> bf16, in-place or out-of-place). */
static inline int ergo_fwht128_bf16_cpu(const uint16_t *in, uint16_t *out, int n_elems) {
    if (!in || !out || n_elems < 0 || (n_elems % ERGO_FWHT128_BLOCK_SIZE) != 0) {
        return -1;
    }
    for (int off = 0; off < n_elems; off += ERGO_FWHT128_BLOCK_SIZE) {
        float buf[ERGO_FWHT128_BLOCK_SIZE];
        for (int i = 0; i < ERGO_FWHT128_BLOCK_SIZE; i++) {
            buf[i] = ergo_bf16_to_f32_cpu(in[off + i]);
        }
        ergo_fwht128_block_inplace_f32_cpu(buf);
        for (int i = 0; i < ERGO_FWHT128_BLOCK_SIZE; i++) {
            out[off + i] = ergo_f32_to_bf16_cpu(buf[i]);
        }
    }
    return 0;
}

#ifdef __CUDACC__

/* Single-warp (32-lane x 4-element) register-only Block-128 FWHT.
 * Lane l owns indices {l, l+32, l+64, l+96}:
 *   - Stages 1..5 (strides 1, 2, 4, 8, 16) use __shfl_xor_sync across lanes.
 *   - Stages 6..7 (strides 32, 64) run purely in registers between (v0,v1,v2,v3).
 * Zero shared memory, zero __syncthreads().
 */
__device__ __forceinline__ void ergo_fwht128_warp_registers(
    float &v0, float &v1, float &v2, float &v3, int lane) {
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float p0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        const float p1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        const float p2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        const float p3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        const bool hi = (lane & mask) != 0;
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    /* Stage 6: stride 32 -> pairs (v0, v1) and (v2, v3) */
    {
        const float a0 = v0, b0 = v1;
        v0 = a0 + b0;
        v1 = a0 - b0;
        const float a2 = v2, b2 = v3;
        v2 = a2 + b2;
        v3 = a2 - b2;
    }
    /* Stage 7: stride 64 -> pairs (v0, v2) and (v1, v3) */
    {
        const float a0 = v0, b0 = v2;
        v0 = a0 + b0;
        v2 = a0 - b0;
        const float a1 = v1, b1 = v3;
        v1 = a1 + b1;
        v3 = a1 - b1;
    }
    const float scale = ERGO_FWHT128_INV_SQRT128;
    v0 *= scale;
    v1 *= scale;
    v2 *= scale;
    v3 *= scale;
}

__global__ void kernel_ergo_fwht128_f32(const float *in, float *out) {
    const int lane = (int)threadIdx.x;
    const int base = (int)blockIdx.x * ERGO_FWHT128_BLOCK_SIZE + lane;
    float v0 = in[base + 0];
    float v1 = in[base + 32];
    float v2 = in[base + 64];
    float v3 = in[base + 96];
    ergo_fwht128_warp_registers(v0, v1, v2, v3, lane);
    out[base + 0] = v0;
    out[base + 32] = v1;
    out[base + 64] = v2;
    out[base + 96] = v3;
}

__global__ void kernel_ergo_fwht128_bf16_to_f32(const __nv_bfloat16 *in, float *out) {
    const int lane = (int)threadIdx.x;
    const int base = (int)blockIdx.x * ERGO_FWHT128_BLOCK_SIZE + lane;
    float v0 = __bfloat162float(in[base + 0]);
    float v1 = __bfloat162float(in[base + 32]);
    float v2 = __bfloat162float(in[base + 64]);
    float v3 = __bfloat162float(in[base + 96]);
    ergo_fwht128_warp_registers(v0, v1, v2, v3, lane);
    out[base + 0] = v0;
    out[base + 32] = v1;
    out[base + 64] = v2;
    out[base + 96] = v3;
}

__global__ void kernel_ergo_fwht128_f32_to_bf16(const float *in, __nv_bfloat16 *out) {
    const int lane = (int)threadIdx.x;
    const int base = (int)blockIdx.x * ERGO_FWHT128_BLOCK_SIZE + lane;
    float v0 = in[base + 0];
    float v1 = in[base + 32];
    float v2 = in[base + 64];
    float v3 = in[base + 96];
    ergo_fwht128_warp_registers(v0, v1, v2, v3, lane);
    out[base + 0] = __float2bfloat16(v0);
    out[base + 32] = __float2bfloat16(v1);
    out[base + 64] = __float2bfloat16(v2);
    out[base + 96] = __float2bfloat16(v3);
}

__global__ void kernel_ergo_fwht128_bf16(const __nv_bfloat16 *in, __nv_bfloat16 *out) {
    const int lane = (int)threadIdx.x;
    const int base = (int)blockIdx.x * ERGO_FWHT128_BLOCK_SIZE + lane;
    float v0 = __bfloat162float(in[base + 0]);
    float v1 = __bfloat162float(in[base + 32]);
    float v2 = __bfloat162float(in[base + 64]);
    float v3 = __bfloat162float(in[base + 96]);
    ergo_fwht128_warp_registers(v0, v1, v2, v3, lane);
    out[base + 0] = __float2bfloat16(v0);
    out[base + 32] = __float2bfloat16(v1);
    out[base + 64] = __float2bfloat16(v2);
    out[base + 96] = __float2bfloat16(v3);
}

#ifdef __cplusplus
extern "C" {
#endif

static inline int ergo_gpu_fwht128_f32(
    const float *d_in, float *d_out, int n_elems, cudaStream_t stream) {
    if (!d_in || !d_out || n_elems < 0 || (n_elems % ERGO_FWHT128_BLOCK_SIZE) != 0) {
        return -1;
    }
    if (n_elems == 0) return 0;
    const int n_blocks = n_elems / ERGO_FWHT128_BLOCK_SIZE;
    kernel_ergo_fwht128_f32<<<n_blocks, 32, 0, stream>>>(d_in, d_out);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

static inline int ergo_gpu_fwht128_bf16_to_f32(
    const void *d_in, float *d_out, int n_elems, cudaStream_t stream) {
    if (!d_in || !d_out || n_elems < 0 || (n_elems % ERGO_FWHT128_BLOCK_SIZE) != 0) {
        return -1;
    }
    if (n_elems == 0) return 0;
    const int n_blocks = n_elems / ERGO_FWHT128_BLOCK_SIZE;
    kernel_ergo_fwht128_bf16_to_f32<<<n_blocks, 32, 0, stream>>>(
        (const __nv_bfloat16 *)d_in, d_out);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

static inline int ergo_gpu_fwht128_f32_to_bf16(
    const float *d_in, void *d_out, int n_elems, cudaStream_t stream) {
    if (!d_in || !d_out || n_elems < 0 || (n_elems % ERGO_FWHT128_BLOCK_SIZE) != 0) {
        return -1;
    }
    if (n_elems == 0) return 0;
    const int n_blocks = n_elems / ERGO_FWHT128_BLOCK_SIZE;
    kernel_ergo_fwht128_f32_to_bf16<<<n_blocks, 32, 0, stream>>>(
        d_in, (__nv_bfloat16 *)d_out);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

static inline int ergo_gpu_fwht128_bf16(
    const void *d_in, void *d_out, int n_elems, cudaStream_t stream) {
    if (!d_in || !d_out || n_elems < 0 || (n_elems % ERGO_FWHT128_BLOCK_SIZE) != 0) {
        return -1;
    }
    if (n_elems == 0) return 0;
    const int n_blocks = n_elems / ERGO_FWHT128_BLOCK_SIZE;
    kernel_ergo_fwht128_bf16<<<n_blocks, 32, 0, stream>>>(
        (const __nv_bfloat16 *)d_in, (__nv_bfloat16 *)d_out);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

#ifdef __cplusplus
}
#endif

#endif /* __CUDACC__ */

#endif /* DS4_ERGO_HADAMARD_H */
