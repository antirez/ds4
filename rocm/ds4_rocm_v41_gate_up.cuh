/* SPDX-License-Identifier: MIT
 * V4.1 Flash IQ2_XXS on gfx1151. Use the paired gate/up tiling of
 * Donato Capitella's kyuz0/ds4 815e8fb6 and MadRocK-AI/ds4 551219f499dcdeb6a3793f739b124b6ba7830862.
 * Keep the original FP16 activations and FP32 accumulation order.
 * IQ2 tables and codecs are from ds4/ggml, see LICENSE. */
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1151__)
namespace v41_iq2 {
using H16 = _Float16 __attribute__((ext_vector_type(16)));
using F8 = float __attribute__((ext_vector_type(8)));
using U8 = unsigned __attribute__((ext_vector_type(8)));

/* Each half-wave expands 16 of the 32 values sharing an IQ2 subscale.
 * Exchange them once, then reuse the pair for up to 64 tokens. */
__device__ static __forceinline__ void unpack(const uint16_t *row, unsigned group,
                                             unsigned side, H16 &lo, H16 &hi) {
    const uint16_t *block = row + (group / 8) * 33;
    const uint16_t *p = block + 1 + (group % 8) * 4;
    const unsigned codes = p[side], signs = p[2] | ((unsigned)p[3] << 16);
    const float d = dev_f16_to_f32(block[0]) * (0.125f + 0.25f * (float)(signs >> 28u));
    H16 own;
    #pragma unroll
    for (unsigned j = 0; j < 2; j++) {
        int32_t a, b;
        dev_iq2_i8x8_lut(cuda_iq2xxs_grid, cuda_ksigns_iq2xs,
            codes >> (8 * j), (signs >> (14 * side + 7 * j)) & 127, &a, &b);
        #pragma unroll
        for (unsigned k = 0; k < 4; k++) {
            own[8 * j + k] = d * (int8_t)(a >> (8 * k));
            own[8 * j + k + 4] = d * (int8_t)(b >> (8 * k));
        }
    }
    const U8 bits = __builtin_bit_cast(U8, own);
    U8 next;
    #pragma unroll
    for (unsigned j = 0; j < 8; j++) next[j] = __shfl_xor(bits[j], 16, 32);
    H16 other = __builtin_bit_cast(H16, next);
    lo = side ? other : own;
    hi = side ? own : other;
}

/* rocWMMA presents each 16-value dot with the lane's own eight
 * entries first. Match it on the upper lanes as well. */
__device__ static __forceinline__ H16 lane_order(H16 a, unsigned side) {
    return side ? __builtin_shufflevector(a, a, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7) : a;
}

/* Four waves share a tile of 64 activations. Each computes 16 gate
 * and up channels and writes the weighted activation straight to the
 * half-precision buffer consumed by the ordinary down projection. */
__global__ static __launch_bounds__(128) void gate_up(
        half *mid, const char *gate, const char *up, const half *x, const float *weights,
        const unsigned *counts, const unsigned *offsets, const unsigned *pairs,
        const unsigned *experts, float clamp) {
    const unsigned expert = experts[blockIdx.z], first = blockIdx.y * 64;
    if (first >= counts[expert]) return;
    const unsigned n = min(64u, counts[expert] - first);
    pairs += offsets[expert] + first;
    const unsigned tid = threadIdx.x, row = tid & 15, side = (tid >> 4) & 1;
    const unsigned f = blockIdx.x * 64 + (tid >> 5) * 16;
    const size_t off = (size_t)expert * 3041280 + (f + row) * 1320;
    const uint16_t *g = (const uint16_t *)(gate + off), *u = (const uint16_t *)(up + off);
    const unsigned t = tid >> 1;
    const unsigned input = t < n ? pairs[t] / 6 : 0;
    const H16 *src = (const H16 *)(x + input * 5120) + (tid & 1);
    __shared__ H16 tile[64][2];
    F8 ag[4] = {}, au[4] = {};
    for (unsigned k = 0; k < 160; k++) {
        tile[t][tid & 1] = src[k * 2];
        H16 g0, g1, u0, u1;
        unpack(g, k, side, g0, g1);
        unpack(u, k, side, u0, u1);
        g0 = lane_order(g0, side); g1 = lane_order(g1, side);
        u0 = lane_order(u0, side); u1 = lane_order(u1, side);
        __syncthreads();
        #pragma unroll
        for (unsigned j = 0; j < 4; j++) {
            if (j * 16 >= n) break;
            const H16 x0 = lane_order(tile[j * 16 + row][0], side);
            const H16 x1 = lane_order(tile[j * 16 + row][1], side);
            ag[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x0, g0, ag[j]);
            au[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x0, u0, au[j]);
            ag[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x1, g1, ag[j]);
            au[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x1, u1, au[j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned j = 0; j < 4; j++) {
        if (j * 16 >= n) break;
        #pragma unroll
        for (unsigned l = 0; l < 8; l++) {
            if (j * 16 + 2 * l + side >= n) break;
            unsigned pair = pairs[j * 16 + 2 * l + side];
            float a = ag[j][l], b = au[j][l];
            if (clamp > 1e-6f) {
                if (a > clamp) a = clamp;
                if (b > clamp) b = clamp;
                if (b < -clamp) b = -clamp;
            }
            /* Match the products in the original HIP SwiGLU. With fast
             * math the compiler can otherwise reassociate them before
             * rounding to half. These barriers emit no instructions. */
            float aw = a * weights[pair];
            asm volatile("" : "+v"(aw));
            float v = aw * b;
            asm volatile("" : "+v"(v));
            mid[pair * 2304 + f + row] = __float2half(v * (1.0f / (1.0f + expf(-a))));
        }
    }
}
} // namespace v41_iq2
#endif
