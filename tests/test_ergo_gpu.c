/* Compare the same native projections on Metal, CUDA and ROCm against a
 * scalar decode of real ggml blocks. An odd block count exercises IQ2 rows
 * which start two bytes into a 32-bit word. */
#include "../ds4_gpu.h"
#include "../ds4_ergo_gpu.h"
#include "../gguf-tools/quants.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define __device__ static
#define __constant__ const
#include "../ds4_iq2_tables_cuda.inc"
#undef __constant__
#undef __device__

static float weight_at(const uint8_t *w, uint32_t type, unsigned i) {
    if (type == 30)
        return ds4q_bf16_to_f32(((const uint16_t *)w)[i]);
    unsigned k = i % 256;
    if (type == 16) {
        w += 66 * (i / 256);
        unsigned sub = k / 32, entry = k % 32 / 8;
        uint32_t aux;
        memcpy(&aux, w + 6 + 8 * sub, 4);
        uint64_t grid = cuda_iq2xxs_grid[w[2 + 8 * sub + entry]];
        unsigned sign = cuda_ksigns_iq2xs[(aux >> (7 * entry)) & 127];
        return ds4q_f16_to_f32(*(const uint16_t *)w) * ((aux >> 28) + 0.5f) * 0.25f *
               ((grid >> (8 * (k % 8))) & 255) * ((sign >> (k % 8)) & 1 ? -1 : 1);
    }
    w += 84 * (i / 256);
    int q = (w[16 + (k / 128) * 32 + k % 32] >> (2 * ((k % 128) / 32))) & 3;
    return ds4q_f16_to_f32(*(const uint16_t *)(w + 80)) * (w[k / 16] & 15) * q -
           ds4q_f16_to_f32(*(const uint16_t *)(w + 82)) * (w[k / 16] >> 4);
}

static int check(uint32_t type, unsigned R, unsigned B) {
    enum { W = 768 };
    float src[R * W], x[B * W], out[B * R], importance[W];
    size_t stride = ds4q_row_size((ds4q_type)type, W);
    uint8_t *packed = calloc(R, stride);
    if (!packed)
        return 0;
    for (unsigned i = 0; i < R * W; i++)
        src[i] = sinf(i * 0.13f) * cosf(i * 0.067f);
    for (unsigned i = 0; i < B * W; i++) {
        x[i] = sinf(i * 0.03f);
        /* This partial token tile also checks the exponent range of the
         * activation operand in both packed expert projections. */
        if (B == 13 && i % W == W - 1) x[i] = 131072.0f;
        if (type == 30 && B > 3) {
            /* The graph stores BF16 activations in F32. An outlier above
             * FP16 range catches accidental use of FP16 tensor operands. */
            if (i % 997 == 0) x[i] = 131072.0f;
            uint16_t bits;
            ds4q_f32_to_bf16_row(&x[i], &bits, 1);
            x[i] = ds4q_bf16_to_f32(bits);
        }
    }
    for (unsigned i = 0; i < W; i++)
        importance[i] = 1;
    if (type == 30)
        ds4q_f32_to_bf16_row(src, (uint16_t *)packed, R * W);
    else {
        ds4q_quantize_init(type);
        if (ds4q_quantize_chunk(type, src, packed, 0, R, W, importance) != R * stride)
            return 0;
    }
    ds4_gpu_tensor *w = ds4_gpu_tensor_alloc(R * stride);
    ds4_gpu_tensor *input = ds4_gpu_tensor_alloc(sizeof(x)), *result = ds4_gpu_tensor_alloc(sizeof(out));
    int ok = w && input && result && ds4_gpu_tensor_write(w, 0, packed, R * stride) &&
             ds4_gpu_tensor_write(input, 0, x, sizeof(x)) &&
             ds4_gpu_ergo_project(result, w, input, type, W, R, B) &&
             ds4_gpu_tensor_read(result, 0, out, sizeof(out));
    double worst = 0;
    for (unsigned b = 0; b < B && ok; b++)
        for (unsigned r = 0; r < R; r++) {
            double dot = 0, abs_sum = 0;
            for (unsigned k = 0; k < W; k++) {
                double term = (double)weight_at(packed + r * stride, type, k) * x[b * W + k];
                dot += term;
                abs_sum += fabs(term);
            }
            double error = fabs(out[b * R + r] - dot);
            if (!isfinite(out[b * R + r]) || error > 2e-6 * (1 + abs_sum))
                ok = 0;
            if (error > worst)
                worst = error;
        }
    printf("type %u, batch %u maximum absolute error %.6g: %s\n", type, B, worst, ok ? "pass" : "FAIL");
    ds4_gpu_tensor_free(result);
    ds4_gpu_tensor_free(input);
    ds4_gpu_tensor_free(w);
    free(packed);
    return ok;
}

int main(void) {
    if (!ds4_gpu_init())
        return 1;
    int ok = check(30, 7, 3) && check(16, 7, 3) && check(10, 7, 3) && check(30, 64, 17) &&
             check(16, 11, 7) && check(10, 11, 7) && check(16, 8, 16) && check(10, 8, 16) &&
             check(16, 11, 33) && check(10, 11, 33) && check(16, 64, 17) && check(10, 64, 17) &&
             check(16, 32, 13) && check(10, 32, 13) && check(16, 128, 33) && check(10, 128, 33);
    ds4_gpu_cleanup();
    return !ok;
}
