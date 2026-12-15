/* IMMUTABLE EVALUATOR CONTRACT (Phase 2 locked) - Phase 3 workers MUST NOT edit this file. */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "ds4_ergo_gpu.h"
#include "ds4_iq2_tables_cuda.inc"
#include "metal/ergo.metal"

#define CUDA_CHECK(call)                                                                                     \
    do {                                                                                                     \
        cudaError_t err__ = (call);                                                                          \
        if (err__ != cudaSuccess) {                                                                          \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__));        \
            exit(1);                                                                                         \
        }                                                                                                    \
    } while (0)

static inline uint32_t ergo_stride_bytes(uint32_t type, uint32_t width) {
    if (type == 30)
        return width * 2u;
    if (type == 8)
        return (width / 32u) * 34u;
    if (type == 10)
        return (width / 256u) * 84u;
    if (type == 11)
        return (width / 256u) * 110u;
    if (type == 12)
        return (width / 256u) * 144u;
    if (type == 17)
        return (width / 256u) * 74u;
    if (type == 19)
        return (width / 256u) * 50u;
    if (type == 29)
        return (width / 256u) * 56u;
    return (width / 256u) * 66u;
}

static inline float cpu_f16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

static inline float cpu_bf16_round(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    float out;
    memcpy(&out, &u, 4);
    return out;
}

static inline float cpu_bf_relu2(float x) {
    if (x <= 0.0f)
        return 0.0f;
    float b = cpu_bf16_round(x);
    return cpu_bf16_round(b * b);
}

static inline int32_t bf16_ulp_diff(float a, float b) {
    uint32_t ua, ub;
    memcpy(&ua, &a, 4);
    memcpy(&ub, &b, 4);
    int32_t ia = (ua & 0x7fffffffu) == 0 ? 0
                 : ((ua & 0x80000000u) ? -(int32_t)((ua & 0x7fffffffu) >> 16) : (int32_t)(ua >> 16));
    int32_t ib = (ub & 0x7fffffffu) == 0 ? 0
                 : ((ub & 0x80000000u) ? -(int32_t)((ub & 0x7fffffffu) >> 16) : (int32_t)(ub >> 16));
    int32_t d = ia - ib;
    return d < 0 ? -d : d;
}

static uint64_t g_host_iq2xxs_grid[256];
static uint64_t g_host_iq2xs_grid[512];
static uint32_t g_host_iq1s_grid_gpu[2048];

static void cpu_ref_project(float *out, const uint8_t *w, const float *x, uint32_t type, uint32_t width,
                            uint32_t rows, bool relu2) {
    uint32_t stride = ergo_stride_bytes(type, width);
    for (uint32_t r = 0; r < rows; r++) {
        const uint8_t *row_w = w + (size_t)r * stride;
        float acc = 0.0f;
        if (type == 8) {
            uint32_t nb = width / 32u;
            for (uint32_t b = 0; b < nb; b++) {
                const uint8_t *blk = row_w + b * 34u;
                uint16_t d16;
                memcpy(&d16, blk, 2);
                float d = cpu_f16_to_f32(d16);
                const int8_t *qs = (const int8_t *)(blk + 2);
                for (uint32_t j = 0; j < 32u; j++)
                    acc += (d * (float)qs[j]) * x[b * 32u + j];
            }
        } else if (type == 12) {
            uint32_t nb = width / 256u;
            for (uint32_t b = 0; b < nb; b++) {
                const uint8_t *blk = row_w + b * 144u;
                uint16_t d16, m16;
                memcpy(&d16, blk, 2);
                memcpy(&m16, blk + 2, 2);
                float d = cpu_f16_to_f32(d16);
                float dm = cpu_f16_to_f32(m16);
                const uint8_t *sc_ptr = blk + 4;
                for (uint32_t j = 0; j < 8u; j++) {
                    uint32_t sc = j < 4 ? (sc_ptr[j] & 63u)
                                        : ((sc_ptr[j + 4] & 0xFu) | ((sc_ptr[j - 4] >> 6) << 4));
                    uint32_t mn = j < 4 ? (sc_ptr[j + 4] & 63u)
                                        : ((uint32_t)(sc_ptr[j + 4] >> 4) | ((uint32_t)(sc_ptr[j] >> 6) << 4));
                    float scale = d * (float)sc;
                    float bias = dm * (float)mn;
                    const uint8_t *qs = blk + 16 + (j >> 1) * 32u;
                    uint32_t shift = (j & 1u) * 4u;
                    for (uint32_t m = 0; m < 32u; m++) {
                        float wv = scale * (float)((qs[m] >> shift) & 15u) - bias;
                        acc += wv * x[b * 256u + j * 32u + m];
                    }
                }
            }
        } else if (type == 16) {
            uint32_t nb = width / 256u;
            for (uint32_t b = 0; b < nb; b++) {
                const uint8_t *blk = row_w + b * 66u;
                uint16_t d16;
                memcpy(&d16, blk, 2);
                float d = cpu_f16_to_f32(d16);
                for (uint32_t sub = 0; sub < 8u; sub++) {
                    const uint16_t *q = (const uint16_t *)(blk + 2 + 8u * sub);
                    uint32_t fields = q[2] | ((uint32_t)q[3] << 16);
                    float scale = d * ((fields >> 28) + 0.5f) * 0.25f;
                    for (uint32_t entry = 0; entry < 4u; entry++) {
                        uint8_t gi = blk[2 + 8u * sub + entry];
                        uint64_t grid = g_host_iq2xxs_grid[gi];
                        uint32_t s7 = (fields >> (7u * entry)) & 127u;
                        uint32_t pop = (uint32_t)__builtin_popcount(s7);
                        uint32_t signs = s7 | ((pop & 1u) << 7);
                        for (uint32_t j = 0; j < 8u; j++) {
                            float v = scale * (float)((grid >> (8u * j)) & 255u);
                            float wv = (signs & (1u << j)) ? -v : v;
                            acc += wv * x[b * 256u + sub * 32u + entry * 8u + j];
                        }
                    }
                }
            }
        } else if (type == 11) {
            uint32_t nb = width / 256u;
            for (uint32_t b = 0; b < nb; b++) {
                const uint8_t *blk = row_w + b * 110u;
                const uint8_t *hmask = blk;
                const uint8_t *qs = blk + 32;
                const uint8_t *scales = blk + 96;
                uint16_t d16;
                memcpy(&d16, blk + 108, 2);
                float d = cpu_f16_to_f32(d16);
                for (uint32_t isc = 0; isc < 16u; isc++) {
                    uint32_t sc_low = (scales[isc & 7u] >> (4u * (isc >> 3))) & 0xFu;
                    uint32_t sc_high = ((scales[8u + (isc & 3u)] >> (2u * (isc >> 2))) & 3u) << 4;
                    int32_t sc = (int32_t)(sc_low | sc_high) - 32;
                    float scale = d * (float)sc;
                    uint32_t elem_base = isc * 16u;
                    uint32_t n = elem_base / 128u;
                    uint32_t l = (elem_base % 128u) / 32u;
                    uint32_t m0 = elem_base % 32u;
                    uint32_t qshift = 2u * l;
                    uint32_t hshift = 4u * n + l;
                    for (uint32_t k = 0; k < 16u; k++) {
                        uint32_t q2 = (qs[n * 32u + m0 + k] >> qshift) & 3u;
                        int32_t hb = ((hmask[m0 + k] >> hshift) & 1u) ? 0 : 4;
                        acc += scale * (float)((int32_t)q2 - hb) * x[b * 256u + elem_base + k];
                    }
                }
            }
        } else if (type == 17) {
            uint32_t nb = width / 256u;
            for (uint32_t b = 0; b < nb; b++) {
                const uint8_t *blk = row_w + b * 74u;
                uint16_t d16;
                memcpy(&d16, blk, 2);
                float d = cpu_f16_to_f32(d16);
                for (uint32_t ib32 = 0; ib32 < 8u; ib32++) {
                    uint8_t sc_byte = blk[66u + ib32];
                    for (uint32_t sub = 0; sub < 4u; sub++) {
                        uint32_t ls = (sub >= 2u) ? (sc_byte >> 4) : (sc_byte & 0x0Fu);
                        float scale = d * (0.5f + (float)ls) * 0.25f;
                        uint16_t q2;
                        memcpy(&q2, blk + 2u + (ib32 * 4u + sub) * 2u, 2);
                        uint64_t grid = g_host_iq2xs_grid[q2 & 0x1FFu];
                        uint32_t s7 = (q2 >> 9) & 127u;
                        uint32_t signs = s7 | (((uint32_t)__builtin_popcount(s7) & 1u) << 7);
                        for (uint32_t j = 0; j < 8u; j++) {
                            float v = scale * (float)((grid >> (8u * j)) & 255u);
                            float wv = (signs & (1u << j)) ? -v : v;
                            acc += wv * x[b * 256u + ib32 * 32u + sub * 8u + j];
                        }
                    }
                }
            }
        } else if (type == 19) {
            uint32_t nb = width / 256u;
            for (uint32_t b = 0; b < nb; b++) {
                const uint8_t *blk = row_w + b * 50u;
                uint16_t d16;
                memcpy(&d16, blk, 2);
                float d = cpu_f16_to_f32(d16);
                for (uint32_t sub = 0; sub < 8u; sub++) {
                    uint16_t qh;
                    memcpy(&qh, blk + 34u + sub * 2u, 2);
                    float d1q = d * (float)(((qh >> 11) & 0x0Eu) + 1u);
                    float delta = (qh & 0x8000u) ? -1.125f : -0.875f;
                    for (uint32_t entry = 0; entry < 4u; entry++) {
                        uint32_t idx = (uint32_t)blk[2u + sub * 4u + entry] | (((uint32_t)(qh >> (3u * entry)) & 7u) << 8);
                        uint32_t g = g_host_iq1s_grid_gpu[idx];
                        for (uint32_t j = 0; j < 4u; j++) {
                            float v0 = (float)((g >> (8u * j)) & 0xFu) + delta;
                            float v1 = (float)((g >> (8u * j + 4u)) & 0xFu) + delta;
                            acc += d1q * v0 * x[b * 256u + sub * 32u + entry * 8u + j];
                            acc += d1q * v1 * x[b * 256u + sub * 32u + entry * 8u + 4u + j];
                        }
                    }
                }
            }
        } else if (type == 29) {
            uint32_t nb = width / 256u;
            for (uint32_t b = 0; b < nb; b++) {
                const uint8_t *blk = row_w + b * 56u;
                uint16_t sc[4];
                memcpy(sc, blk + 48u, 8);
                uint16_t d16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) | ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u);
                float d = cpu_f16_to_f32(d16);
                for (uint32_t lane = 0; lane < 32u; lane++) {
                    uint8_t qh_byte = blk[32u + (lane >> 1)];
                    uint32_t qhl = (lane & 1u) ? (qh_byte >> 4) : (qh_byte & 0x0Fu);
                    uint32_t idx = (uint32_t)blk[lane] | ((qhl & 7u) << 8);
                    uint32_t g = g_host_iq1s_grid_gpu[idx];
                    uint32_t sc_idx = lane >> 3;
                    uint32_t sc_shift = 6u * ((lane >> 2) & 1u) + 3u * ((lane >> 1) & 1u);
                    float scale = d * (float)(2u * ((sc[sc_idx] >> sc_shift) & 7u) + 1u);
                    float delta = (qhl & 8u) ? -1.125f : -0.875f;
                    for (uint32_t j = 0; j < 4u; j++) {
                        float v0 = (float)((g >> (8u * j)) & 0xFu) + delta;
                        float v1 = (float)((g >> (8u * j + 4u)) & 0xFu) + delta;
                        acc += scale * v0 * x[b * 256u + lane * 8u + j];
                        acc += scale * v1 * x[b * 256u + lane * 8u + 4u + j];
                    }
                }
            }
        } else if (type == 10) {
            uint32_t nb = width / 256u;
            for (uint32_t b = 0; b < nb; b++) {
                const uint8_t *blk = row_w + b * 84u;
                uint16_t d16, m16;
                memcpy(&d16, blk + 80, 2);
                memcpy(&m16, blk + 82, 2);
                float d = cpu_f16_to_f32(d16);
                float dm = cpu_f16_to_f32(m16);
                for (uint32_t lane = 0; lane < 32u; lane++) {
                    uint32_t g = lane / 2u;
                    uint32_t start = 16u + 32u * (g / 8u) + 16u * (g % 2u) + 8u * (lane % 2u);
                    uint32_t shift = 2u * ((g / 2u) % 4u);
                    float scale = d * (float)(blk[g] & 15u);
                    float bias = dm * (float)(blk[g] >> 4);
                    uint32_t l0 = (lane % 4u) * 8u;
                    uint32_t jsub = lane / 4u;
                    for (uint32_t j = 0; j < 8u; j++) {
                        float wv = scale * (float)((blk[start + j] >> shift) & 3u) - bias;
                        acc += wv * x[b * 256u + jsub * 32u + l0 + j];
                    }
                }
            }
        }
        out[r] = relu2 ? cpu_bf_relu2(acc) : acc;
    }
}

static void fill_deterministic_quant(uint8_t *buf, uint32_t type, uint32_t width, uint32_t rows, uint32_t seed) {
    uint32_t stride = ergo_stride_bytes(type, width);
    size_t total = (size_t)stride * rows;
    uint32_t rng = seed ? seed : 0x12345678u;
    for (size_t i = 0; i < total; i++) {
        rng = rng * 1664525u + 1013904223u;
        buf[i] = (uint8_t)(rng >> 24);
    }
    /* Set valid small FP16 scales so outputs stay well-conditioned */
    const uint16_t fp16_scales[4] = {0x2800u /* 0.03125 */, 0x2c00u /* 0.0625 */,
                                     0x2e00u /* 0.09375 */, 0x3000u /* 0.125 */};
    for (uint32_t r = 0; r < rows; r++) {
        uint8_t *row_w = buf + (size_t)r * stride;
        if (type == 8) {
            for (uint32_t b = 0; b < width / 32u; b++) {
                uint16_t s = fp16_scales[(r + b) & 3u];
                memcpy(row_w + b * 34u, &s, 2);
            }
        } else if (type == 12) {
            for (uint32_t b = 0; b < width / 256u; b++) {
                uint16_t s0 = fp16_scales[(r + b) & 3u];
                uint16_t s1 = fp16_scales[(r + b + 1) & 3u];
                memcpy(row_w + b * 144u, &s0, 2);
                memcpy(row_w + b * 144u + 2, &s1, 2);
            }
        } else if (type == 16) {
            for (uint32_t b = 0; b < width / 256u; b++) {
                uint16_t s = fp16_scales[(r + b) & 3u];
                memcpy(row_w + b * 66u, &s, 2);
            }
        } else if (type == 11) {
            for (uint32_t b = 0; b < width / 256u; b++) {
                uint16_t s = fp16_scales[(r + b) & 3u];
                memcpy(row_w + b * 110u + 108u, &s, 2);
            }
        } else if (type == 17) {
            for (uint32_t b = 0; b < width / 256u; b++) {
                uint16_t s = fp16_scales[(r + b) & 3u];
                memcpy(row_w + b * 74u, &s, 2);
            }
        } else if (type == 19) {
            for (uint32_t b = 0; b < width / 256u; b++) {
                uint16_t s = fp16_scales[(r + b) & 3u];
                memcpy(row_w + b * 50u, &s, 2);
            }
        } else if (type == 29) {
            for (uint32_t b = 0; b < width / 256u; b++) {
                uint16_t s = fp16_scales[(r + b) & 3u];
                uint16_t sc[4];
                memcpy(sc, row_w + b * 56u + 48u, 8);
                sc[0] = (sc[0] & 0x0FFFu) | (uint16_t)((s & 0x000Fu) << 12);
                sc[1] = (sc[1] & 0x0FFFu) | (uint16_t)((s & 0x00F0u) << 8);
                sc[2] = (sc[2] & 0x0FFFu) | (uint16_t)((s & 0x0F00u) << 4);
                sc[3] = (sc[3] & 0x0FFFu) | (uint16_t)(s & 0xF000u);
                memcpy(row_w + b * 56u + 48u, sc, 8);
            }
        } else if (type == 10) {
            for (uint32_t b = 0; b < width / 256u; b++) {
                uint16_t s0 = fp16_scales[(r + b) & 3u];
                uint16_t s1 = fp16_scales[(r + b + 1) & 3u];
                memcpy(row_w + b * 84u + 80, &s0, 2);
                memcpy(row_w + b * 84u + 82, &s1, 2);
            }
        }
    }
}

template <unsigned TYPE, bool RELU2>
static bool verify_type(const char *name) {
    const uint32_t width = 512, rows = 32, count = 4;
    const uint32_t stride = ergo_stride_bytes(TYPE, width);
    const size_t w_bytes = (size_t)stride * rows;
    const size_t x_bytes = (size_t)width * sizeof(float);
    const size_t y_bytes = (size_t)rows * sizeof(float);

    uint8_t *h_w = (uint8_t *)malloc(w_bytes * count);
    float *h_x = (float *)malloc(x_bytes * count);
    float *h_ref = (float *)malloc(y_bytes * count);
    float *h_1r = (float *)malloc(y_bytes * count);
    float *h_4r = (float *)malloc(y_bytes * count);

    for (uint32_t c = 0; c < count; c++) {
        fill_deterministic_quant(h_w + c * w_bytes, TYPE, width, rows, 1000u + c * 97u + TYPE);
        for (uint32_t i = 0; i < width; i++)
            h_x[c * width + i] = 0.01f * (float)(((int)((i * 17 + c * 31) % 41)) - 20);
        cpu_ref_project(h_ref + c * rows, h_w + c * w_bytes, h_x + c * width, TYPE, width, rows, RELU2);
    }

    uint8_t *d_w = nullptr;
    float *d_x = nullptr, *d_1r = nullptr, *d_4r = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, w_bytes * count));
    CUDA_CHECK(cudaMalloc(&d_x, x_bytes * count));
    CUDA_CHECK(cudaMalloc(&d_1r, y_bytes * count));
    CUDA_CHECK(cudaMalloc(&d_4r, y_bytes * count));
    CUDA_CHECK(cudaMemcpy(d_w, h_w, w_bytes * count, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x, x_bytes * count, cudaMemcpyHostToDevice));

    /* Single 1r vs 4r vs CPU */
    if (RELU2)
        kernel_ergo_project_t_act<TYPE, true><<<(rows + 7) / 8, 256>>>(d_1r, d_w, d_x, width, rows, stride);
    else
        kernel_ergo_project_t<TYPE><<<(rows + 7) / 8, 256>>>(d_1r, d_w, d_x, width, rows, stride);
    kernel_ergo_project_b1_4r<TYPE, RELU2><<<(rows + 31) / 32, 256>>>(d_4r, d_w, d_x, width, rows, stride);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_1r, d_1r, y_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_4r, d_4r, y_bytes, cudaMemcpyDeviceToHost));

    double max_diff_single = 0.0;
    int bit_mismatch_single = 0;
    bool single_ok = true;
    for (uint32_t r = 0; r < rows; r++) {
        double diff = fabs((double)h_1r[r] - (double)h_ref[r]);
        if (diff > max_diff_single)
            max_diff_single = diff;
        if (RELU2) {
            if (!(diff <= 1e-4 || bf16_ulp_diff(h_1r[r], h_ref[r]) <= 4))
                single_ok = false;
        } else if (diff > 1e-4) {
            single_ok = false;
        }
        if (memcmp(&h_1r[r], &h_4r[r], sizeof(float)) != 0)
            bit_mismatch_single++;
    }

    /* Multi_b1 1r vs 4r vs CPU */
    ergo_multi_b1_ptrs p1 = {}, p4 = {};
    for (uint32_t c = 0; c < count; c++) {
        p1.out[c] = d_1r + c * rows;
        p4.out[c] = d_4r + c * rows;
        p1.w[c] = p4.w[c] = d_w + c * w_bytes;
        p1.x[c] = p4.x[c] = d_x + c * width;
    }
    kernel_ergo_project_multi_b1_1r<TYPE, RELU2><<<dim3((rows + 7) / 8, count), 256>>>(p1, width, rows, stride);
    kernel_ergo_project_multi_b1_4r<TYPE, RELU2><<<dim3((rows + 31) / 32, count), 256>>>(p4, width, rows, stride);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_1r, d_1r, y_bytes * count, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_4r, d_4r, y_bytes * count, cudaMemcpyDeviceToHost));

    double max_diff_multi = 0.0;
    int bit_mismatch_multi = 0;
    bool multi_ok = true;
    for (uint32_t i = 0; i < count * rows; i++) {
        double diff = fabs((double)h_1r[i] - (double)h_ref[i]);
        if (diff > max_diff_multi)
            max_diff_multi = diff;
        if (RELU2) {
            if (!(diff <= 1e-4 || bf16_ulp_diff(h_1r[i], h_ref[i]) <= 4))
                multi_ok = false;
        } else if (diff > 1e-4) {
            multi_ok = false;
        }
        if (memcmp(&h_1r[i], &h_4r[i], sizeof(float)) != 0)
            bit_mismatch_multi++;
    }

    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_1r);
    cudaFree(d_4r);
    free(h_w);
    free(h_x);
    free(h_ref);
    free(h_1r);
    free(h_4r);

    bool ok = (single_ok && multi_ok && bit_mismatch_single == 0 && bit_mismatch_multi == 0);
    printf("  [PARITY] %-10s relu2=%d : single_diff=%.2e multi_diff=%.2e 1r_vs_4r_bit_err=(%d,%d) %s\n",
           name, (int)RELU2, max_diff_single, max_diff_multi, bit_mismatch_single, bit_mismatch_multi,
           ok ? "PASS" : "FAIL");
    return ok;
}

static bool run_correctness_gate(void) {
    printf("=== Local Correctness & 1r/4r Bit-Parity Gate ===\n");
    CUDA_CHECK(cudaMemcpyFromSymbol(g_host_iq2xxs_grid, cuda_iq2xxs_grid, sizeof(g_host_iq2xxs_grid)));
    CUDA_CHECK(cudaMemcpyFromSymbol(g_host_iq2xs_grid, cuda_iq2xs_grid, sizeof(g_host_iq2xs_grid)));
    CUDA_CHECK(cudaMemcpyFromSymbol(g_host_iq1s_grid_gpu, cuda_iq1s_grid_gpu, sizeof(g_host_iq1s_grid_gpu)));
    bool ok = true;
    ok &= verify_type<8, false>("Q8_0");
    ok &= verify_type<8, true>("Q8_0");
    ok &= verify_type<12, false>("Q4_K");
    ok &= verify_type<12, true>("Q4_K");
    ok &= verify_type<11, false>("Q3_K");
    ok &= verify_type<11, true>("Q3_K");
    ok &= verify_type<16, false>("IQ2_XXS");
    ok &= verify_type<16, true>("IQ2_XXS");
    ok &= verify_type<17, false>("IQ2_XS");
    ok &= verify_type<17, true>("IQ2_XS");
    ok &= verify_type<10, false>("Q2_K");
    ok &= verify_type<10, true>("Q2_K");
    ok &= verify_type<19, false>("IQ1_S");
    ok &= verify_type<19, true>("IQ1_S");
    ok &= verify_type<29, false>("IQ1_M");
    ok &= verify_type<29, true>("IQ1_M");
    if (!ok)
        fprintf(stderr, "ERROR: Correctness / parity gate FAILED!\n");
    return ok;
}

struct bench_result {
    const char *name;
    double us;
    double gbps;
    uint32_t mult;
    double weighted_ms;
};

template <typename Fn>
static bench_result run_bench(const char *name, uint64_t bytes_moved, uint32_t mult, Fn launch) {
    const int WARMUP = 10, ITERS = 50;
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    for (int i = 0; i < WARMUP; i++)
        launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(ev0, 0));
    for (int i = 0; i < ITERS; i++)
        launch();
    CUDA_CHECK(cudaEventRecord(ev1, 0));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventSynchronize(ev1));

    float total_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, ev0, ev1));
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);

    double us = ((double)total_ms * 1000.0) / (double)ITERS;
    double gbps = us > 0.0 ? ((double)bytes_moved / (us * 1e3)) : 0.0;
    double weighted_ms = (us * (double)mult) / 1000.0;
    printf("  %-28s : %8.2f us  | %7.1f GB/s | x%-3u = %6.3f ms/tok\n",
           name, us, gbps, mult, weighted_ms);
    return bench_result{name, us, gbps, mult, weighted_ms};
}

int main(void) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    if (!run_correctness_gate())
        return 1;

    /* Allocate reusable device buffers sized for the largest Ergo b=1 decode shapes */
    const uint64_t max_w_bytes = (uint64_t)262144u * ergo_stride_bytes(8, 8192); /* ~2.12 GiB for LM head */
    const uint32_t max_dim = 32768u;
    const uint32_t max_rows = 262144u;
    uint8_t *d_w = nullptr;
    float *d_x = nullptr, *d_y = nullptr, *d_state = nullptr, *d_norm = nullptr, *d_branch = nullptr;
    float *d_w0 = nullptr, *d_w1 = nullptr, *d_w2 = nullptr, *d_routes = nullptr, *d_shared = nullptr;
    float *d_prob = nullptr, *d_kv = nullptr, *d_q = nullptr, *d_scratch = nullptr;
    uint32_t *d_route_exps = nullptr;

    CUDA_CHECK(cudaMalloc(&d_w, max_w_bytes));
    CUDA_CHECK(cudaMemset(d_w, 0x11, max_w_bytes));
    CUDA_CHECK(cudaMalloc(&d_x, max_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, max_rows * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_state, 8192u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_norm, 8192u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_branch, 8192u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w0, 8192u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w1, 8192u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w2, 8192u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_routes, 8u * 8192u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_shared, 8192u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_prob, 8u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_route_exps, 8u * sizeof(uint32_t)));
    uint32_t h_exps[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    CUDA_CHECK(cudaMemcpy(d_route_exps, h_exps, sizeof(h_exps), cudaMemcpyHostToDevice));
    /* KV cache: cap=512, kv_heads=8, head_dim=128, K+V = 2 * 512 * 8 * 128 floats */
    CUDA_CHECK(cudaMalloc(&d_kv, 2ull * 512u * 8u * 128u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, 64u * 128u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, 64u * 16u * 132u * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_x, 0, max_dim * sizeof(float)));

    printf("\n=== Ergo Phase 2 Blackwell Kernel Microbenchmark (b=1 decode, N=50) ===\n");
    bench_result res[32];
    int nr = 0;

    /* 1. Q8_0 Attention QKV (8192 -> 10240, x64) */
    {
        uint32_t s = ergo_stride_bytes(8, 8192);
        res[nr++] = run_bench("q8_0_attn_qkv", (uint64_t)10240 * s + 8192 * 4, 64, [&]() {
            kernel_ergo_project_b1_4r<8, false><<<(10240u + 31u) / 32u, 256>>>(d_y, d_w, d_x, 8192, 10240, s);
        });
    }
    /* 2. Q8_0 Attention O (8192 -> 8192, x64) */
    {
        uint32_t s = ergo_stride_bytes(8, 8192);
        res[nr++] = run_bench("q8_0_attn_o", (uint64_t)8192 * s + 8192 * 4, 64, [&]() {
            kernel_ergo_project_b1_4r<8, false><<<8192u / 32u, 256>>>(d_y, d_w, d_x, 8192, 8192, s);
        });
    }
    /* 3. Q8_0 L0 dense up+relu2 (8192 -> 32768, x1) */
    {
        uint32_t s = ergo_stride_bytes(8, 8192);
        res[nr++] = run_bench("q8_0_l0_dense_up", (uint64_t)32768 * s + 8192 * 4, 1, [&]() {
            kernel_ergo_project_b1_4r<8, true><<<32768u / 32u, 256>>>(d_y, d_w, d_x, 8192, 32768, s);
        });
    }
    /* 4. Q8_0 L0 dense down (32768 -> 8192, x1) */
    {
        uint32_t s = ergo_stride_bytes(8, 32768);
        res[nr++] = run_bench("q8_0_l0_dense_down", (uint64_t)8192 * s + 32768 * 4, 1, [&]() {
            kernel_ergo_project_b1_4r<8, false><<<8192u / 32u, 256>>>(d_y, d_w, d_x, 32768, 8192, s);
        });
    }
    /* 5. Q8_0 LM Head (8192 -> 262144, x1) */
    {
        uint32_t s = ergo_stride_bytes(8, 8192);
        res[nr++] = run_bench("q8_0_lm_head", (uint64_t)262144 * s + 8192 * 4, 1, [&]() {
            kernel_ergo_project_b1_4r<8, false><<<262144u / 32u, 256>>>(d_y, d_w, d_x, 8192, 262144, s);
        });
    }
    /* 6. Q4_K Shared up+relu2 (8192 -> 8192, x63) */
    {
        uint32_t s = ergo_stride_bytes(12, 8192);
        res[nr++] = run_bench("q4_k_shared_up", (uint64_t)8192 * s + 8192 * 4, 63, [&]() {
            kernel_ergo_project_b1_4r<12, true><<<8192u / 32u, 256>>>(d_y, d_w, d_x, 8192, 8192, s);
        });
    }
    /* 7. Q4_K Shared down (8192 -> 8192, x63) */
    {
        uint32_t s = ergo_stride_bytes(12, 8192);
        res[nr++] = run_bench("q4_k_shared_down", (uint64_t)8192 * s + 8192 * 4, 63, [&]() {
            kernel_ergo_project_b1_4r<12, false><<<8192u / 32u, 256>>>(d_y, d_w, d_x, 8192, 8192, s);
        });
    }
    /* 8. IQ2_XXS Routed multi_b1 up+relu2 (8192 -> 4096, count=6, x63) */
    {
        uint32_t s = ergo_stride_bytes(16, 8192);
        ergo_multi_b1_ptrs ptrs = {};
        uint64_t exp_bytes = (uint64_t)4096 * s;
        for (uint32_t c = 0; c < 6; c++) {
            ptrs.out[c] = d_y + c * 4096u;
            ptrs.w[c] = d_w + c * exp_bytes;
            ptrs.x[c] = d_x;
        }
        res[nr++] = run_bench("iq2_xxs_routed_up_c6", 6ull * exp_bytes + 8192 * 4, 63, [&]() {
            kernel_ergo_project_multi_b1_4r<16, true><<<dim3(4096u / 32u, 6u), 256>>>(ptrs, 8192, 4096, s);
        });
    }
    /* 9. IQ2_XXS Routed multi_b1 down (4096 -> 8192, count=6, x56) */
    {
        uint32_t s = ergo_stride_bytes(16, 4096);
        ergo_multi_b1_ptrs ptrs = {};
        uint64_t exp_bytes = (uint64_t)8192 * s;
        for (uint32_t c = 0; c < 6; c++) {
            ptrs.out[c] = d_routes + c * 8192u;
            ptrs.w[c] = d_w + c * exp_bytes;
            ptrs.x[c] = d_x + c * 4096u;
        }
        res[nr++] = run_bench("iq2_xxs_routed_dn_c6", 6ull * (exp_bytes + 4096 * 4), 56, [&]() {
            kernel_ergo_project_multi_b1_4r<16, false><<<dim3(8192u / 32u, 6u), 256>>>(ptrs, 4096, 8192, s);
        });
    }
    /* 10. Q2_K Edge routed multi_b1 down (4096 -> 8192, count=6, x7) */
    {
        uint32_t s = ergo_stride_bytes(10, 4096);
        ergo_multi_b1_ptrs ptrs = {};
        uint64_t exp_bytes = (uint64_t)8192 * s;
        for (uint32_t c = 0; c < 6; c++) {
            ptrs.out[c] = d_routes + c * 8192u;
            ptrs.w[c] = d_w + c * exp_bytes;
            ptrs.x[c] = d_x + c * 4096u;
        }
        res[nr++] = run_bench("q2_k_routed_dn_c6", 6ull * (exp_bytes + 4096 * 4), 7, [&]() {
            kernel_ergo_project_multi_b1_4r<10, false><<<dim3(8192u / 32u, 6u), 256>>>(ptrs, 4096, 8192, s);
        });
    }
    /* 10b. Q3_K Routed multi_b1 up+relu2 (8192 -> 4096, count=6, x0) */
    {
        uint32_t s = ergo_stride_bytes(11, 8192);
        ergo_multi_b1_ptrs ptrs = {};
        uint64_t exp_bytes = (uint64_t)4096 * s;
        for (uint32_t c = 0; c < 6; c++) {
            ptrs.out[c] = d_y + c * 4096u;
            ptrs.w[c] = d_w + c * exp_bytes;
            ptrs.x[c] = d_x;
        }
        res[nr++] = run_bench("q3_k_routed_up_c6", 6ull * exp_bytes + 8192 * 4, 0, [&]() {
            kernel_ergo_project_multi_b1_4r<11, true><<<dim3(4096u / 32u, 6u), 256>>>(ptrs, 8192, 4096, s);
        });
    }
    /* 10c. IQ2_XS Routed multi_b1 up+relu2 (8192 -> 4096, count=6, x0) */
    {
        uint32_t s = ergo_stride_bytes(17, 8192);
        ergo_multi_b1_ptrs ptrs = {};
        uint64_t exp_bytes = (uint64_t)4096 * s;
        for (uint32_t c = 0; c < 6; c++) {
            ptrs.out[c] = d_y + c * 4096u;
            ptrs.w[c] = d_w + c * exp_bytes;
            ptrs.x[c] = d_x;
        }
        res[nr++] = run_bench("iq2_xs_routed_up_c6", 6ull * exp_bytes + 8192 * 4, 0, [&]() {
            kernel_ergo_project_multi_b1_4r<17, true><<<dim3(4096u / 32u, 6u), 256>>>(ptrs, 8192, 4096, s);
        });
    }
    /* 10d. IQ1_S Routed multi_b1 up+relu2 (8192 -> 4096, count=6, x0) */
    {
        uint32_t s = ergo_stride_bytes(19, 8192);
        ergo_multi_b1_ptrs ptrs = {};
        uint64_t exp_bytes = (uint64_t)4096 * s;
        for (uint32_t c = 0; c < 6; c++) {
            ptrs.out[c] = d_y + c * 4096u;
            ptrs.w[c] = d_w + c * exp_bytes;
            ptrs.x[c] = d_x;
        }
        res[nr++] = run_bench("iq1_s_routed_up_c6", 6ull * exp_bytes + 8192 * 4, 0, [&]() {
            kernel_ergo_project_multi_b1_4r<19, true><<<dim3(4096u / 32u, 6u), 256>>>(ptrs, 8192, 4096, s);
        });
    }
    /* 10e. IQ1_M Routed multi_b1 up+relu2 (8192 -> 4096, count=6, x0) */
    {
        uint32_t s = ergo_stride_bytes(29, 8192);
        ergo_multi_b1_ptrs ptrs = {};
        uint64_t exp_bytes = (uint64_t)4096 * s;
        for (uint32_t c = 0; c < 6; c++) {
            ptrs.out[c] = d_y + c * 4096u;
            ptrs.w[c] = d_w + c * exp_bytes;
            ptrs.x[c] = d_x;
        }
        res[nr++] = run_bench("iq1_m_routed_up_c6", 6ull * exp_bytes + 8192 * 4, 0, [&]() {
            kernel_ergo_project_multi_b1_4r<29, true><<<dim3(4096u / 32u, 6u), 256>>>(ptrs, 8192, 4096, s);
        });
    }
    /* 11. BF16 Router (8192 -> 256, x63) */
    {
        uint32_t s = ergo_stride_bytes(30, 8192);
        res[nr++] = run_bench("bf16_router", (uint64_t)256 * s + 8192 * 4, 63, [&]() {
            kernel_ergo_project_t<30><<<256u / 8u, 256>>>(d_y, d_w, d_x, 8192, 256, s);
        });
    }
    /* 12. ERGO_MIX_NORM (dim=8192, x65) */
    res[nr++] = run_bench("ergo_mix_norm", 6ull * 8192 * 4, 65, [&]() {
        kernel_ergo_mix_norm_fast<<<1, 512>>>(d_state, d_norm, d_branch, d_w0, d_w1, d_w2, 8192, 1e-6f);
    });
    /* 13. ERGO_ROUTE_BATCH_B1 (used=8, dim=8192, x63) */
    res[nr++] = run_bench("ergo_route_batch_b1", 8ull * 2ull * 8192 * 4, 63, [&]() {
        kernel_ergo_route_batch_b1<<<8, 512>>>(d_routes, d_w0, d_prob, d_route_exps, 8192, 8, 1e-6f);
    });
    /* 14. ERGO_SUM_MIX_NORM_B1 (used=8, dim=8192, x63) */
    res[nr++] = run_bench("ergo_sum_mix_norm_b1", (8ull + 5ull) * 8192 * 4, 63, [&]() {
        kernel_ergo_sum_mix_norm_b1<<<1, 512>>>(d_state, d_norm, d_routes, d_shared, d_w0, d_w1, d_w2, 8192, 8,
                                                1e-6f);
    });
    /* 15. ERGO_ATTN split-K GQA (64 heads, 8 kv_heads, head_dim=128, len=512, x64) */
    {
        ds4_ergo_args ap = {};
        ap.op = ERGO_ATTN;
        ap.dim = 8192;
        ap.rows = 64;
        ap.heads = 64;
        ap.kv_heads = 8;
        ap.head_dim = 128;
        ap.pos = 511;
        ap.cap = 512;
        ap.window = 0;
        const uint32_t splits = (512u + 31u) / 32u;
        const uint32_t group = 64u / 8u;
        uint64_t bytes = 2ull * 512u * 8u * 128u * 4u + 64ull * 128u * 4u;
        res[nr++] = run_bench("ergo_attn_split_gqa_512", bytes, 64, [&]() {
            kernel_ergo_attn_split_gqa<<<dim3(8, splits), group * 32u>>>(ap, d_scratch, d_kv, d_q, splits);
            kernel_ergo_attn_reduce<<<64, 32>>>(ap, d_y, d_scratch, splits);
        });
    }

    double composite = 0.0;
    for (int i = 0; i < nr; i++)
        composite += res[i].weighted_ms;
    printf("\nComposite Compute Score (lower_is_better): %.3f ms/tok (%.1f tok/s compute ceiling)\n",
           composite, composite > 0.0 ? 1000.0 / composite : 0.0);

    printf("BENCH_JSON: {\"device\":\"%s\",\"sm\":\"%d%d\",\"composite_compute_ms_per_tok\":%.4f",
           prop.name, prop.major, prop.minor, composite);
    for (int i = 0; i < nr; i++) {
        printf(",\"%s_us\":%.3f,\"%s_gbps\":%.2f",
               res[i].name, res[i].us, res[i].name, res[i].gbps);
    }
    printf("}\n");

    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_state);
    cudaFree(d_norm);
    cudaFree(d_branch);
    cudaFree(d_w0);
    cudaFree(d_w1);
    cudaFree(d_w2);
    cudaFree(d_routes);
    cudaFree(d_shared);
    cudaFree(d_prob);
    cudaFree(d_route_exps);
    cudaFree(d_kv);
    cudaFree(d_q);
    cudaFree(d_scratch);
    return 0;
}
