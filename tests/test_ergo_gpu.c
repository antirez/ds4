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

static int check_width(uint32_t type, unsigned R, unsigned B, unsigned W) {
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
#ifdef __APPLE__
    /* Compare the BF16 token tile and its tail with scalar projections.
     * For IQ2, two tokens take the scalar path and one takes the cached GEMV. */
    if ((type == 30 && R == 7 && B == 7) || (type == 16 && B == 2)) {
        float single[R];
        for (unsigned b = 0; b < B && ok; b++) {
            ds4_gpu_tensor *row = ds4_gpu_tensor_view(input, (uint64_t)b * W * sizeof(float), W * sizeof(float));
            ok = row && ds4_gpu_ergo_project(result, w, row, type, W, R, 1) &&
                 ds4_gpu_tensor_read(result, 0, single, sizeof(single)) &&
                 !memcmp(single, out + b * R, sizeof(single));
            ds4_gpu_tensor_free(row);
        }
    }
#endif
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

static int check(uint32_t type, unsigned R, unsigned B) {
    return check_width(type, R, B, 768);
}

static int check_router(unsigned n, unsigned k) {
    enum { B = 5 };
    float logits[B * n], bias[n];
    ds4_ergo_choice got[B * k];
    for (unsigned i = 0; i < n; i++) {
        bias[i] = (i % 2) ? -0x1.2p-23f : 0;
        for (unsigned r = 0; r < B; r++)
            logits[r * n + i] = 4.f * ((i + 7 * r) % n) / n - 2.f;
        logits[2 * n + i] = -12;
        logits[3 * n + i] = 0;
    }
    /* GPU and CPU sigmoid can disagree on the order of this pair. */
    logits[2 * n] = -0x1.cabd50p0f;
    logits[2 * n + 1] = -0x1.cabd3cp0f;
    logits[4 * n + 1] = NAN;
    const ds4_ergo_args p = {.op = ERGO_ROUTER, .dim = n, .rows = B, .used = k};
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(sizeof(logits)), *b = ds4_gpu_tensor_alloc(sizeof(bias));
    ds4_gpu_tensor *selected = ds4_gpu_tensor_alloc(sizeof(got));
    int ok = x && b && selected && ds4_gpu_tensor_write(x, 0, logits, sizeof(logits)) &&
             ds4_gpu_tensor_write(b, 0, bias, sizeof(bias)) &&
             ds4_gpu_ergo_rows(&p, selected, NULL, x, b, NULL, NULL) &&
             ds4_gpu_tensor_read(selected, 0, got, sizeof(got));
    for (unsigned r = 0; r < 2 && ok; r++) {
        float rank[n];
        for (unsigned i = 0; i < n; i++)
            rank[i] = 1.f / (1.f + expf(-logits[r * n + i])) + bias[i];
        for (unsigned j = 0; j < k; j++) {
            unsigned best = 0;
            for (unsigned i = 1; i < n; i++)
                if (rank[i] > rank[best])
                    best = i;
            rank[best] = -INFINITY;
            if (got[r * k + j].expert != (int)best || got[r * k + j].logit != logits[r * n + best])
                ok = 0;
        }
    }
    for (unsigned r = 2; r < B && ok; r++)
        ok = got[r * k].expert < 0;
    printf("router top %u of %u: %s\n", k, n, ok ? "pass" : "FAIL");
    ds4_gpu_tensor_free(selected);
    ds4_gpu_tensor_free(b);
    ds4_gpu_tensor_free(x);
    return ok;
}

/* Decode and the first token of a two-token prefill see the same KV history.
 * An odd number of visible positions also exercises a partial attention tile. */
static int check_attention(unsigned pos, unsigned window) {
    enum { CAP = 99, HEADS = 4, KV_HEADS = 2, D = 128 };
    uint16_t cache[2 * CAP * KV_HEADS * D];
    float q[2 * HEADS * D], decode[HEADS * D], prefill[2 * HEADS * D];
    for (unsigned i = 0; i < sizeof(cache) / sizeof(*cache); i++) {
        float v = sinf(i * 0.013f) - cosf(i * 0.07f);
        ds4q_f32_to_bf16_row(&v, &cache[i], 1);
    }
    for (unsigned i = 0; i < 2 * HEADS * D; i++)
        q[i] = sinf(i * 0.09f);
    ds4_gpu_tensor *kv = ds4_gpu_tensor_alloc(sizeof(cache)), *x = ds4_gpu_tensor_alloc(sizeof(q));
    ds4_gpu_tensor *y = ds4_gpu_tensor_alloc(sizeof(prefill));
    ds4_ergo_args p = {.op = ERGO_ATTN, .dim = HEADS * D, .rows = HEADS, .heads = HEADS,
                       .kv_heads = KV_HEADS, .head_dim = D, .pos = pos, .cap = CAP, .window = window};
    int ok = kv && x && y && ds4_gpu_tensor_write(kv, 0, cache, sizeof(cache)) &&
             ds4_gpu_tensor_write(x, 0, q, sizeof(q)) && ds4_gpu_ergo_rows(&p, y, kv, x, NULL, NULL, NULL) &&
             ds4_gpu_tensor_read(y, 0, decode, sizeof(decode));
    p.rows = 2 * HEADS;
    ok = ok && ds4_gpu_ergo_rows(&p, y, kv, x, NULL, NULL, NULL) &&
         ds4_gpu_tensor_read(y, 0, prefill, sizeof(prefill)) && !memcmp(decode, prefill, sizeof(decode));
    printf("attention decode at position %u, window %u: %s\n", pos, window, ok ? "pass" : "FAIL");
    ds4_gpu_tensor_free(y);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(kv);
    return ok;
}

int main(void) {
    if (!ds4_gpu_init())
        return 1;
    int ok = check(30, 7, 3) && check(16, 7, 3) && check(10, 7, 3) && check(30, 7, 7) && check(30, 64, 17) &&
             check(16, 8, 4) && check(10, 8, 4) && check(16, 11, 7) && check(10, 11, 7) &&
             check(16, 8, 16) && check(10, 8, 16) &&
             check(16, 11, 33) && check(10, 11, 33) && check(16, 64, 17) && check(10, 64, 17) &&
             check(16, 32, 13) && check(10, 32, 13) && check(16, 128, 33) && check(10, 128, 33);
    ok = ok && check_width(16, 32, 2, 17 * 256);
    ok = ok && check_router(256, 8) && check_router(273, 37) && check_router(5, 5) && check_router(2, 1);
    ok = ok && check_attention(68, 0) && check_attention(147, 65);
    ds4_gpu_cleanup();
    return !ok;
}
