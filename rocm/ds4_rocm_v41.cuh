/* gfx1151 specializations for DeepSeek V4.1. Adapted from Donato
 * Capitella's work in kyuz0/ds4. Included by ds4_deepseek41_cuda.cuh.
 *
 * One wave owns one output channel. Reuse each weight across four tokens
 * while keeping the scalar kernel's column order and reduction per token. */
template<unsigned TT, unsigned WAVES, unsigned SEG>
__global__ static void v41_f16_sharedx_token_reuse(
        float *out, const __half *weight, const float *input,
        uint32_t in_dim, uint32_t out_dim, uint32_t rows) {
    extern __shared__ float tile[];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t row = blockIdx.x * WAVES + wave;
    const uint32_t token0 = blockIdx.y * TT;
    float acc[TT] = {};
    const __half *wr = row < out_dim ? weight + (uint64_t)row * in_dim : NULL;

    for (uint32_t base = 0; base < in_dim; base += SEG) {
        const uint32_t remaining = in_dim - base;
        const uint32_t valid = remaining < SEG ? remaining : SEG;
        for (uint32_t j = tid; j < TT * SEG; j += WAVES * 32u) {
            const uint32_t token = j / SEG;
            const uint32_t offset = j - token * SEG;
            tile[j] = token0 + token < rows && offset < valid ?
                input[(uint64_t)(token0 + token) * in_dim + base + offset] : 0.0f;
        }
        __syncthreads();
        if (row < out_dim) {
            for (uint32_t offset = lane; offset < valid; offset += 32u) {
                const float w = __half2float(wr[base + offset]);
#pragma unroll
                for (uint32_t token = 0; token < TT; token++) {
                    if (token0 + token < rows)
                        acc[token] += w * tile[token * SEG + offset];
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (uint32_t token = 0; token < TT; token++) {
        const float total = warp_sum_f32(acc[token]);
        if (row < out_dim && token0 + token < rows && lane == 0u)
            out[(uint64_t)(token0 + token) * out_dim + row] = total;
    }
}

template<unsigned TT, unsigned SEG>
static void v41_launch_f16_sharedx_token_reuse(
        float *out, const __half *weight, const float *input,
        uint32_t in_dim, uint32_t out_dim, uint32_t rows) {
    const uint32_t waves = 16u;
    const dim3 grid((out_dim + waves - 1u) / waves,
                    (rows + TT - 1u) / TT, 1u);
    v41_f16_sharedx_token_reuse<TT, 16u, SEG>
        <<<grid, waves * 32u, TT * SEG * sizeof(float)>>>(
            out, weight, input, in_dim, out_dim, rows);
}

/* The large Engram projection is bandwidth bound during verification.
 * Let the whole draft share one read of the weights. Keep the unrounded
 * F32 inputs, since Engram scales can exceed the range of F16. */
template<unsigned ROWS, unsigned WAVES, unsigned SEG>
__global__ static void v41_engram_reuse(float *out, const __half *w, const float *x) {
    constexpr unsigned K = 6144, N = 25600;
    static_assert(K % SEG == 0 && SEG % 256 == 0 && N % WAVES == 0, "partial Engram tile");
    const unsigned tid = threadIdx.x, lane = tid & 31u;
    const unsigned row = blockIdx.x * WAVES + (tid >> 5u);
    __shared__ float tile[ROWS][SEG];
    float acc[ROWS] = {};
    for (unsigned base = 0; base < K; base += SEG) {
        for (unsigned j = tid; j < ROWS * SEG; j += WAVES * 32u)
            tile[j / SEG][j % SEG] = x[(j / SEG) * K + base + j % SEG];
        __syncthreads();
        /* Match the scalar path's eight consecutive FMAs per lane. */
        for (unsigned group = 0; group < SEG; group += 256u) {
#pragma unroll
            for (unsigned t = 0; t < ROWS; t++) {
#pragma unroll
                for (unsigned i = 0; i < 8; i++) {
                    const unsigned k = group + lane + i * 32u;
                    acc[t] += __half2float(w[row * K + base + k]) * tile[t][k];
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned t = 0; t < ROWS; t++) {
        const float total = warp_sum_f32(acc[t]);
        if (!lane) out[t * N + row] = total;
    }
}

static void v41_engram_projection(float *out, const __half *w, const float *x, uint32_t rows) {
    switch (rows) {
    case 2: v41_engram_reuse<2, 2,  768><<<12800,  64>>>(out, w, x); break;
    case 3: v41_engram_reuse<3, 4, 1024><<< 6400, 128>>>(out, w, x); break;
    case 4: v41_engram_reuse<4, 8, 1024><<< 3200, 256>>>(out, w, x); break;
    case 5: v41_engram_reuse<5, 4, 1024><<< 6400, 128>>>(out, w, x); break;
    case 6: v41_engram_reuse<6, 4,  512><<< 6400, 128>>>(out, w, x); break;
    }
}

/* Query-A and KV share a single copy of the input quantized by the normal
 * decode kernel. Each lane handles five Q8 blocks of an output channel.
 * Preserve the reduction order of both the scalar and verification paths. */
template<unsigned ROWS>
__global__ static void v41_query_kv_q8(float *q, float *kv, const unsigned char *qw,
                                       const unsigned char *kw, const int8_t *x, const float *xs) {
    /* The scalar kernel fuses accumulation. The batched one rounds
     * each product before reducing its 256-thread tree. */
#pragma clang fp reassociate(off) contract(off)
    constexpr unsigned K = 5120, NQ = 1280, NK = 512;
    const unsigned lane = threadIdx.x & 31u;
    const unsigned channel = (blockIdx.x * blockDim.x + threadIdx.x) >> 5u;
    const bool is_kv = channel >= NQ;
    const unsigned row = is_kv ? channel - NQ : channel;
    const unsigned char *w = (is_kv ? kw : qw) + row * (K / 32u * 34u);
    float acc[ROWS] = {}, part[ROWS][5];
#pragma unroll
    for (unsigned j = 0; j < 5; j++) {
        const unsigned b = lane + j * 32;
        const unsigned char *block = w + b * 34u;
        const float scale = __half2float(*(const __half *)block);
#pragma unroll
        for (unsigned t = 0; t < ROWS; t++) {
            const unsigned i = t * 160 + b;
            const int dot = dot_i8x32_dp4a((const int8_t *)(block + 2u), x + i * 32u);
            const float p = scale * (float)dot;
            if (ROWS == 1) acc[t] = fmaf(p, xs[i], acc[t]);
            else {
                float v = p * xs[i];
                /* HIP fast math can still contract the tree below. */
                asm volatile("" : "+v"(v));
                part[t][j] = v;
            }
        }
    }
#pragma unroll
    for (unsigned t = 0; t < ROWS; t++) {
        /* The first three reduction levels join blocks at distances
         * 128, 64 and 32. Only five blocks per lane are nonzero. */
        if (ROWS > 1)
            acc[t] = ((part[t][0] + part[t][4]) + part[t][2]) + (part[t][1] + part[t][3]);
        const float sum = warp_sum_f32(acc[t]);
        if (!lane) (is_kv ? kv : q)[t * (is_kv ? NK : NQ) + row] = dsv41_bf16(sum);
    }
}

static bool v41_overlap(const void *a, uint64_t an, const void *b, uint64_t bn) {
    const uintptr_t x = (uintptr_t)a, y = (uintptr_t)b;
    return x <= y ? y - x < an : x - y < bn;
}

extern "C" int ds4_gpu_dsv41_q8_attention_pair_bf16(
        ds4_gpu_tensor *q, ds4_gpu_tensor *kv, const void *map, uint64_t size,
        uint64_t qa_offset, uint64_t kv_offset, uint32_t rows, const ds4_gpu_tensor *x) {
    const uint32_t k = 5120, nq = 1280, nk = 512, stride = k / 32u * 34u;
    if (g_quality_mode || !cuda_q8_prequant_decode_enabled() ||
        !map || !rows || rows > 8u || !ds4_rocm_is_gfx1151() ||
        !cuda_model_range_fits(size, qa_offset, nq * stride) ||
        !cuda_model_range_fits(size, kv_offset, nk * stride) ||
        !dsv41_has_floats(x, k * rows) || !dsv41_has_floats(q, nq * rows) ||
        !dsv41_has_floats(kv, nk * rows) ||
        v41_overlap(q->ptr, nq * rows * 4, kv->ptr, nk * rows * 4) ||
        v41_overlap(q->ptr, nq * rows * 4, x->ptr, k * rows * 4) ||
        v41_overlap(kv->ptr, nk * rows * 4, x->ptr, k * rows * 4)) return 0;
    const unsigned char *qw = (const unsigned char *)cuda_model_range_ptr(
        map, qa_offset, nq * stride, "V4.1 query-A");
    const unsigned char *kw = (const unsigned char *)cuda_model_range_ptr(
        map, kv_offset, nk * stride, "V4.1 KV");
    if (!qw || !kw) return 0;
    int8_t *act = (int8_t *)cuda_tmp_alloc((k + 160u * sizeof(float)) * rows, "V4.1 input");
    if (!act) return 0;
    float *scales = (float *)(act + k * rows);
    quantize_q8_0_f32_kernel<<<dim3(160, rows), 32>>>(act, scales, (const float *)x->ptr, k, 160);
    if (!cuda_ok(cudaGetLastError(), "V4.1 query/KV quantization")) return 0;
    /* More waves per block amortize the launch cost for a single row. */
#define V41_PAIR(N, WAVES) case N: \
    v41_query_kv_q8<N><<<(nq + nk) / WAVES, WAVES * 32>>>( \
        (float *)q->ptr, (float *)kv->ptr, qw, kw, act, scales); break
    switch (rows) {
        V41_PAIR(1, 8); V41_PAIR(2, 1); V41_PAIR(3, 1); V41_PAIR(4, 1);
        V41_PAIR(5, 1); V41_PAIR(6, 1); V41_PAIR(7, 1); V41_PAIR(8, 1);
    }
#undef V41_PAIR
    return cuda_ok(cudaGetLastError(), "V4.1 paired query-A and KV");
}

extern "C" int ds4_gpu_dsv41_project_pair_q8(ds4_gpu_tensor *q, ds4_gpu_tensor *kv,
        const void *map, uint64_t size, uint64_t qa_offset, uint64_t kv_offset,
        uint32_t width, uint32_t nq, uint32_t nk, const ds4_gpu_tensor *in) {
    return width == 5120u && nq == 1280u && nk == 512u &&
        ds4_gpu_dsv41_q8_attention_pair_bf16(q, kv, map, size, qa_offset, kv_offset, 1, in);
}

/* Group consecutive queries by head. At long contexts the same keys can
 * then serve 31 or 32 queries in a single FP32 matrix multiplication. */
__global__ static void v41_indexer_head_queries_kernel(float *qh, const float *q, unsigned rows) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * 4096u) return;
    const unsigned d = i % 128u, h = (i / 128u) % 32u, t = i / 4096u;
    qh[(h * rows + t) * 128u + d] = q[i];
}

__global__ static void v41_indexer_reduce_heads_kernel(float *out, const float *dots,
        const float *weights, uint32_t width, uint32_t rows, uint32_t h0, uint32_t heads,
        uint32_t start, uint32_t ratio) {
    const uint32_t key = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (key >= width) return;
    const size_t i = (size_t)row * width + key;
    if (key >= (start + row + 1u) / ratio) {
        out[i] = -INFINITY;
        return;
    }
    float total = h0 ? out[i] : 0.0f;
    for (uint32_t h = 0; h < heads; h++) {
        const float dot = dots[(size_t)h * rows * width + i];
        total += fmaxf(dot, 0.0f) * weights[row * 32u + h0 + h];
    }
    out[i] = h0 + heads == 32u ? total * (1.0f / 64.0f) : total;
}

/* Keep the query tile wide for GEMM; partition heads to bound scratch instead
 * of shrinking N to eight columns at long context. All operands remain F32. */
static int v41_indexer_head_gemm(float *out, const float *q, const float *weights,
        const float *keys, uint32_t width, uint32_t rows, uint32_t start, uint32_t ratio) {
    const uint64_t per_head = (uint64_t)rows * width * sizeof(float);
    const uint32_t heads = (uint32_t)min(UINT64_C(32), (UINT64_C(64) << 20) / per_head);
    const uint64_t q_bytes = (uint64_t)rows * 32u * 128u * sizeof(float);
    char *scratch = (char *)cuda_tmp_alloc(q_bytes + heads * per_head, "V4.1 indexer head GEMM");
    if (!scratch) return 0;
    float *qh = (float *)scratch, *dots = (float *)(scratch + q_bytes);
    v41_indexer_head_queries_kernel<<<(rows * 4096u + 255u) / 256u, 256u>>>(qh, q, rows);
    if (!cuda_ok(cudaGetLastError(), "V4.1 indexer query preparation")) return 0;
    const float one = 1.0f, zero = 0.0f;
    for (uint32_t h0 = 0; h0 < 32u; h0 += heads) {
        const uint32_t count = min(heads, 32u - h0);
        if (!cublas_ok(cublasSgemmStridedBatched(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                width, rows, 128, &one, keys, 128, 0,
                qh + (uint64_t)h0 * rows * 128u, 128, (long long)rows * 128,
                &zero, dots, width, (long long)rows * width, count), "V4.1 indexer head GEMM")) return 0;
        v41_indexer_reduce_heads_kernel<<<dim3((width + 255u) / 256u, rows), 256u>>>(
            out, dots, weights, width, rows, h0, count, start, ratio);
        if (!cuda_ok(cudaGetLastError(), "V4.1 indexer head reduction")) return 0;
    }
    return 1;
}
