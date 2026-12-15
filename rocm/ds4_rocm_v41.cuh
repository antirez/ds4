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
