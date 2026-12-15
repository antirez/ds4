/* Indexed attention for V4.1 on gfx1151. Adapted by Donato Capitella from
 * gufo-org/gufo 9da89d64b03c13f76085f6221074e927f9d91472, ds4_rocm_attention.hip.hpp.
 * Copyright (c) 2026 gufo contributors. See licenses/gufo-MIT.txt. */
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
__global__ __launch_bounds__(1024, 1) static void attention_mixed_heads32_gufo_wmma_kernel(
        float *heads,
        const float *sinks,
        const float *q,
        const float *raw_kv,
        const float *comp_kv,
        const int32_t *topk,
        uint32_t n_tokens,
        uint32_t pos0,
        uint32_t n_raw,
        uint32_t raw_cap,
        uint32_t raw_start,
        uint32_t n_comp,
        uint32_t ratio,
        uint32_t n_head) {
    constexpr uint32_t top_k = 512u, window = 128u;
    constexpr uint32_t BM = 16u;
    constexpr uint32_t BN = 16u;
    constexpr uint32_t BK = 16u;
    constexpr uint32_t HEADS = 32u;
    constexpr uint32_t ROWS = 16u;
    constexpr uint32_t DIM = 512u;
    constexpr uint32_t LDS_DIM = DIM + 4u;

    const uint32_t t = (uint32_t)blockIdx.x;
    const uint32_t head0 = (uint32_t)blockIdx.y * HEADS;
    if (t >= n_tokens || head0 + HEADS > n_head) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    __shared__ uint32_t raw_rows[window];
    __shared__ uint32_t comp_rows[top_k];
    __shared__ uint32_t comp_count_s;
    /* Store Q transposed so KV times Q^T reads both operands row-major.
     * Each score tile has one row per key and one column per head. */
    constexpr uint32_t QT_PITCH = HEADS + 2u;
    __shared__ half qt_half[DIM * QT_PITCH];
    __shared__ half kv_half[ROWS * LDS_DIM];
    __shared__ float scores[HEADS * ROWS];
    /* Second half of the K split; group 0 writes straight into `scores`. */
    constexpr uint32_t QK_WG = 2u;
    __shared__ float qk_part[2u * (QK_WG - 1u) * BM * ROWS];
    __shared__ half probs[HEADS * ROWS];
    __shared__ float softmax_max[HEADS];
    __shared__ float softmax_den[HEADS];
    __shared__ float softmax_rescale[HEADS];

    const uint32_t qpos = pos0 + t;
    const uint32_t first_raw_pos = pos0 + n_tokens - n_raw;
    uint32_t visible_comp = n_comp;
    if (ratio != 0u) {
        visible_comp = (qpos + 1u) / ratio;
        if (visible_comp > n_comp) visible_comp = n_comp;
    }
    /* Load the candidate IDs in parallel, then compact the visible ones
     * in their original order. The first score tile reuses this scratch. */
    uint32_t raw_count = 0u;
    uint32_t raw_first_idx = 0u;
    if (n_raw != 0u) {
        const uint32_t raw_last_pos = first_raw_pos + n_raw - 1u;
        if (qpos >= first_raw_pos) {
            uint32_t lo = first_raw_pos;
            if (window != 0u && qpos + 1u > window) {
                const uint32_t wlo = qpos + 1u - window;
                if (wlo > lo) lo = wlo;
            }
            const uint32_t hi = qpos < raw_last_pos ? qpos : raw_last_pos;
            if (hi >= lo) {
                raw_first_idx = lo - first_raw_pos;
                raw_count = hi - lo + 1u;
                if (raw_count > window) raw_count = window;
            }
        }
    }
    for (uint32_t r = tid; r < raw_count; r += blockDim.x) {
        raw_rows[r] = (raw_start + raw_first_idx + r) % raw_cap;
    }
    uint32_t *cand = reinterpret_cast<uint32_t *>(scores);
    static_assert(HEADS * ROWS == top_k, "one candidate per score");
    if (tid < top_k) {
        const int32_t ci = topk[(uint64_t)t * top_k + tid];
        cand[tid] = (uint32_t)ci < visible_comp ? (uint32_t)ci : UINT32_MAX;
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t count = 0u;
        for (uint32_t i = 0u; i < top_k; i++)
            if (cand[i] != UINT32_MAX) comp_rows[count++] = cand[i];
        comp_count_s = count;
    }
    __syncthreads();

    for (uint32_t j = tid; j < HEADS * DIM; j += blockDim.x) {
        const uint32_t h = j / DIM;
        const uint32_t d = j - h * DIM;
        qt_half[d * QT_PITCH + h] = __float2half(
            q[((uint64_t)t * n_head + head0 + h) * DIM + d]);
    }
    if (tid < HEADS) {
        softmax_max[tid] = sinks[head0 + tid];
        softmax_den[tid] = 1.0f;
    }
    __syncthreads();

    using frag_a = rocwmma::fragment<
        rocwmma::matrix_a, BM, BN, BK, half, rocwmma::row_major>;
    using frag_b_row = rocwmma::fragment<
        rocwmma::matrix_b, BM, BN, BK, half, rocwmma::row_major>;
    using frag_c = rocwmma::fragment<
        rocwmma::accumulator, BM, BN, BK, float>;

    frag_c out0;
    frag_c out1;
    rocwmma::fill_fragment(out0, 0.0f);
    rocwmma::fill_fragment(out1, 0.0f);
    const uint32_t n_score = raw_count + comp_count_s;
    const float score_scale = rsqrtf((float)DIM);
    const uint32_t lane = tid & 31u;
    /* On gfx1151 wave32, element e is in row 2*e + lane/16 of a
     * 16x16 F32 accumulator. The two fragments cover heads 0..15 and 16..31. */
    const uint32_t acc_row_base = lane >> 4u;

    /* Online softmax. Rescale earlier blocks by exp(old_max - new_max)
     * before adding the next block. Defer division until the last one. */
    for (uint32_t row0 = 0u; row0 < n_score; row0 += ROWS) {
        const uint32_t nr = n_score - row0 < ROWS ? n_score - row0 : ROWS;
        constexpr uint32_t DIM4 = DIM / 4u;
        static_assert(LDS_DIM % 4u == 0u, "row pitch must allow 8-byte stores");
        for (uint32_t j = tid; j < ROWS * DIM4; j += blockDim.x) {
            const uint32_t rr = j / DIM4;
            const uint32_t d = (j - rr * DIM4) * 4u;
            uint2 packed = make_uint2(0u, 0u);
            if (rr < nr) {
                const uint32_t sr = row0 + rr;
                const float *src = sr < raw_count ?
                    raw_kv + (uint64_t)raw_rows[sr] * DIM :
                    comp_kv + (uint64_t)comp_rows[sr - raw_count] * DIM;
                const float4 v4 = *reinterpret_cast<const float4 *>(src + d);
                const __half2 lo = __floats2half2_rn(v4.x, v4.y);
                const __half2 hi = __floats2half2_rn(v4.z, v4.w);
                packed.x = *reinterpret_cast<const uint32_t *>(&lo);
                packed.y = *reinterpret_cast<const uint32_t *>(&hi);
            }
            *reinterpret_cast<uint2 *>(&kv_half[rr * LDS_DIM + d]) = packed;
        }
        __syncthreads();

        constexpr uint32_t QK_WAVES = 2u * QK_WG;
        constexpr uint32_t K_PER_WG = DIM / QK_WG;
        const uint32_t qk_head_block = wave / QK_WG;
        const uint32_t qk_group = wave % QK_WG;
        frag_c score_acc;
        if (wave < QK_WAVES) {
            rocwmma::fill_fragment(score_acc, 0.0f);
            for (uint32_t k0 = qk_group * K_PER_WG;
                 k0 < (qk_group + 1u) * K_PER_WG; k0 += BK) {
                frag_a ka;
                frag_b_row qb;
                rocwmma::load_matrix_sync(ka, kv_half + k0, LDS_DIM);
                rocwmma::load_matrix_sync(
                    qb, qt_half + k0 * QT_PITCH + qk_head_block * BM, QT_PITCH);
                rocwmma::mma_sync(score_acc, ka, qb, score_acc);
            }
            if (qk_group == 0u) {
                rocwmma::store_matrix_sync(scores + qk_head_block * BM,
                                            score_acc, HEADS,
                                            rocwmma::mem_row_major);
            } else {
                rocwmma::store_matrix_sync(
                    qk_part +
                        (qk_head_block * (QK_WG - 1u) + qk_group - 1u) * BM * ROWS,
                    score_acc, ROWS, rocwmma::mem_row_major);
            }
        }
        __syncthreads();
        for (uint32_t j = tid; j < 2u * BM * ROWS; j += blockDim.x) {
            const uint32_t b = j / (BM * ROWS);
            const uint32_t o = j - b * (BM * ROWS);
            float sum = 0.0f;
#pragma unroll
            for (uint32_t gq = 1u; gq < QK_WG; gq++) {
                sum += qk_part[(b * (QK_WG - 1u) + gq - 1u) * BM * ROWS + o];
            }
            const uint32_t r = o / BM;
            const uint32_t hl = o - r * BM;
            scores[r * HEADS + b * BM + hl] += sum;
        }
        __syncthreads();

        /* Advance the online statistics and publish this block's rescale.
         *
         * One wave per head, one row per lane. The obvious form walks the 16
         * rows on 32 of the block's 1024 threads with a carried dependency on
         * both the maximum and the denominator, so the whole workgroup waits on
         * a 16-deep serial chain of `expf`. Reducing across lanes instead needs
         * eight shuffles and keeps every wave busy. Rows beyond `nr` contribute
         * -inf to the maximum and 0 to the sum, so the tail needs no branch. */
        if (wave < HEADS) {
            const float s = lane < nr
                    ? scores[lane * HEADS + wave] * score_scale
                    : -INFINITY;
            float m_new = s;
            for (int off = 16; off > 0; off >>= 1) {
                m_new = fmaxf(m_new, __shfl_xor(m_new, off, 32));
            }
            const float m_old = softmax_max[wave];
            m_new = fmaxf(m_old, m_new);
            float block_sum = lane < nr ? expf(s - m_new) : 0.0f;
            for (int off = 16; off > 0; off >>= 1) {
                block_sum += __shfl_xor(block_sum, off, 32);
            }
            if (lane == 0u) {
                const float factor = expf(m_old - m_new);
                softmax_den[wave] = softmax_den[wave] * factor + block_sum;
                softmax_max[wave] = m_new;
                softmax_rescale[wave] = factor;
            }
            /* This wave already holds exp(score - m_new) for its own lane while
             * forming the block sum, which is exactly what the separate
             * probability pass recomputed -- so write it here and drop that pass
             * along with the barrier in front of it. Same value, same rounding. */
            if (lane < ROWS) {
                probs[wave * ROWS + lane] =
                    __float2half(lane < nr ? expf(s - m_new) : 0.0f);
            }
        }
        __syncthreads();

        if (row0 != 0u) {
#pragma unroll
            for (uint32_t e = 0u; e < out0.num_elements; e++) {
                const uint32_t r = 2u * e + acc_row_base;
                out0.x[e] *= softmax_rescale[r];
                out1.x[e] *= softmax_rescale[BM + r];
            }
        }

        if (wave < 32u) {
            frag_a p0;
            frag_a p1;
            frag_b_row vb;
            rocwmma::load_matrix_sync(p0, probs, ROWS);
            rocwmma::load_matrix_sync(p1, probs + BM * ROWS, ROWS);
            rocwmma::load_matrix_sync(vb, kv_half + wave * BN, LDS_DIM);
            rocwmma::mma_sync(out0, p0, vb, out0);
            rocwmma::mma_sync(out1, p1, vb, out1);
        }
        __syncthreads();
    }

    if (wave < 32u) {
        /* The denominator was deferred so that no block had to be revisited. */
#pragma unroll
        for (uint32_t e = 0u; e < out0.num_elements; e++) {
            const uint32_t r = 2u * e + acc_row_base;
            const float d0 = softmax_den[r];
            const float d1 = softmax_den[BM + r];
            if (d0 != 0.0f) out0.x[e] /= d0;
            if (d1 != 0.0f) out1.x[e] /= d1;
        }
        float *out = heads + ((uint64_t)t * n_head + head0) * DIM;
        rocwmma::store_matrix_sync(
            out + wave * BN, out0, DIM, rocwmma::mem_row_major);
        rocwmma::store_matrix_sync(
            out + BM * DIM + wave * BN,
            out1,
            DIM,
            rocwmma::mem_row_major);
    }
}
#endif
