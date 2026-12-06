/* Shared by CUDA and ROCm. Each indexer row uses eight groups of 32 lanes.
 * Return the number of items preceding this lane in the whole block. */
__device__ __forceinline__ unsigned idx_prefix(unsigned count, unsigned *totals) {
    const unsigned lane = threadIdx.x % 32, group = threadIdx.x / 32;
    unsigned sum = count;
    #pragma unroll
    for (unsigned offset = 1; offset < 32; offset *= 2) {
#ifdef __HIP_PLATFORM_AMD__
        const unsigned prev = __shfl_up(sum, offset, 32);
#else
        const unsigned prev = __shfl_up_sync(0xffffffffu, sum, offset);
#endif
        if (lane >= offset) sum += prev;
    }
    if (lane == 31) totals[group] = sum;
    __syncthreads();
    #pragma unroll
    for (unsigned i = 0; i < 8; i++)
        if (i < group) sum += totals[i];
    return sum - count;
}

/* Find the exact kth score a byte at a time. Scan the histogram from high
 * to low so just the lane containing the requested rank updates the prefix.
 * Gather in index order, with ties following the strictly greater scores. */
__global__ void idx_select(int *out, const float *score, unsigned N, unsigned K) {
    const unsigned tid = threadIdx.x, t = blockIdx.x;
    __shared__ unsigned hist[256], greater[8], equal[8], threshold, need;
    const float *row = score + (uint64_t)t * N;
    if (!tid) { threshold = 0; need = K; }
    __syncthreads();
    for (unsigned pass = 0; pass < 4; pass++) {
        const unsigned shift = 24 - 8 * pass, mask = pass ? (0xffffffffu << (shift + 8)) : 0;
        const unsigned rank = need, prefix = threshold;
        hist[tid] = 0;
        __syncthreads();
        for (unsigned i = tid; i < N; i += 256) {
            const unsigned key = __float_as_uint(fmaxf(row[i], 0));
            if ((key & mask) == prefix) atomicAdd(hist + ((key >> shift) & 255), 1u);
        }
        __syncthreads();
        const unsigned digit = 255 - tid, count = hist[digit];
        const unsigned before = idx_prefix(count, greater);
        if (before < rank && rank <= before + count) {
            threshold |= digit << shift;
            need = rank - before;
        }
        __syncthreads();
    }
    /* Give each lane a contiguous range so the output order is stable.
     * For long rows keep the ranges aligned to eight scores. Odd strides
     * make adjacent lanes touch more cache sectors during both passes. */
    const unsigned cutoff = threshold, ties = need;
    unsigned chunk = (N + 255) / 256;
    if (chunk >= 32) chunk = (chunk + 7) & ~7u;
    const unsigned begin = min(N, tid * chunk), end = min(N, begin + chunk);
    unsigned ng = 0, ne = 0;
    for (unsigned i = begin; i < end; i++) {
        const unsigned key = __float_as_uint(fmaxf(row[i], 0));
        ng += key > cutoff;
        ne += key == cutoff;
    }
    unsigned g = idx_prefix(ng, greater);
    unsigned e = idx_prefix(ne, equal);
    for (unsigned i = begin; i < end; i++) {
        const unsigned key = __float_as_uint(fmaxf(row[i], 0));
        if (key > cutoff) out[(uint64_t)t * K + g++] = i;
        else if (key == cutoff && e < ties) out[(uint64_t)t * K + K - ties + e++] = i;
    }
}
