/* Qwen streaming convolution shared by CUDA and ROCm. */

/* Save the three input rows crossing each tile boundary before the
 * in-place convolution overwrites them. Only the last tile updates history. */
static constexpr unsigned conv_tile = 64;
__global__ void conv_boundary(float *halo, const float *x, const float *history, unsigned C) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const unsigned start = blockIdx.y * conv_tile;
    const float *src = start ? x + (uint64_t)(start - 3) * C : history;
    for (unsigned i = 0; i < 3; i++)
        halo[((uint64_t)blockIdx.y * 3 + i) * C + c] = src[(uint64_t)i * C + c];
}

template<bool tiled>
__global__ void conv(float *x, float *history, const float *w, unsigned T,
                     unsigned C, unsigned K, bool activate,
                     float *snap, unsigned snap_t, float *snap2, unsigned snap2_t,
                     const float *halo) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const unsigned start = tiled ? blockIdx.y * conv_tile : 0;
    const unsigned end = tiled ? start + min(T - start, conv_tile) : T;
    if (tiled) K = 4;
    const float *initial = tiled ? halo + (uint64_t)blockIdx.y * 3 * C : history;
    float win[3], taps[4];
    for (unsigned i = 0; i < K - 1; i++) win[i] = initial[(uint64_t)i * C + c];
    for (unsigned i = 0; i < K; i++) taps[i] = w[c * K + i];
    constexpr int unroll_factor = tiled ? 4 : 1;
    #pragma unroll unroll_factor
    for (unsigned t = start; t < end; t++) {
        const uint64_t pos = (uint64_t)t * C + c;
        const float raw = x[pos];
        float v = taps[K - 1] * raw;
        /* With four known taps the compiler can fuse the first two products the
         * other way around. Keep the same rounding as the streaming loop. */
        for (unsigned i = 0; i < K - 1; i++) {
            if (tiled) v = fmaf(taps[i], win[i], v);
            else v += taps[i] * win[i];
        }
        for (unsigned i = 0; i + 2 < K; i++) win[i] = win[i + 1];
        win[K - 2] = raw;
        x[pos] = activate ? silu(v) : v;
        if (!tiled && snap && t == snap_t) for (unsigned i = 0; i < K - 1; i++) snap[(uint64_t)i * C + c] = win[i];
        if (!tiled && snap2 && t == snap2_t) for (unsigned i = 0; i < K - 1; i++) snap2[(uint64_t)i * C + c] = win[i];
    }
    if (end != T) return;
    for (unsigned i = 0; i < K - 1; i++) history[(uint64_t)i * C + c] = win[i];
}

static int launch_conv(float *x, float *history, const float *w, unsigned T, unsigned C,
        unsigned K, bool activate, float *snap, unsigned st, float *snap2, unsigned st2) {
#ifdef __HIP_PLATFORM_AMD__
    const cudaStream_t stream = 0;
#else
    const cudaStream_t stream = cuda_decode_stream();
#endif
    const unsigned tiles = (T - 1) / conv_tile + 1;
    if (tiles > 1 && tiles <= 65535 && K == 4 && !snap && !snap2) {
        const uint64_t bytes = (uint64_t)tiles * 3 * C * sizeof(float);
        float *halo = (float *)cuda_tmp_alloc(bytes, "Qwen convolution boundaries");
        if (halo) {
            const dim3 grid((C+127)/128, tiles);
            conv_boundary<<<grid,128,0,stream>>>(halo,x,history,C);
            if (!launched()) return 0;
            conv<true><<<grid,128,0,stream>>>(x,history,w,T,C,K,activate,NULL,0,NULL,0,halo);
            return launched();
        }
    }
    conv<false><<<(C+255)/256,256,0,stream>>>(x,history,w,T,C,K,activate,snap,st,snap2,st2,NULL);
    return launched();
}
