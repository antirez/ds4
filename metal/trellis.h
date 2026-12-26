/* DwarfStar GGUF types 128 (TQ2, 66 bytes) and 129 (TQ2_5, 84 bytes).
 * A negative first scale marks a trellis block. All other blocks retain
 * their IQ2_XXS or Q2_K meaning. Reset history at each 16-weight boundary.
 * Index by the little-endian bit window so every lookup is independent.
 * The same tables are compiled by Metal, HIP, CUDA and the CPU verifier. */
#ifndef DS4_TRELLIS_H
#define DS4_TRELLIS_H

#if defined(__METAL_VERSION__)
#define TQ_TABLE constant
#define TQ_FN inline
#elif defined(__CUDACC__) || defined(__HIPCC__)
#define TQ_TABLE static __device__ const
#define TQ_FN static __device__ __forceinline__
#else
#define TQ_TABLE static const
#define TQ_FN static inline
#endif

TQ_TABLE float ds4_tq2[68] = {
    -1.31610f, -0.30397f,  0.43463f,  1.42808f,  0.24220f,  0.22985f, -0.55575f,  2.58369f,
     1.75592f, -1.17208f,  0.10820f, -1.03689f, -0.58660f,  2.03734f,  0.58564f, -1.66989f,
    -0.31458f, -0.19864f,  1.12584f, -0.98017f,  1.17941f, -0.53847f,  0.27665f,  0.14139f,
    -0.26861f,  1.68328f, -0.71419f,  0.60874f,  0.19890f, -0.82437f, -2.39503f, -0.65392f,
     0.46010f,  1.07499f, -1.39703f, -0.14582f, -0.52058f,  1.16310f, -1.62804f,  0.98824f,
    -1.15376f,  0.59061f,  1.93707f, -0.17050f,  0.94545f, -0.03206f, -0.18604f,  1.01775f,
     1.43415f,  0.33520f,  0.16759f, -2.24266f, -1.52339f, -1.60344f,  1.26719f, -0.69559f,
     0.54369f, -0.22246f,  0.90587f,  1.63302f, -1.89113f,  0.76737f, -1.01516f,  0.09183f,
    -1.22833f, -1.02361f, -0.50415f,  0.65498f,
};

TQ_TABLE float ds4_tq25[68] = {
    -1.45961f, -0.43115f,  0.42657f,  1.47604f,  0.87585f,  0.35694f, -0.42197f,  0.09393f,
    -0.63523f,  2.53063f,  1.01095f,  1.66801f, -2.04037f, -1.43778f,  0.40759f, -0.56303f,
    -0.14965f, -0.90229f, -1.59024f, -1.01386f,  0.18229f,  0.85460f, -0.93892f, -0.19821f,
     0.52437f, -0.48804f,  0.01439f,  1.03794f, -1.17646f,  1.50853f, -2.57535f, -1.72592f,
     1.40182f, -0.11502f,  1.93287f,  0.56636f,  0.36670f, -0.97861f, -0.78520f,  0.21812f,
    -0.22456f,  0.92604f, -1.71701f, -1.13031f, -0.50405f, -0.19004f,  0.06118f, -0.65817f,
     0.62503f, -1.78654f,  1.75593f,  0.88106f,  1.46257f,  0.51764f,  0.80069f, -1.52226f,
    -0.94743f,  0.02351f, -0.39659f, -0.52144f, -1.31737f,  1.29970f,  2.55613f,  1.21487f,
    -2.46290f,  1.97223f,  0.50991f,  0.07541f,
};

/* TQ2 reads three adjacent symbols. For symbol 1 the missing predecessor
 * is zero. TQ2_5 reads two symbols, alternating 2 then 3 bits. */
TQ_FN unsigned ds4_tq2_index(unsigned code, unsigned i) {
    if (!i) return code & 3u;
    return 4u + (i == 1 ? (code & 15u) << 2 : (code >> (2*i-4)) & 63u);
}

TQ_FN unsigned ds4_tq25_index(unsigned lo, unsigned hi, unsigned i) {
    if (!i) return lo & 3u;
    unsigned bit = i/2*5 - (i&1 ? 0u : 3u);
    unsigned window = bit >= 32 ? hi >> (bit-32) :
                      bit == 30 ? (lo >> 30) | (hi << 2) : lo >> bit;
    return (i&1 ? 4u : 36u) + (window & 31u);
}

#undef TQ_TABLE
#undef TQ_FN
#endif
