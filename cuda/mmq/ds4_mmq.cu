// SPDX-License-Identifier: MIT
// ds4_mmq.cu - host wrapper around llama.cpp's vendored mul_mat_q kernels.
//
// The fused target-prefill MoE dispatcher (ds4_mmq_fused_down,
// ds4_swiglu_weighted_f32, the fused_down branches of
// ds4_mmq_moe_pair_impl, and the ds4_mmq_iq2_xxs_q2_K_moe_fused_* entry
// points) is Portions Copyright (c) 2026 Marco Palaferri (MIT), adapted
// from xangel82/DS4-GB10-GX10-DSpark-CUDA commit 910501e (v0.5 inc-9).
//
// Implements the public ds4_mmq_* entry points and explicitly instantiates
// the mul_mat_q_case<T> template for each quant type the caller needs.
//
// Status:
//   Q8_0 dense ............ implemented, parity-tested against CPU reference
//   Q2_K dense ............ pending (Phase 3)
//   IQ2_XXS dense ......... pending (Phase 3)
//   Q8_0 MoE _id .......... pending (Phase 4)
//   Q2_K MoE _id .......... pending (Phase 4)
//   IQ2_XXS MoE _id ....... pending (Phase 4)

#include "ds4_mmq.h"

#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"
#include "mmid.cuh"
#include "ds4_mmq_d2r.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstring>

#if defined(__has_include)
#if __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define DS4_MMQ_HAS_NVTX 1
#endif
#endif
#ifndef DS4_MMQ_HAS_NVTX
#define DS4_MMQ_HAS_NVTX 0
#endif

static bool ds4_mmq_nvtx_requested() {
    static int enabled = -1;
    if (enabled < 0) {
        const char *nvtx = getenv("DS4_CUDA_NVTX");
        const char *capture = getenv("DS4_CUDA_NSYS_PREFILL_START_POS");
        enabled = (nvtx != nullptr && std::strcmp(nvtx, "1") == 0) ||
                  (capture != nullptr && capture[0] != '\0');
    }
    return enabled != 0;
}

static bool ds4_mmq_gfx1151_flag(const char *name, int cc) {
    const char *env = getenv(name);
    return env ? env[0] != '0' : cc == GGML_CUDA_CC_OFFSET_AMD + 0x1151;
}

static uint64_t ds4_mmq_nvtx_payload(uint32_t first, uint32_t second) {
    return ((uint64_t)first << 32) | second;
}

class ds4_mmq_nvtx_scope {
public:
    ds4_mmq_nvtx_scope(const char *name, uint64_t payload, bool enabled)
        : active_(enabled) {
#if DS4_MMQ_HAS_NVTX
        if (active_) {
            nvtxEventAttributes_t attr = {};
            attr.version = NVTX_VERSION;
            attr.size = NVTX_EVENT_ATTRIB_STRUCT_SIZE;
            attr.payloadType = NVTX_PAYLOAD_TYPE_UNSIGNED_INT64;
            attr.payload.ullValue = payload;
            attr.messageType = NVTX_MESSAGE_TYPE_ASCII;
            attr.message.ascii = name;
            (void)nvtxRangePushEx(&attr);
        }
#else
        (void)name;
        (void)payload;
        active_ = false;
#endif
    }

    ~ds4_mmq_nvtx_scope() {
#if DS4_MMQ_HAS_NVTX
        if (active_) (void)nvtxRangePop();
#endif
    }

    ds4_mmq_nvtx_scope(const ds4_mmq_nvtx_scope &) = delete;
    ds4_mmq_nvtx_scope &operator=(const ds4_mmq_nvtx_scope &) = delete;

private:
    bool active_;
};

// ----------------------------------------------------------------------------
// Init
// ----------------------------------------------------------------------------

// Step 7 task #29: experimental persistent Q8_1 scratch buffer.
//
// Hypothesis: ggml_cuda_pool_alloc inside ds4_mmq_moe_vec_impl records a
// cudaMallocAsync graph node into the captured layer graph.  At replay
// time the alloc node returns a (potentially different) address, but the
// matvec kernel's pointer argument was baked in at capture time.  Result:
// the matvec reads stale/wrong memory and produces a different output
// than eager execution, even with identical inputs.
//
// Mitigation under test: pre-allocate a persistent device buffer at
// startup via plain cudaMalloc (NOT cudaMallocAsync, NOT inside any
// capture).  When the env flag DS4_CUDA_MMQ_Q81_PERSISTENT=1 is set,
// ds4_mmq_moe_vec_impl uses this persistent buffer instead of pool_alloc.
//
// Sized for V4 Flash decode shapes: gate Q8_1 ~8 KB, down Q8_1 ~14 KB.
// 256 KB allocation gives generous headroom for short prefill batches.
static void *g_q81_scratch_ptr   = nullptr;
static size_t g_q81_scratch_bytes = 0;
static bool   g_q81_scratch_enabled = false;
static void  *g_aligned_q81_scratch_ptr = nullptr;
static size_t g_aligned_q81_scratch_bytes = 0;
static int    g_aligned_q81_scratch_device = -1;
static void  *g_dev_q81_scratch[GGML_CUDA_MAX_DEVICES] = {};
static size_t g_dev_q81_scratch_bytes[GGML_CUDA_MAX_DEVICES] = {};

static void *ds4_mmq_get_persistent_q81_scratch(int device, size_t nbytes, cudaStream_t stream) {
    if (g_aligned_q81_scratch_ptr &&
        g_aligned_q81_scratch_device == device &&
        g_aligned_q81_scratch_bytes >= nbytes) {
        return g_aligned_q81_scratch_ptr;
    }
    if (g_q81_scratch_enabled && g_q81_scratch_ptr && g_q81_scratch_bytes >= nbytes) {
        return g_q81_scratch_ptr;
    }
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) return nullptr;
    if (g_dev_q81_scratch[device] && g_dev_q81_scratch_bytes[device] >= nbytes) {
        return g_dev_q81_scratch[device];
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return nullptr;
    }
    size_t alloc_bytes = 2u * 1024u * 1024u;
    if (alloc_bytes < nbytes) alloc_bytes = nbytes;
    if (g_dev_q81_scratch[device]) {
        (void)cudaFree(g_dev_q81_scratch[device]);
        g_dev_q81_scratch[device] = nullptr;
        g_dev_q81_scratch_bytes[device] = 0;
    }
    void *ptr = nullptr;
    if (cudaMalloc(&ptr, alloc_bytes) == cudaSuccess && ptr) {
        g_dev_q81_scratch[device] = ptr;
        g_dev_q81_scratch_bytes[device] = alloc_bytes;
        return ptr;
    }
    (void)cudaGetLastError();
    return nullptr;
}

// The gfx1151 IQ2 pair path is fed in tiles of at most 2048 tokens with six
// routed experts per token. Keep its small routing maps out of the ROCm async
// pool: repeated shape churn can recycle/remap those allocations while the
// following quantize kernel still consumes them. One plain allocation per
// device gives the maps a stable lifetime for the full MMQ session.
static constexpr size_t MMQ_GFX1151_PAIR_MAP_ROWS = 2048u * 6u;
static constexpr size_t MMQ_GFX1151_PAIR_MAP_EXPERTS = 256u;

struct mmq_pair_map_scratch {
    int32_t *base = nullptr;
    int32_t *ids_src1 = nullptr;
    int32_t *ids_dst = nullptr;
    int32_t *expert_bounds = nullptr;
};

static mmq_pair_map_scratch g_mmq_pair_maps[GGML_CUDA_MAX_DEVICES] = {};

extern "C" void ds4_mmq_set_aligned_q81_scratch(void *ptr, size_t bytes) {
    g_aligned_q81_scratch_ptr = ptr;
    g_aligned_q81_scratch_bytes = ptr ? bytes : 0;
    g_aligned_q81_scratch_device = -1;
    if (ptr) (void)cudaGetDevice(&g_aligned_q81_scratch_device);
}

static void *ds4_mmq_aligned_q81_scratch(int device, size_t bytes) {
    return g_aligned_q81_scratch_ptr &&
           g_aligned_q81_scratch_device == device &&
           g_aligned_q81_scratch_bytes >= bytes
        ? g_aligned_q81_scratch_ptr : nullptr;
}

// Read by ds4_mmq_moe_vec_impl; non-zero means use the persistent buffer.
// Set by ds4_mmq_init once based on env.  (Single-threaded GPU work; no
// atomicity needed.)
extern "C" int ds4_mmq_q81_persistent_enabled(void) {
    return g_q81_scratch_enabled ? 1 : 0;
}

extern "C" void *ds4_mmq_q81_scratch_ptr(void) {
    return g_q81_scratch_ptr;
}

// M2-Inc2a: registry of producer-emitted q8_1 activations (ds4_cuda.cu).
// A hit returns canonical block_q8_1 codes for this exact activation
// pointer (bit-exact vs quantize_row_q8_1_cuda), letting the caller skip
// its quantize prelude.  Only valid for single-token unpadded rows
// (ne10_padded == K); the registry itself guarantees freshness (slots are
// reset by the producing entry every layer and pops are one-shot).
extern "C" int ds4_cuda_q8_fold_take_q81(const void *src, uint64_t in_dim,
                                         const void **q81);
static char *ds4_mmq_folded_q81(const float *X_f32, int64_t K, int n_tokens,
                                int64_t ne10_padded) {
    if (n_tokens != 1 || ne10_padded != K) return nullptr;
    const void *p = nullptr;
    if (!ds4_cuda_q8_fold_take_q81((const void *)X_f32, (uint64_t)K, &p)) return nullptr;
    static int logged = 0;
    if (!logged) {
        logged = 1;
        fprintf(stderr, "ds4: M2-Inc2a q8_1 activation fold active (mmvq decode)\n");
    }
    return (char *)(uintptr_t)p;
}

// Default ON (2026-07-09 gated increment: same-boot ABBA 427->493 tok/s @12k,
// gsm8k 97.5 / mbpp 90). DS4_MMQ_D2R=0 is the kill switch back to the
// mul_mat_q SoA-tile down path.
static bool d2r_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("DS4_MMQ_D2R");
        cached = (env && env[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

static bool d2r_iq2_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("DS4_MMQ_D2R_IQ2");
        cached = (env && env[0] == '0') ? 0 : 1;
    }
    return cached != 0;
}

// Blanket output zeroing on the dense/MoE-down/pair GEMM entries.  Added by
// 82b2622 as belt-and-suspenders while root-causing the cont BOS spam; the
// actual roots were fixed in the same commit (stream-K fixup write_back goes
// dense + tmp_fixup zeroed + ncols_max=ne_get_rows), after which every
// element a consumer reads is stored by the GEMM itself and the zeroing was
// ~1.0 s/12k-admission of pure memset tax.  Default OFF (2026-07-09 gated
// increment: L42 deep tensors BIT-IDENTICAL with/without, same-boot ABBA
// 641.5 -> 678 tok/s @12k, gsm8k 119/120 / mbpp 36/40 / canary=[]).
// DS4_MMQ_OUT_MEMSET=1 restores the zeroing.
static bool out_memset_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("DS4_MMQ_OUT_MEMSET");
        cached = (env && env[0] == '1') ? 1 : 0;
        if (cached) {
            fprintf(stderr, "ds4: DS4_MMQ_OUT_MEMSET=1 - blanket GEMM output zeroing restored\n");
        }
    }
    return cached != 0;
}

/* v0.5 inc-12 slice 2: Y-buffer (q8_1 activation) memset diet.  The S1.1a-era
 * zero of every quantize staging buffer before quantize_mmq_q8_1 cost ~2.3
 * s/180k of stream time (reslice10 MEMSET table: 56.6/28.3/18.9/9.45/4.7 MB
 * classes = the gateup/down/o_proj/dense/shexp Y buffers).  quantize writes
 * every valid column; only the never-written pad/slack tail is at stake, and
 * the mmq write_back masks tail lanes out of the output (the D2R kernels
 * guard their token loops outright).  Modes, same contract as the cublas ws
 * knob:
 *   DS4_MMQ_YBUF_MEMSET unset/0 -> no zero (default; bit-exact IFF no tail
 *     byte can reach an output, proven by the poison gate)
 *   =1      -> S1.1a always-zero (the old behavior)
 *   =poison -> fill 0xFF: the bit-exactness instrument.  Exact twins vs
 *     always-zero across the gate battery prove the masking claim; any
 *     drift means some path DOES leak tail bytes and OFF must not ship. */
static int ybuf_memset_mode() {
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("DS4_MMQ_YBUF_MEMSET");
        cached = 0;
        if (env && env[0] == '1') cached = 1;
        else if (env && (env[0] == 'p' || env[0] == 'P')) cached = 2;
        if (cached) {
            fprintf(stderr, "ds4: DS4_MMQ_YBUF_MEMSET=%s - q8_1 staging %s\n",
                    cached == 1 ? "1" : "poison",
                    cached == 1 ? "zeroing restored" : "poisoned (0xFF)");
        }
    }
    return cached;
}

static void ybuf_memset(void *ptr, size_t bytes, cudaStream_t stream) {
    const int mode = ybuf_memset_mode();
    if (mode == 0 || ptr == NULL || bytes == 0) return;
    (void)cudaMemsetAsync(ptr, mode == 1 ? 0 : 0xFF, bytes, stream);
}

/* flat-pool p5b: the direct fused gate/up path stages its input Q8 through
 * the ids_src1 column->token map inside the D2R kernel, so the activation
 * quantize runs once per TOKEN (n_tokens rows) instead of once per
 * assignment slot (n_tokens * top-k rows and bytes).  Bit-identical by
 * construction: the quantize is row-local, so a gathered slot for token t
 * holds exactly the bytes of compact row t; the kernel consumes the same
 * blocks in the same tile order through the indirection.  DS4_MMQ_NO_YIND
 * restores the slot-gathered quantize; DS4_MMQ_YIND_VERIFY byte-compares
 * the two buffers in situ (expect bad=0). */
static int moe_yind_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        cached = getenv("DS4_MMQ_NO_YIND") == NULL ? 1 : 0;
        if (!cached) {
            fprintf(stderr, "ds4: DS4_MMQ_NO_YIND - moe gate/up y-indirect staging disabled\n");
        }
    }
    return cached;
}

static int moe_yind_verify_enabled(void) {
    static int cached = -1;
    if (cached < 0) {
        cached = getenv("DS4_MMQ_YIND_VERIFY") != NULL ? 1 : 0;
    }
    return cached;
}

static int64_t d2r_min_cols() {
    static int64_t cached = -1;
    if (cached < 0) {
        cached = 1024;
        const char *env = getenv("DS4_MMQ_D2R_MIN_COLS");
        if (env && env[0] != '\0') {
            char *end = nullptr;
            const long v = strtol(env, &end, 10);
            if (end != env && v > 0) {
                cached = (int64_t)v;
            }
        }
    }
    return cached;
}

extern "C" size_t ds4_mmq_q81_scratch_bytes(void) {
    return g_q81_scratch_bytes;
}

extern "C" int ds4_mmq_init(int device) {
    if (device < 0) {
        fprintf(stderr, "ds4_mmq_init: invalid device %d\n", device);
        return -1;
    }
    ggml_cuda_set_device(device);
    // Trigger lazy population of the device-info singleton.
    const auto & info = ggml_cuda_info();
    if (info.device_count == 0) {
        fprintf(stderr, "ds4_mmq_init: no CUDA devices found\n");
        return -1;
    }
    if (device >= info.device_count) {
        fprintf(stderr, "ds4_mmq_init: device %d out of range (have %d)\n",
                device, info.device_count);
        return -1;
    }

    if (info.devices[device].cc == GGML_CUDA_CC_OFFSET_AMD + 0x1151 &&
        !g_mmq_pair_maps[device].base) {
        constexpr size_t map_ints =
            2u * MMQ_GFX1151_PAIR_MAP_ROWS + MMQ_GFX1151_PAIR_MAP_EXPERTS + 1u;
        int32_t *base = nullptr;
        const cudaError_t err = cudaMalloc((void **)&base, map_ints * sizeof(int32_t));
        if (err != cudaSuccess) {
            fprintf(stderr,
                    "ds4_mmq_init: cudaMalloc(gfx1151 pair maps %zu B) failed: %s\n",
                    map_ints * sizeof(int32_t), cudaGetErrorString(err));
            return -1;
        }
        auto & maps = g_mmq_pair_maps[device];
        maps.base = base;
        maps.ids_src1 = base;
        maps.ids_dst = base + MMQ_GFX1151_PAIR_MAP_ROWS;
        maps.expert_bounds = base + 2u * MMQ_GFX1151_PAIR_MAP_ROWS;
    }

    if (device >= 0 && device < GGML_CUDA_MAX_DEVICES && !g_dev_q81_scratch[device]) {
        const size_t bytes = 2u * 1024u * 1024u;
        void *ptr = nullptr;
        if (cudaMalloc(&ptr, bytes) == cudaSuccess && ptr) {
            g_dev_q81_scratch[device] = ptr;
            g_dev_q81_scratch_bytes[device] = bytes;
        } else {
            (void)cudaGetLastError();
        }
    }

    // Step 7 task #29: pre-allocate persistent Q8_1 scratch if enabled.
    // Must happen here (before any layer-graph capture) so the cudaMalloc
    // is not forbidden by capture-mode restrictions, and so the kernel
    // pointer arg baked into the captured graph stays valid at replay.
    if (getenv("DS4_CUDA_MMQ_Q81_PERSISTENT") && !g_q81_scratch_ptr) {
        const size_t bytes = 256 * 1024;
        cudaError_t err = cudaMalloc(&g_q81_scratch_ptr, bytes);
        if (err != cudaSuccess) {
            fprintf(stderr, "ds4_mmq_init: cudaMalloc(q81_scratch %zu B) failed: %s; "
                            "falling back to pool_alloc\n",
                    bytes, cudaGetErrorString(err));
            g_q81_scratch_ptr = nullptr;
            g_q81_scratch_enabled = false;
        } else {
            g_q81_scratch_bytes = bytes;
            g_q81_scratch_enabled = true;
            fprintf(stderr, "ds4_mmq_init: persistent Q8_1 scratch enabled (%zu B at %p)\n",
                    bytes, g_q81_scratch_ptr);
        }
    }
    return 0;
}

// ----------------------------------------------------------------------------
// Gating: when should the caller choose mmq over dequant+cublas?
//
// Body lifted verbatim from llama.cpp's ggml/src/ggml-cuda/mmq.cu:267-372
// (we do not vendor mmq.cu itself, since its other half talks to ggml_tensor
// and ggml_backend internals we don't carry over).
// ----------------------------------------------------------------------------

static bool ds4_should_use_mmq_impl(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    GGML_UNUSED(type); GGML_UNUSED(cc); GGML_UNUSED(ne11); GGML_UNUSED(n_experts);
    return false;
#endif

    bool mmq_supported;
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
            mmq_supported = true;
            break;
        default:
            mmq_supported = false;
            break;
    }
    if (!mmq_supported) return false;

    if (turing_mma_available(cc)) {
        return true;
    }
    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        return false;
    }
#ifdef GGML_CUDA_FORCE_MMQ
    GGML_UNUSED(ne11); GGML_UNUSED(n_experts);
    return true;
#endif

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
    }
    if (amd_mfma_available(cc)) {
        if (GGML_CUDA_CC_IS_CDNA3(cc)) return true;
        if (n_experts > 64 || ne11 <= 128) return true;
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 ||
            type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) return true;
        if (ne11 <= 256 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) return true;
        return false;
    }
    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            if (n_experts >= 64) return true;
            switch (type) {
                case GGML_TYPE_Q2_K: return ne11 <= 128;
                case GGML_TYPE_Q6_K: return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || ne11 <= 128;
                default: return true;
            }
        }
        return true;
    }
    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

extern "C" int ds4_mmq_should_use(int type_x, int64_t ne11, int64_t n_experts) {
    const int dev = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[dev].cc;
    const enum ggml_type t = (enum ggml_type) type_x;
    return ds4_should_use_mmq_impl(t, cc, ne11, n_experts) ? 1 : 0;
}

// ----------------------------------------------------------------------------
// Dense matmul implementation, shared across all three quant types.
//
// Computes  out[col, row] = sum_k W[row, k] * X[k, col]   with W in the
// type-specific block layout and X / out in F32 (X K-innermost row-major,
// out column-major out[col*M + row]).
//
// Mirrors upstream mmq.cu:154-159 (the no-ids branch) but builds mmq_args
// from plain pointers + shape ints instead of ggml_tensor introspection.
// ----------------------------------------------------------------------------

// Per-device singleton context. Owns the pool for stream-K fixup scratch.
// Phase 4 will make this per-stream as well; for now a single context per
// device is sufficient for the dense path.
namespace {

__global__ static void ds4_mmq_sanitize_f32_kernel(float *p, uint64_t n) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = p[i];
    if (!isfinite(v)) p[i] = 0.0f;
}

static void ds4_mmq_sanitize_f32(float *p, uint64_t n, cudaStream_t stream) {
    if (!p || n == 0) return;
    ds4_mmq_sanitize_f32_kernel<<<(unsigned)((n + 255u) / 256u), 256, 0, stream>>>(p, n);
}

ggml_backend_cuda_context * get_ctx_for_device(int device) {
    static ggml_backend_cuda_context * cached[GGML_CUDA_MAX_DEVICES] = {};
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) return nullptr;
    if (!cached[device]) {
        cached[device] = new ggml_backend_cuda_context(device);
    }
    return cached[device];
}
#ifndef GGML_USE_HIP

/* Exact dense Q8_0 GEMV for Spark verify batches: the TP rank's attention
 * q_b (K = 1024, 16384 rows) with 2..8 columns.
 *
 * mul_mat_q fixes the float result of every element through its stream-k
 * schedule (mmq_x 8, mmq_y 128, G CTAs, 8-block iterations): each Q8_0 block
 * contributes an exact int32 dot C; a CTA accumulates its blocks of a tile
 * in ascending order as sum += C*dA*dB; the CTA reaching the tile's end
 * stores its sum, the fixup adds the earlier CTAs' sums (accumulated from 0,
 * descending, skipping empty CTAs), and the sanitize pass zeroes non-finite
 * results.  This kernel streams each raw row once through registers (on
 * GB10 ld.global.v4 reads near bandwidth where cp.async staging does not),
 * computes the same int32 block sums with dp4a and replays exactly those
 * float chains, so its output equals quantize + mul_mat_q + fixup + sanitize
 * bit for bit, without the fixup scratch and the extra launches. */
constexpr int DS4_Q8_GEMV_K = 1024;
constexpr int DS4_Q8_GEMV_BLOCKS = DS4_Q8_GEMV_K / QK8_0;               /* one block per lane */
constexpr int DS4_Q8_GEMV_ROW_U4 = DS4_Q8_GEMV_BLOCKS * (int)sizeof(block_q8_0) / 16;
constexpr int DS4_Q8_GEMV_WARPS = 8;
constexpr int DS4_Q8_GEMV_MMQ_Y = 128;
constexpr int DS4_Q8_GEMV_ITER_BLOCKS = MMQ_ITER_K / QK8_0;
static_assert(DS4_Q8_GEMV_BLOCKS == WARP_SIZE, "one Q8_0 block per lane");
static_assert(DS4_Q8_GEMV_ROW_U4 * 16 == DS4_Q8_GEMV_BLOCKS * (int)sizeof(block_q8_0),
              "rows are whole 16-byte units");
static_assert(DS4_Q8_GEMV_ROW_U4 <= 3 * WARP_SIZE, "a row is at most three uint4 per lane");

/* First k-block unit of stream-k CTA b, as mul_mat_q and its fixup compute it. */
__device__ __forceinline__ static int ds4_q8_gemv_sk_unit(int b, int units, int G) {
    const int k = (int)((int64_t)b * units / G);
    return k - (k % DS4_Q8_GEMV_BLOCKS) % DS4_Q8_GEMV_ITER_BLOCKS;
}

/* One CTA's chain over blocks [b0, b1) of a tile: sum += C*dA*dB. */
__device__ __forceinline__ static float ds4_q8_gemv_chain(const float *c, const float *da, const float *db,
                                                          int b0, int b1) {
    float sum = 0.0f;
    for (int b = b0; b < b1; b++) sum = __fmaf_rn(__fmul_rn(c[b], da[b]), db[b], sum);
    return sum;
}

template <int ncols>
__global__ static void __launch_bounds__(DS4_Q8_GEMV_WARPS * WARP_SIZE)
ds4_mmq_q8_0_exact_gemv_kernel(const block_q8_0 * __restrict__ W, const block_q8_1_mmq * __restrict__ Y,
                               float * __restrict__ out, const int M, const int G) {
    /* The row stage keeps one spare uint4: the last lane's funnel shift reads
     * one word past the row.  Per-column rows are padded to 33 floats so the
     * chain lanes (one per column) read the same block in different banks. */
    __shared__ uint4 stage[DS4_Q8_GEMV_WARPS][DS4_Q8_GEMV_ROW_U4 + 1];
    __shared__ float s_c[DS4_Q8_GEMV_WARPS][ncols][DS4_Q8_GEMV_BLOCKS + 1];
    __shared__ float s_da[DS4_Q8_GEMV_WARPS][DS4_Q8_GEMV_BLOCKS];
    __shared__ float s_db[ncols][DS4_Q8_GEMV_BLOCKS + 1];
    const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
    const int units = M / DS4_Q8_GEMV_MMQ_Y * DS4_Q8_GEMV_BLOCKS;
    if (lane == 0) stage[warp][DS4_Q8_GEMV_ROW_U4] = make_uint4(0, 0, 0, 0);

    /* This lane's activation block for every column stays in registers. */
    int yq[ncols][QI8_0];
    {
        const int kc = lane / 4, sub = lane % 4;
#pragma unroll
        for (int c = 0; c < ncols; c++) {
            const block_q8_1_mmq *yb = Y + kc * ncols + c;
            const int4 a = ((const int4 *)yb->qs)[2 * sub], b = ((const int4 *)yb->qs)[2 * sub + 1];
            yq[c][0] = a.x; yq[c][1] = a.y; yq[c][2] = a.z; yq[c][3] = a.w;
            yq[c][4] = b.x; yq[c][5] = b.y; yq[c][6] = b.z; yq[c][7] = b.w;
            if (warp == 0) s_db[c][lane] = yb->d4[sub];
        }
    }
    __syncthreads();

    const int nwarps = gridDim.x * DS4_Q8_GEMV_WARPS;
    int row = blockIdx.x * DS4_Q8_GEMV_WARPS + warp;
    /* Rows stream through registers one row ahead. */
    auto load = [&](int r, uint4 (&v)[3]) {
        const uint4 *src = (const uint4 *)(W + (size_t)r * DS4_Q8_GEMV_BLOCKS);
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const int k = lane + WARP_SIZE * j;
            v[j] = (r < M && k < DS4_Q8_GEMV_ROW_U4) ? __ldcs(src + k) : make_uint4(0, 0, 0, 0);
        }
    };
    uint4 cur[3], next[3];
    load(row, cur);
    for (; row < M; row += nwarps) {
        load(row + nwarps, next);
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const int k = lane + WARP_SIZE * j;
            if (k < DS4_Q8_GEMV_ROW_U4) stage[warp][k] = cur[j];
        }
        __syncwarp();

        /* Block `lane` of the row: half d, then 32 int8, 34 bytes in all. */
        const uint32_t *w32 = (const uint32_t *)stage[warp];
        const int byte = (int)sizeof(block_q8_0) * lane;
        const uint16_t dbits = (uint16_t)(w32[byte / 4] >> (byte % 4 * 8));
        const int qbyte = byte + (int)sizeof(ggml_half), qw = qbyte / 4, sh = qbyte % 4 * 8;
        int q[QI8_0];
#pragma unroll
        for (int i = 0; i < QI8_0; i++) q[i] = (int)__funnelshift_r(w32[qw + i], w32[qw + i + 1], sh);
#pragma unroll
        for (int c = 0; c < ncols; c++) {
            int sumi = 0;
#pragma unroll
            for (int i = 0; i < QI8_0; i++) sumi = ggml_cuda_dp4a(q[i], yq[c][i], sumi);
            s_c[warp][c][lane] = (float)sumi;
        }
        s_da[warp][lane] = __half2float(__ushort_as_half(dbits));
        __syncwarp();

        if (lane < ncols) {
            const int c = lane;
            const int ts = row / DS4_Q8_GEMV_MMQ_Y * DS4_Q8_GEMV_BLOCKS, te = ts + DS4_Q8_GEMV_BLOCKS;
            /* The CTA holding the tile's last unit, then the fixup walk. */
            int bend = (int)((int64_t)(te - 1) * G / units);
            while (bend + 1 < G && ds4_q8_gemv_sk_unit(bend + 1, units, G) <= te - 1) bend++;
            while (bend > 0 && ds4_q8_gemv_sk_unit(bend, units, G) > te - 1) bend--;
            const float *cc = s_c[warp][c], *da = s_da[warp], *db = s_db[c];
            const int kend = ds4_q8_gemv_sk_unit(bend, units, G);
            const int e0 = max(kend, ts) - ts;
            float v = ds4_q8_gemv_chain(cc, da, db, e0, DS4_Q8_GEMV_BLOCKS);
            if (e0 > 0) {
                float fix = 0.0f;
                bool any = false;
                int stop = kend;
                for (int b = bend - 1; b >= 0; b--) {
                    const int kbc = ds4_q8_gemv_sk_unit(b, units, G);
                    if (kbc == stop) continue;                     /* had no data */
                    fix += ds4_q8_gemv_chain(cc, da, db, max(kbc, ts) - ts, min(stop, te) - ts);
                    any = true;
                    if (kbc <= ts) break;
                    stop = kbc;
                }
                if (any) v += fix;
            }
            out[(size_t)c * M + row] = isfinite(v) ? v : 0.0f;
        }
        __syncwarp();
#pragma unroll
        for (int j = 0; j < 3; j++) cur[j] = next[j];
    }
}

/* One wave of the ncols kernel on this device; 0 when it cannot run. */
template <int ncols>
static int ds4_mmq_q8_0_exact_gemv_blocks(int dev) {
    static int per_sm[GGML_CUDA_MAX_DEVICES] = {};             /* 0 unknown, -1 unavailable */
    if (per_sm[dev] == 0) {
        int n = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, ds4_mmq_q8_0_exact_gemv_kernel<ncols>,
                                                          DS4_Q8_GEMV_WARPS * WARP_SIZE, 0) != cudaSuccess ||
            n <= 0) {
            (void)cudaGetLastError();
            n = -1;
        }
        per_sm[dev] = n;
    }
    return per_sm[dev] > 0 ? per_sm[dev] * ggml_cuda_info().devices[dev].nsm : 0;
}

static int ds4_mmq_q8_0_exact_gemv_blocks(int dev, int N) {
    switch (N) {
    case 2: return ds4_mmq_q8_0_exact_gemv_blocks<2>(dev);
    case 3: return ds4_mmq_q8_0_exact_gemv_blocks<3>(dev);
    case 4: return ds4_mmq_q8_0_exact_gemv_blocks<4>(dev);
    case 5: return ds4_mmq_q8_0_exact_gemv_blocks<5>(dev);
    case 6: return ds4_mmq_q8_0_exact_gemv_blocks<6>(dev);
    case 7: return ds4_mmq_q8_0_exact_gemv_blocks<7>(dev);
    case 8: return ds4_mmq_q8_0_exact_gemv_blocks<8>(dev);
    default: return 0;
    }
}

/* The same exact GEMV for K = 4096 (the TP rank's attention q_a and kv, 1024
 * and 512 rows), where rows are few: each row is spread over four warps, one
 * 1024-wide chunk each, and the stream-k chains of its tile run in parallel
 * lanes, one (column, CTA segment) each, from a per-tile segment table the
 * host derives with mul_mat_q's formula.  The end segment plus the earlier
 * ones accumulated from 0 in descending order is the fixup's combine. */
constexpr int DS4_Q8_GEMV4_BLOCKS = 4096 / QK8_0;
constexpr int DS4_Q8_GEMV4_ROWS = DS4_Q8_GEMV_WARPS / (DS4_Q8_GEMV4_BLOCKS / WARP_SIZE);   /* rows per CTA step */
constexpr int DS4_Q8_GEMV4_MAX_TILES = 8;                                                  /* M <= 1024 */
constexpr int DS4_Q8_GEMV4_MAX_SEGS = DS4_Q8_GEMV4_BLOCKS / DS4_Q8_GEMV_ITER_BLOCKS;
static_assert(DS4_Q8_GEMV4_ROWS * DS4_Q8_GEMV4_BLOCKS == DS4_Q8_GEMV_WARPS * WARP_SIZE,
              "one block per lane of a CTA step");
static_assert(8 * DS4_Q8_GEMV4_MAX_SEGS <= DS4_Q8_GEMV4_BLOCKS, "a row's lanes cover every (column, segment)");

/* The CTA segments of each tile: block bounds within the tile, ascending.
 * Passed by value and copied to shared memory word by word with constant
 * indices, so no SM needs dynamic parameter indexing. */
union ds4_q8_gemv4_segs {
    struct {
        uint8_t nseg[DS4_Q8_GEMV4_MAX_TILES];
        uint8_t bound[DS4_Q8_GEMV4_MAX_TILES][DS4_Q8_GEMV4_MAX_SEGS + 1];
    } t;
    uint32_t w[(DS4_Q8_GEMV4_MAX_TILES * (DS4_Q8_GEMV4_MAX_SEGS + 2) + 3) / 4];
};
static_assert(sizeof(((ds4_q8_gemv4_segs *)nullptr)->t) <= sizeof(((ds4_q8_gemv4_segs *)nullptr)->w),
              "the word view covers the table");

template <int ncols, bool full_row = false>
__global__ static void __launch_bounds__(DS4_Q8_GEMV_WARPS * WARP_SIZE)
ds4_mmq_q8_0_exact_gemv4_kernel(const block_q8_0 * __restrict__ W, const block_q8_1_mmq * __restrict__ Y,
                                float * __restrict__ out, const int M, const ds4_q8_gemv4_segs segs_param) {
    constexpr int blocks = DS4_Q8_GEMV4_BLOCKS, chunks = blocks / WARP_SIZE;
    constexpr int seg_words = sizeof(segs_param.w) / sizeof(uint32_t);
    __shared__ uint4 stage[DS4_Q8_GEMV_WARPS][DS4_Q8_GEMV_ROW_U4 + 1];
    __shared__ float s_c[DS4_Q8_GEMV4_ROWS][ncols][blocks + 1];
    __shared__ float s_da[DS4_Q8_GEMV4_ROWS][blocks];
    __shared__ float s_db[ncols][blocks + 1];
    __shared__ float s_part[DS4_Q8_GEMV4_ROWS][ncols][DS4_Q8_GEMV4_MAX_SEGS + 1];
    __shared__ ds4_q8_gemv4_segs segs;
    const int lane = threadIdx.x % WARP_SIZE, warp = threadIdx.x / WARP_SIZE;
    const int slot = warp / chunks, chunk = warp % chunks;
    if (lane == 0) stage[warp][DS4_Q8_GEMV_ROW_U4] = make_uint4(0, 0, 0, 0);
    if (!full_row && threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < seg_words; i++) segs.w[i] = segs_param.w[i];
    }
    if (warp == 0) {
        for (int b = lane; b < blocks; b += WARP_SIZE) {
#pragma unroll
            for (int c = 0; c < ncols; c++) s_db[c][b] = Y[b / 4 * ncols + c].d4[b % 4];
        }
    }
    __syncthreads();

    /* This warp's chunk of its row streams through registers one step ahead. */
    auto load = [&](int r, uint4 (&v)[3]) {
        const uint4 *src = (const uint4 *)(W + (size_t)r * blocks + chunk * WARP_SIZE);
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const int k = lane + WARP_SIZE * j;
            v[j] = (r < M && k < DS4_Q8_GEMV_ROW_U4) ? __ldcs(src + k) : make_uint4(0, 0, 0, 0);
        }
    };
    uint4 cur[3], next[3];
    load(blockIdx.x * DS4_Q8_GEMV4_ROWS + slot, cur);
    for (int step = blockIdx.x; step * DS4_Q8_GEMV4_ROWS < M; step += gridDim.x) {
        const int row = step * DS4_Q8_GEMV4_ROWS + slot;
        load(row + gridDim.x * DS4_Q8_GEMV4_ROWS, next);
#pragma unroll
        for (int j = 0; j < 3; j++) {
            const int k = lane + WARP_SIZE * j;
            if (k < DS4_Q8_GEMV_ROW_U4) stage[warp][k] = cur[j];
        }
        __syncwarp();

        /* Block chunk*32 + lane: half d, then 32 int8, 34 bytes in all. */
        const uint32_t *w32 = (const uint32_t *)stage[warp];
        const int byte = (int)sizeof(block_q8_0) * lane;
        const uint16_t dbits = (uint16_t)(w32[byte / 4] >> (byte % 4 * 8));
        const int qbyte = byte + (int)sizeof(ggml_half), qw = qbyte / 4, sh = qbyte % 4 * 8;
        int q[QI8_0];
#pragma unroll
        for (int i = 0; i < QI8_0; i++) q[i] = (int)__funnelshift_r(w32[qw + i], w32[qw + i + 1], sh);
        const int b = chunk * WARP_SIZE + lane;
#pragma unroll
        for (int c = 0; c < ncols; c++) {
            const int4 *ys = (const int4 *)Y[b / 4 * ncols + c].qs + 2 * (b % 4);
            const int4 y0 = __ldg(ys), y1 = __ldg(ys + 1);
            const int y[QI8_0] = {y0.x, y0.y, y0.z, y0.w, y1.x, y1.y, y1.z, y1.w};
            int sumi = 0;
#pragma unroll
            for (int i = 0; i < QI8_0; i++) sumi = ggml_cuda_dp4a(q[i], y[i], sumi);
            s_c[slot][c][b] = (float)sumi;
        }
        s_da[slot][b] = __half2float(__ushort_as_half(dbits));
        __syncthreads();

        if constexpr (full_row) {
            /* With one MMQ CTA per row tile there is no stream-K fixup:
             * each output accumulates all 128 block products in order. */
            if (chunk == 0 && lane < ncols && row < M) {
                float sum = 0.0f;
                for (int bb = 0; bb < blocks; bb++) {
                    sum = __fmaf_rn(__fmul_rn(s_c[slot][lane][bb], s_da[slot][bb]),
                                   s_db[lane][bb], sum);
                }
                out[(size_t)lane * M + row] = isfinite(sum) ? sum : 0.0f;
            }
            __syncthreads();
        } else {
            /* The row's 128 lanes: one (column, segment) chain each, ascending. */
            const int tile = row / DS4_Q8_GEMV_MMQ_Y, nseg = segs.t.nseg[tile];
            {
                const int k = chunk * WARP_SIZE + lane, c = k % ncols, s = k / ncols;
                if (c < ncols && s < nseg && row < M) {
                    float sum = 0.0f;
                    for (int bb = segs.t.bound[tile][s]; bb < segs.t.bound[tile][s + 1]; bb++)
                        sum = __fmaf_rn(__fmul_rn(s_c[slot][c][bb], s_da[slot][bb]), s_db[c][bb], sum);
                    s_part[slot][c][s] = sum;
                }
            }
            __syncthreads();

            /* The end CTA's sum plus the earlier ones from 0, descending (the
             * fixup), then the sanitize. */
            if (chunk == 0 && lane < ncols && row < M) {
                float v = s_part[slot][lane][nseg - 1];
                if (nseg > 1) {
                    float fix = 0.0f;
                    for (int s = nseg - 2; s >= 0; s--) fix += s_part[slot][lane][s];
                    v += fix;
                }
                out[(size_t)lane * M + row] = isfinite(v) ? v : 0.0f;
            }
        }
#pragma unroll
        for (int j = 0; j < 3; j++) cur[j] = next[j];
    }
}

/* mul_mat_q's stream-k segments of every tile for the q_a (1024) or kv (512)
 * rows: G as mul_mat_q_case picks it, each CTA's first block as mul_mat_q
 * computes it.  Built once per device and shape; null when the shape does
 * not fit the table. */
static const ds4_q8_gemv4_segs *ds4_q8_gemv4_segments(int dev, int M) {
    static ds4_q8_gemv4_segs table[GGML_CUDA_MAX_DEVICES][2];
    static int8_t state[GGML_CUDA_MAX_DEVICES][2] = {};          /* 0 unknown, 1 ready, -1 unavailable */
    const int which = M == 1024 ? 0 : M == 512 ? 1 : -1;
    if (which < 0 || dev < 0 || dev >= GGML_CUDA_MAX_DEVICES) return nullptr;
    if (state[dev][which] == 0) {
        ds4_q8_gemv4_segs s = {};
        const int B = DS4_Q8_GEMV4_BLOCKS, ntiles = M / DS4_Q8_GEMV_MMQ_Y, nsm = ggml_cuda_info().devices[dev].nsm;
        bool ok = ntiles <= DS4_Q8_GEMV4_MAX_TILES && nsm > 0;
        if (ok) {
            const int nwaves = (ntiles + nsm - 1) / nsm;
            const int G = 100 * ntiles / (nsm * nwaves) >= 90 ? ntiles : nsm;
            const int units = ntiles * B;
            auto first = [&](int b) {
                if (b >= G) return units;
                const int k = (int)((int64_t)b * units / G);
                return k - (k % B) % DS4_Q8_GEMV_ITER_BLOCKS;
            };
            for (int t = 0; t < ntiles && ok; t++) {
                const int ts = t * B, te = ts + B;
                int m = 0;
                for (int b = 0; b < G && ok; b++) {
                    const int s0 = std::max(first(b), ts), s1 = std::min(first(b + 1), te);
                    if (s1 <= s0) continue;                            /* no data in this tile */
                    if (m == DS4_Q8_GEMV4_MAX_SEGS || (m > 0 && s.t.bound[t][m] != s0 - ts)) { ok = false; break; }
                    s.t.bound[t][m] = (uint8_t)(s0 - ts);
                    s.t.bound[t][m + 1] = (uint8_t)(s1 - ts);
                    m++;
                }
                ok = ok && m >= 1 && s.t.bound[t][0] == 0 && s.t.bound[t][m] == B;
                s.t.nseg[t] = (uint8_t)m;
            }
        }
        table[dev][which] = s;
        state[dev][which] = ok ? 1 : -1;
    }
    return state[dev][which] > 0 ? &table[dev][which] : nullptr;
}

/* One wave of the K = 4096 kernel on this device; 0 when it cannot run. */
template <int ncols>
static int ds4_mmq_q8_0_exact_gemv4_blocks(int dev) {
    static int per_sm[GGML_CUDA_MAX_DEVICES] = {};             /* 0 unknown, -1 unavailable */
    if (per_sm[dev] == 0) {
        int n = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, ds4_mmq_q8_0_exact_gemv4_kernel<ncols>,
                                                          DS4_Q8_GEMV_WARPS * WARP_SIZE, 0) != cudaSuccess ||
            n <= 0) {
            (void)cudaGetLastError();
            n = -1;
        }
        /* Limit the six-row grid to leave scheduling room for the
         * concurrent compressor/indexer work. */
        if (ncols == 6 && n > 2) n = 2;
        per_sm[dev] = n;
    }
    return per_sm[dev] > 0 ? per_sm[dev] * ggml_cuda_info().devices[dev].nsm : 0;
}

static int ds4_mmq_q8_0_exact_gemv4_blocks(int dev, int N) {
    switch (N) {
    case 2: return ds4_mmq_q8_0_exact_gemv4_blocks<2>(dev);
    case 3: return ds4_mmq_q8_0_exact_gemv4_blocks<3>(dev);
    case 4: return ds4_mmq_q8_0_exact_gemv4_blocks<4>(dev);
    case 5: return ds4_mmq_q8_0_exact_gemv4_blocks<5>(dev);
    case 6: return ds4_mmq_q8_0_exact_gemv4_blocks<6>(dev);
    case 7: return ds4_mmq_q8_0_exact_gemv4_blocks<7>(dev);
    case 8: return ds4_mmq_q8_0_exact_gemv4_blocks<8>(dev);
    default: return 0;
    }
}

template <int ncols>
static void ds4_mmq_q8_0_exact_gemv4_launch(const void *W, const void *Y, float *out, int M, int dev,
                                            cudaStream_t stream) {
    ds4_mmq_q8_0_exact_gemv4_kernel<ncols><<<ds4_mmq_q8_0_exact_gemv4_blocks<ncols>(dev),
                                             DS4_Q8_GEMV_WARPS * WARP_SIZE, 0, stream>>>(
            (const block_q8_0 *)W, (const block_q8_1_mmq *)Y, out, M, *ds4_q8_gemv4_segments(dev, M));
}

static void ds4_mmq_q8_0_exact_gemv4(const void *W, const void *Y, float *out, int M, int N, int dev,
                                     cudaStream_t stream) {
    switch (N) {
    case 2: ds4_mmq_q8_0_exact_gemv4_launch<2>(W, Y, out, M, dev, stream); break;
    case 3: ds4_mmq_q8_0_exact_gemv4_launch<3>(W, Y, out, M, dev, stream); break;
    case 4: ds4_mmq_q8_0_exact_gemv4_launch<4>(W, Y, out, M, dev, stream); break;
    case 5: ds4_mmq_q8_0_exact_gemv4_launch<5>(W, Y, out, M, dev, stream); break;
    case 6: ds4_mmq_q8_0_exact_gemv4_launch<6>(W, Y, out, M, dev, stream); break;
    case 7: ds4_mmq_q8_0_exact_gemv4_launch<7>(W, Y, out, M, dev, stream); break;
    case 8: ds4_mmq_q8_0_exact_gemv4_launch<8>(W, Y, out, M, dev, stream); break;
    }
}

template <int ncols>
static int ds4_mmq_q8_0_head_blocks(int dev) {
    static int per_sm[GGML_CUDA_MAX_DEVICES] = {};
    if (per_sm[dev] == 0) {
        int n = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,
                ds4_mmq_q8_0_exact_gemv4_kernel<ncols, true>,
                DS4_Q8_GEMV_WARPS * WARP_SIZE, 0) != cudaSuccess || n <= 0) {
            (void)cudaGetLastError();
            n = -1;
        }
        per_sm[dev] = n;
    }
    return per_sm[dev] > 0 ? per_sm[dev] * ggml_cuda_info().devices[dev].nsm : 0;
}

static bool ds4_mmq_q8_0_head_ok(int dev, int M, int N) {
    if (M != 64640 || (N != 5 && N != 6 && N != 8) || M % DS4_Q8_GEMV_MMQ_Y != 0) return false;
    const int nsm = ggml_cuda_info().devices[dev].nsm;
    if (nsm <= 0) return false;
    const int tiles = M / DS4_Q8_GEMV_MMQ_Y;
    const int waves = (tiles + nsm - 1) / nsm;
    if (100 * tiles / (nsm * waves) < 90) return false;
    return (N == 5 ? ds4_mmq_q8_0_head_blocks<5>(dev) :
            N == 6 ? ds4_mmq_q8_0_head_blocks<6>(dev) : ds4_mmq_q8_0_head_blocks<8>(dev)) > 0;
}

template <int ncols>
static void ds4_mmq_q8_0_head_launch(const void *W, const void *Y, float *out, int M, int dev,
                                    cudaStream_t stream) {
    ds4_q8_gemv4_segs unused = {};
    ds4_mmq_q8_0_exact_gemv4_kernel<ncols, true><<<ds4_mmq_q8_0_head_blocks<ncols>(dev),
            DS4_Q8_GEMV_WARPS * WARP_SIZE, 0, stream>>>(
            (const block_q8_0 *)W, (const block_q8_1_mmq *)Y, out, M, unused);
}

/* The measured Spark TP shapes only: attention projections and vocabulary
 * head. Everything else stays on mul_mat_q. */
static bool ds4_mmq_q8_0_exact_gemv_ok(int dev, const void *W, int M, int N, int K) {
    if (ggml_cuda_info().devices[dev].cc != GGML_CUDA_CC_DGX_SPARK ||
        get_mmq_y_host(GGML_CUDA_CC_DGX_SPARK) != DS4_Q8_GEMV_MMQ_Y ||
        N < 2 || N > 8 || ((uintptr_t)W & 15u) != 0) {
        return false;
    }
    if (K == DS4_Q8_GEMV_K && M == 16384) return ds4_mmq_q8_0_exact_gemv_blocks(dev, N) > 0;
    if (K == 4096 && ds4_mmq_q8_0_head_ok(dev, M, N)) return true;
    if (K == 4096 && (M == 1024 || M == 512)) {
        return ds4_q8_gemv4_segments(dev, M) != nullptr && ds4_mmq_q8_0_exact_gemv4_blocks(dev, N) > 0;
    }
    return false;
}

template <int ncols>
static void ds4_mmq_q8_0_exact_gemv_launch(const void *W, const void *Y, float *out, int M, int dev,
                                           cudaStream_t stream) {
    /* The stream-k grid mul_mat_q_case uses for this shape (one column tile). */
    const int nsm = ggml_cuda_info().devices[dev].nsm;
    const int ntiles = M / DS4_Q8_GEMV_MMQ_Y;
    const int nwaves = (ntiles + nsm - 1) / nsm;
    const int G = 100 * ntiles / (nsm * nwaves) >= 90 ? ntiles : nsm;
    ds4_mmq_q8_0_exact_gemv_kernel<ncols><<<ds4_mmq_q8_0_exact_gemv_blocks<ncols>(dev),
                                            DS4_Q8_GEMV_WARPS * WARP_SIZE, 0, stream>>>(
            (const block_q8_0 *)W, (const block_q8_1_mmq *)Y, out, M, G);
}

static void ds4_mmq_q8_0_exact_gemv(const void *W, const void *Y, float *out, int M, int N, int dev,
                                    cudaStream_t stream) {
    switch (N) {
    case 2: ds4_mmq_q8_0_exact_gemv_launch<2>(W, Y, out, M, dev, stream); break;
    case 3: ds4_mmq_q8_0_exact_gemv_launch<3>(W, Y, out, M, dev, stream); break;
    case 4: ds4_mmq_q8_0_exact_gemv_launch<4>(W, Y, out, M, dev, stream); break;
    case 5: ds4_mmq_q8_0_exact_gemv_launch<5>(W, Y, out, M, dev, stream); break;
    case 6: ds4_mmq_q8_0_exact_gemv_launch<6>(W, Y, out, M, dev, stream); break;
    case 7: ds4_mmq_q8_0_exact_gemv_launch<7>(W, Y, out, M, dev, stream); break;
    case 8: ds4_mmq_q8_0_exact_gemv_launch<8>(W, Y, out, M, dev, stream); break;
    }
}
#endif

template <ggml_type type>
bool ds4_mmq_k_tile_supported(const char *tag, int K, int cc) {
    if constexpr (type == GGML_TYPE_NVFP4) {
        if (blackwell_mma_available(cc) && K % MMQ_ITER_K_FP4 != 0) {
            fprintf(stderr,
                    "%s: Blackwell FP4 K=%d must be a multiple of %d\n",
                    tag, K, MMQ_ITER_K_FP4);
            return false;
        }
    }
    return true;
}

template <ggml_type type>
int ds4_mmq_dense_impl(
        const char  * tag,
        const void  * W,
        const float * X_f32,
        float       * out_f32,
        int           M,
        int           N,
        int           K,
        cudaStream_t  stream) {

    if (!W || !X_f32 || !out_f32) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (K <= 0 || M <= 0 || N <= 0) {
        fprintf(stderr, "%s: bad shape M=%d N=%d K=%d\n", tag, M, N, K);
        return -1;
    }
    if (K % 256 != 0) {
        // mmq requires K to be a multiple of the largest super-block size
        // it sees during the inner tile loop, which is QK_K=256.
        fprintf(stderr, "%s: K=%d must be a multiple of 256\n", tag, K);
        return -1;
    }

    const int dev = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[dev].cc;
    if (!ds4_mmq_k_tile_supported<type>(tag, K, cc)) return -1;

    ggml_backend_cuda_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get cuda context for device %d\n", tag, dev);
        return -1;
    }

    /* Task #22 fix: order the pool's cudaMallocAsync/cudaFreeAsync on the SAME
     * stream the kernels below launch on.  The pool defaults to
     * cudaStreamPerThread; with kernels on the legacy stream the RAII free is
     * ordered on an EMPTY stream, so the driver can recycle/remap the scratch
     * while the in-flight quantize/GEMM still reads it -> intermittent illegal
     * access under shape churn (the batched-draft early-step crash).  The vec
     * impls already do this (graph-capture fix); the batched impls were missed. */
    ds4_pool_set_stream(stream);

    // 1. Quantize F32 activations into the format consumed by MMQ. Blackwell
    //    MXFP4 retains Q8 activations, including on native FP4 hardware.
    const int64_t ne00         = K;
    const int64_t ne10_padded  = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const int64_t ne11         = N;
    const int64_t ne12         = 1;
    const int64_t ne13         = 1;

    const bool use_native_fp4 =
        type == GGML_TYPE_NVFP4 && blackwell_mma_available(cc);
    const size_t y_block_size = use_native_fp4
        ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4
        ? QK_FP4_MMQ : 4 * QK8_1;
    const size_t nbytes_src1_q8_1 =
        ne13 * ne12 * ne11 * ne10_padded * y_block_size /
            y_values_per_block +
        get_mmq_x_max_host(cc) * sizeof(block_q8_1_mmq);

    ggml_cuda_pool_alloc<char> src1_q8_1_pool;
    char *src1_q8_1 = nullptr;
    if (void *scratch = ds4_mmq_aligned_q81_scratch(
            dev, nbytes_src1_q8_1)) {
        src1_q8_1 = (char *)scratch;
    } else {
        src1_q8_1_pool.alloc(ctx->pool(), nbytes_src1_q8_1);
        src1_q8_1 = src1_q8_1_pool.get();
    }

    // S1.1a fix: the mmq Y (activation) buffer is over-allocated for the kernel's
    // tail-tile reads (the +mmq_x_max blocks above), and ne11 columns may not fill
    // the final column tile -- but quantize_mmq_q8_1_cuda only writes the ne11 valid
    // columns.  The mmq kernel (mmq.cuh:3528) unconditionally loads the full column
    // tile, reading the never-written tail.  Pool allocs reuse stale device memory,
    // so that tail is non-deterministic: any allocator/stream perturbation (e.g. an
    // MTP draft's cudaMalloc) changes it and flips a near-threshold argmax in the
    // batched forward (confirmed by compute-sanitizer --tool initcheck on a PRO6000
    // / sm_120: 4-byte uninitialized __global__ read in mul_mat_q_process_tile).
    // The tail's dot-products are masked out by write_back, so only their
    // non-determinism matters; zero the buffer so the tail is a deterministic zero
    // (a zero q8_1 block contributes 0 to the dot product).
#ifndef GGML_USE_HIP
    // The exact Q8_0 GEMV reads only the valid columns: no memset there.
    bool exact_gemv = false;
    if constexpr (type == GGML_TYPE_Q8_0) exact_gemv = ds4_mmq_q8_0_exact_gemv_ok(dev, W, M, N, K);
    if (!exact_gemv)
#endif
    ybuf_memset(src1_q8_1, nbytes_src1_q8_1, stream);

    if (use_native_fp4) {
        quantize_mmq_fp4_cuda(
            X_f32, /*ids=*/nullptr, (void *)src1_q8_1,
            type, /*ne00=*/K, /*s11=*/(int64_t)K, /*s12=*/0, /*s13=*/0,
            /*ne0=*/ne10_padded, /*ne1=*/ne11, /*ne2=*/ne12, /*ne3=*/ne13,
            stream);
    } else {
        quantize_mmq_q8_1_cuda(
            X_f32, /*ids=*/nullptr, (void *)src1_q8_1,
            type, /*ne00=*/K, /*s11=*/(int64_t)K, /*s12=*/0, /*s13=*/0,
            /*ne0=*/ne10_padded, /*ne1=*/ne11, /*ne2=*/ne12, /*ne3=*/ne13,
            stream);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: quantize failed: %s\n", tag, cudaGetErrorString(err));
        return -2;
    }
#ifndef GGML_USE_HIP

    if (exact_gemv) {
        if (out_memset_enabled()) {
            (void)cudaMemsetAsync(out_f32, 0, (size_t)M * (size_t)N * sizeof(float), stream);
        }
        if (K == 4096 && M == 64640) {
            if (N == 5) ds4_mmq_q8_0_head_launch<5>(W, src1_q8_1, out_f32, M, dev, stream);
            else if (N == 6) ds4_mmq_q8_0_head_launch<6>(W, src1_q8_1, out_f32, M, dev, stream);
            else ds4_mmq_q8_0_head_launch<8>(W, src1_q8_1, out_f32, M, dev, stream);
        } else if (K == 4096) ds4_mmq_q8_0_exact_gemv4(W, src1_q8_1, out_f32, M, N, dev, stream);
        else ds4_mmq_q8_0_exact_gemv(W, src1_q8_1, out_f32, M, N, dev, stream);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "%s: exact q8_0 gemv launch failed: %s\n", tag, cudaGetErrorString(err));
            return -3;
        }
        return 0;
    }
#endif

    // 2. Build mmq_args. stride_row_x is in WEIGHT BLOCKS per row, which
    //    is K / blck_size(type). Q8_0 has block size 32; Q2_K and IQ2_XXS
    //    are K-quants with block size 256.
    const int64_t blck   = ggml_blck_size(type);
    const int64_t s01    = (int64_t)K / blck;
    const int64_t s1     = (int64_t)M;
    const int64_t s12    = ne11 * ne10_padded * y_block_size /
                           (y_values_per_block * sizeof(int));
    const int64_t s13    = ne12 * s12;

    const bool use_stream_k =
        (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA) ||
        GGML_CUDA_CC_IS_CDNA(cc);

    if (out_memset_enabled()) {
        (void)cudaMemsetAsync(out_f32, 0, (size_t)M * (size_t)N * sizeof(float), stream);
    }

    const mmq_args args = {
        /*x=*/(const char *)W,
        /*type_x=*/type,
        /*y=*/(const int *)src1_q8_1,
        /*ids_dst=*/nullptr,
        /*expert_bounds=*/nullptr,
        /*dst=*/out_f32,
        /*ncols_x=*/ne00,    /*nrows_x=*/(int64_t)M,    /*ncols_dst=*/ne11,
        /*stride_row_x=*/s01,/*ncols_y=*/ne11,          /*nrows_dst=*/s1,
        /*nchannels_x=*/1,   /*nchannels_y=*/1,
        /*stride_channel_x=*/0, /*stride_channel_y=*/s12, /*stride_channel_dst=*/0,
        /*nsamples_x=*/1,    /*nsamples_y=*/1,
        /*stride_sample_x=*/0, /*stride_sample_y=*/s13, /*stride_sample_dst=*/0,
        /*use_stream_k=*/use_stream_k,
        /*ncols_max=*/ne11,
    };

    mul_mat_q_case<type>(*ctx, args, stream);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: mul_mat_q_case launch failed: %s\n", tag, cudaGetErrorString(err));
        return -3;
    }
    ds4_mmq_sanitize_f32(out_f32, (uint64_t)M * (uint64_t)N, stream);
    return 0;
}

} // anonymous namespace

extern "C" int ds4_mmq_q8_0_dense(
        const void * W, const float * X, float * out,
        int M, int N, int K, cudaStream_t stream) {
    return ds4_mmq_dense_impl<GGML_TYPE_Q8_0>("ds4_mmq_q8_0_dense", W, X, out, M, N, K, stream);
}

/* p5a verify instrument: run the REFERENCE quantizer (exact dense_impl
 * parameters) into a caller buffer so producers can be diffed
 * byte-for-byte against it (DS4_CUDA_OUTA_Q8EMIT_VERIFY). */
extern "C" int ds4_mmq_q8_0_quantize_ref(
        const float * X, void * y, size_t y_bytes, int N, int K,
        cudaStream_t stream) {
    if (!X || !y || N <= 0 || K <= 0 || K % 256 != 0) return -1;
    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const int dev = ggml_cuda_get_device();
    ggml_backend_cuda_context * ctx = get_ctx_for_device(dev);
    if (!ctx) return -1;
    ds4_pool_set_stream(stream);
    const size_t need = (size_t)N * ne10_padded * sizeof(block_q8_1) / QK8_1;
    if (y_bytes < need) return -1;
    (void)cudaMemsetAsync(y, 0, y_bytes, stream);
    quantize_mmq_q8_1_cuda(
        X, /*ids=*/nullptr, y, GGML_TYPE_Q8_0,
        /*ne00=*/K, /*s11=*/(int64_t)K, /*s12=*/0, /*s13=*/0,
        /*ne0=*/ne10_padded, /*ne1=*/(int64_t)N, /*ne2=*/1, /*ne3=*/1, stream);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}

/* v0.5 flat-pool p5a: dense Q8_0 mmq consuming a PRODUCER-EMITTED
 * block_q8_1_mmq activation buffer (the fused own out_a kernel dual-emits
 * the q8_1 of `low` in its epilogue, op-for-op equal to
 * quantize_mmq_q8_1<D4> -- the batched sibling of the M2-Inc2a
 * producer-codes affordance on the vec entry).  The caller owns the
 * buffer: all N*(K/128) blocks written by the producer, PLUS the
 * mmq_x_max tail-tile slack which THIS entry zeroes (S1.1a determinism;
 * the producer's sticky scratch may hold stale bytes).  Requires the
 * padded row width to equal K so the producer's block addressing
 * (ib = kseg*N + row) matches the quantizer's exactly. */
static int ds4_q8_0_dense_preq(
        const void * W, const void * Y_q8_mmq, size_t y_bytes, float * out,
        int M, int N, int K, cudaStream_t stream, bool half_rows, int batches, bool pad) {
    const char *tag = "ds4_mmq_q8_0_dense_preq";
    if (!W || !Y_q8_mmq || !out) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (K <= 0 || M <= 0 || N <= 0 || K % 256 != 0) {
        fprintf(stderr, "%s: bad shape M=%d N=%d K=%d\n", tag, M, N, K);
        return -1;
    }
    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    if (ne10_padded != (int64_t)K) return -1;  /* producer layout requires no row padding */

    const int dev = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[dev].cc;
    ggml_backend_cuda_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get cuda context for device %d\n", tag, dev);
        return -1;
    }
    ds4_pool_set_stream(stream);

    const size_t data_bytes =
        (size_t)batches * N * (size_t)ne10_padded * sizeof(block_q8_1) / QK8_1;
    const size_t slack_bytes =
        (size_t)get_mmq_x_max_host(cc) * sizeof(block_q8_1_mmq);
    if (y_bytes < data_bytes + slack_bytes) {
        fprintf(stderr, "%s: y buffer too small (%zu < %zu)\n", tag,
                y_bytes, data_bytes + slack_bytes);
        return -1;
    }
    /* Tail-tile slack: deterministic zeros (S1.1a).  ~18 KiB, stream-ordered
     * after the producer's emit on the same stream. */
    if (pad && cudaMemsetAsync((char *)Y_q8_mmq + data_bytes, 0, slack_bytes, stream) != cudaSuccess)
        return -2;

    const int64_t s01 = (int64_t)K / QK8_0;
    const int64_t s12 = (int64_t)N * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));

    const bool use_stream_k =
        (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA) ||
        GGML_CUDA_CC_IS_CDNA(cc);

    if (out_memset_enabled()) {
        (void)cudaMemsetAsync(out, 0, (size_t)M * N * batches * sizeof(float), stream);
    }

    const mmq_args args = {
        /*x=*/(const char *)W,
        /*type_x=*/GGML_TYPE_Q8_0,
        /*y=*/(const int *)Y_q8_mmq,
        /*ids_dst=*/nullptr,
        /*expert_bounds=*/nullptr,
        /*dst=*/out,
        /*ncols_x=*/(int64_t)K, /*nrows_x=*/(int64_t)M, /*ncols_dst=*/(int64_t)N,
        /*stride_row_x=*/s01,   /*ncols_y=*/(int64_t)N, /*nrows_dst=*/(int64_t)M,
        /*nchannels_x=*/1,   /*nchannels_y=*/1,
        /*stride_channel_x=*/0, /*stride_channel_y=*/s12, /*stride_channel_dst=*/0,
        /*nsamples_x=*/1,    /*nsamples_y=*/1,
        /*stride_sample_x=*/0, /*stride_sample_y=*/s12, /*stride_sample_dst=*/0,
        /*use_stream_k=*/use_stream_k,
        /*ncols_max=*/(int64_t)N,
        /*x_soa=*/nullptr, /*soa_blocks=*/0, /*half_rows=*/half_rows, /*prompt_batches=*/batches,
    };
    mul_mat_q_case<GGML_TYPE_Q8_0>(*ctx, args, stream);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: mul_mat_q_case launch failed: %s\n", tag, cudaGetErrorString(err));
        return -3;
    }
    ds4_mmq_sanitize_f32(out, (uint64_t)M * N * batches, stream);
    return 0;
}

extern "C" int ds4_mmq_q8_0_dense_preq(
        const void * W, const void * Y_q8_mmq, size_t y_bytes, float * out,
        int M, int N, int K, cudaStream_t stream) {
    return ds4_q8_0_dense_preq(W, Y_q8_mmq, y_bytes, out, M, N, K, stream, false, 1, true);
}

// Match the reference grid. With at least one tile per CTA the
// reduction has at most one split, at an MMQ_ITER_K boundary.
// Zero disables D2R, one denotes unsplit tiles, otherwise return the
// actual number of blocks used to partition the K dimension.
static int ds4_prompt_grid(int m, int n, int k, int half_rows, int *width = nullptr) {
    if (m < 1280 || m > 22528 || m % 128 || n <= 8 || n > 512 ||
        k < 1536 || k > 22528 || k % 512) return 0;
    const auto &dev = ggml_cuda_info().devices[ggml_cuda_get_device()];
    if (dev.cc != GGML_CUDA_CC_DGX_SPARK || dev.nsm <= 0 || dev.nsm % 2 ||
        !ds4_mmq_q8_0_dense_d2r_available(dev.cc)) return 0;
    const int nsm = dev.nsm / (half_rows ? 2 : 1);
    const int x = mmq_select_x<GGML_TYPE_Q8_0>(n);
    if (!x || get_mmq_y_host(dev.cc) != 128) return 0;
    const int tiles = (m / 128) * ((n + x - 1) / x);
    const int blocks = mmq_stream_k_blocks(dev.cc, nsm, tiles);
    // The two column warps work in pairs of eight. A single tile can
    // be padded to that width without changing any split. For multiple
    // tiles keep the reference width so the fixup lands on the same rows.
    const int pitch = n <= x ? (n + 15) / 16 * 16 : x;
    if (pitch % 16 || pitch > 128 || tiles < blocks) return 0;
    if (width) *width = pitch;
    return tiles % blocks == 0 ? 1 : blocks;
}

extern "C" int ds4_mmq_q8_0_prompt_packed(int m, int n, int k, int half_rows) {
    return ds4_prompt_grid(m, n, k, half_rows) > 0;
}

extern "C" int ds4_mmq_q8_0_prompt(const ds4_mmq_projection *proj, int count, unsigned half_mask,
                                   const float *x, size_t prequantized_bytes, int n, int k, int tile,
                                   cudaStream_t stream, const ds4_mmq_side *side) {
    if (!proj || !x || count <= 0 || count > 6 || (half_mask >> count) ||
        n <= 8 || n > 8192 || (tile != n && tile != 512) || n % tile ||
        k < 1536 || k > 22528 || k % MATRIX_ROW_PADDING) return -1;
    const int dev = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[dev].cc;
    const int nsm = ggml_cuda_info().devices[dev].nsm;
    if (cc != GGML_CUDA_CC_DGX_SPARK || nsm <= 0 || nsm % 2) return -1;
    for (int i = 0; i < count; ++i) {
        if (!proj[i].w || !proj[i].out || proj[i].rows <= 0 || proj[i].rows > 22528 ||
            ((half_mask & (1u << i)) && proj[i].rows % get_mmq_y_host(cc))) return -1;
    }
    ggml_backend_cuda_context *ctx = get_ctx_for_device(dev);
    if (!ctx) return -1;
    ds4_pool_set_stream(stream);
    const size_t tail = get_mmq_x_max_host(cc) * sizeof(block_q8_1_mmq);
    const size_t bytes = (size_t)n * k * sizeof(block_q8_1) / QK8_1 + tail;
    ggml_cuda_pool_alloc<char> scratch(ctx->pool());
    // Separate activation channels keep the per-512-token Q8 layout
    // and Stream-K reduction boundaries while sharing one launch.
    const int batches = n / tile;
    const void *y = x;
    if (prequantized_bytes) {
        if (prequantized_bytes < bytes) return -1;
    } else {
        char *buf = scratch.alloc(bytes);
        ybuf_memset(buf, bytes, stream);
        quantize_mmq_q8_1_cuda(x, nullptr, buf, GGML_TYPE_Q8_0, k, k, (int64_t)k * tile, 0,
                               k, tile, batches, 1, stream);
        if (cudaGetLastError() != cudaSuccess) return -2;
        y = buf;
    }
    if (side) {
        // Issue the padding store exactly once before either stream
        // reads the shared activation. Reject overlapping destinations.
        if (!side->stream || side->stream == stream || !side->ready || !side->done) return -1;
        for (int i = 0; i < count; ++i) {
            const uintptr_t a = (uintptr_t)proj[i].out;
            const size_t size = (size_t)n * proj[i].rows * sizeof(float);
            if (a < (uintptr_t)y + bytes && (uintptr_t)y < a + size) return -1;
            for (int j = 0; j < i; ++j) {
                const uintptr_t b = (uintptr_t)proj[j].out;
                if (b < a + size && a < b + (size_t)n * proj[j].rows * sizeof(float)) return -1;
            }
        }
        if (cudaMemsetAsync((char *)y + bytes - tail, 0, tail, stream) != cudaSuccess ||
            cudaEventRecord(side->ready, stream) != cudaSuccess ||
            cudaStreamWaitEvent(side->stream, side->ready, 0) != cudaSuccess) return -2;
    }
    int rc = 0;
    for (int i = 0; i < count && !rc; ++i) {
        const bool half = half_mask & (1u << i);
        cudaStream_t dst = side && (side->mask & (1u << i)) ? side->stream : stream;
        int width = 0;
        const int grid = proj[i].packed ? ds4_prompt_grid(proj[i].rows, tile, k, half, &width) : 0;
        if (grid) {
            rc = ds4_mmq_q8_0_prompt_d2r_launch(proj[i].packed, y, proj[i].out,
                                                proj[i].rows, tile, k, batches, grid, width, dst,
                                                proj[i].scale_offset);
        } else {
            rc = ds4_q8_0_dense_preq(proj[i].w, y, bytes, proj[i].out,
                                     proj[i].rows, tile, k, dst, half, batches, !side);
        }
    }
    if (side) {
        // A failed launch must still join outstanding work before
        // scratch is returned to the caller's stream-ordered pool.
        ds4_pool_set_stream(stream);
        if (cudaEventRecord(side->done, side->stream) != cudaSuccess ||
            cudaStreamWaitEvent(stream, side->done, 0) != cudaSuccess) {
            (void)cudaStreamSynchronize(side->stream);
            return -3;
        }
    }
    return rc ? -3 : 0;
}

// Dense Q8_0 D2R entry: same activation quantize + scratch treatment as
// ds4_mmq_dense_impl (incl. the S1.1a zero for the never-written tail), then
// the D2R kernel on the kind-5 aligned artifact instead of mul_mat_q_case.
// No out-memset / trailing sanitize: the D2R epilogue writes every element
// through an isfinite guard.  Caller (ds4_cuda.cu) resolves W_aligned and
// gates on shape (M%128, K%1024, K<=4096) + n_tok.
extern "C" int ds4_mmq_q8_0_dense_d2r(
        const void * W_aligned, const float * X_f32, float * out_f32,
        int M, int N, int K, cudaStream_t stream) {
    const char *tag = "ds4_mmq_q8_0_dense_d2r";
    if (!W_aligned || !X_f32 || !out_f32) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (M <= 0 || (M % 128) != 0 || N <= 0 || K <= 0 || (K % 1024) != 0) {
        fprintf(stderr, "%s: bad shape M=%d N=%d K=%d\n", tag, M, N, K);
        return -1;
    }
    const int dev = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[dev].cc;
    if (!ds4_mmq_q8_0_dense_d2r_available(cc)) {
        return -1;
    }
    ggml_backend_cuda_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get cuda context for device %d\n", tag, dev);
        return -1;
    }
    ds4_pool_set_stream(stream);

    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    // Slack: the guarded last col tile reads up to 128 blocks past N*K/128.
    const int64_t slack_blocks = std::max<int64_t>(get_mmq_x_max_host(cc), 128);
    const size_t nbytes_src1_q8_1 =
        (int64_t)N * ne10_padded * sizeof(block_q8_1) / QK8_1 +
        slack_blocks * sizeof(block_q8_1_mmq);

    ggml_cuda_pool_alloc<char> src1_q8_1_pool;
    char *src1_q8_1 = nullptr;
    if (void *scratch = ds4_mmq_aligned_q81_scratch(
            dev, nbytes_src1_q8_1)) {
        src1_q8_1 = (char *)scratch;
    } else {
        src1_q8_1_pool.alloc(ctx->pool(), nbytes_src1_q8_1);
        src1_q8_1 = src1_q8_1_pool.get();
    }
    ybuf_memset(src1_q8_1, nbytes_src1_q8_1, stream);

    quantize_mmq_q8_1_cuda(
        X_f32, /*ids=*/nullptr, (void *)src1_q8_1,
        GGML_TYPE_Q8_0, /*ne00=*/K, /*s11=*/(int64_t)K, /*s12=*/0, /*s13=*/0,
        /*ne0=*/ne10_padded, /*ne1=*/(int64_t)N, /*ne2=*/1, /*ne3=*/1,
        stream);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: quantize failed: %s\n", tag, cudaGetErrorString(err));
        return -2;
    }
    return ds4_mmq_q8_0_dense_d2r_launch(W_aligned, src1_q8_1, out_f32,
                                         M, N, K, stream);
}

/* flat-pool p5c: D2R dense entry over a producer-quantized Y (token-major
 * block_q8_1_mmq, ib = kseg*N + row, no row padding).  Same contract as
 * ds4_mmq_q8_0_dense_d2r minus the activation quantize; the caller's
 * buffer must carry the guarded-tail slack (zeroed here each call, S1.1a:
 * the producer rewrites every payload byte, the slack region may hold a
 * previous larger emit's bytes). */
extern "C" int ds4_mmq_q8_0_dense_d2r_preq(
        const void * W_aligned, const void * Y_q8_mmq, size_t y_bytes,
        float * out_f32, int M, int N, int K, cudaStream_t stream) {
    if (!W_aligned || !Y_q8_mmq || !out_f32) {
        return -1;
    }
    if (M <= 0 || (M % 128) != 0 || N <= 0 || K <= 0 || (K % 1024) != 0) {
        return -1;
    }
    const int dev = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[dev].cc;
    if (!ds4_mmq_q8_0_dense_d2r_available(cc)) {
        return -1;
    }
    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    if (ne10_padded != (int64_t)K) return -1;  /* producer layout requires no row padding */
    const int64_t slack_blocks = std::max<int64_t>(get_mmq_x_max_host(cc), 128);
    const size_t data_bytes =
        (size_t)N * (size_t)ne10_padded * sizeof(block_q8_1) / QK8_1;
    const size_t slack_bytes = (size_t)slack_blocks * sizeof(block_q8_1_mmq);
    if (y_bytes < data_bytes + slack_bytes) {
        return -1;
    }
    (void)cudaMemsetAsync((char *)Y_q8_mmq + data_bytes, 0, slack_bytes, stream);
    return ds4_mmq_q8_0_dense_d2r_launch(W_aligned, Y_q8_mmq, out_f32,
                                         M, N, K, stream);
}

extern "C" int ds4_mmq_q2_K_dense(
        const void * W, const float * X, float * out,
        int M, int N, int K, cudaStream_t stream) {
    return ds4_mmq_dense_impl<GGML_TYPE_Q2_K>("ds4_mmq_q2_K_dense", W, X, out, M, N, K, stream);
}

extern "C" int ds4_mmq_iq2_xxs_dense(
        const void * W, const float * X, float * out,
        int M, int N, int K, cudaStream_t stream) {
    return ds4_mmq_dense_impl<GGML_TYPE_IQ2_XXS>("ds4_mmq_iq2_xxs_dense", W, X, out, M, N, K, stream);
}

extern "C" int ds4_mmq_q4_K_dense(
        const void * W, const float * X, float * out,
        int M, int N, int K, cudaStream_t stream) {
    return ds4_mmq_dense_impl<GGML_TYPE_Q4_K>("ds4_mmq_q4_K_dense", W, X, out, M, N, K, stream);
}

extern "C" int ds4_mmq_mxfp4_dense(
        const void * W, const float * X, float * out,
        int M, int N, int K, cudaStream_t stream) {
    return ds4_mmq_dense_impl<GGML_TYPE_MXFP4>("ds4_mmq_mxfp4_dense", W, X, out, M, N, K, stream);
}

// ----------------------------------------------------------------------------
// MoE matmul implementation, shared across all three quant types.
//
// Mirrors upstream mmq.cu:163-222 (the ids != nullptr branch).  Caller
// provides:
//   - per-expert weights stacked contiguously
//   - per-token activations [n_tokens, K]
//   - routing table ids[t, s] = expert id
// The wrapper invokes:
//   1. ggml_cuda_launch_mm_ids_helper to build (ids_src1, ids_dst,
//      expert_bounds) - permutations that sort assignments by expert.
//   2. quantize_mmq_q8_1_cuda with ids_src1 - gathers and quantizes the
//      activation into the expert-major flat layout.
//   3. mul_mat_q_case<type> with ids_dst + expert_bounds - the matmul.
// ----------------------------------------------------------------------------

namespace {

#ifndef GGML_USE_HIP
// The regular MMQ mapper scans every assignment once per expert. With
// thousands of SSD slots most of those scans discover no matches. Count
// and scatter the routed pairs in one block, preserving each pair's
// original destination. The source of a down product is already a pair.
static __global__ void m5_mmq_routes(const int *ids, int *src, int *dst, int *bounds,
                                     unsigned ne, unsigned count, unsigned k) {
    extern __shared__ int cursor[];
    const unsigned tid = threadIdx.x;
    for (unsigned e = tid; e < ne; e += blockDim.x) cursor[e] = 0;
    __syncthreads();
    for (unsigned i = tid; i < count; i += blockDim.x) {
        const unsigned e = ids[i];
        if (e < ne) atomicAdd(cursor + e, 1);
    }
    __syncthreads();
    if (tid < 32) {
        int base = 0;
        for (unsigned first = 0; first < ne; first += 32) {
            const unsigned e = first + tid;
            const int n = e < ne ? cursor[e] : 0;
            int prefix = n;
#pragma unroll
            for (unsigned d = 1; d < 32; d *= 2) {
                const int v = __shfl_up_sync(0xffffffffu, prefix, d);
                if (tid >= d) prefix += v;
            }
            if (e < ne) bounds[e] = cursor[e] = base + prefix - n;
            base += __shfl_sync(0xffffffffu, prefix, 31);
        }
        if (!tid) bounds[ne] = base;
    }
    __syncthreads();
    for (unsigned i = tid; i < count; i += blockDim.x) {
        const unsigned e = ids[i];
        if (e >= ne) continue;
        const int j = atomicAdd(cursor + e, 1);
        src[j] = i / k;
        dst[j] = i;
    }
}

// Mistral routes a few dozen tokens to a typical expert. A rectangular
// grid sized for the busiest one launches thousands of empty blocks,
// especially when the expert IDs are physical SSD cache slots.
template<int N>
static __global__ void m5_build_mmq_jobs(int2 *jobs, const int *bounds, int ne) {
    const unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= ne) return;
    const int count = bounds[e+1] - bounds[e];
    if (!count) return;
    const int n = (count + N - 1) / N;
    const int first = atomicAdd(&jobs[0].x, n);
    for (int i = 0; i < n; i++) jobs[1 + first + i] = make_int2(e, i * N);
}

template<int N>
static __global__ void m5_mmq_tiles(const int2 *jobs, const mmq_args a) {
    if (blockIdx.y >= jobs[0].x) return;
    const int2 job = jobs[blockIdx.y + 1];
    const int col = a.expert_bounds[job.x] + job.y;
    const int left = a.expert_bounds[job.x + 1] - col;
    const int row = blockIdx.x * get_mmq_y_device();
    extern __shared__ int ids[];
    const unsigned tid = threadIdx.y * blockDim.x + threadIdx.x;
    if (tid < N) ids[tid] = tid < left ? a.ids_dst[col + tid] : 0;
    __syncthreads();

    // Same Q8 activation buffer, MXFP4 product and scatter as regular
    // MMQ. The weight offset can exceed INT_MAX on a large SSD cache.
    const int64_t x0 = (int64_t)job.x * a.stride_channel_x + row * a.stride_row_x;
    const int *y = a.y + (uint64_t)col * (sizeof(block_q8_1_mmq) / sizeof(int));
    mul_mat_q_process_tile<GGML_TYPE_MXFP4, N, false, false>(
        a.x, x0, y, ids, a.dst + row, nullptr, a.stride_row_x, a.ncols_y, a.nrows_dst,
        a.nrows_x - row - 1, left - 1, 0, a.stride_row_x, nullptr, 0);
}

template<int N>
static void m5_launch_mmq(ggml_backend_cuda_context &ctx, const mmq_args &a,
                          int cc, cudaStream_t stream) {
    const int nw = mmq_get_nwarps_host(cc, 32);
    const int height = get_mmq_y_host(cc);
    const int bytes = mmq_get_nbytes_shared<GGML_TYPE_MXFP4>(N, height, cc, 32, nw);
    CUDA_SET_SHARED_MEMORY_LIMIT((m5_mmq_tiles<N>), bytes);
    // Each expert contributes at most one partially filled tile.
    const int cap = a.ncols_dst / N + a.nchannels_x;
    ggml_cuda_pool_alloc<int2> jobs(ctx.pool(), cap + 1);
    cudaMemsetAsync(jobs.get(), 0, sizeof(int2), stream);
    m5_build_mmq_jobs<N><<<(a.nchannels_x + 255)/256, 256, 0, stream>>>(
        jobs.get(), a.expert_bounds, a.nchannels_x);
    m5_mmq_tiles<N><<<dim3(a.nrows_x / height, cap), dim3(32, nw), bytes, stream>>>(jobs.get(), a);
}
#endif

template <ggml_type type>
int ds4_mmq_moe_impl(
        const char    * tag,
        const void    * W,
        const float   * X_f32,
        const int32_t * ids,
        float         * out_f32,
        int             M,
        int             K,
        int             n_tokens,
        int             n_experts,
        int             n_expert_used,
        cudaStream_t    stream,
        /* ds4 (P4 Inc3): optional aligned-SoA artifact; when non-null the mmq
         * kernel loads tiles from it directly and W is ignored (see mmq_args). */
        const char    * x_soa      = NULL,
        int64_t         soa_blocks = 0,
        /* ds4 (P3): false skips the whole-buffer nonfinite pass; only valid
         * when every consumer sanitizes at read (the routed-MoE swiglu/sum
         * kernels do). */
        bool            sanitize_out = true,
        int             rows_per_expert = 0) {

    if (!W || !X_f32 || !ids || !out_f32) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (M <= 0 || K <= 0 || n_tokens <= 0 || n_experts <= 0 || n_expert_used <= 0) {
        fprintf(stderr, "%s: bad shape M=%d K=%d ntok=%d nexp=%d nused=%d\n",
                tag, M, K, n_tokens, n_experts, n_expert_used);
        return -1;
    }
    if (K % 256 != 0) {
        fprintf(stderr, "%s: K=%d must be a multiple of 256\n", tag, K);
        return -1;
    }
    if (n_expert_used > n_experts) {
        fprintf(stderr, "%s: n_expert_used=%d > n_experts=%d\n", tag, n_expert_used, n_experts);
        return -1;
    }

    const int dev = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[dev].cc;
    if (!ds4_mmq_k_tile_supported<type>(tag, K, cc)) return -1;

    ggml_backend_cuda_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get cuda context for device %d\n", tag, dev);
        return -1;
    }

    ds4_pool_set_stream(stream);  /* task #22: pool ops must be stream-ordered with the kernels (see ds4_mmq_dense_impl) */

    const int64_t ne_get_rows  = (int64_t)n_tokens * n_expert_used;
    const int64_t ne00         = K;
    const int64_t ne10_padded  = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const int64_t ne11         = 1;             // src1 rows per channel (one per token)
    const int64_t ne12         = n_tokens;      // src1 channels (= tokens)
    const int64_t blck         = ggml_blck_size(type);
    const int64_t s01          = (int64_t)K / blck;
    const int64_t s02          = (int64_t)M * s01;   // per-expert weight stride in blocks

    // 1. Build the expert-major work map.
    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx->pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx->pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> expert_bounds(ctx->pool(), n_experts + 1);

    // Task #22 root-cause fix: mm_ids_helper COMPACTS - it only writes ids_src1
    // entries for in-range router ids and drops invalid ones (the router's NaN
    // path emits -1 by design), so with any dropped id the tail of ids_src1
    // stays unwritten pool memory.  quantize_mmq_q8_1's grid covers all
    // ne_get_rows rows and gathers x rows via ids_src1[i1] unconditionally
    // (quantize.cu:304), so a stale/garbage tail entry becomes a wild OOB read
    // (the intermittent batched-draft illegal access; B200 memcheck-convicted).
    // Zero both id maps so unwritten tail slots gather/scatter row 0 instead:
    // those lanes' output is never consumed (the mmq write-back loop is
    // expert_bounds-bounded), the cost is a few KB of memset on-stream.
    (void)cudaMemsetAsync(ids_src1.get(), 0, ne_get_rows * sizeof(int32_t), stream);
    (void)cudaMemsetAsync(ids_dst.get(),  0, ne_get_rows * sizeof(int32_t), stream);

    // si1 = stride between tokens in the ids tensor, in elements. Our ids is
    // contiguous [n_tokens, n_expert_used] so si1 = n_expert_used.
    // sis1 = stride between src1 channels in row-units. With ne11=1, sis1=1
    //        means each "channel" of src1 is one row of K floats.
    const int si1  = n_expert_used;
    const int sis1 = 1;

    // The smem mm_ids_helper uses n_tokens * 4 bytes of dynamic shared memory;
    // the down matmul reaches here with n_tokens = assignments (6x the forward
    // width), so 8192-row prefill chunks pass 48384 "tokens" > cap.  P5: past
    // the cap the launcher dispatches the bit-identical two-pass global
    // variant instead (mmid.cu mm_ids_helper_global) — refusing here used to
    // throw the WHOLE MoE block (including gate/up mmq work) onto the legacy
    // expert-tile fallback, the W8192 prefill cliff.  DS4_MMID_LARGE=0
    // restores the refusal.
    if ((size_t)n_tokens * 4u > ggml_cuda_info().devices[dev].smpbo && !ds4_mmid_large_enabled()) {
        fprintf(stderr, "%s: n_tokens=%d exceeds mm_ids_helper shared-mem cap; falling back\n",
                tag, n_tokens);
        return -1;
    }

#ifndef GGML_USE_HIP
    if (type == GGML_TYPE_MXFP4 && rows_per_expert > 0 && n_experts <= 8192 &&
        ne_get_rows <= INT_MAX) {
        m5_mmq_routes<<<1, 256, n_experts * sizeof(int), stream>>>(
            ids, ids_src1.get(), ids_dst.get(), expert_bounds.get(),
            n_experts, ne_get_rows, n_expert_used);
    } else
#endif
    {
        ggml_cuda_launch_mm_ids_helper(
            ids, ids_src1.get(), ids_dst.get(), expert_bounds.get(),
            n_experts, n_tokens, n_expert_used, /*nchannels_y=*/(int)ne11, si1, sis1, stream);
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: mm_ids_helper failed: %s\n", tag, cudaGetErrorString(err));
        return -2;
    }

    // 2. Gather + quantize activations, retaining Q8 precision for MXFP4.
    const bool use_native_fp4 =
        type == GGML_TYPE_NVFP4 && blackwell_mma_available(cc);
    const size_t y_block_size = use_native_fp4
        ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4
        ? QK_FP4_MMQ : 4 * QK8_1;
    const size_t nbytes_src1_q8_1 =
        ne_get_rows * ne10_padded * y_block_size / y_values_per_block +
        get_mmq_x_max_host(cc) * sizeof(block_q8_1_mmq);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx->pool(), nbytes_src1_q8_1);

    // S1.1a fix (same as the dense path): the mmq Y buffer is over-allocated for the
    // kernel's tail-tile reads and ne_get_rows columns need not fill the final mmq
    // column tile, but quantize only writes the valid columns.  The mmq kernel
    // (mmq.cuh:3528) unconditionally loads the full tile, reading the never-written
    // tail from stale pool memory -> allocator-perturbation-dependent garbage in the
    // (write_back-masked) tail lanes -> non-deterministic batched-forward output.
    // Zero it so the masked-out tail is a deterministic zero.
    ybuf_memset(src1_q8_1.get(), nbytes_src1_q8_1, stream);

    // src1 logical [K, ne11=1, ne12=n_tokens, ne13=1] - K innermost, then
    // one row per channel, channels = tokens.
    const int64_t s11_src = (int64_t)K;                                 // stride between rows of a channel
    const int64_t s12_src = (int64_t)K * ne11;                          // stride between channels = K*1
    const int64_t s13_src = (int64_t)K * ne11 * ne12;                   // stride between samples

    if (use_native_fp4) {
        quantize_mmq_fp4_cuda(
            X_f32, ids_src1.get(), (void *)src1_q8_1.get(),
            type, /*ne00=*/K, s11_src, s12_src, s13_src,
            /*ne0=*/ne10_padded, /*ne1=*/ne_get_rows, /*ne2=*/1, /*ne3=*/1,
            stream);
    } else {
        quantize_mmq_q8_1_cuda(
            X_f32, ids_src1.get(), (void *)src1_q8_1.get(),
            type, /*ne00=*/K, s11_src, s12_src, s13_src,
            /*ne0=*/ne10_padded, /*ne1=*/ne_get_rows, /*ne2=*/1, /*ne3=*/1,
            stream);
    }

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: MMQ activation quantize failed: %s\n",
                tag, cudaGetErrorString(err));
        return -3;
    }

    // 3. Build mmq_args for the MoE path.
    //
    // dst layout convention matches upstream's MoE branch
    // (mmq.cu:215-220): dst is interpreted as [M, n_expert_used, n_tokens]
    // with M innermost and n_expert_used as the second dim that mmq writes
    // through ids_dst.  s1 = M (the column stride in the flat dst buffer
    // mmq writes into).  The output is column-major: out[col*M + row].
    const int64_t s1            = (int64_t)M;
    // stride_channel_y per upstream: ne11 * ne10_padded * sizeof(block_q8_1)
    //                                     / (QK8_1 * sizeof(int))
    // In MoE mode the kernel zeroes out the channel-stride contribution to
    // offset_y after reading expert_bounds, so the value is permissive -
    // but we set it consistently with upstream.
    const int64_t s12_mmq = ne11 * ne10_padded * y_block_size /
                            (y_values_per_block * sizeof(int));
    const int64_t s13_mmq = ne12 * s12_mmq;

    const bool use_stream_k =
        (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA) ||
        GGML_CUDA_CC_IS_CDNA(cc);

    if (out_memset_enabled()) {
        (void)cudaMemsetAsync(out_f32, 0, (size_t)M * (size_t)ne_get_rows * sizeof(float), stream);
    }

    if (type == GGML_TYPE_Q2_K && x_soa != nullptr && d2r_enabled() &&
        K % 256 == 0 && M % 2 == 0 && ne_get_rows >= d2r_min_cols()) {
        static int d2r_avail_cc = -1;
        static int d2r_avail = 0;
        if (d2r_avail_cc != cc) {
            d2r_avail_cc = cc;
            d2r_avail = ds4_mmq_q2_K_moe_d2r_available(cc) ? 1 : 0;
        }
        if (d2r_avail) {
            const size_t d2r_work_bytes =
                ds4_mmq_q2_K_moe_d2r_scratch_bytes(ne_get_rows, n_experts);
            if (d2r_work_bytes != 0) {
                ggml_cuda_pool_alloc<char> d2r_work(ctx->pool(), d2r_work_bytes);
                const int d2r_rc = ds4_mmq_q2_K_moe_d2r_launch(
                    x_soa, soa_blocks, src1_q8_1.get(), ids_dst.get(), expert_bounds.get(),
                    out_f32, M, K, ne_get_rows, n_experts, d2r_work.get(), d2r_work_bytes,
                    stream);
                if (d2r_rc == 0) {
                    return 0;
                }
            }
        }
    }

    const mmq_args args = {
        /*x=*/(const char *)W,
        /*type_x=*/type,
        /*y=*/(const int *)src1_q8_1.get(),
        /*ids_dst=*/ids_dst.get(),
        /*expert_bounds=*/expert_bounds.get(),
        /*dst=*/out_f32,
        /*ncols_x=*/ne00,
        /*nrows_x=*/(int64_t)M,
        /*ncols_dst=*/ne_get_rows,
        /*stride_row_x=*/s01,
        /*ncols_y=*/ne_get_rows,
        /*nrows_dst=*/s1,
        /*nchannels_x=*/(int64_t)n_experts,
        /*nchannels_y=*/(int64_t)n_experts,
        /*stride_channel_x=*/s02,
        /*stride_channel_y=*/s12_mmq,
        /*stride_channel_dst=*/(int64_t)0,
        /*nsamples_x=*/1,
        /*nsamples_y=*/1,
        /*stride_sample_x=*/0,
        /*stride_sample_y=*/s13_mmq,
        /*stride_sample_dst=*/0,
        /*use_stream_k=*/use_stream_k,
        /*ncols_max=*/rows_per_expert > 0 ? rows_per_expert : ne_get_rows,
        /*x_soa=*/x_soa,
        /*soa_blocks=*/soa_blocks,
    };

#ifndef GGML_USE_HIP
    // Only the bounded Mistral entry point supplies rows_per_expert.
    if (type == GGML_TYPE_MXFP4 && rows_per_expert > 0 && turing_mma_available(cc) &&
        M % get_mmq_y_host(cc) == 0 && ne_get_rows / 16 + n_experts <= 65535) {
        if (ne_get_rows <= 8192) m5_launch_mmq<16>(*ctx, args, cc, stream);
        else m5_launch_mmq<32>(*ctx, args, cc, stream);
    } else
#endif
    {
        mul_mat_q_case<type>(*ctx, args, stream);
    }

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: mul_mat_q_case (moe) launch failed: %s\n", tag, cudaGetErrorString(err));
        return -4;
    }
    if (sanitize_out) {
        ds4_mmq_sanitize_f32(out_f32, (uint64_t)M * (uint64_t)ne_get_rows, stream);
    }
    return 0;
}

struct ds4_mmq_fused_down {
    const void  * W;
    const char  * W_soa;
    int64_t       soa_blocks;
    const float * router_weights;
    float       * mid_f32;
    float       * out;
    int           out_dim;
    float         clamp;
    bool          direct_gateup_q8;
    void        * input_q8_scratch;
    size_t        input_q8_scratch_bytes;
    void        * q8_scratch;
    size_t        q8_scratch_bytes;
    void        * work_scratch;
    size_t        work_scratch_bytes;
    /* flat-pool p5c: producer-emitted token-compact q8 of X (see the
     * fused_direct_soa doc in ds4_mmq.h); NULL = quantize internally. */
    const void  * input_q8_ext;
    size_t        input_q8_ext_bytes;
};

static bool ds4_mmq_take_scratch(
        void *base, size_t capacity, size_t *offset,
        size_t bytes, size_t alignment, void **result) {
    if (!base || !offset || !result || alignment == 0 ||
        (alignment & (alignment - 1)) != 0) {
        return false;
    }
    if (*offset > capacity) return false;
    const uintptr_t address = (uintptr_t)base + *offset;
    const size_t padding = (size_t)(-(uintptr_t)address) & (alignment - 1);
    if (padding > capacity - *offset) return false;
    const size_t aligned = *offset + padding;
    if (bytes > capacity - aligned) return false;
    *result = (char *)base + aligned;
    *offset = aligned + bytes;
    return true;
}

static bool ds4_mmq_scratch_overlaps(
        const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    const uintptr_t a_addr = (uintptr_t)a;
    const uintptr_t b_addr = (uintptr_t)b;
    return a_addr <= b_addr
        ? b_addr - a_addr < a_bytes
        : a_addr - b_addr < b_bytes;
}

// Produce the weighted SwiGLU rows in their canonical pair-major order. The
// proven upstream quantizer below gathers them through the already available
// ids_dst map, so gate/up and down share one expert-major schedule without a
// second mm_ids_helper.
static __global__ void ds4_swiglu_weighted_f32(
        const float * __restrict__ gate,
        const float * __restrict__ up,
        const float * __restrict__ router_weights,
        float * __restrict__ mid,
        uint64_t n,
        int K,
        float clamp) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint64_t pair = i / (uint64_t)K;
    float g = isfinite(gate[i]) ? gate[i] : 0.0f;
    float u = isfinite(up[i]) ? up[i] : 0.0f;
    if (clamp > 1.0e-6f) {
        g = fminf(g, clamp);
        u = fminf(fmaxf(u, -clamp), clamp);
    }
    mid[i] = (g / (1.0f + expf(-g))) * u * router_weights[pair];
}

// Paired MoE: one helper + one quantize covers both weights.  See the
// header comment on ds4_mmq_iq2_xxs_moe_pair for motivation.  Internal
// structure mirrors ds4_mmq_moe_impl above; the only differences are the
// two W pointers, the two output pointers, and the second mul_mat_q_case
// launch with a fresh (x, dst) pair.
template <ggml_type type, bool profile_fused_prefill = false>
int ds4_mmq_moe_pair_impl(
        const char    * tag,
        const void    * W_a,
        const void    * W_b,
        const float   * X_f32,
        const int32_t * ids,
        float         * out_a,
        float         * out_b,
        int             M,
        int             K,
        int             n_tokens,
        int             n_experts,
        int             n_expert_used,
        cudaStream_t    stream,
        /* ds4 (P4 Inc3): optional aligned-SoA artifacts for W_a / W_b (same
         * shape, so one block count); see ds4_mmq_moe_impl. */
        const char    * xa_soa     = NULL,
        const char    * xb_soa     = NULL,
        int64_t         soa_blocks = 0,
        /* ds4 (P3): see ds4_mmq_moe_impl. */
        bool            sanitize_out = true,
        const ds4_mmq_fused_down *fused_down = nullptr,
        bool allow_d2r = true) {

    const bool direct_gateup_q8 =
        fused_down != nullptr && fused_down->direct_gateup_q8;
    if (!W_a || !W_b || !X_f32 || !ids ||
        (!direct_gateup_q8 && (!out_a || !out_b))) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (M <= 0 || K <= 0 || n_tokens <= 0 || n_experts <= 0 || n_expert_used <= 0) {
        fprintf(stderr, "%s: bad shape M=%d K=%d ntok=%d nexp=%d nused=%d\n",
                tag, M, K, n_tokens, n_experts, n_expert_used);
        return -1;
    }
    if (K % 256 != 0) {
        fprintf(stderr, "%s: K=%d must be a multiple of 256\n", tag, K);
        return -1;
    }
    if (n_expert_used > n_experts) {
        fprintf(stderr, "%s: n_expert_used=%d > n_experts=%d\n", tag, n_expert_used, n_experts);
        return -1;
    }
    if (fused_down &&
        (type != GGML_TYPE_IQ2_XXS || !fused_down->W ||
         !fused_down->router_weights ||
         (!direct_gateup_q8 && !fused_down->mid_f32) ||
         (direct_gateup_q8 &&
          (!xa_soa || !xb_soa || !fused_down->W_soa ||
           !fused_down->input_q8_scratch ||
           fused_down->input_q8_scratch_bytes == 0 ||
           !fused_down->q8_scratch || fused_down->q8_scratch_bytes == 0 ||
           !fused_down->work_scratch || fused_down->work_scratch_bytes == 0)) ||
         !fused_down->out || fused_down->out_dim <= 0 || M % 256 != 0)) {
        fprintf(stderr, "%s: invalid fused Q2_K down configuration\n", tag);
        return -1;
    }

    const bool nvtx_prefill = profile_fused_prefill &&
                              fused_down != nullptr &&
                              n_tokens >= 1024 &&
                              ds4_mmq_nvtx_requested();
    ds4_mmq_nvtx_scope fused_scope(
            "ds4/prefill/moe/mmq_fused",
            ds4_mmq_nvtx_payload((uint32_t)n_tokens, (uint32_t)n_expert_used),
            nvtx_prefill);

    const int dev = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[dev].cc;
    if (!ds4_mmq_k_tile_supported<type>(tag, K, cc)) return -1;

    ggml_backend_cuda_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get cuda context for device %d\n", tag, dev);
        return -1;
    }

    ds4_pool_set_stream(stream);  /* task #22: pool ops must be stream-ordered with the kernels (see ds4_mmq_dense_impl) */

    const int64_t ne_get_rows  = (int64_t)n_tokens * n_expert_used;
    const int64_t ne00         = K;
    const int64_t ne10_padded  = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const int64_t ne11         = 1;
    const int64_t ne12         = n_tokens;
    const int64_t blck         = ggml_blck_size(type);
    const int64_t s01          = (int64_t)K / blck;
    const int64_t s02          = (int64_t)M * s01;

    ggml_cuda_pool_alloc<int32_t> ids_src1_alloc;
    ggml_cuda_pool_alloc<int32_t> ids_dst_alloc;
    ggml_cuda_pool_alloc<int32_t> expert_bounds_alloc;
    int32_t *ids_src1 = nullptr;
    int32_t *ids_dst = nullptr;
    int32_t *expert_bounds = nullptr;
    void *direct_work = nullptr;
    size_t direct_work_bytes = 0;

    const bool use_native_fp4 =
        type == GGML_TYPE_NVFP4 && blackwell_mma_available(cc);
    const size_t y_block_size = use_native_fp4
        ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4
        ? QK_FP4_MMQ : 4 * QK8_1;
    const size_t nbytes_src1_q8_1 =
        ne_get_rows * ne10_padded * y_block_size / y_values_per_block +
        get_mmq_x_max_host(cc) * sizeof(block_q8_1_mmq);
    size_t direct_down_q8_bytes = 0;
    const bool persistent_pair_maps =
        !direct_gateup_q8 && type == GGML_TYPE_IQ2_XXS &&
        cc == GGML_CUDA_CC_OFFSET_AMD + 0x1151 && stream == nullptr &&
        n_expert_used == 6 && n_experts == (int)MMQ_GFX1151_PAIR_MAP_EXPERTS &&
        ne_get_rows <= (int64_t)MMQ_GFX1151_PAIR_MAP_ROWS &&
        g_mmq_pair_maps[dev].base != nullptr;
    if (direct_gateup_q8) {
        const int64_t down_ne10_padded = GGML_PAD((int64_t)M, MATRIX_ROW_PADDING);
        direct_down_q8_bytes =
            (size_t)ne_get_rows * (size_t)down_ne10_padded *
                sizeof(block_q8_1) / QK8_1 +
            (size_t)get_mmq_x_max_host(cc) * sizeof(block_q8_1_mmq);
        const size_t gateup_work_bytes =
            ds4_mmq_iq2_xxs_moe_d2r_fused_scratch_bytes(
                ne_get_rows, n_experts);
        const size_t down_work_bytes =
            ds4_mmq_q2_K_moe_d2r_scratch_bytes(ne_get_rows, n_experts);
        if (fused_down->input_q8_scratch_bytes < nbytes_src1_q8_1) return -91;
        if (fused_down->q8_scratch_bytes < direct_down_q8_bytes) return -92;
        if (gateup_work_bytes == 0 || down_work_bytes == 0) return -93;
        if (!allow_d2r || !d2r_enabled() || !d2r_iq2_enabled()) return -94;
        if (ne_get_rows < d2r_min_cols()) return -95;
        if (!ds4_mmq_iq2_xxs_moe_d2r_available(cc) ||
            !ds4_mmq_q2_K_moe_d2r_available(cc)) {
            return -96;
        }

        size_t offset = 0;
        void *ids_src1_raw = nullptr;
        void *ids_dst_raw = nullptr;
        void *expert_bounds_raw = nullptr;
        direct_work_bytes = gateup_work_bytes > down_work_bytes
            ? gateup_work_bytes : down_work_bytes;
        if (!ds4_mmq_take_scratch(
                fused_down->work_scratch, fused_down->work_scratch_bytes,
                &offset, (size_t)ne_get_rows * sizeof(int32_t), 256,
                &ids_src1_raw) ||
            !ds4_mmq_take_scratch(
                fused_down->work_scratch, fused_down->work_scratch_bytes,
                &offset, (size_t)ne_get_rows * sizeof(int32_t), 256,
                &ids_dst_raw) ||
            !ds4_mmq_take_scratch(
                fused_down->work_scratch, fused_down->work_scratch_bytes,
                &offset, (size_t)(n_experts + 1) * sizeof(int32_t), 256,
                &expert_bounds_raw) ||
            !ds4_mmq_take_scratch(
                fused_down->work_scratch, fused_down->work_scratch_bytes,
                &offset, direct_work_bytes, 256, &direct_work)) {
            return -97;
        }
        ids_src1 = (int32_t *)ids_src1_raw;
        ids_dst = (int32_t *)ids_dst_raw;
        expert_bounds = (int32_t *)expert_bounds_raw;
    } else if (persistent_pair_maps) {
        const auto & maps = g_mmq_pair_maps[dev];
        ids_src1 = maps.ids_src1;
        ids_dst = maps.ids_dst;
        expert_bounds = maps.expert_bounds;
    } else {
        ids_src1 = ids_src1_alloc.alloc(ctx->pool(), ne_get_rows);
        ids_dst = ids_dst_alloc.alloc(ctx->pool(), ne_get_rows);
        expert_bounds = expert_bounds_alloc.alloc(ctx->pool(), n_experts + 1);
    }

    const int si1  = n_expert_used;
    const int sis1 = 1;

    // Same cap guard as ds4_mmq_moe_impl (see comment there): past the smem
    // cap the launcher takes the bit-identical global variant (P5); only
    // refuse with DS4_MMID_LARGE=0.
    if ((size_t)n_tokens * 4u > ggml_cuda_info().devices[dev].smpbo && !ds4_mmid_large_enabled()) {
        fprintf(stderr, "%s: n_tokens=%d exceeds mm_ids_helper shared-mem cap; falling back\n",
                tag, n_tokens);
        return -1;
    }

    cudaError_t err = cudaSuccess;
    {
        ds4_mmq_nvtx_scope stage(
                "ds4/prefill/moe/expert_map",
                ds4_mmq_nvtx_payload((uint32_t)n_tokens, (uint32_t)n_experts),
                nvtx_prefill);
        // Task #22 root-cause fix (same as ds4_mmq_moe_impl): zero the id maps
        // so entries dropped by mm_ids_helper never expose stale pool memory.
        (void)cudaMemsetAsync(ids_src1, 0, ne_get_rows * sizeof(int32_t), stream);
        (void)cudaMemsetAsync(ids_dst,  0, ne_get_rows * sizeof(int32_t), stream);
        ggml_cuda_launch_mm_ids_helper(
            ids, ids_src1, ids_dst, expert_bounds,
            n_experts, n_tokens, n_expert_used, /*nchannels_y=*/(int)ne11,
            si1, sis1, stream);

        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "%s: mm_ids_helper failed: %s\n", tag, cudaGetErrorString(err));
            return -2;
        }
    }

    const bool use_stream_k =
        (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA) ||
        GGML_CUDA_CC_IS_CDNA(cc);
    /* The fused target-prefill path receives a true top-k assignment: one
     * token cannot select the same expert twice, so no expert bucket can
     * exceed n_tokens rows. Keep the conservative gathered-row bound for all
     * generic MMQ callers, including DSpark/MTP. */
    /* The IQ2 gate/up route is a true top-k selection: one token contributes
     * at most one row to any expert. The default gathered-row upper bound
     * overlaunches empty expert tiles by top_k; keep this opt-in until the
     * compact expert-tile launch replaces the rectangular grid entirely. */
    const bool tight_iq2_ncols =
        type == GGML_TYPE_IQ2_XXS &&
        ds4_mmq_gfx1151_flag("DS4_ROCM_MMQ_TIGHT_NCOLS", cc);
    const int64_t routed_ncols_max = (fused_down || tight_iq2_ncols)
        ? (int64_t)n_tokens
        : ne_get_rows;

    /* The materialized path stream-frees gate/up Q8_1 before allocating the
     * down Q8_1. The direct path needs both simultaneously, but writes down
     * Q8_1 into caller-owned gate scratch instead of growing the CUDA pool. */
    {
    ggml_cuda_pool_alloc<char> src1_q8_1_alloc;
    char *src1_q8_1 = direct_gateup_q8
        ? (char *)fused_down->input_q8_scratch
        : src1_q8_1_alloc.alloc(ctx->pool(), nbytes_src1_q8_1);

    // S1.1a fix (same as the dense/moe paths): zero the over-allocated mmq Y buffer
    // so the kernel's unconditional masked-out tail-tile read (mmq.cuh:3528) returns
    // a deterministic zero instead of allocator-perturbation-dependent stale memory.
    const int64_t s11_src = (int64_t)K;
    const int64_t s12_src = (int64_t)K * ne11;
    const int64_t s13_src = (int64_t)K * ne11 * ne12;
    /* p5b: token-compact input quantize on the direct fused path (the
     * materialized paths below keep the slot-gathered form: their pair/mmq
     * consumers address Y by assignment slot).
     * p5c: a producer-emitted token-compact buffer replaces even the
     * compact quantize — same layout by construction (ib = kseg*n_tokens
     * + row), so the p5b indirection consumes it unchanged. */
    const bool moe_yind = direct_gateup_q8 && moe_yind_enabled();
    const void *input_q8_ext = nullptr;
    if (moe_yind && fused_down && fused_down->input_q8_ext) {
        const size_t ext_need =
            (size_t)n_tokens * (size_t)ne10_padded * sizeof(block_q8_1) / QK8_1;
        if (fused_down->input_q8_ext_bytes >= ext_need) {
            input_q8_ext = fused_down->input_q8_ext;
        }
    }
    if (input_q8_ext) {
        src1_q8_1 = (char *)const_cast<void *>(input_q8_ext);
        static bool ext_logged = false;
        if (!ext_logged) {
            ext_logged = true;
            fprintf(stderr, "ds4: moe gateup consuming producer q8 "
                    "(flat-pool p5c, first n_tokens=%d)\n", n_tokens);
        }
    }
    const int64_t quant_rows = moe_yind ? (int64_t)n_tokens : ne_get_rows;
    if (!input_q8_ext) {
        ds4_mmq_nvtx_scope stage(
                "ds4/prefill/moe/input_quant_q8_1",
                ds4_mmq_nvtx_payload((uint32_t)quant_rows, (uint32_t)K),
                nvtx_prefill);
        ybuf_memset(src1_q8_1, nbytes_src1_q8_1, stream);
        if (use_native_fp4) {
            quantize_mmq_fp4_cuda(
                X_f32, moe_yind ? nullptr : ids_src1, (void *)src1_q8_1,
                type, /*ne00=*/K, s11_src, s12_src, s13_src,
                /*ne0=*/ne10_padded, /*ne1=*/quant_rows, /*ne2=*/1, /*ne3=*/1,
                stream);
        } else {
            quantize_mmq_q8_1_cuda(
                X_f32, moe_yind ? nullptr : ids_src1, (void *)src1_q8_1,
                type, /*ne00=*/K, s11_src, s12_src, s13_src,
                /*ne0=*/ne10_padded, /*ne1=*/quant_rows, /*ne2=*/1, /*ne3=*/1,
                stream);
        }

        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "%s: MMQ activation quantize failed: %s\n",
                    tag, cudaGetErrorString(err));
            return -3;
        }
    }

    if (direct_gateup_q8) {
        if (moe_yind) {
            static bool yind_logged = false;
            if (!yind_logged) {
                yind_logged = true;
                fprintf(stderr, "ds4: moe gateup y-indirect q8 staging engage "
                        "(flat-pool p5b, first n_tokens=%d n_assign=%lld)\n",
                        n_tokens, (long long)ne_get_rows);
            }
        }
        if (moe_yind && moe_yind_verify_enabled()) {
            /* In-situ byte-diff (p5a VERIFY pattern): run the slot-gathered
             * reference quantize into a temp buffer and compare every
             * assignment slot's blocks against the token-compact buffer
             * through ids_src1.  Instrument only - synchronous. */
            const size_t blk = sizeof(block_q8_1_mmq);
            const int nkseg = (int)(ne10_padded / (4 * QK8_1));
            const size_t ref_payload = (size_t)nkseg * (size_t)ne_get_rows * blk;
            const size_t cmp_payload = (size_t)nkseg * (size_t)n_tokens * blk;
            char *ref = nullptr;
            if (cudaMalloc((void **)&ref, ref_payload) == cudaSuccess) {
                quantize_mmq_q8_1_cuda(
                    X_f32, ids_src1, (void *)ref,
                    type, K, s11_src, s12_src, s13_src,
                    ne10_padded, ne_get_rows, 1, 1, stream);
                char *h_ref = (char *)malloc(ref_payload);
                char *h_cmp = (char *)malloc(cmp_payload);
                int32_t *h_ids = (int32_t *)malloc((size_t)ne_get_rows * sizeof(int32_t));
                if (h_ref && h_cmp && h_ids) {
                    (void)cudaMemcpyAsync(h_ref, ref, ref_payload, cudaMemcpyDeviceToHost, stream);
                    (void)cudaMemcpyAsync(h_cmp, src1_q8_1, cmp_payload, cudaMemcpyDeviceToHost, stream);
                    (void)cudaMemcpyAsync(h_ids, ids_src1, (size_t)ne_get_rows * sizeof(int32_t),
                                          cudaMemcpyDeviceToHost, stream);
                    (void)cudaStreamSynchronize(stream);
                    long long bad = 0;
                    long long first_slot = -1, first_kseg = -1;
                    for (int ks = 0; ks < nkseg; ++ks) {
                        for (int64_t slot = 0; slot < ne_get_rows; ++slot) {
                            const char *a = h_ref + ((size_t)ks * (size_t)ne_get_rows + (size_t)slot) * blk;
                            const char *b = h_cmp + ((size_t)ks * (size_t)n_tokens + (size_t)h_ids[slot]) * blk;
                            if (memcmp(a, b, blk) != 0) {
                                if (first_slot < 0) { first_slot = slot; first_kseg = ks; }
                                ++bad;
                            }
                        }
                    }
                    fprintf(stderr, "ds4: moe yind VERIFY n_tokens=%d n_assign=%lld ksegs=%d "
                            "bad=%lld/%lld first_slot=%lld first_kseg=%lld\n",
                            n_tokens, (long long)ne_get_rows, nkseg,
                            bad, (long long)nkseg * (long long)ne_get_rows,
                            first_slot, first_kseg);
                }
                free(h_ref); free(h_cmp); free(h_ids);
                (void)cudaFree(ref);
            }
        }
        ybuf_memset(fused_down->q8_scratch, direct_down_q8_bytes, stream);
        const size_t gateup_work_bytes =
            ds4_mmq_iq2_xxs_moe_d2r_fused_scratch_bytes(
                ne_get_rows, n_experts);
        if (gateup_work_bytes == 0) {
            return -9;
        }
        {
            ds4_mmq_nvtx_scope stage(
                    "ds4/prefill/moe/iq2_gate_up_swiglu_q8_d2r",
                    ds4_mmq_nvtx_payload((uint32_t)ne_get_rows, (uint32_t)M),
                    nvtx_prefill);
            const int d2r_rc = ds4_mmq_iq2_xxs_moe_d2r_fused_launch(
                    xa_soa, xb_soa, soa_blocks,
                    src1_q8_1,
                    moe_yind ? ids_src1 : nullptr,
                    moe_yind ? n_tokens : 0,
                    ids_dst, expert_bounds,
                    fused_down->router_weights, fused_down->q8_scratch,
                    M, K, ne_get_rows, n_experts, fused_down->clamp,
                    direct_work, gateup_work_bytes, stream);
            if (d2r_rc != 0) {
                return -10;
            }
        }

        if (out_memset_enabled()) {
            (void)cudaMemsetAsync(fused_down->out, 0,
                                  (size_t)fused_down->out_dim * (size_t)ne_get_rows * sizeof(float),
                                  stream);
        }
        const size_t down_work_bytes =
            ds4_mmq_q2_K_moe_d2r_scratch_bytes(ne_get_rows, n_experts);
        if (down_work_bytes == 0) {
            return -11;
        }
        {
            ds4_mmq_nvtx_scope stage(
                    "ds4/prefill/moe/q2_down_d2r",
                    ds4_mmq_nvtx_payload((uint32_t)ne_get_rows,
                                         (uint32_t)fused_down->out_dim),
                    nvtx_prefill);
            const int down_rc = ds4_mmq_q2_K_moe_d2r_launch(
                    fused_down->W_soa,
                    fused_down->soa_blocks,
                    fused_down->q8_scratch,
                    ids_dst, expert_bounds,
                    fused_down->out,
                    fused_down->out_dim, M, ne_get_rows, n_experts,
                    direct_work, down_work_bytes, stream);
            if (down_rc != 0) {
                return -12;
            }
        }
        return 0;
    }

    const int64_t s1      = (int64_t)M;
    const int64_t s12_mmq = ne11 * ne10_padded * y_block_size /
                            (y_values_per_block * sizeof(int));
    const int64_t s13_mmq = ne12 * s12_mmq;

    if (out_memset_enabled()) {
        (void)cudaMemsetAsync(out_a, 0, (size_t)M * (size_t)ne_get_rows * sizeof(float), stream);
        (void)cudaMemsetAsync(out_b, 0, (size_t)M * (size_t)ne_get_rows * sizeof(float), stream);
    }

    bool gate_up_done = false;
    if (type == GGML_TYPE_IQ2_XXS && xa_soa != nullptr && xb_soa != nullptr &&
        allow_d2r && d2r_enabled() && d2r_iq2_enabled() && K % 256 == 0 &&
        ne_get_rows >= d2r_min_cols()) {
        static int d2r_iq2_avail_cc = -1;
        static int d2r_iq2_avail = 0;
        if (d2r_iq2_avail_cc != cc) {
            d2r_iq2_avail_cc = cc;
            d2r_iq2_avail = ds4_mmq_iq2_xxs_moe_d2r_available(cc) ? 1 : 0;
        }
        if (d2r_iq2_avail) {
            const size_t d2r_work_bytes =
                ds4_mmq_iq2_xxs_moe_d2r_pair_scratch_bytes(ne_get_rows, n_experts);
            if (d2r_work_bytes != 0) {
                ggml_cuda_pool_alloc<char> d2r_work(ctx->pool(), d2r_work_bytes);
                ds4_mmq_nvtx_scope stage(
                        "ds4/prefill/moe/iq2_gate_up_d2r",
                        ds4_mmq_nvtx_payload((uint32_t)ne_get_rows, (uint32_t)M),
                        nvtx_prefill);
                const int d2r_rc = ds4_mmq_iq2_xxs_moe_d2r_pair_launch(
                        xa_soa, xb_soa, soa_blocks, src1_q8_1, ids_dst,
                        expert_bounds, out_a, out_b, M, K, ne_get_rows, n_experts,
                        d2r_work.get(), d2r_work_bytes, stream);
                if (d2r_rc == 0) {
                    gate_up_done = true;
                }
            }
        }
    }

    if (!gate_up_done) {
    mmq_args args = {
        /*x=*/(const char *)W_a,
        /*type_x=*/type,
        /*y=*/(const int *)src1_q8_1,
        /*ids_dst=*/ids_dst,
        /*expert_bounds=*/expert_bounds,
        /*dst=*/out_a,
        /*ncols_x=*/ne00,
        /*nrows_x=*/(int64_t)M,
        /*ncols_dst=*/ne_get_rows,
        /*stride_row_x=*/s01,
        /*ncols_y=*/ne_get_rows,
        /*nrows_dst=*/s1,
        /*nchannels_x=*/(int64_t)n_experts,
        /*nchannels_y=*/(int64_t)n_experts,
        /*stride_channel_x=*/s02,
        /*stride_channel_y=*/s12_mmq,
        /*stride_channel_dst=*/(int64_t)0,
        /*nsamples_x=*/1,
        /*nsamples_y=*/1,
        /*stride_sample_x=*/0,
        /*stride_sample_y=*/s13_mmq,
        /*stride_sample_dst=*/0,
        /*use_stream_k=*/use_stream_k,
        /*ncols_max=*/routed_ncols_max,
        /*x_soa=*/xa_soa,
        /*soa_blocks=*/soa_blocks,
    };

    {
        ds4_mmq_nvtx_scope stage(
                "ds4/prefill/moe/iq2_gate",
                ds4_mmq_nvtx_payload((uint32_t)ne_get_rows, (uint32_t)M),
                nvtx_prefill);
        mul_mat_q_case<type>(*ctx, args, stream);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "%s: mul_mat_q_case (pair a) launch failed: %s\n", tag, cudaGetErrorString(err));
            return -4;
        }
    }

    // Second matmul over the same activation buffer and same routing map.
    args.x     = (const char *)W_b;
    args.dst   = out_b;
    args.x_soa = xb_soa;
    {
        ds4_mmq_nvtx_scope stage(
                "ds4/prefill/moe/iq2_up",
                ds4_mmq_nvtx_payload((uint32_t)ne_get_rows, (uint32_t)M),
                nvtx_prefill);
        mul_mat_q_case<type>(*ctx, args, stream);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "%s: mul_mat_q_case (pair b) launch failed: %s\n", tag, cudaGetErrorString(err));
            return -5;
        }
    }
    }
    }

    if (fused_down) {
        const int64_t down_ne10_padded = GGML_PAD((int64_t)M, MATRIX_ROW_PADDING);
        const size_t logical_q8_bytes =
            (size_t)ne_get_rows * (size_t)down_ne10_padded * sizeof(block_q8_1) / QK8_1;
        const size_t tail_q8_bytes =
            (size_t)get_mmq_x_max_host(cc) * sizeof(block_q8_1_mmq);
        ggml_cuda_pool_alloc<char> down_q8_1(
            ctx->pool(), logical_q8_bytes + tail_q8_bytes);

        const uint64_t mid_values = (uint64_t)ne_get_rows * (uint64_t)M;
        {
            ds4_mmq_nvtx_scope stage(
                    "ds4/prefill/moe/swiglu_down_quant",
                    ds4_mmq_nvtx_payload((uint32_t)ne_get_rows, (uint32_t)M),
                    nvtx_prefill);
            ybuf_memset(down_q8_1.get(), logical_q8_bytes + tail_q8_bytes, stream);
            ds4_swiglu_weighted_f32<<<
                (uint32_t)((mid_values + 255u) / 256u), 256, 0, stream>>>(
                    out_a, out_b, fused_down->router_weights,
                    fused_down->mid_f32, mid_values, M, fused_down->clamp);
            err = cudaGetLastError();
            if (err != cudaSuccess) {
                fprintf(stderr, "%s: weighted SwiGLU launch failed: %s\n",
                        tag, cudaGetErrorString(err));
                return -6;
            }

            quantize_mmq_q8_1_cuda(
                fused_down->mid_f32, ids_dst, (void *)down_q8_1.get(),
                GGML_TYPE_Q2_K, /*ne00=*/M, /*s01=*/M,
                /*s02=*/(int64_t)M, /*s03=*/(int64_t)M * ne_get_rows,
                /*ne0=*/down_ne10_padded, /*ne1=*/ne_get_rows,
                /*ne2=*/1, /*ne3=*/1, stream);
            err = cudaGetLastError();
            if (err != cudaSuccess) {
                fprintf(stderr, "%s: down quantize_mmq_q8_1_cuda failed: %s\n",
                        tag, cudaGetErrorString(err));
                return -7;
            }
        }

        if (out_memset_enabled()) {
            (void)cudaMemsetAsync(fused_down->out, 0,
                                  (size_t)fused_down->out_dim * (size_t)ne_get_rows * sizeof(float),
                                  stream);
        }
        const int64_t down_s01 = (int64_t)M / ggml_blck_size(GGML_TYPE_Q2_K);
        const int64_t down_s02 = (int64_t)fused_down->out_dim * down_s01;
        const int64_t down_s12 =
            down_ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const mmq_args down_args = {
            /*x=*/(const char *)fused_down->W,
            /*type_x=*/GGML_TYPE_Q2_K,
            /*y=*/(const int *)down_q8_1.get(),
            /*ids_dst=*/ids_dst,
            /*expert_bounds=*/expert_bounds,
            /*dst=*/fused_down->out,
            /*ncols_x=*/(int64_t)M,
            /*nrows_x=*/(int64_t)fused_down->out_dim,
            /*ncols_dst=*/ne_get_rows,
            /*stride_row_x=*/down_s01,
            /*ncols_y=*/ne_get_rows,
            /*nrows_dst=*/(int64_t)fused_down->out_dim,
            /*nchannels_x=*/(int64_t)n_experts,
            /*nchannels_y=*/(int64_t)n_experts,
            /*stride_channel_x=*/down_s02,
            /*stride_channel_y=*/down_s12,
            /*stride_channel_dst=*/(int64_t)0,
            /*nsamples_x=*/1,
            /*nsamples_y=*/1,
            /*stride_sample_x=*/0,
            /*stride_sample_y=*/ne_get_rows * down_s12,
            /*stride_sample_dst=*/0,
            /*use_stream_k=*/use_stream_k,
            /*ncols_max=*/routed_ncols_max,
            /*x_soa=*/fused_down->W_soa,
            /*soa_blocks=*/fused_down->soa_blocks,
        };
        bool down_done = false;
        if (fused_down->W_soa != nullptr && allow_d2r && d2r_enabled() &&
            ne_get_rows >= d2r_min_cols() &&
            ds4_mmq_q2_K_moe_d2r_available(cc)) {
            const size_t work_bytes =
                ds4_mmq_q2_K_moe_d2r_scratch_bytes(ne_get_rows, n_experts);
            if (work_bytes != 0u) {
                ggml_cuda_pool_alloc<char> work(ctx->pool(), work_bytes);
                ds4_mmq_nvtx_scope stage(
                        "ds4/prefill/moe/q2_down_d2r",
                        ds4_mmq_nvtx_payload((uint32_t)ne_get_rows,
                                             (uint32_t)fused_down->out_dim),
                        nvtx_prefill);
                down_done = ds4_mmq_q2_K_moe_d2r_launch(
                        fused_down->W_soa,
                        fused_down->soa_blocks,
                        down_q8_1.get(),
                        ids_dst,
                        expert_bounds,
                        fused_down->out,
                        fused_down->out_dim,
                        M,
                        ne_get_rows,
                        n_experts,
                        work.get(),
                        work_bytes,
                        stream) == 0;
            }
        }
        if (!down_done) {
            ds4_mmq_nvtx_scope stage(
                    "ds4/prefill/moe/q2_down",
                    ds4_mmq_nvtx_payload((uint32_t)ne_get_rows,
                                         (uint32_t)fused_down->out_dim),
                    nvtx_prefill);
            mul_mat_q_case<GGML_TYPE_Q2_K>(*ctx, down_args, stream);
            err = cudaGetLastError();
            if (err != cudaSuccess) {
                fprintf(stderr, "%s: fused Q2_K down launch failed: %s\n",
                        tag, cudaGetErrorString(err));
                return -8;
            }
        }
    }
    if (sanitize_out) {
        ds4_mmq_sanitize_f32(out_a, (uint64_t)M * (uint64_t)ne_get_rows, stream);
        ds4_mmq_sanitize_f32(out_b, (uint64_t)M * (uint64_t)ne_get_rows, stream);
    }
    return 0;
}

} // anonymous namespace

extern "C" int ds4_mmq_q8_0_moe(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_impl<GGML_TYPE_Q8_0>("ds4_mmq_q8_0_moe", W, X, ids, out, M, K,
                                            n_tokens, n_experts, n_expert_used, stream);
}

extern "C" int ds4_mmq_q2_K_moe(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_impl<GGML_TYPE_Q2_K>("ds4_mmq_q2_K_moe", W, X, ids, out, M, K,
                                            n_tokens, n_experts, n_expert_used, stream);
}

extern "C" int ds4_mmq_iq2_xxs_moe(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_impl<GGML_TYPE_IQ2_XXS>("ds4_mmq_iq2_xxs_moe", W, X, ids, out, M, K,
                                               n_tokens, n_experts, n_expert_used, stream);
}

/* ds4 (P4 Inc3): mmq MoE over the aligned row-pair-SoA Q2_K artifact
 * (weight server --repack-q2k-aligned) -- no raw-layout weights and no
 * derepack scratch involved; the mul_mat_q tile loader reads the SoA
 * sections directly (load_tiles_q2_K_soa, bit-identical tiles). */
extern "C" int ds4_mmq_q2_K_moe_soa(
        const void * W_soa, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    if (M <= 0 || M % 2 != 0 || K <= 0 || K % 256 != 0 || n_experts <= 0) {
        fprintf(stderr, "ds4_mmq_q2_K_moe_soa: bad shape M=%d K=%d nexp=%d\n", M, K, n_experts);
        return -1;
    }
    const int64_t npair = (int64_t)n_experts * (int64_t)(M/2) * (int64_t)(K/256);
    /* W_soa doubles as the (unused) raw pointer so the impl's null checks
     * hold.  sanitize_out=false: the routed-MoE consumers (swiglu / moe_sum)
     * sanitize at read, saving the whole-buffer pass (P3). */
    return ds4_mmq_moe_impl<GGML_TYPE_Q2_K>("ds4_mmq_q2_K_moe_soa", W_soa, X, ids, out, M, K,
                                            n_tokens, n_experts, n_expert_used, stream,
                                            (const char *)W_soa, npair,
                                            /*sanitize_out=*/false);
}

extern "C" int ds4_mmq_q4_K_moe(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_impl<GGML_TYPE_Q4_K>("ds4_mmq_q4_K_moe", W, X, ids, out, M, K,
                                            n_tokens, n_experts, n_expert_used, stream);
}

extern "C" int ds4_mmq_mxfp4_moe(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_impl<GGML_TYPE_MXFP4>("ds4_mmq_mxfp4_moe", W, X, ids, out, M, K,
                                             n_tokens, n_experts, n_expert_used, stream);
}

extern "C" int ds4_mmq_mxfp4_moe_bounded(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        int rows_per_expert, cudaStream_t stream) {
    return ds4_mmq_moe_impl<GGML_TYPE_MXFP4>("ds4_mmq_mxfp4_moe", W, X, ids, out, M, K,
                                             n_tokens, n_experts, n_expert_used, stream,
                                             nullptr, 0, true, rows_per_expert);
}

extern "C" int ds4_mmq_iq2_xxs_moe_pair(
        const void * W_a, const void * W_b,
        const float * X, const int32_t * ids, float * out_a, float * out_b,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_pair_impl<GGML_TYPE_IQ2_XXS>(
        "ds4_mmq_iq2_xxs_moe_pair", W_a, W_b, X, ids, out_a, out_b,
        M, K, n_tokens, n_experts, n_expert_used, stream);
}

/* ds4 (P4 Inc3): paired mmq MoE over the aligned-SoA IQ2_XXS gate/up
 * artifacts (weight server --repack-iq2-aligned); same contract as
 * ds4_mmq_q2_K_moe_soa. */
extern "C" int ds4_mmq_iq2_xxs_moe_pair_soa(
        const void * Wa_soa, const void * Wb_soa,
        const float * X, const int32_t * ids, float * out_a, float * out_b,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    if (M <= 0 || K <= 0 || K % 256 != 0 || n_experts <= 0) {
        fprintf(stderr, "ds4_mmq_iq2_xxs_moe_pair_soa: bad shape M=%d K=%d nexp=%d\n", M, K, n_experts);
        return -1;
    }
    const int64_t nblk = (int64_t)n_experts * (int64_t)M * (int64_t)(K/256);
    /* sanitize_out=false: see ds4_mmq_q2_K_moe_soa. */
    return ds4_mmq_moe_pair_impl<GGML_TYPE_IQ2_XXS>(
        "ds4_mmq_iq2_xxs_moe_pair_soa", Wa_soa, Wb_soa, X, ids, out_a, out_b,
        M, K, n_tokens, n_experts, n_expert_used, stream,
        (const char *)Wa_soa, (const char *)Wb_soa, nblk,
        /*sanitize_out=*/false);
}

/* v0.5 inc-9 (F7, derived from Marco Palaferri's GB10 fork, MIT): fused
 * target-prefill MoE pipeline over the aligned-SoA artifacts.  One
 * mm_ids_helper + one input quantize serve gate/up AND down; clamp + SwiGLU +
 * router weighting run in the pair-major mid buffer, which is gathered and
 * quantized for the Q2_K down MMQ through the same ids_dst/expert_bounds.
 * gate/up/mid/down keep the standard pair-major output layout. */
extern "C" int ds4_mmq_iq2_xxs_q2_K_moe_fused_soa(
        const void * W_gate, const void * W_up, const void * W_down,
        const float * X, const int32_t * ids, const float * router_weights,
        float * gate, float * up, float * mid_f32, float * down,
        int expert_mid_dim, int expert_in_dim, int out_dim,
        int n_tokens, int n_experts, int n_expert_used,
        float clamp, int preserve_reduction, cudaStream_t stream) {
    if (expert_mid_dim <= 0 || expert_in_dim <= 0 || out_dim <= 0 ||
        n_tokens <= 0 || n_experts <= 0 || n_expert_used <= 0 ||
        n_expert_used > n_experts || expert_in_dim % 256 != 0 ||
        expert_mid_dim % 256 != 0 || out_dim % 2 != 0) {
        return -1;
    }
    const int64_t iq2_blocks =
        (int64_t)n_experts * expert_mid_dim * (expert_in_dim / 256);
    const int64_t q2_pairs =
        (int64_t)n_experts * (out_dim / 2) * (expert_mid_dim / 256);
    const ds4_mmq_fused_down fused_down = {
        W_down,
        (const char *)W_down,
        q2_pairs,
        router_weights,
        mid_f32,
        down,
        out_dim,
        clamp,
        false,
        nullptr,
        0,
        nullptr,
        0,
        nullptr,
        0,
        nullptr,
        0,
    };
    return ds4_mmq_moe_pair_impl<GGML_TYPE_IQ2_XXS, true>(
        "ds4_mmq_iq2_xxs_q2_K_moe_fused_soa",
        W_gate, W_up, X, ids, gate, up,
        expert_mid_dim, expert_in_dim, n_tokens, n_experts, n_expert_used,
        stream,
        (const char *)W_gate, (const char *)W_up, iq2_blocks,
        /*sanitize_out=*/false, &fused_down, !preserve_reduction);
}

extern "C" int ds4_mmq_iq2_xxs_q2_K_moe_fused_direct_scratch_sizes(
        int expert_mid_dim,
        int expert_in_dim,
        int n_tokens,
        int n_experts,
        int n_expert_used,
        size_t *input_q8_bytes,
        size_t *down_q8_bytes,
        size_t *work_bytes) {
    if (expert_mid_dim <= 0 || expert_in_dim <= 0 || n_tokens <= 0 ||
        n_experts <= 0 || n_expert_used <= 0 ||
        n_expert_used > n_experts || !input_q8_bytes || !down_q8_bytes ||
        !work_bytes) {
        return -1;
    }
    auto mul_u64 = [](uint64_t a, uint64_t b, uint64_t *out) -> bool {
        if (a != 0u && b > UINT64_MAX / a) return false;
        *out = a * b;
        return true;
    };
    uint64_t rows = 0;
    if (!mul_u64((uint64_t)n_tokens, (uint64_t)n_expert_used, &rows) ||
        rows > INT_MAX) {
        return -1;
    }
    const int dev = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[dev].cc;
    const uint64_t x_max = (uint64_t)get_mmq_x_max_host(cc);
    const uint64_t input_padded =
        (uint64_t)GGML_PAD((int64_t)expert_in_dim, MATRIX_ROW_PADDING);
    const uint64_t mid_padded =
        (uint64_t)GGML_PAD((int64_t)expert_mid_dim, MATRIX_ROW_PADDING);
    uint64_t input_values = 0, input_storage = 0, input_slack = 0;
    uint64_t down_values = 0, down_storage = 0, down_slack = 0;
    if (!mul_u64(rows, input_padded, &input_values) ||
        !mul_u64(input_values, sizeof(block_q8_1_mmq), &input_storage) ||
        !mul_u64(x_max, sizeof(block_q8_1_mmq), &input_slack) ||
        !mul_u64(rows, mid_padded, &down_values) ||
        !mul_u64(down_values, sizeof(block_q8_1), &down_storage) ||
        !mul_u64(x_max, sizeof(block_q8_1_mmq), &down_slack)) {
        return -1;
    }
    input_storage /= 4u * QK8_1;
    down_storage /= QK8_1;
    if (input_storage > UINT64_MAX - input_slack ||
        down_storage > UINT64_MAX - down_slack) {
        return -1;
    }
    const uint64_t input_bytes = input_storage + input_slack;
    const uint64_t down_bytes = down_storage + down_slack;
    const size_t gateup_work =
        ds4_mmq_iq2_xxs_moe_d2r_fused_scratch_bytes(
            (int64_t)rows, n_experts);
    const size_t down_work = ds4_mmq_q2_K_moe_d2r_scratch_bytes(
        (int64_t)rows, n_experts);
    if (input_bytes > SIZE_MAX || down_bytes > SIZE_MAX ||
        gateup_work == 0 || down_work == 0) {
        return -1;
    }

    size_t offset = 0;
    auto reserve_aligned = [&offset](size_t bytes) -> bool {
        if (offset > SIZE_MAX - 255u) return false;
        offset = (offset + 255u) & ~(size_t)255u;
        if (bytes > SIZE_MAX - offset) return false;
        offset += bytes;
        return true;
    };
    if (!reserve_aligned((size_t)rows * sizeof(int32_t)) ||
        !reserve_aligned((size_t)rows * sizeof(int32_t)) ||
        !reserve_aligned(((size_t)n_experts + 1u) * sizeof(int32_t)) ||
        !reserve_aligned(gateup_work > down_work ? gateup_work : down_work) ||
        offset > SIZE_MAX - 255u) {
        return -1;
    }
    *input_q8_bytes = (size_t)input_bytes;
    *down_q8_bytes = (size_t)down_bytes;
    *work_bytes = offset + 255u;
    return 0;
}

/* Aligned-artifact production fast path: gate/up accumulators stay in
 * registers, weighted SwiGLU is quantized directly into down_q8_scratch by
 * the fused D2R kernel, and only the pair-major down output is materialized.
 * Caller-owned scratch keeps the hot path free of stream-ordered pool
 * allocations; all three ranges must be distinct and sized to their LOGICAL
 * segments (never an owning arena's capacity - the overlap guard would
 * falsely cover adjacent views). */
extern "C" int ds4_mmq_iq2_xxs_q2_K_moe_fused_direct_soa(
        const void * W_gate, const void * W_up, const void * W_down,
        const float * X, const int32_t * ids, const float * router_weights,
        void * input_q8_scratch, size_t input_q8_scratch_bytes,
        void * down_q8_scratch, size_t down_q8_scratch_bytes,
        void * work_scratch, size_t work_scratch_bytes,
        const void * input_q8_ext, size_t input_q8_ext_bytes,
        float * down,
        int expert_mid_dim, int expert_in_dim, int out_dim,
        int n_tokens, int n_experts, int n_expert_used,
        float clamp, cudaStream_t stream) {
    if (expert_mid_dim <= 0 || expert_in_dim <= 0 || out_dim <= 0 ||
        n_tokens <= 0 || n_experts <= 0 || n_expert_used <= 0 ||
        n_expert_used > n_experts || expert_in_dim % 256 != 0 ||
        expert_mid_dim % 256 != 0 || out_dim % 2 != 0 ||
        !input_q8_scratch || input_q8_scratch_bytes == 0 ||
        !down_q8_scratch || down_q8_scratch_bytes == 0 ||
        !work_scratch || work_scratch_bytes == 0 || !down) {
        return -1;
    }
    const size_t down_bytes =
        (size_t)n_tokens * (size_t)n_expert_used *
        (size_t)out_dim * sizeof(float);
    if (ds4_mmq_scratch_overlaps(
            input_q8_scratch, input_q8_scratch_bytes,
            down_q8_scratch, down_q8_scratch_bytes) ||
        ds4_mmq_scratch_overlaps(
            input_q8_scratch, input_q8_scratch_bytes,
            work_scratch, work_scratch_bytes) ||
        ds4_mmq_scratch_overlaps(
            down_q8_scratch, down_q8_scratch_bytes,
            work_scratch, work_scratch_bytes) ||
        ds4_mmq_scratch_overlaps(
            input_q8_scratch, input_q8_scratch_bytes, down, down_bytes) ||
        ds4_mmq_scratch_overlaps(
            down_q8_scratch, down_q8_scratch_bytes, down, down_bytes) ||
        ds4_mmq_scratch_overlaps(
            work_scratch, work_scratch_bytes, down, down_bytes)) {
        return -1;
    }
    const int64_t iq2_blocks =
        (int64_t)n_experts * expert_mid_dim * (expert_in_dim / 256);
    const int64_t q2_pairs =
        (int64_t)n_experts * (out_dim / 2) * (expert_mid_dim / 256);
    const ds4_mmq_fused_down fused_down = {
        W_down,
        (const char *)W_down,
        q2_pairs,
        router_weights,
        nullptr,
        down,
        out_dim,
        clamp,
        true,
        input_q8_scratch,
        input_q8_scratch_bytes,
        down_q8_scratch,
        down_q8_scratch_bytes,
        work_scratch,
        work_scratch_bytes,
        input_q8_ext,
        input_q8_ext_bytes,
    };
    return ds4_mmq_moe_pair_impl<GGML_TYPE_IQ2_XXS, true>(
        "ds4_mmq_iq2_xxs_q2_K_moe_fused_direct_soa",
        W_gate, W_up, X, ids, nullptr, nullptr,
        expert_mid_dim, expert_in_dim, n_tokens, n_experts, n_expert_used,
        stream,
        (const char *)W_gate, (const char *)W_up, iq2_blocks,
        /*sanitize_out=*/false, &fused_down);
}

extern "C" int ds4_mmq_q4_K_moe_pair(
        const void * W_a, const void * W_b,
        const float * X, const int32_t * ids, float * out_a, float * out_b,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_pair_impl<GGML_TYPE_Q4_K>(
        "ds4_mmq_q4_K_moe_pair", W_a, W_b, X, ids, out_a, out_b,
        M, K, n_tokens, n_experts, n_expert_used, stream);
}

extern "C" int ds4_mmq_mxfp4_moe_pair(
        const void * W_a, const void * W_b,
        const float * X, const int32_t * ids, float * out_a, float * out_b,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_pair_impl<GGML_TYPE_MXFP4>(
        "ds4_mmq_mxfp4_moe_pair", W_a, W_b, X, ids, out_a, out_b,
        M, K, n_tokens, n_experts, n_expert_used, stream);
}

// ----------------------------------------------------------------------------
// mmvq-backed entry points (Step 6 of the optimization plan).
//
// mmvq is upstream's matrix-vector matmul family, optimised for the
// n_tokens <= MMVQ_MAX_BATCH_SIZE=8 regime. Unlike mmq it consumes the
// CANONICAL block_q8_1 layout (via quantize_row_q8_1_cuda), not the
// interleaved block_q8_1_mmq that quantize_mmq_q8_1_cuda produces.
//
// The single-W _moe_vec entries cover:
//   - the down matmul at decode (treating [n_tokens=1, n_expert_used=6]
//     as [n_tokens=6, n_expert_used=1])
//   - dense attention projections at decode (n_tokens=1, no MoE)
//   - any small-batch path where mmvq's per-token grid wins over mmq's
//     tile-based approach
//
// The pair-fused _moe_pair_vec entries cover the gate+up matmuls at
// decode using mmvq's built-in fusion. fusion.gate is the up_w pointer
// and fusion.glu_op is GGML_GLU_OP_SWIGLU - the kernel computes
// silu(gate@x) * (up@x) in a single launch. mmvq's fusion is supported
// only at ncols_dst=1, so n_tokens=1 is the only valid case.
// ----------------------------------------------------------------------------

#include "mmvq.cuh"

namespace {

template <ggml_type type>
int ds4_mmq_moe_vec_impl(
        const char    * tag,
        const void    * W,
        const float   * X_f32,
        const int32_t * ids,
        float         * out_f32,
        int             M,
        int             K,
        int             n_tokens,
        int             n_experts,
        int             n_expert_used,
        cudaStream_t    stream) {

    if (!W || !X_f32 || !ids || !out_f32) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (M <= 0 || K <= 0 || n_tokens <= 0 || n_experts <= 0 || n_expert_used <= 0) {
        fprintf(stderr, "%s: bad shape M=%d K=%d ntok=%d nexp=%d nused=%d\n",
                tag, M, K, n_tokens, n_experts, n_expert_used);
        return -1;
    }
    if (K % 256 != 0) {
        fprintf(stderr, "%s: K=%d must be a multiple of 256\n", tag, K);
        return -1;
    }
    if (n_expert_used > n_experts) {
        fprintf(stderr, "%s: n_expert_used=%d > n_experts=%d\n", tag, n_expert_used, n_experts);
        return -1;
    }
    // mmvq's per-arch batch cap. ncols_dst as computed below is
    // max(n_tokens, n_expert_used) depending on which dim we route into.
    // We follow upstream's convention: ne_y = n_tokens, ne_dst = n_expert_used.
    // So ncols_dst = n_tokens and nchannels_dst = n_expert_used.
    // FD Inc2a: n_tokens beyond the per-launch column cap no longer rejects;
    // the launch loop below splits the column dim into capped chunks.

    const int dev = ggml_cuda_get_device();
    ggml_backend_cuda_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get cuda context for device %d\n", tag, dev);
        return -1;
    }

    // Route the pool's cudaMallocAsync / cudaFreeAsync through the same
    // stream the caller uses for kernel launches.  Required for Step 8
    // (CUDA Graph capture): pool allocations on a different stream than
    // the capture stream would invalidate the capture.
    ds4_pool_set_stream(stream);

    // 1. Quantize X into CANONICAL Q8_1 (NOT the MMQ-interleaved variant).
    //    Layout: [ne13=1, ne12=n_tokens, ne11=1, ne10_padded blocks].
    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const size_t  nbytes_q8_1 = (size_t)n_tokens * ne10_padded *
                                sizeof(block_q8_1) / QK8_1;
    // Step 7 task #29: experimental persistent Q8_1 scratch.  Avoids
    // pool_alloc (cudaMallocAsync) graph nodes whose pointer baked at
    // capture time may not match the address resolved at replay.  When
    // disabled (default) or when the persistent buffer is too small,
    // fall back to the pool path.  See ds4_mmq_init for setup.
    ggml_cuda_pool_alloc<char> src1_q8_1_pool;
    char *src1_q8_1_ptr = (char *)ds4_mmq_get_persistent_q81_scratch(dev, nbytes_q8_1, stream);
    if (!src1_q8_1_ptr) {
        src1_q8_1_pool.alloc(ctx->pool(), nbytes_q8_1);
        src1_q8_1_ptr = src1_q8_1_pool.get();
    }

    // s11 = stride between rows of an src1 channel in source-float units.
    //       Logical src1 [K, ne11=1, ne12=n_tokens, ne13=1] - K innermost.
    // s12 = stride between channels = K * ne11 = K.
    // s13 = stride between samples = K * ne11 * ne12 = K * n_tokens.
    quantize_row_q8_1_cuda(
        X_f32, /*ids=*/nullptr, (void *)src1_q8_1_ptr,
        type, /*ne00=*/K,
        /*s11=*/(int64_t)K, /*s12=*/(int64_t)K, /*s13=*/(int64_t)K * n_tokens,
        /*ne0=*/ne10_padded, /*ne1=*/1, /*ne2=*/n_tokens, /*ne3=*/1,
        stream);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: quantize_row_q8_1_cuda failed: %s\n",
                tag, cudaGetErrorString(err));
        return -2;
    }

    // 2. mmvq stride setup. Mirror upstream's ggml_cuda_mul_mat_vec_q
    //    dispatch (mmvq.cu:1101-1136).
    //
    //    For MoE (ids != nullptr): per the dispatch math at line 1121-1130,
    //      ncols_dst          = ne2  = n_tokens
    //      nchannels_y        = ne11 = 1
    //      nchannels_dst      = ne1  = n_expert_used
    //      stride_col_y       = s12  = ne11 * (ne10_padded / QK8_1)
    //      stride_col_dst     = s2   = n_expert_used * M (token stride in dst)
    //      stride_channel_y   = s11  = ne10_padded / QK8_1
    //      stride_channel_dst = s1   = M (channel/slot stride in dst)
    //      ids_stride         = stride between rows of ids[] tensor
    //
    //    FD Inc2a stride fix: stride_col_dst was previously M, same as the
    //    channel stride.  That was invisible while every caller degenerated
    //    one dim (gate/up at n_tokens=1: col index always 0; down at
    //    n_expert_used=1: channel index always 0, and 1 * M == M keeps it
    //    bit-identical here).  At n_tokens >= 2 with n_expert_used > 1 the
    //    multi-token MoE kernel writes dst[chan*s1 + col*s2 + row], and
    //    equal strides collide (token=0,slot=1) with (token=1,slot=0).
    //    s2 = n_expert_used * M yields the row-major
    //    [token * n_expert_used + slot, M] layout the swiglu consumer
    //    expects.
    const int64_t blck      = ggml_blck_size(type);
    const int64_t s01_row   = (int64_t)K / blck;            // weight row stride in blocks
    const int64_t s02_chan  = (int64_t)M * s01_row;         // expert-stack stride
    const int64_t s11_y     = ne10_padded / QK8_1;          // src1 channel stride in blocks
    const int64_t s12_y     = (int64_t)1 * s11_y;           // ne11 * s11
    const int64_t s1_dst    = (int64_t)M;                   // dst channel (slot) stride
    const int64_t s2_dst    = (int64_t)n_expert_used * M;   // dst col (token) stride

    // ids_stride: stride between rows of the ids tensor in int32 elements.
    // Caller passes ids[t * n_expert_used + s], so stride between tokens
    // is n_expert_used.
    const int ids_stride = n_expert_used;

    ggml_cuda_mm_fusion_args_device fusion = {};

    if (out_memset_enabled()) {
        (void)cudaMemsetAsync(out_f32, 0, (size_t)M * (size_t)n_tokens * (size_t)n_expert_used * sizeof(float), stream);
    }

    // FD Inc2a: one mmvq launch serves at most col_cap columns -- the moe
    // kernel runs one warp per column (block.y = ncols_dst) under
    // __launch_bounds__ baked per COMPILED arch + type
    // (get_mmvq_mmid_max_batch_for_device).  The runtime device cc can
    // exceed the compiled arch (CUDA_ARCH= builds run default-arch PTX on
    // newer GPUs), so the host cap MUST be looked up at the compiled arch:
    // asking the runtime cc says 8 where the compiled bounds say 7 (e.g.
    // Q2_K builds at turing_plus -> 7*warp_size threads) and the launch
    // dies with cudaErrorInvalidValue.  Wider batches run as
    // ceil(n_tokens / col_cap) launches; every per-column stride (vy, ids,
    // dst) is uniform, so a chunk is plain pointer offsets.  The single
    // quantize above already covers all columns.
    const int cc      = ggml_cuda_info().devices[dev].cc;
    const int col_cap = get_mmvq_mmid_max_batch(type, ggml_cuda_highest_compiled_arch(cc));

    for (int c0 = 0; c0 < n_tokens; c0 += col_cap) {
        const int ncols = (n_tokens - c0 < col_cap) ? (n_tokens - c0) : col_cap;
        mul_mat_vec_q_switch_type(
            /*vx=*/W, /*type_x=*/type,
            /*vy=*/(const void *)(src1_q8_1_ptr + (size_t)c0 * s12_y * sizeof(block_q8_1)),
            /*ids=*/ids + (size_t)c0 * ids_stride, /*fusion=*/fusion,
            /*dst=*/out_f32 + (int64_t)c0 * s2_dst,
            /*ncols_x=*/K, /*nrows_x=*/M, /*ncols_dst=*/ncols,
            /*stride_row_x=*/(int)s01_row,
            /*stride_col_y=*/(int)s12_y,
            /*stride_col_dst=*/(int)s2_dst,
            /*nchannels_x=*/n_experts,
            /*nchannels_y=*/1,
            /*nchannels_dst=*/n_expert_used,
            /*stride_channel_x=*/(int)s02_chan,
            /*stride_channel_y=*/(int)s11_y,
            /*stride_channel_dst=*/(int)s1_dst,
            /*nsamples_x=*/1, /*nsamples_dst=*/1,
            /*stride_sample_x=*/0, /*stride_sample_y=*/0, /*stride_sample_dst=*/0,
            /*ids_stride=*/ids_stride, stream);

        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "%s: mul_mat_vec_q_switch_type launch failed: %s (cols %d..%d cap %d)\n",
                    tag, cudaGetErrorString(err), c0, c0 + ncols - 1, col_cap);
            return -3;
        }
    }

    if constexpr (type != GGML_TYPE_Q8_0 && type != GGML_TYPE_MXFP4) {
        ds4_mmq_sanitize_f32(out_f32, (uint64_t)M * (uint64_t)n_tokens * (uint64_t)n_expert_used, stream);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Aligned-SoA IQ2_XXS decode matvec (megakernel program M1-Inc1).
//
// Layout contract (see ds4_mmq.h): W_aligned = [__half dq[nblk]][pad to 64B]
// [uint2 qs[nblk*8]], nblk = n_experts * M * (K/256), block linear order equal
// to the raw tensor byte order.  Per-pair integer math is bit-identical to
// vec_dot_iq2_xxs_q8_1 (vecdotq.cuh); only the float accumulation order
// differs (per-warp-row here vs per-mmvq-tile there).  Proven +12% over the
// raw-layout vec path at the production decode shape
// (cuda/mmq/test/proto_iq2_aligned.cu).
__global__ void iq2_xxs_aligned_moe_vec_kernel(
        float             *out,        // [n_tokens*n_expert_used, M]
        const uint2       *qs,         // 64B-aligned code pairs
        const __half      *dq,         // block scales
        const block_q8_1  *x8,         // [n_tokens][nyb] canonical Q8_1 activations
        const int32_t     *ids,        // [n_tokens*n_expert_used] expert ids
        int                M,
        int                nb,         // IQ2_XXS blocks per row = K/256
        int                nyb,        // Q8_1 blocks per activation row
        int                n_expert_used)
{
    const int row  = blockIdx.x;
    const int slot = blockIdx.y;       // flat assignment = token*n_expert_used+slot
    const int lane = threadIdx.x;      // 32 lanes: lane covers (block b, pair p)
    // The router's NaN path emits -1 expert ids by design (same guard as
    // mul_mat_vec_q_moe): clamp the pointer math to expert 0, skip the dot
    // loop, write a clean 0.
    const int32_t id_raw = ids[slot];
    const bool invalid_id = id_raw < 0;
    const long long rbase = ((long long)(invalid_id ? 0 : id_raw) * M + row) * nb;
    x8 += (long long)(slot / n_expert_used) * nyb;

    float acc = 0.0f;
    // 32 lanes cover 4 blocks x 8 pairs per pass.
    for (int b0 = 0; !invalid_id && b0 < nb; b0 += 4) {
        const int b = b0 + (lane >> 3);
        const int p = lane & 7;
        const uint2 cw   = qs[(rbase + b) * 8 + p];   // aligned 8B load
        const uint32_t q2 = cw.x, aux32 = cw.y;
        const uint8_t *aux8 = (const uint8_t *)&q2;

        int sumi = 0;
        const int q8i = (b * 256 + p * 32) / 32;   // q8_1 block covering these 32 values
        const int *u = (const int *)x8[q8i].qs;
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 grid_pos = ((const uint2 *)iq2xxs_grid)[aux8[k0 / 2]];
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));

            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int grid0  = __vsub4(grid_pos.x ^ signs0, signs0);
            sumi = ggml_cuda_dp4a(grid0, u[k0 + 0], sumi);

            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            const int grid1  = __vsub4(grid_pos.y ^ signs1, signs1);
            sumi = ggml_cuda_dp4a(grid1, u[k0 + 1], sumi);
        }
        const int ls = aux32 >> 27 | 1;
        sumi = sumi * ls / 8;
        const float d = __half2float(dq[rbase + b]) * __low2float(x8[q8i].ds);
        acc += d * (float)sumi;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) out[(long long)slot * M + row] = acc;
}

// M1-Inc2 variant P: one launch covers gate and up (blockIdx.z selects the
// weight stream); nonfinite accs are zeroed in-kernel so no sanitize pass is
// needed.  Same per-warp math as iq2_xxs_aligned_moe_vec_kernel.
__global__ void iq2_xxs_aligned_moe_pair_vec_kernel(
        float             *out_gate,   // [n_tokens*n_expert_used, M]
        float             *out_up,     // [n_tokens*n_expert_used, M]
        const uint2       *qs_gate,
        const __half      *dq_gate,
        const uint2       *qs_up,
        const __half      *dq_up,
        const block_q8_1  *x8,         // [n_tokens][nyb]
        const int32_t     *ids,        // [n_tokens*n_expert_used]
        int                M,
        int                nb,
        int                nyb,
        int                n_expert_used)
{
    const int row  = blockIdx.x;
    const int slot = blockIdx.y;       // flat assignment = token*n_expert_used+slot
    const int lane = threadIdx.x;
    const uint2  *qs = blockIdx.z ? qs_up : qs_gate;
    const __half *dq = blockIdx.z ? dq_up : dq_gate;
    float        *out = blockIdx.z ? out_up : out_gate;
    const int32_t id_raw = ids[slot];
    const bool invalid_id = id_raw < 0;
    const long long rbase = ((long long)(invalid_id ? 0 : id_raw) * M + row) * nb;
    x8 += (long long)(slot / n_expert_used) * nyb;

    float acc = 0.0f;
    for (int b0 = 0; !invalid_id && b0 < nb; b0 += 4) {
        const int b = b0 + (lane >> 3);
        const int p = lane & 7;
        const uint2 cw   = qs[(rbase + b) * 8 + p];
        const uint32_t q2 = cw.x, aux32 = cw.y;
        const uint8_t *aux8 = (const uint8_t *)&q2;

        int sumi = 0;
        const int q8i = (b * 256 + p * 32) / 32;
        const int *u = (const int *)x8[q8i].qs;
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            const uint2 grid_pos = ((const uint2 *)iq2xxs_grid)[aux8[k0 / 2]];
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));

            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int grid0  = __vsub4(grid_pos.x ^ signs0, signs0);
            sumi = ggml_cuda_dp4a(grid0, u[k0 + 0], sumi);

            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            const int grid1  = __vsub4(grid_pos.y ^ signs1, signs1);
            sumi = ggml_cuda_dp4a(grid1, u[k0 + 1], sumi);
        }
        const int ls = aux32 >> 27 | 1;
        sumi = sumi * ls / 8;
        const float d = __half2float(dq[rbase + b]) * __low2float(x8[q8i].ds);
        acc += d * (float)sumi;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        if (!isfinite(acc)) acc = 0.0f;
        out[(long long)slot * M + row] = acc;
    }
}

// M1-Inc2 variant F: gate and up accumulated in the same warp (interleaved so
// each q8 activation block is loaded once), clamp/SwiGLU/router-weight
// epilogue folded in (semantics copied from
// ds4_mmq_moe_gate_up_mid_q8_1_qwarp32_kernel) -> mid directly.  Replaces
// quantize+gate+up+sanitize+swiglu with quantize+one launch.
__global__ void iq2_xxs_aligned_moe_gate_up_mid_kernel(
        float             *mid,        // [n_tokens*n_expert_used, M]
        const uint2       *qs_gate,
        const __half      *dq_gate,
        const uint2       *qs_up,
        const __half      *dq_up,
        const block_q8_1  *x8,         // [n_tokens][nyb]
        const int32_t     *ids,        // [n_tokens*n_expert_used]
        const float       *weights,    // [n_tokens*n_expert_used] router weights
        int                M,
        int                nb,
        int                nyb,
        int                n_expert_used,
        float              clamp)
{
    const int row  = blockIdx.x;
    const int slot = blockIdx.y;       // flat assignment = token*n_expert_used+slot
    const int lane = threadIdx.x;
    const int32_t id_raw = ids[slot];
    const bool invalid_id = id_raw < 0;
    const long long rbase = ((long long)(invalid_id ? 0 : id_raw) * M + row) * nb;
    x8 += (long long)(slot / n_expert_used) * nyb;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int b0 = 0; !invalid_id && b0 < nb; b0 += 4) {
        const int b = b0 + (lane >> 3);
        const int p = lane & 7;
        const int q8i = (b * 256 + p * 32) / 32;
        const int *u = (const int *)x8[q8i].qs;
        const float d8 = __low2float(x8[q8i].ds);

        const uint2 cwg = qs_gate[(rbase + b) * 8 + p];
        const uint2 cwu = qs_up[(rbase + b) * 8 + p];
        const uint8_t *aux8g = (const uint8_t *)&cwg.x;
        const uint8_t *aux8u = (const uint8_t *)&cwu.x;

        int sumi_g = 0;
        int sumi_u = 0;
#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            {
                const uint2 grid_pos = ((const uint2 *)iq2xxs_grid)[aux8g[k0 / 2]];
                const uint32_t signs = unpack_ksigns(cwg.y >> (7 * k0 / 2));
                const int signs0 = __vcmpne4(signs & 0x08040201, 0);
                const int grid0  = __vsub4(grid_pos.x ^ signs0, signs0);
                sumi_g = ggml_cuda_dp4a(grid0, u[k0 + 0], sumi_g);
                const int signs1 = __vcmpne4(signs & 0x80402010, 0);
                const int grid1  = __vsub4(grid_pos.y ^ signs1, signs1);
                sumi_g = ggml_cuda_dp4a(grid1, u[k0 + 1], sumi_g);
            }
            {
                const uint2 grid_pos = ((const uint2 *)iq2xxs_grid)[aux8u[k0 / 2]];
                const uint32_t signs = unpack_ksigns(cwu.y >> (7 * k0 / 2));
                const int signs0 = __vcmpne4(signs & 0x08040201, 0);
                const int grid0  = __vsub4(grid_pos.x ^ signs0, signs0);
                sumi_u = ggml_cuda_dp4a(grid0, u[k0 + 0], sumi_u);
                const int signs1 = __vcmpne4(signs & 0x80402010, 0);
                const int grid1  = __vsub4(grid_pos.y ^ signs1, signs1);
                sumi_u = ggml_cuda_dp4a(grid1, u[k0 + 1], sumi_u);
            }
        }
        const int ls_g = cwg.y >> 27 | 1;
        const int ls_u = cwu.y >> 27 | 1;
        acc_g += __half2float(dq_gate[rbase + b]) * d8 * (float)(sumi_g * ls_g / 8);
        acc_u += __half2float(dq_up[rbase + b])   * d8 * (float)(sumi_u * ls_u / 8);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_down_sync(0xffffffffu, acc_g, off);
        acc_u += __shfl_down_sync(0xffffffffu, acc_u, off);
    }
    if (lane == 0) {
        float gate = acc_g;
        float up = acc_u;
        if (!isfinite(gate)) gate = 0.0f;
        if (!isfinite(up)) up = 0.0f;
        if (clamp > 1.0e-6f) {
            if (gate > clamp) gate = clamp;
            if (up > clamp) up = clamp;
            if (up < -clamp) up = -clamp;
        }
        const float silu = gate / (1.0f + expf(-gate));
        mid[(long long)slot * M + row] = silu * up * weights[slot];
    }
}

// v0.4 V6: expert-overlap dedup for the gate_up mid kernel at DSpark
// verify widths (proto_gemm_gateup_iq2xxs_dedup).  A live census measured
// a mean of 18.2 DISTINCT experts per 30 assignment slots at w5 (~40%
// overlap across the verify tokens); the per-slot kernel above re-reads
// every duplicate's weights from DRAM.  First-owner dedup keeps the grid
// at (M, n_slots) -- capture-safe (the decision replays from LIVE ids
// content inside baked MoE graphs), sort-free, no host id knowledge:
// each CTA exits unless it is the first slot bearing its expert id, and
// otherwise accumulates ALL matching slots (<= n_tokens; top-k is
// without replacement) as extra q8_1 columns.  Weight bytes and the iq2
// grid/sign decode collapse to distinct experts.  Per-slot int dots are
// exact and float folds stay block-major => outputs are BITWISE the
// per-slot kernel's (proto: 0 mismatches on every leg incl. invalid-id
// sign-zeros; timing D=18 1.53x, D=12 2.03x, D=30 0.93x -- the
// no-overlap tail is ~9% of live launches and priced).
template <int MAXM>
__global__ void iq2_xxs_aligned_moe_gate_up_mid_dedup_kernel(
        float             *mid,
        const uint2       *qs_gate,
        const __half      *dq_gate,
        const uint2       *qs_up,
        const __half      *dq_up,
        const block_q8_1  *x8,
        const int32_t     *ids,
        const float       *weights,
        int                M,
        int                nb,
        int                nyb,
        int                n_expert_used,
        int                n_slots,
        float              clamp)
{
    const int row  = blockIdx.x;
    const int slot = blockIdx.y;
    const int lane = threadIdx.x;
    const int32_t id_raw = ids[slot];

    if (id_raw < 0) {
        /* The per-slot kernel's zero path runs the epilogue with acc 0:
         * (+0)*(+0)*w = sign(w)*0 -- keep the sign bitwise. */
        if (lane == 0) mid[(long long)slot * M + row] = 0.0f * weights[slot];
        return;
    }
    for (int j = 0; j < slot; j++)
        if (ids[j] == id_raw) return;

    int msl[MAXM];
    const block_q8_1 *xcol[MAXM];
    int nm = 0;
    for (int j = slot; j < n_slots && nm < MAXM; j++)
        if (ids[j] == id_raw) {
            msl[nm] = j;
            xcol[nm] = x8 + (long long)(j / n_expert_used) * nyb;
            nm++;
        }

    const long long rbase = ((long long)id_raw * M + row) * nb;

    float acc_g[MAXM];
    float acc_u[MAXM];
#pragma unroll
    for (int m = 0; m < MAXM; m++) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

    for (int b0 = 0; b0 < nb; b0 += 4) {
        const int b = b0 + (lane >> 3);
        const int p = lane & 7;
        const int q8i = (b * 256 + p * 32) / 32;

        const uint2 cwg = qs_gate[(rbase + b) * 8 + p];
        const uint2 cwu = qs_up[(rbase + b) * 8 + p];
        const uint8_t *aux8g = (const uint8_t *)&cwg.x;
        const uint8_t *aux8u = (const uint8_t *)&cwu.x;

        int sumi_g[MAXM];
        int sumi_u[MAXM];
#pragma unroll
        for (int m = 0; m < MAXM; m++) { sumi_g[m] = 0; sumi_u[m] = 0; }

#pragma unroll
        for (int k0 = 0; k0 < 8; k0 += 2) {
            int g0g, g1g, g0u, g1u;
            {
                const uint2 grid_pos = ((const uint2 *)iq2xxs_grid)[aux8g[k0 / 2]];
                const uint32_t signs = unpack_ksigns(cwg.y >> (7 * k0 / 2));
                const int signs0 = __vcmpne4(signs & 0x08040201, 0);
                g0g = __vsub4(grid_pos.x ^ signs0, signs0);
                const int signs1 = __vcmpne4(signs & 0x80402010, 0);
                g1g = __vsub4(grid_pos.y ^ signs1, signs1);
            }
            {
                const uint2 grid_pos = ((const uint2 *)iq2xxs_grid)[aux8u[k0 / 2]];
                const uint32_t signs = unpack_ksigns(cwu.y >> (7 * k0 / 2));
                const int signs0 = __vcmpne4(signs & 0x08040201, 0);
                g0u = __vsub4(grid_pos.x ^ signs0, signs0);
                const int signs1 = __vcmpne4(signs & 0x80402010, 0);
                g1u = __vsub4(grid_pos.y ^ signs1, signs1);
            }
#pragma unroll
            for (int m = 0; m < MAXM; m++) {
                if (m < nm) {
                    const int *u = (const int *)xcol[m][q8i].qs;
                    sumi_g[m] = ggml_cuda_dp4a(g0g, u[k0 + 0], sumi_g[m]);
                    sumi_g[m] = ggml_cuda_dp4a(g1g, u[k0 + 1], sumi_g[m]);
                    sumi_u[m] = ggml_cuda_dp4a(g0u, u[k0 + 0], sumi_u[m]);
                    sumi_u[m] = ggml_cuda_dp4a(g1u, u[k0 + 1], sumi_u[m]);
                }
            }
        }
        const int ls_g = cwg.y >> 27 | 1;
        const int ls_u = cwu.y >> 27 | 1;
        const float dg = __half2float(dq_gate[rbase + b]);
        const float du = __half2float(dq_up[rbase + b]);
#pragma unroll
        for (int m = 0; m < MAXM; m++) {
            if (m < nm) {
                const float d8 = __low2float(xcol[m][q8i].ds);
                acc_g[m] += dg * d8 * (float)(sumi_g[m] * ls_g / 8);
                acc_u[m] += du * d8 * (float)(sumi_u[m] * ls_u / 8);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAXM; m++) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc_g[m] += __shfl_down_sync(0xffffffffu, acc_g[m], off);
            acc_u[m] += __shfl_down_sync(0xffffffffu, acc_u[m], off);
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < MAXM; m++) {
            if (m < nm) {
                float gate = acc_g[m];
                float up = acc_u[m];
                if (!isfinite(gate)) gate = 0.0f;
                if (!isfinite(up)) up = 0.0f;
                if (clamp > 1.0e-6f) {
                    if (gate > clamp) gate = clamp;
                    if (up > clamp) up = clamp;
                    if (up < -clamp) up = -clamp;
                }
                const float silu = gate / (1.0f + expf(-gate));
                mid[(long long)msl[m] * M + row] = silu * up * weights[msl[m]];
            }
        }
    }
}

template <ggml_type type>
int ds4_mmq_moe_pair_raw_vec_impl(
        const char    * tag,
        const void    * W_a,
        const void    * W_b,
        const float   * X_f32,
        const int32_t * ids,
        float         * out_a,
        float         * out_b,
        int             M,
        int             K,
        int             n_tokens,
        int             n_experts,
        int             n_expert_used,
        cudaStream_t    stream) {

    if (!W_a || !W_b || !X_f32 || !ids || !out_a || !out_b) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (M <= 0 || K <= 0 || n_tokens <= 0 || n_experts <= 0 || n_expert_used <= 0) {
        fprintf(stderr, "%s: bad shape M=%d K=%d ntok=%d nexp=%d nused=%d\n",
                tag, M, K, n_tokens, n_experts, n_expert_used);
        return -1;
    }
    if (K % 256 != 0) {
        fprintf(stderr, "%s: K=%d must be a multiple of 256\n", tag, K);
        return -1;
    }
    if (n_expert_used > n_experts) {
        fprintf(stderr, "%s: n_expert_used=%d > n_experts=%d\n", tag, n_expert_used, n_experts);
        return -1;
    }

    const int dev = ggml_cuda_get_device();
    ggml_backend_cuda_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get cuda context for device %d\n", tag, dev);
        return -1;
    }

    ds4_pool_set_stream(stream);

    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const size_t  nbytes_q8_1 = (size_t)n_tokens * ne10_padded *
                                sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> src1_q8_1_pool;
    char *src1_q8_1_ptr = nullptr;
    if (g_q81_scratch_enabled && g_q81_scratch_ptr && g_q81_scratch_bytes >= nbytes_q8_1) {
        src1_q8_1_ptr = (char *)g_q81_scratch_ptr;
    } else {
        src1_q8_1_pool.alloc(ctx->pool(), nbytes_q8_1);
        src1_q8_1_ptr = src1_q8_1_pool.get();
    }

    quantize_row_q8_1_cuda(
        X_f32, /*ids=*/nullptr, (void *)src1_q8_1_ptr,
        type, /*ne00=*/K,
        /*s11=*/(int64_t)K, /*s12=*/(int64_t)K, /*s13=*/(int64_t)K * n_tokens,
        /*ne0=*/ne10_padded, /*ne1=*/1, /*ne2=*/n_tokens, /*ne3=*/1,
        stream);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: quantize_row_q8_1_cuda failed: %s\n",
                tag, cudaGetErrorString(err));
        return -2;
    }

    const int64_t blck      = ggml_blck_size(type);
    const int64_t s01_row   = (int64_t)K / blck;
    const int64_t s02_chan  = (int64_t)M * s01_row;
    const int64_t s11_y     = ne10_padded / QK8_1;
    const int64_t s12_y     = (int64_t)1 * s11_y;
    const int64_t s1_dst    = (int64_t)M;
    const int64_t s2_dst    = (int64_t)n_expert_used * M;
    const int ids_stride    = n_expert_used;
    const int cc            = ggml_cuda_info().devices[dev].cc;
    const int col_cap       = get_mmvq_mmid_max_batch(type, ggml_cuda_highest_compiled_arch(cc));
    ggml_cuda_mm_fusion_args_device fusion = {};

    const size_t out_bytes = (size_t)M * (size_t)n_tokens * (size_t)n_expert_used * sizeof(float);
    (void)cudaMemsetAsync(out_a, 0, out_bytes, stream);
    (void)cudaMemsetAsync(out_b, 0, out_bytes, stream);

    for (int c0 = 0; c0 < n_tokens; c0 += col_cap) {
        const int ncols = (n_tokens - c0 < col_cap) ? (n_tokens - c0) : col_cap;
        const void *vy = (const void *)(src1_q8_1_ptr + (size_t)c0 * s12_y * sizeof(block_q8_1));
        const int32_t *ids_chunk = ids + (size_t)c0 * ids_stride;
        float *out_a_chunk = out_a + (int64_t)c0 * s2_dst;
        float *out_b_chunk = out_b + (int64_t)c0 * s2_dst;

        mul_mat_vec_q_switch_type(
            /*vx=*/W_a, /*type_x=*/type,
            /*vy=*/vy, /*ids=*/ids_chunk, /*fusion=*/fusion,
            /*dst=*/out_a_chunk,
            /*ncols_x=*/K, /*nrows_x=*/M, /*ncols_dst=*/ncols,
            /*stride_row_x=*/(int)s01_row,
            /*stride_col_y=*/(int)s12_y,
            /*stride_col_dst=*/(int)s2_dst,
            /*nchannels_x=*/n_experts,
            /*nchannels_y=*/1,
            /*nchannels_dst=*/n_expert_used,
            /*stride_channel_x=*/(int)s02_chan,
            /*stride_channel_y=*/(int)s11_y,
            /*stride_channel_dst=*/(int)s1_dst,
            /*nsamples_x=*/1, /*nsamples_dst=*/1,
            /*stride_sample_x=*/0, /*stride_sample_y=*/0, /*stride_sample_dst=*/0,
            /*ids_stride=*/ids_stride, stream);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "%s: mul_mat_vec_q_switch_type (a) failed: %s (cols %d..%d cap %d)\n",
                    tag, cudaGetErrorString(err), c0, c0 + ncols - 1, col_cap);
            return -3;
        }

        mul_mat_vec_q_switch_type(
            /*vx=*/W_b, /*type_x=*/type,
            /*vy=*/vy, /*ids=*/ids_chunk, /*fusion=*/fusion,
            /*dst=*/out_b_chunk,
            /*ncols_x=*/K, /*nrows_x=*/M, /*ncols_dst=*/ncols,
            /*stride_row_x=*/(int)s01_row,
            /*stride_col_y=*/(int)s12_y,
            /*stride_col_dst=*/(int)s2_dst,
            /*nchannels_x=*/n_experts,
            /*nchannels_y=*/1,
            /*nchannels_dst=*/n_expert_used,
            /*stride_channel_x=*/(int)s02_chan,
            /*stride_channel_y=*/(int)s11_y,
            /*stride_channel_dst=*/(int)s1_dst,
            /*nsamples_x=*/1, /*nsamples_dst=*/1,
            /*stride_sample_x=*/0, /*stride_sample_y=*/0, /*stride_sample_dst=*/0,
            /*ids_stride=*/ids_stride, stream);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "%s: mul_mat_vec_q_switch_type (b) failed: %s (cols %d..%d cap %d)\n",
                    tag, cudaGetErrorString(err), c0, c0 + ncols - 1, col_cap);
            return -4;
        }
    }

    const uint64_t out_count = (uint64_t)M * (uint64_t)n_tokens * (uint64_t)n_expert_used;
    ds4_mmq_sanitize_f32(out_a, out_count, stream);
    ds4_mmq_sanitize_f32(out_b, out_count, stream);
    return 0;
}

template <ggml_type type>
int ds4_mmq_moe_pair_vec_impl(
        const char    * tag,
        const void    * W_a,
        const void    * W_b,
        const float   * X_f32,
        const int32_t * ids,
        float         * out_silu,
        int             M,
        int             K,
        int             n_experts,
        int             n_expert_used,
        cudaStream_t    stream) {

    if (!W_a || !W_b || !X_f32 || !ids || !out_silu) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (M <= 0 || K <= 0 || n_experts <= 0 || n_expert_used <= 0) {
        fprintf(stderr, "%s: bad shape M=%d K=%d nexp=%d nused=%d\n",
                tag, M, K, n_experts, n_expert_used);
        return -1;
    }
    if (K % 256 != 0) {
        fprintf(stderr, "%s: K=%d must be a multiple of 256\n", tag, K);
        return -1;
    }
    if (n_expert_used > n_experts) {
        fprintf(stderr, "%s: n_expert_used=%d > n_experts=%d\n", tag, n_expert_used, n_experts);
        return -1;
    }

    const int dev = ggml_cuda_get_device();
    ggml_backend_cuda_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get cuda context for device %d\n", tag, dev);
        return -1;
    }

    // Route the pool's cudaMallocAsync through the caller-supplied stream
    // for Step 8 / CUDA Graph compatibility.  See ds4_mmq_moe_vec_impl.
    ds4_pool_set_stream(stream);

    const int n_tokens = 1;  // fusion only supported at ncols_dst=1.

    // Quantize X (single token) into canonical Q8_1.
    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const size_t  nbytes_q8_1 = (size_t)n_tokens * ne10_padded *
                                sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx->pool(), nbytes_q8_1);

    quantize_row_q8_1_cuda(
        X_f32, /*ids=*/nullptr, (void *)src1_q8_1.get(),
        type, /*ne00=*/K,
        /*s11=*/(int64_t)K, /*s12=*/(int64_t)K, /*s13=*/(int64_t)K * n_tokens,
        /*ne0=*/ne10_padded, /*ne1=*/1, /*ne2=*/n_tokens, /*ne3=*/1,
        stream);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: quantize_row_q8_1_cuda failed: %s\n",
                tag, cudaGetErrorString(err));
        return -2;
    }

    const int64_t blck      = ggml_blck_size(type);
    const int64_t s01_row   = (int64_t)K / blck;
    const int64_t s02_chan  = (int64_t)M * s01_row;
    const int64_t s11_y     = ne10_padded / QK8_1;
    const int64_t s12_y     = (int64_t)1 * s11_y;
    const int64_t s1_dst    = (int64_t)M;
    const int ids_stride    = n_expert_used;

    // Configure fusion: gate=W_b (up weights), glu_op=SWIGLU.
    // mmvq's kernel will compute, for each (channel_dst, row):
    //   a = vec_dot(W_a, x); b = vec_dot(W_b, x);
    //   dst = silu(a) * b
    ggml_cuda_mm_fusion_args_device fusion = {};
    fusion.gate   = W_b;
    fusion.glu_op = GGML_GLU_OP_SWIGLU;

    (void)cudaMemsetAsync(out_silu, 0, (size_t)M * (size_t)n_expert_used * sizeof(float), stream);

    mul_mat_vec_q_switch_type(
        /*vx=*/W_a, /*type_x=*/type,
        /*vy=*/(const void *)src1_q8_1.get(),
        /*ids=*/ids, /*fusion=*/fusion,
        /*dst=*/out_silu,
        /*ncols_x=*/K, /*nrows_x=*/M, /*ncols_dst=*/n_tokens,
        /*stride_row_x=*/(int)s01_row,
        /*stride_col_y=*/(int)s12_y,
        /*stride_col_dst=*/(int)s1_dst,
        /*nchannels_x=*/n_experts,
        /*nchannels_y=*/1,
        /*nchannels_dst=*/n_expert_used,
        /*stride_channel_x=*/(int)s02_chan,
        /*stride_channel_y=*/(int)s11_y,
        /*stride_channel_dst=*/(int)s1_dst,
        /*nsamples_x=*/1, /*nsamples_dst=*/1,
        /*stride_sample_x=*/0, /*stride_sample_y=*/0, /*stride_sample_dst=*/0,
        /*ids_stride=*/ids_stride, stream);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: mul_mat_vec_q_switch_type (fused) launch failed: %s\n",
                tag, cudaGetErrorString(err));
        return -3;
    }
    ds4_mmq_sanitize_f32(out_silu, (uint64_t)M * (uint64_t)n_expert_used, stream);
    return 0;
}

#ifndef GGML_USE_HIP
// Mistral 5 verification on GB10. A block reads one or two rows for all tokens.
// Keep the four partial sums and their addition order identical to MMVQ.
// Concatenate the grids, not the weights or the destination tensors.
struct ds4_q8_group {
    ds4_mmq_projection p[6];
};

/* Same code and FP16 scale as quantize_q8_1. Q8_0 never consumes the
 * sums. Store the scales after the code array so two adjacent int32
 * loads are aligned throughout a long verification block. */
static __global__ void ds4_q8_quantize_aligned(const float *x, int8_t *q, unsigned size) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    const float v = x[i], amax = warp_reduce_max<32>(fabsf(v));
    const float scale = amax / 127.0f;
    q[i] = amax == 0.0f ? 0 : roundf(v / scale);
    if (!(i % 32)) ((half *)(q + size))[i / 32] = __float2half(scale);
}

/* Q8 down projections after squared ReLU. Quantize as above, then
 * mark a column only when its integer code is nonzero for at least
 * one token. Every work item still contributes the same eight-code
 * dot product to the same partial sum as ds4_q8_project_kernel. */
template<int N> struct ds4_q8_columns {
    int codes[2*N];
    half scale[N];
    unsigned mask;
};

template<int N>
static __global__ void ds4_q8_column_input(ds4_q8_columns<N> *out, const float *x, int k) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    ds4_q8_columns<N> pack = {};
#pragma unroll
    for (int t = 0; t < N; ++t) {
        const float *p = x + t*k + 8*i;
        float a = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) a = fmaxf(a, fabsf(p[j]));
        a = warp_reduce_max<4>(a);
        const float d = a / 127.0f;
        unsigned v[2] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const unsigned q = a == 0 ? 0u : (unsigned)(int)roundf(p[j] / d) & 255u;
            v[j/4] |= q << (8*(j%4));
            pack.mask |= (unsigned)(q != 0) << j;
        }
        pack.codes[2*t] = (int)v[0];
        pack.codes[2*t+1] = (int)v[1];
        pack.scale[t] = __float2half(d);
    }
    out[i] = pack;
}

template<int N>
static __global__ void __launch_bounds__(1024, 1) ds4_q8_column_project(
        float * __restrict__ out, const uint8_t * __restrict__ weights,
        const ds4_q8_columns<N> * __restrict__ input, int k, int rows, const int *range) {
    const int first = blockIdx.x * 32, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (range && (first >= range[1] || first+32 <= range[0])) return;
    const uint8_t *q = weights + first*k;
    const half *d = (const half *)(weights + rows*k) + blockIdx.x*k;
    float sum[4][N] = {};
#pragma unroll 1
    for (int base = warp; base < k/8; base += 128) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = base + r*32;
            const ds4_q8_columns<N> x = input[i];
            const half scale = d[i/4*32+lane];
            int w[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                unsigned v = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = 4*h + j;
                    if (x.mask & (1u << col))
                        v |= (unsigned)__ldcs(q + (8*i+col)*32 + lane) << (8*j);
                }
                w[h] = (int)v;
            }
#pragma unroll
            for (int t = 0; t < N; ++t)
                sum[r][t] += vec_dot_q8_0_q8_1_impl<float,2>(w, x.codes+2*t, scale, x.scale[t]);
        }
    }
    // Exchange the K and output axes before the original warp reduction.
    __shared__ float part[N][32][33];
#pragma unroll
    for (int t = 0; t < N; ++t)
        part[t][warp][lane] = sum[0][t] + sum[1][t] + sum[2][t] + sum[3][t];
    __syncthreads();
    const int row = first+warp;
    if (range && (row < range[0] || row >= range[1])) return;
#pragma unroll
    for (int t = 0; t < N; ++t) {
        const float v = warp_reduce_sum<32>(part[t][lane][warp]);
        if (!lane) out[t*rows + row] = v;
    }
}

template<int N>
static int ds4_q8_down(const ds4_mmq_projection &p, const float *x, char *scratch, int k, cudaStream_t stream) {
    auto *input = (ds4_q8_columns<N> *)scratch;
    ds4_q8_column_input<N><<<k/1024,128,0,stream>>>(input, x, k);
    if (cudaGetLastError() != cudaSuccess) return -2;
    ds4_q8_column_project<N><<<p.rows/32,1024,0,stream>>>(p.out, p.columns, input, k, p.rows, p.row_range);
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

template<int N, int Warps, bool Packed, int AlignedRows = 0, bool Ordered = false>
static __global__ void ds4_q8_project_kernel(ds4_q8_group group, const block_q8_1 *x,
                                             int blocks, int pitch) {
    constexpr int R = AlignedRows ? AlignedRows : 1;
    int row = blockIdx.x * R;
    int i = 0;
    while (row >= group.p[i].rows) row -= group.p[i++].rows;
    const ds4_mmq_projection p = group.p[i];
    if (p.row_range && (row < p.row_range[0] || row >= p.row_range[1])) return;
    int index[R];
#pragma unroll
    for (int r = 0; r < R; r++) index[r] = row+r;
    if constexpr (Ordered) {
        const unsigned a = p.row_order[row], b = p.row_order[row+1];
        index[0] = a & 32767;
        index[1] = b & 32767;
        if ((a & b) & 32768) {
            const unsigned tid = threadIdx.x;
            if (tid < N) {
                p.out[tid * p.rows + index[0]] = 0.0f;
                p.out[tid * p.rows + index[1]] = 0.0f;
            }
            return;
        }
    }
    const block_q8_0 *w = (const block_q8_0 *)p.w + row * blocks;
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int qs = (tid % 4) * 2;
    float sum[N][R] = {};
    // Load each row's codes before looping over the tokens. Limiting
    // unrolling on a full batch keeps two rows resident in registers.
#pragma unroll (N > 8 ? 1 : AlignedRows && N >= 6 ? 4 : 2)
    for (int b = tid / 4; b < blocks; b += 8*Warps) {
        int2 weight[R];
        half scale[R];
        if constexpr (Packed) {
            const int2 *q = (const int2 *)p.packed;
            const half *d = (const half *)(q + p.rows * blocks * 4);
#pragma unroll
            for (int r = 0; r < R; r++) {
                const int id = index[r] * blocks + b;
                // Stream both weight planes on short verifications so
                // the repeatedly accessed activation rows stay cached.
                const int2 *codes = q + id * 4 + tid % 4;
                weight[r] = AlignedRows == 1 ? __ldcs(codes) : *codes;
                if (AlignedRows == 1 && p.scale_table) {
                    const unsigned *idx = (const unsigned *)(p.scale_table + 1024);
                    const unsigned word = idx[(unsigned)id/3];
                    const unsigned code = (word >> (10*((unsigned)id%3))) & 1023;
                    scale[r] = ((const half *)p.scale_table)[code];
                } else scale[r] = AlignedRows == 1 ? __ldcs(d + id) : d[id];
            }
        }
#pragma unroll
        for (int t = 0; t < N; t++) {
            const block_q8_1 *y = x + t * pitch + b;
            if constexpr (!Packed) {
                sum[t][0] += vec_dot_q8_0_q8_1(w, y, b, qs);
            } else {
                int2 xv;
                half sx;
                if constexpr (AlignedRows) {
                    const int2 *a = (const int2 *)x;
                    const half *dx = (const half *)(a + N * blocks * 4);
                    const int ix = t * blocks + b;
                    xv = a[ix * 4 + tid % 4];
                    sx = dx[ix];
                } else {
                    xv = make_int2(get_int_b4(y->qs, qs), get_int_b4(y->qs, qs+1));
                    sx = __low2half(y->ds);
                }
                const int input[2] = {xv.x, xv.y};
#pragma unroll
                for (int r = 0; r < R; r++) {
                    const int wt[2] = {weight[r].x, weight[r].y};
                    sum[t][r] += vec_dot_q8_0_q8_1_impl<float, 2>(wt, input, scale[r], sx);
                }
            }
        }
    }
    __shared__ float partial[Warps-1][N][R][32];
    if (warp) {
#pragma unroll
        for (int t = 0; t < N; t++)
#pragma unroll
            for (int r = 0; r < R; r++) partial[warp-1][t][r][lane] = sum[t][r];
    }
    __syncthreads();
    if (warp) return;
#pragma unroll
    for (int t = 0; t < N; t++) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
#pragma unroll
            for (int j = 0; j < Warps-1; j++) sum[t][r] += partial[j][t][r][lane];
            const float v = warp_reduce_sum<32>(sum[t][r]);
            if (!lane) p.out[t * p.rows + index[r]] = v;
        }
    }
}
#endif

template <ggml_type type>
int ds4_mmq_dense_vec_impl(
        const char  * tag,
        const void  * W,
        const float * X_f32,
        float       * out_f32,
        int           M,
        int           N,
        int           K,
        cudaStream_t  stream, const ds4_mmq_projection *proj = nullptr,
        int count = 1, bool prompt = false) {

    if (!W || !X_f32 || !out_f32) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (M <= 0 || N <= 0 || K <= 0) {
        fprintf(stderr, "%s: bad shape M=%d N=%d K=%d\n", tag, M, N, K);
        return -1;
    }
    if (K % 256 != 0) {
        fprintf(stderr, "%s: K=%d must be a multiple of 256\n", tag, K);
        return -1;
    }
    /* Only the GB10 verification kernel below accepts a full 16-row
     * copy. Never pass a wider batch into the generic MMVQ dispatch. */
    if (N > MMVQ_MAX_BATCH_SIZE && !(proj && N == 16)) {
        fprintf(stderr, "%s: N=%d exceeds MMVQ_MAX_BATCH_SIZE=%d\n",
                tag, N, MMVQ_MAX_BATCH_SIZE);
        return -1;
    }

    const int dev = ggml_cuda_get_device();
    ggml_backend_cuda_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get cuda context for device %d\n", tag, dev);
        return -1;
    }

    // Route the pool's cudaMallocAsync through the caller-supplied stream
    // for Step 8 / CUDA Graph compatibility.  See ds4_mmq_moe_vec_impl.
    ds4_pool_set_stream(stream);

    // Dense: no MoE, ids=null. Layout [K, N, 1, 1] for src1.
    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const size_t  nbytes_q8_1 = (size_t)N * ne10_padded *
                                sizeof(block_q8_1) / QK8_1;
    size_t scratch_bytes = nbytes_q8_1;
#ifndef GGML_USE_HIP
    const bool columns = type == GGML_TYPE_Q8_0 && (!prompt || N <= 4) && proj && count == 1 && proj->columns &&
                         N >= 2 && N <= 5 && !(K % 1024) && !(M % 32);
    if (columns) scratch_bytes = (K/8) * sizeof(ds4_q8_columns<5>);
#endif
    ggml_cuda_pool_alloc<char> src1_q8_1_pool;
    char *src1_q8_1_ptr = (char *)ds4_mmq_get_persistent_q81_scratch(dev, scratch_bytes, stream);
    if (!src1_q8_1_ptr) {
        src1_q8_1_pool.alloc(ctx->pool(), scratch_bytes);
        src1_q8_1_ptr = src1_q8_1_pool.get();
    }

#ifndef GGML_USE_HIP
    if constexpr (type == GGML_TYPE_Q8_0) {
        if (proj && count > 0 && count <= 6 && K >= 1024 && (N <= 8 || N == 16) && !out_memset_enabled() &&
            ggml_cuda_info().devices[dev].cc == GGML_CUDA_CC_DGX_SPARK) {
            ds4_q8_group group = {};
            bool packed = true, paired = N >= 2 && K <= INT_MAX / N;
            int rows = 0;
            for (int i = 0; i < count; i++) {
                if (!proj[i].w || !proj[i].out || proj[i].rows <= 0 ||
                    proj[i].rows > INT_MAX / K - rows) return -1;
                group.p[i] = proj[i];
                packed = packed && proj[i].packed;
                paired = paired && proj[i].packed && !(proj[i].rows % 2);
                rows += proj[i].rows;
            }
            if (columns) {
                switch (N) {
                    case 2: return ds4_q8_down<2>(*proj, X_f32, src1_q8_1_ptr, K, stream);
                    case 3: return ds4_q8_down<3>(*proj, X_f32, src1_q8_1_ptr, K, stream);
                    case 4: return ds4_q8_down<4>(*proj, X_f32, src1_q8_1_ptr, K, stream);
                    case 5: return ds4_q8_down<5>(*proj, X_f32, src1_q8_1_ptr, K, stream);
                }
            }
            if (paired) {
                ds4_q8_quantize_aligned<<<N*K/256,256,0,stream>>>(
                    X_f32, (int8_t *)src1_q8_1_ptr, N*K);
            } else {
                quantize_row_q8_1_cuda(X_f32, nullptr, src1_q8_1_ptr, type,
                    K, K, (int64_t)K*N, (int64_t)K*N, ne10_padded, N, 1, 1, stream);
            }
            if (cudaGetLastError() != cudaSuccess) return -2;
            const block_q8_1 *x = (const block_q8_1 *)src1_q8_1_ptr;
            const int pitch = ne10_padded / QK8_1;
            // Short verification blocks benefit from more independent
            // weight reads. Longer blocks reuse each aligned input across
            // two rows. The ordered zero-row map always describes pairs.
#define DS4_PROJECT(T, W) case T: \
    if (T >= 2 && paired && count == 1 && proj->row_order) ds4_q8_project_kernel<T,W,true,2,true><<<rows/2,32*W,0,stream>>>(group, x, K/32, pitch); \
    else if (T >= 2 && paired) { \
        constexpr int R = T <= 5 ? 1 : 2; \
        ds4_q8_project_kernel<T,W,true,R><<<rows/R,32*W,0,stream>>>(group, x, K/32, pitch); \
    } \
    else if (packed) ds4_q8_project_kernel<T,W,true><<<rows,32*W,0,stream>>>(group, x, K/32, pitch); \
    else ds4_q8_project_kernel<T,W,false><<<rows,32*W,0,stream>>>(group, x, K/32, pitch); \
    break
            // Match the native two-warp reduction for 5..8 prompt
            // rows. All verification rows follow single-token order.
            if (prompt && N >= 5 && N <= 8) {
                switch (N) {
                    DS4_PROJECT(5,2); DS4_PROJECT(6,2); DS4_PROJECT(7,2); DS4_PROJECT(8,2);
                }
            } else {
                switch (N) {
                    DS4_PROJECT(1,4); DS4_PROJECT(2,4); DS4_PROJECT(3,4); DS4_PROJECT(4,4);
                    DS4_PROJECT(5,4); DS4_PROJECT(6,4); DS4_PROJECT(7,4); DS4_PROJECT(8,4);
                    DS4_PROJECT(16,4);
                    default: return -1;
                }
            }
#undef DS4_PROJECT
            return cudaGetLastError() == cudaSuccess ? 0 : -3;
        }
    }
#endif
    if (N > MMVQ_MAX_BATCH_SIZE) return -1;
    // Dense src1 layout: K innermost, N next; ne11=N, ne12=1, ne13=1.
    quantize_row_q8_1_cuda(
        X_f32, /*ids=*/nullptr, (void *)src1_q8_1_ptr,
        type, /*ne00=*/K,
        /*s11=*/(int64_t)K, /*s12=*/(int64_t)K * N, /*s13=*/(int64_t)K * N,
        /*ne0=*/ne10_padded, /*ne1=*/N, /*ne2=*/1, /*ne3=*/1,
        stream);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: quantize_row_q8_1_cuda failed: %s\n",
                tag, cudaGetErrorString(err));
        return -2;
    }

    // Dense (no ids): per upstream dispatch (mmvq.cu:1121-1127),
    //   ncols_dst          = ne1  = N
    //   nchannels_y        = ne12 = 1
    //   nchannels_dst      = ne2  = 1
    //   stride_col_y       = s11  = ne10_padded / QK8_1
    //   stride_channel_y   = s12  = N * (ne10_padded / QK8_1)
    const int64_t blck      = ggml_blck_size(type);
    const int64_t s01_row   = (int64_t)K / blck;
    const int64_t s11_y     = ne10_padded / QK8_1;
    const int64_t s12_y     = (int64_t)N * s11_y;
    // Several projections may share a single Q8_1 activation. Leave each
    // individual product and its reduction tree exactly as in the one-output call.
    for (int i = 0; i < count; i++) {
        if (proj) {
            W = proj[i].w;
            out_f32 = proj[i].out;
            M = proj[i].rows;
        }
        const int64_t s1_dst    = (int64_t)M;

        ggml_cuda_mm_fusion_args_device fusion = {};

        if (out_memset_enabled()) {
            (void)cudaMemsetAsync(out_f32, 0, (size_t)M * (size_t)N * sizeof(float), stream);
        }

        mul_mat_vec_q_switch_type(
            /*vx=*/W, /*type_x=*/type,
            /*vy=*/(const void *)src1_q8_1_ptr,
            /*ids=*/nullptr, /*fusion=*/fusion,
            /*dst=*/out_f32,
            /*ncols_x=*/K, /*nrows_x=*/M, /*ncols_dst=*/N,
            /*stride_row_x=*/(int)s01_row,
            /*stride_col_y=*/(int)s11_y,
            /*stride_col_dst=*/(int)s1_dst,
            /*nchannels_x=*/1,
            /*nchannels_y=*/1,
            /*nchannels_dst=*/1,
            /*stride_channel_x=*/0,
            /*stride_channel_y=*/(int)s12_y,
            /*stride_channel_dst=*/0,
            /*nsamples_x=*/1, /*nsamples_dst=*/1,
            /*stride_sample_x=*/0, /*stride_sample_y=*/0, /*stride_sample_dst=*/0,
            /*ids_stride=*/0, stream);

        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "%s: mul_mat_vec_q_switch_type (dense) launch failed: %s\n",
                    tag, cudaGetErrorString(err));
            return -3;
        }
        if constexpr (type != GGML_TYPE_Q8_0) {
            ds4_mmq_sanitize_f32(out_f32, (uint64_t)M * (uint64_t)N, stream);
        }
    }
    return 0;
}

template <ggml_type type> struct ds4_mmq_vdr_mmvq_value;
template <> struct ds4_mmq_vdr_mmvq_value<GGML_TYPE_IQ2_XXS> { static constexpr int value = VDR_IQ2_XXS_Q8_1_MMVQ; };
template <> struct ds4_mmq_vdr_mmvq_value<GGML_TYPE_Q2_K>    { static constexpr int value = VDR_Q2_K_Q8_1_MMVQ; };
template <> struct ds4_mmq_vdr_mmvq_value<GGML_TYPE_Q4_K>    { static constexpr int value = VDR_Q4_K_Q8_1_MMVQ; };
template <> struct ds4_mmq_vdr_mmvq_value<GGML_TYPE_MXFP4>   { static constexpr int value = VDR_MXFP4_Q8_1_MMVQ; };

template <ggml_type type>
static __device__ __forceinline__ float ds4_mmq_vec_dot_q8_1(
        const void * __restrict__ W,
        const block_q8_1 * __restrict__ X_q8,
        const int & kbx,
        const int & iqs) {
    if constexpr (type == GGML_TYPE_IQ2_XXS) {
        return vec_dot_iq2_xxs_q8_1(W, X_q8, kbx, iqs);
    } else if constexpr (type == GGML_TYPE_Q2_K) {
        return vec_dot_q2_K_q8_1(W, X_q8, kbx, iqs);
    } else if constexpr (type == GGML_TYPE_Q4_K) {
        return vec_dot_q4_K_q8_1(W, X_q8, kbx, iqs);
    } else {
        static_assert(type == GGML_TYPE_MXFP4, "unsupported fused vector type");
        return vec_dot_mxfp4_q8_1(W, X_q8, kbx, iqs);
    }
}

/* MXFP4 short routed batches: give the token/assignment index the fastest
 * grid dimension, so every row that uses one 64-row weight block runs together
 * and repeated experts are served from L2. Only the block-to-work mapping
 * moves; each block's per-thread arithmetic and output location are unchanged.
 * Other formats keep their established row-block-major launch. */
template <ggml_type type>
struct ds4_mmq_vec_assignment_major {
    static constexpr bool value = type == GGML_TYPE_MXFP4;
};

static __device__ __forceinline__ float ds4_mmq_half_warp_sum_f32(float v) {
    const uint32_t mask = 0xffffu << (threadIdx.x & 16u);
    for (int offset = 8; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(mask, v, offset, 16);
    }
    return v;
}

template <ggml_type type, int ROWS = 8>
static __global__ void ds4_mmq_moe_down_sum6_q8_1_qwarp32_kernel(
        const void       * __restrict__ W,
        const block_q8_1 * __restrict__ X_q8,
        const int32_t    * __restrict__ ids,
        float            * __restrict__ out,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint32_t n_tokens,
        const uint32_t n_experts,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_channel_x) {

    constexpr int top_k = 6;
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int q8_per_k = qk / QK8_1;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = ds4_mmq_vdr_mmvq_value<type>::value;
    constexpr int lanes_per_k = qi / vdr;
    constexpr int blocks_per_iter = vdr * 16 / qi;
    const uint32_t lane = threadIdx.x & 15u;
    const uint32_t row_lane = threadIdx.x >> 4u;
    constexpr bool assignment_major = ds4_mmq_vec_assignment_major<type>::value;
    const uint32_t tok       = assignment_major ? blockIdx.x : blockIdx.y;
    const uint32_t row_block = assignment_major ? blockIdx.y : blockIdx.x;
    if (tok >= n_tokens) return;

    const uint32_t blocks_per_row_x = ncols_x / qk;
    const uint32_t kbx0 = lane / lanes_per_k;
    const int kqs = vdr * (lane % lanes_per_k);

#pragma unroll
    for (uint32_t rr = 0; rr < (uint32_t)ROWS; ++rr) {
        const uint32_t row = row_block * (8u * ROWS) + row_lane + rr * 8u;
        if (row >= nrows_x) continue;
        float total = 0.0f;
#pragma unroll
        for (uint32_t slot = 0; slot < top_k; ++slot) {
            const uint32_t assignment = tok * top_k + slot;
            const int32_t id_raw = ids[assignment];
            const bool invalid_id = id_raw < 0 || (uint32_t)id_raw >= n_experts;
            const uint32_t expert = invalid_id ? 0u : (uint32_t)id_raw;
            const block_q8_1 * xq = X_q8 + (uint64_t)assignment * stride_col_y;
            const int kbx_base = (int)(expert * stride_channel_x + row * stride_row_x);
            float acc = 0.0f;
            for (uint32_t b = kbx0; !invalid_id && b < blocks_per_row_x; b += blocks_per_iter) {
                acc += ds4_mmq_vec_dot_q8_1<type>(
                    W, xq + (uint64_t)b * q8_per_k, kbx_base + (int)b, kqs);
            }
            acc = ds4_mmq_half_warp_sum_f32(acc);
            if (lane == 0) {
                if (!isfinite(acc)) acc = 0.0f;
                total += acc;
            }
        }
        if (lane == 0) {
            out[(uint64_t)tok * nrows_x + row] = total;
        }
    }
}

template <ggml_type type>
static __global__ void ds4_mmq_moe_gate_up_mid_q8_1_qwarp32_kernel(
        const void       * __restrict__ W_gate,
        const void       * __restrict__ W_up,
        const block_q8_1 * __restrict__ X_q8,
        const int32_t    * __restrict__ ids,
        const float      * __restrict__ weights,
        float            * __restrict__ mid,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint32_t n_tokens,
        const uint32_t n_experts,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_channel_x,
        const float clamp) {

    constexpr int top_k = 6;
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int q8_per_k = qk / QK8_1;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = ds4_mmq_vdr_mmvq_value<type>::value;
    constexpr int lanes_per_k = qi / vdr;
    constexpr int blocks_per_iter = vdr * 16 / qi;
    const uint32_t lane = threadIdx.x & 15u;
    const uint32_t row_lane = threadIdx.x >> 4u;
    constexpr bool assignment_major = ds4_mmq_vec_assignment_major<type>::value;
    const uint32_t assignment = assignment_major ? blockIdx.x : blockIdx.y;
    const uint32_t row_block  = assignment_major ? blockIdx.y : blockIdx.x;
    const uint32_t tok = assignment / top_k;
    const uint32_t slot = assignment - tok * top_k;
    if (tok >= n_tokens) return;

    const int32_t id_raw = ids[(uint64_t)tok * top_k + slot];
    const bool invalid_id = id_raw < 0 || (uint32_t)id_raw >= n_experts;
    const uint32_t expert = invalid_id ? 0u : (uint32_t)id_raw;
    const block_q8_1 * xq = X_q8 + (uint64_t)tok * stride_col_y;
    const uint32_t blocks_per_row_x = ncols_x / qk;
    const uint32_t kbx0 = lane / lanes_per_k;
    const int kqs = vdr * (lane % lanes_per_k);

#pragma unroll
    for (uint32_t rr = 0; rr < 4u; ++rr) {
        const uint32_t row = row_block * 64u + row_lane + rr * 16u;
        if (row >= nrows_x) continue;
        const int kbx_base = (int)(expert * stride_channel_x + row * stride_row_x);
        float gate = 0.0f;
        float up = 0.0f;
        for (uint32_t b = kbx0; !invalid_id && b < blocks_per_row_x; b += blocks_per_iter) {
            const block_q8_1 * xb = xq + (uint64_t)b * q8_per_k;
            const int kbx = kbx_base + (int)b;
            gate += ds4_mmq_vec_dot_q8_1<type>(W_gate, xb, kbx, kqs);
            up   += ds4_mmq_vec_dot_q8_1<type>(W_up,   xb, kbx, kqs);
        }
        gate = ds4_mmq_half_warp_sum_f32(gate);
        up   = ds4_mmq_half_warp_sum_f32(up);
        if (lane == 0) {
            if (!isfinite(gate)) gate = 0.0f;
            if (!isfinite(up)) up = 0.0f;
            if (clamp > 1.0e-6f) {
                if (gate > clamp) gate = clamp;
                if (up > clamp) up = clamp;
                if (up < -clamp) up = -clamp;
            }
            const float silu = gate / (1.0f + expf(-gate));
            mid[(uint64_t)assignment * nrows_x + row] = silu * up * weights[(uint64_t)tok * top_k + slot];
        }
    }
}

#ifndef GGML_USE_HIP
/* Staged-row MXFP4 gate/up: bit-identical to
 * ds4_mmq_moe_gate_up_mid_q8_1_qwarp32_kernel (same lane mapping, integer
 * dots, float operation order, reduction and epilogue).  Each half-warp
 * copies its gate and up rows into shared memory with 16-byte cp.async
 * copies, then reads each lane's packed ints with aligned 32-bit loads.
 * Needs 16-byte aligned rows (K/32 a multiple of 16). */
__device__ __forceinline__ static void ds4_stage_cp16(void *dst, const void *src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned smem = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(smem), "l"(src) : "memory");
#else
    *reinterpret_cast<int4 *>(dst) = *reinterpret_cast<const int4 *>(src);
#endif
}

__device__ __forceinline__ static void ds4_stage_wait_all(void) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;" ::: "memory");
#endif
}

/* Half-warp copies one row of n16 16-byte units into stage. */
__device__ __forceinline__ static void ds4_stage_row(uint4 *stage, const uint4 *src,
                                                     uint32_t n16, uint32_t lane) {
    for (uint32_t j = lane; j < n16; j += 16u) ds4_stage_cp16(stage + j, src + j);
}

/* The 32-bit word holding bytes [byte, byte + 4) of a 4-byte aligned stage. */
__device__ __forceinline__ static int ds4_stage_int(const uint32_t *stage32, uint32_t byte) {
    const uint32_t w = byte >> 2;
    const uint32_t sh = (byte & 3u) * 8u;
    const uint32_t lo = stage32[w];
    const uint32_t hi = sh ? stage32[w + 1u] : lo;
    return (int)__funnelshift_r(lo, hi, sh);
}

/* vec_dot_mxfp4_q8_1 for a block held in shared memory: identical ints,
 * identical dp4a chain and scale arithmetic. */
__device__ __forceinline__ static float ds4_mxfp4_dot_q8_1_stage(
        const uint32_t *stage32, uint32_t block_byte, const block_q8_1 * __restrict__ bq8_1,
        int iqs) {
    const int * q8 = (const int *) bq8_1->qs + iqs;
    int sumi = 0;
#pragma unroll
    for (int l = 0; l < VDR_MXFP4_Q8_1_MMVQ; ++l) {
        const int aux_q4 = ds4_stage_int(stage32, block_byte + 1u + 4u * (uint32_t)(iqs + l));
        const int2 v = get_int_from_table_16(aux_q4, kvalues_mxfp4);
        sumi = ggml_cuda_dp4a(v.x, q8[l + 0], sumi);
        sumi = ggml_cuda_dp4a(v.y, q8[l + 4], sumi);
    }
    const uint8_t e = ((const uint8_t *)stage32)[block_byte];
    const float d = ggml_cuda_e8m0_to_fp32(e) * 0.5f * __low2float(bq8_1->ds);
    return d * sumi;
}

/* 64 bytes between half-warp stages shift them by 16 shared-memory banks. */
#define DS4_STAGE_PAD_U4 4u

template <ggml_type type>
static __global__ void ds4_mmq_moe_gate_up_mid_mxfp4_staged_kernel(
        const void       * __restrict__ W_gate,
        const void       * __restrict__ W_up,
        const block_q8_1 * __restrict__ X_q8,
        const int32_t    * __restrict__ ids,
        const float      * __restrict__ weights,
        float            * __restrict__ mid,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint32_t n_tokens,
        const uint32_t n_experts,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_channel_x,
        const float clamp) {
    static_assert(type == GGML_TYPE_MXFP4, "staged rows are MXFP4 only");
    extern __shared__ uint4 ds4_mxfp4_row_stage[];
    constexpr int top_k = 6;
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int q8_per_k = qk / QK8_1;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = ds4_mmq_vdr_mmvq_value<type>::value;
    constexpr int lanes_per_k = qi / vdr;
    constexpr int blocks_per_iter = vdr * 16 / qi;
    const uint32_t lane = threadIdx.x & 15u;
    const uint32_t row_lane = threadIdx.x >> 4u;
    const uint32_t row_lanes = blockDim.x >> 4u;
    const uint32_t assignment = blockIdx.x;
    const uint32_t row_block = blockIdx.y;
    const uint32_t tok = assignment / top_k;
    const uint32_t slot = assignment - tok * top_k;
    if (tok >= n_tokens) return;

    const int32_t id_raw = ids[(uint64_t)tok * top_k + slot];
    const bool invalid_id = id_raw < 0 || (uint32_t)id_raw >= n_experts;
    const uint32_t expert = invalid_id ? 0u : (uint32_t)id_raw;
    const block_q8_1 * xq = X_q8 + (uint64_t)tok * stride_col_y;
    const uint32_t blocks_per_row_x = ncols_x / qk;
    const uint32_t row_u4 = blocks_per_row_x * (uint32_t)sizeof(block_mxfp4) / 16u;
    uint4 *gate_stage = ds4_mxfp4_row_stage +
        (uint64_t)row_lane * (2u * row_u4 + DS4_STAGE_PAD_U4);
    uint4 *up_stage = gate_stage + row_u4;
    const uint32_t *gate32 = (const uint32_t *)gate_stage;
    const uint32_t *up32 = (const uint32_t *)up_stage;
    const unsigned half_mask = 0xffffu << (threadIdx.x & 16u);
    const uint32_t kbx0 = lane / lanes_per_k;
    const int kqs = vdr * (lane % lanes_per_k);
    const uint32_t rows_per_block = row_lanes * 4u;

#pragma unroll
    for (uint32_t rr = 0; rr < 4u; ++rr) {
        const uint32_t row = row_block * rows_per_block + row_lane + rr * row_lanes;
        if (row >= nrows_x) continue;
        float gate = 0.0f;
        float up = 0.0f;
        if (!invalid_id) {
            const uint64_t kbx_base = (uint64_t)expert * stride_channel_x + (uint64_t)row * stride_row_x;
            ds4_stage_row(gate_stage, (const uint4 *)((const block_mxfp4 *)W_gate + kbx_base), row_u4, lane);
            ds4_stage_row(up_stage, (const uint4 *)((const block_mxfp4 *)W_up + kbx_base), row_u4, lane);
            ds4_stage_wait_all();
            __syncwarp(half_mask);
            for (uint32_t b = kbx0; b < blocks_per_row_x; b += blocks_per_iter) {
                const block_q8_1 * xb = xq + (uint64_t)b * q8_per_k;
                const uint32_t bb = b * (uint32_t)sizeof(block_mxfp4);
                gate += ds4_mxfp4_dot_q8_1_stage(gate32, bb, xb, kqs);
                up   += ds4_mxfp4_dot_q8_1_stage(up32,   bb, xb, kqs);
            }
            __syncwarp(half_mask);   /* the stage is reused by the next row */
        }
        gate = ds4_mmq_half_warp_sum_f32(gate);
        up   = ds4_mmq_half_warp_sum_f32(up);
        if (lane == 0) {
            if (!isfinite(gate)) gate = 0.0f;
            if (!isfinite(up)) up = 0.0f;
            if (clamp > 1.0e-6f) {
                if (gate > clamp) gate = clamp;
                if (up > clamp) up = clamp;
                if (up < -clamp) up = -clamp;
            }
            const float silu = gate / (1.0f + expf(-gate));
            mid[(uint64_t)assignment * nrows_x + row] = silu * up * weights[(uint64_t)tok * top_k + slot];
        }
    }
}

/* Enabled on DGX Spark (sm_121).  At 64 threads the stage is
 * 4 * (2 * row + 64) bytes, within the default 48 KiB of dynamic shared
 * memory for K up to 8192. */
static constexpr int DS4_MXFP4_STAGED_THREADS = 64;

static bool ds4_mmq_mxfp4_staged_ok(int dev, const void *w0, const void *w1, int K,
                                    uint32_t stride_row_x, uint32_t stride_channel_x) {
    const uint32_t blocks_per_row = (uint32_t)K / 32u;
    const size_t smem = (size_t)(DS4_MXFP4_STAGED_THREADS / 16) *
        (2u * blocks_per_row * sizeof(block_mxfp4) + DS4_STAGE_PAD_U4 * 16u);
    return ggml_cuda_info().devices[dev].cc == GGML_CUDA_CC_DGX_SPARK &&
           (((uintptr_t)w0 | (uintptr_t)w1) & 15u) == 0 &&
           blocks_per_row % 16u == 0 && stride_row_x % 16u == 0 &&
           stride_channel_x % 16u == 0 && stride_row_x >= blocks_per_row &&
           smem <= 48u * 1024u;
}
#endif

template <ggml_type type, int c_rows_per_block>
static __global__ void ds4_mmq_moe_down_sum6_vec_kernel(
        const void       * __restrict__ W,
        const block_q8_1 * __restrict__ X_q8,
        const int32_t    * __restrict__ ids,
        float            * __restrict__ out,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint32_t n_tokens,
        const uint32_t n_experts,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_channel_x) {

    constexpr int top_k = 6;
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = ds4_mmq_vdr_mmvq_value<type>::value;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const uint32_t slot  = threadIdx.y;
    const uint32_t token = blockIdx.y;
    const uint32_t row0  = c_rows_per_block * blockIdx.x;

    if (slot >= top_k || token >= n_tokens) {
        return;
    }

    const uint32_t assignment = token * top_k + slot;
    const int32_t  id_raw     = ids[assignment];
    const bool     invalid_id = id_raw < 0 || (uint32_t)id_raw >= n_experts;
    const uint32_t expert     = invalid_id ? 0u : (uint32_t)id_raw;

    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const block_q8_1 * y = X_q8 + (uint64_t)assignment * stride_col_y;
    const int kbx_offset = (int)(expert * stride_channel_x + row0 * stride_row_x);

    float tmp[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi / vdr); !invalid_id && kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += ds4_mmq_vec_dot_q8_1<type>(
                W, &y[kby], kbx_offset + i * stride_row_x + kbx, kqs);
        }
    }

#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
    }

    __shared__ float partial[top_k][c_rows_per_block];
    if (threadIdx.x < c_rows_per_block) {
        const uint32_t row = row0 + threadIdx.x;
        partial[slot][threadIdx.x] = row < nrows_x ? tmp[threadIdx.x] : 0.0f;
    }
    __syncthreads();

    if (slot == 0 && threadIdx.x < c_rows_per_block) {
        const uint32_t row = row0 + threadIdx.x;
        if (row < nrows_x) {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < top_k; ++s) {
                sum += partial[s][threadIdx.x];
            }
            out[(uint64_t)token * nrows_x + row] = sum;
        }
    }
}

template <ggml_type type>
int ds4_mmq_moe_down_sum6_vec_impl(
        const char    * tag,
        const void    * W,
        const float   * X_f32,
        const int32_t * ids,
        float         * out_f32,
        int             M,
        int             K,
        int             n_tokens,
        int             n_experts,
        int             n_expert_used,
        cudaStream_t    stream) {

    if (!W || !X_f32 || !ids || !out_f32) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (M <= 0 || K <= 0 || n_tokens <= 0 || n_experts <= 0 || n_expert_used != 6) {
        fprintf(stderr, "%s: bad shape M=%d K=%d ntok=%d nexp=%d nused=%d\n",
                tag, M, K, n_tokens, n_experts, n_expert_used);
        return -1;
    }
    if (K % 256 != 0) {
        fprintf(stderr, "%s: K=%d must be a multiple of 256\n", tag, K);
        return -1;
    }

    const int dev = ggml_cuda_get_device();
    ggml_backend_cuda_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get cuda context for device %d\n", tag, dev);
        return -1;
    }

    ds4_pool_set_stream(stream);

    const int n_assignments = n_tokens * n_expert_used;
    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const size_t nbytes_q8_1 = (size_t)n_assignments * ne10_padded *
                               sizeof(block_q8_1) / QK8_1;

    ggml_cuda_pool_alloc<char> src1_q8_1_pool;
    char *src1_q8_1_ptr = nullptr;
    if (g_q81_scratch_enabled && g_q81_scratch_ptr && g_q81_scratch_bytes >= nbytes_q8_1) {
        src1_q8_1_ptr = (char *)g_q81_scratch_ptr;
    } else {
        src1_q8_1_pool.alloc(ctx->pool(), nbytes_q8_1);
        src1_q8_1_ptr = src1_q8_1_pool.get();
    }

    quantize_row_q8_1_cuda(
        X_f32, /*ids=*/nullptr, (void *)src1_q8_1_ptr,
        type, /*ne00=*/K,
        /*s11=*/(int64_t)K, /*s12=*/(int64_t)K, /*s13=*/(int64_t)K * n_assignments,
        /*ne0=*/ne10_padded, /*ne1=*/1, /*ne2=*/n_assignments, /*ne3=*/1,
        stream);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: quantize_row_q8_1_cuda failed: %s\n",
                tag, cudaGetErrorString(err));
        return -2;
    }

    const int64_t blck = ggml_blck_size(type);
    const uint32_t stride_row_x     = (uint32_t)((int64_t)K / blck);
    const uint32_t stride_col_y     = (uint32_t)(ne10_padded / QK8_1);
    const uint32_t stride_channel_x = (uint32_t)((int64_t)M * stride_row_x);

    /* Short Flash blocks need more CTAs to fill Spark, especially at one
     * token. The dot products and ordered six-expert sum stay unchanged. */
    bool small_tiles = false;
#ifndef GGML_USE_HIP
    small_tiles = type == GGML_TYPE_MXFP4 &&
        ggml_cuda_info().devices[dev].cc == GGML_CUDA_CC_DGX_SPARK &&
        M == 4096 && (K == 1024 || K == 2048) && n_tokens <= 8;
#endif
    const uint32_t tile_rows = small_tiles ? 8u : 64u;
    const uint32_t row_blocks = ((uint32_t)M + tile_rows - 1u) / tile_rows;
    if (ds4_mmq_vec_assignment_major<type>::value && row_blocks > 65535u) {
        fprintf(stderr, "%s: M=%d exceeds the assignment-major grid\n", tag, M);
        return -1;
    }
    const dim3 block_nums = ds4_mmq_vec_assignment_major<type>::value ?
        dim3((unsigned)n_tokens, row_blocks) : dim3(row_blocks, (unsigned)n_tokens);
    const dim3 block_dims(128);

#define DS4_LAUNCH_DOWN_ROWS(R) \
    ds4_mmq_moe_down_sum6_q8_1_qwarp32_kernel<type, R><<<block_nums, block_dims, 0, stream>>>( \
        W, (const block_q8_1 *)src1_q8_1_ptr, ids, out_f32, \
        (uint32_t)K, (uint32_t)M, (uint32_t)n_tokens, (uint32_t)n_experts, \
        stride_row_x, stride_col_y, stride_channel_x)
#ifndef GGML_USE_HIP
    if constexpr (type == GGML_TYPE_MXFP4) {
        if (small_tiles) { DS4_LAUNCH_DOWN_ROWS(1); }
        else { DS4_LAUNCH_DOWN_ROWS(8); }
    } else
#endif
    { DS4_LAUNCH_DOWN_ROWS(8); }
#undef DS4_LAUNCH_DOWN_ROWS

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: fused down+sum launch failed: %s\n",
                tag, cudaGetErrorString(err));
        return -3;
    }

    return 0;
}

template <ggml_type type, int ROWS>
static __global__ void ds4_mmq_moe_down_sum_weighted_q8_1_qwarp32_kernel(
        const void       * __restrict__ W,
        const block_q8_1 * __restrict__ X_q8,
        const int32_t    * __restrict__ ids,
        const float      * __restrict__ weights,
        float            * __restrict__ out,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint32_t n_tokens,
        const uint32_t n_experts,
        const uint32_t top_k,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_channel_x) {

    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int q8_per_k = qk / QK8_1;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = ds4_mmq_vdr_mmvq_value<type>::value;
    constexpr int lanes_per_k = qi / vdr;
    constexpr int blocks_per_iter = vdr * 16 / qi;
    const uint32_t lane = threadIdx.x & 15u;
    const uint32_t row_lane = threadIdx.x >> 4u;
    constexpr bool assignment_major = ds4_mmq_vec_assignment_major<type>::value;
    const uint32_t tok       = assignment_major ? blockIdx.x : blockIdx.y;
    const uint32_t row_block = assignment_major ? blockIdx.y : blockIdx.x;
    if (tok >= n_tokens) return;

    const uint32_t blocks_per_row_x = ncols_x / qk;
    const uint32_t kbx0 = lane / lanes_per_k;
    const int kqs = vdr * (lane % lanes_per_k);

#pragma unroll
    for (uint32_t rr = 0; rr < (uint32_t)ROWS; ++rr) {
        const uint32_t row = row_block * (8u * ROWS) + row_lane + rr * 8u;
        if (row >= nrows_x) continue;
        float total = 0.0f;
        for (uint32_t slot = 0; slot < top_k; ++slot) {
            const uint32_t assignment = tok * top_k + slot;
            const int32_t id_raw = ids[assignment];
            const bool invalid_id = id_raw < 0 || (uint32_t)id_raw >= n_experts;
            const uint32_t expert = invalid_id ? 0u : (uint32_t)id_raw;
            const block_q8_1 * xq = X_q8 + (uint64_t)assignment * stride_col_y;
            // Match the large-cache addressing of the unfused MMVQ path.
            const void *weights_base = W;
            int kbx_base = row * stride_row_x;
            if constexpr (type == GGML_TYPE_MXFP4) {
                weights_base = (const block_mxfp4 *)W + (uint64_t)expert * stride_channel_x;
            } else {
                kbx_base += expert * stride_channel_x;
            }
            float acc = 0.0f;
            for (uint32_t b = kbx0; !invalid_id && b < blocks_per_row_x; b += blocks_per_iter) {
                acc += ds4_mmq_vec_dot_q8_1<type>(
                    weights_base, xq + (uint64_t)b * q8_per_k, kbx_base + (int)b, kqs);
            }
            acc = ds4_mmq_half_warp_sum_f32(acc);
            if (lane == 0) {
                if (!isfinite(acc)) acc = 0.0f;
                if (weights) acc *= weights[assignment];
                total += acc;
            }
        }
        if (lane == 0) {
            out[(uint64_t)tok * nrows_x + row] = total;
        }
    }
}

template <ggml_type type>
static int ds4_mmq_moe_down_sum_vec_impl(
        const char    * tag,
        const void    * W,
        const float   * X_f32,
        const int32_t * ids,
        const float   * weights,
        float         * out_f32,
        int             M,
        int             K,
        int             n_tokens,
        int             n_experts,
        int             n_expert_used,
        cudaStream_t    stream) {

    if (!W || !X_f32 || !ids || !out_f32) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (M <= 0 || K <= 0 || n_tokens <= 0 || n_experts <= 0 || n_expert_used <= 0) {
        fprintf(stderr, "%s: bad shape M=%d K=%d ntok=%d nexp=%d nused=%d\n",
                tag, M, K, n_tokens, n_experts, n_expert_used);
        return -1;
    }
    if (K % 256 != 0) {
        fprintf(stderr, "%s: K=%d must be a multiple of 256\n", tag, K);
        return -1;
    }

    const int dev = ggml_cuda_get_device();
    ggml_backend_cuda_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get cuda context for device %d\n", tag, dev);
        return -1;
    }

    ds4_pool_set_stream(stream);

    const int n_assignments = n_tokens * n_expert_used;
    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const size_t nbytes_q8_1 = (size_t)n_assignments * ne10_padded *
                               sizeof(block_q8_1) / QK8_1;

    ggml_cuda_pool_alloc<char> src1_q8_1_pool;
    char *src1_q8_1_ptr = (char *)ds4_mmq_get_persistent_q81_scratch(dev, nbytes_q8_1, stream);
    if (!src1_q8_1_ptr) {
        src1_q8_1_pool.alloc(ctx->pool(), nbytes_q8_1);
        src1_q8_1_ptr = src1_q8_1_pool.get();
    }

    quantize_row_q8_1_cuda(
        X_f32, /*ids=*/nullptr, (void *)src1_q8_1_ptr,
        type, /*ne00=*/K,
        /*s11=*/(int64_t)K, /*s12=*/(int64_t)K, /*s13=*/(int64_t)K * n_assignments,
        /*ne0=*/ne10_padded, /*ne1=*/1, /*ne2=*/n_assignments, /*ne3=*/1,
        stream);

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: quantize_row_q8_1_cuda failed: %s\n",
                tag, cudaGetErrorString(err));
        return -2;
    }

    const int64_t blck = ggml_blck_size(type);
    const uint32_t stride_row_x     = (uint32_t)((int64_t)K / blck);
    const uint32_t stride_col_y     = (uint32_t)(ne10_padded / QK8_1);
    const uint32_t stride_channel_x = (uint32_t)((int64_t)M * stride_row_x);

    /* Use 8-row tiles (ROWS=1) when M is small (e.g. Mistral 5 latent dim 512/1024)
     * so 64-128+ CTAs saturate every SM on H100/GB300! */
    const bool small_tiles = (M <= 1024 && n_tokens <= 8) || (M * n_tokens <= 4096);
    const uint32_t tile_rows = small_tiles ? 8u : 64u;
    const uint32_t row_blocks = ((uint32_t)M + tile_rows - 1u) / tile_rows;
    if (ds4_mmq_vec_assignment_major<type>::value && row_blocks > 65535u) {
        fprintf(stderr, "%s: M=%d exceeds the assignment-major grid\n", tag, M);
        return -1;
    }
    const dim3 block_nums = ds4_mmq_vec_assignment_major<type>::value ?
        dim3((unsigned)n_tokens, row_blocks) : dim3(row_blocks, (unsigned)n_tokens);
    const dim3 block_dims(128);

    if (small_tiles) {
        ds4_mmq_moe_down_sum_weighted_q8_1_qwarp32_kernel<type, 1><<<block_nums, block_dims, 0, stream>>>(
            W, (const block_q8_1 *)src1_q8_1_ptr, ids, weights, out_f32,
            (uint32_t)K, (uint32_t)M, (uint32_t)n_tokens, (uint32_t)n_experts, (uint32_t)n_expert_used,
            stride_row_x, stride_col_y, stride_channel_x);
    } else {
        ds4_mmq_moe_down_sum_weighted_q8_1_qwarp32_kernel<type, 8><<<block_nums, block_dims, 0, stream>>>(
            W, (const block_q8_1 *)src1_q8_1_ptr, ids, weights, out_f32,
            (uint32_t)K, (uint32_t)M, (uint32_t)n_tokens, (uint32_t)n_experts, (uint32_t)n_expert_used,
            stride_row_x, stride_col_y, stride_channel_x);
    }

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: fused down+sum launch failed: %s\n",
                tag, cudaGetErrorString(err));
        return -3;
    }

    return 0;
}

template <ggml_type type, int c_rows_per_block>
static __global__ void ds4_mmq_moe_gate_up_mid_vec_kernel(
        const void       * __restrict__ W_gate,
        const void       * __restrict__ W_up,
        const block_q8_1 * __restrict__ X_q8,
        const int32_t    * __restrict__ ids,
        const float      * __restrict__ weights,
        float            * __restrict__ mid,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint32_t n_tokens,
        const uint32_t n_experts,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_channel_x,
        const float clamp) {

    constexpr int top_k = 6;
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = ds4_mmq_vdr_mmvq_value<type>::value;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const uint32_t slot  = threadIdx.y;
    const uint32_t token = blockIdx.y;
    const uint32_t row0  = c_rows_per_block * blockIdx.x;

    const uint32_t assignment = token * top_k + slot;
    const int32_t  id_raw     = ids[assignment];
    const bool     invalid_id = id_raw < 0 || (uint32_t)id_raw >= n_experts;
    const uint32_t expert     = invalid_id ? 0u : (uint32_t)id_raw;

    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const block_q8_1 * y = X_q8 + (uint64_t)token * stride_col_y;
    const int kbx_offset = (int)(expert * stride_channel_x + row0 * stride_row_x);

    float gate[c_rows_per_block] = {0.0f};
    float up[c_rows_per_block]   = {0.0f};

    for (int kbx = threadIdx.x / (qi / vdr); !invalid_id && kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            const int row_kbx = kbx_offset + i * stride_row_x + kbx;
            gate[i] += ds4_mmq_vec_dot_q8_1<type>(W_gate, &y[kby], row_kbx, kqs);
            up[i]   += ds4_mmq_vec_dot_q8_1<type>(W_up,   &y[kby], row_kbx, kqs);
        }
    }

#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        gate[i] = warp_reduce_sum<warp_size>(gate[i]);
        up[i]   = warp_reduce_sum<warp_size>(up[i]);
    }

    if (threadIdx.x < c_rows_per_block) {
        const uint32_t row = row0 + threadIdx.x;
        if (row < nrows_x) {
            float g = gate[threadIdx.x];
            float u = up[threadIdx.x];
            if (!isfinite(g)) g = 0.0f;
            if (!isfinite(u)) u = 0.0f;
            if (clamp > 1.0e-6f) {
                if (g > clamp) g = clamp;
                if (u > clamp) u = clamp;
                if (u < -clamp) u = -clamp;
            }
            const float silu = g / (1.0f + expf(-g));
            mid[(uint64_t)assignment * nrows_x + row] = silu * u * weights[assignment];
        }
    }
}

template <ggml_type type, int c_rows_per_block>
static __global__ void ds4_mmq_moe_gate_up_mid_vec_by_slot_kernel(
        const void       * __restrict__ W_gate,
        const void       * __restrict__ W_up,
        const block_q8_1 * __restrict__ X_q8,
        const int32_t    * __restrict__ ids,
        const float      * __restrict__ weights,
        float            * __restrict__ mid,
        const uint32_t ncols_x,
        const uint32_t nrows_x,
        const uint32_t n_experts,
        const uint32_t stride_row_x,
        const uint32_t stride_col_y,
        const uint32_t stride_channel_x,
        const uint32_t token0,
        const float clamp) {

    constexpr int top_k = 6;
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = ds4_mmq_vdr_mmvq_value<type>::value;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const uint32_t slot  = blockIdx.y;
    const uint32_t token = token0 + threadIdx.y;
    const uint32_t row0  = c_rows_per_block * blockIdx.x;

    const uint32_t assignment = token * top_k + slot;
    const int32_t  id_raw     = ids[assignment];
    const bool     invalid_id = id_raw < 0 || (uint32_t)id_raw >= n_experts;
    const uint32_t expert     = invalid_id ? 0u : (uint32_t)id_raw;

    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const block_q8_1 * y = X_q8 + (uint64_t)token * stride_col_y;
    const int kbx_offset = (int)(expert * stride_channel_x + row0 * stride_row_x);

    float gate[c_rows_per_block] = {0.0f};
    float up[c_rows_per_block]   = {0.0f};

    for (int kbx = threadIdx.x / (qi / vdr); !invalid_id && kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk / QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi / vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            const int row_kbx = kbx_offset + i * stride_row_x + kbx;
            gate[i] += ds4_mmq_vec_dot_q8_1<type>(W_gate, &y[kby], row_kbx, kqs);
            up[i]   += ds4_mmq_vec_dot_q8_1<type>(W_up,   &y[kby], row_kbx, kqs);
        }
    }

#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        gate[i] = warp_reduce_sum<warp_size>(gate[i]);
        up[i]   = warp_reduce_sum<warp_size>(up[i]);
    }

    if (threadIdx.x < c_rows_per_block) {
        const uint32_t row = row0 + threadIdx.x;
        if (row < nrows_x) {
            float g = gate[threadIdx.x];
            float u = up[threadIdx.x];
            if (!isfinite(g)) g = 0.0f;
            if (!isfinite(u)) u = 0.0f;
            if (clamp > 1.0e-6f) {
                if (g > clamp) g = clamp;
                if (u > clamp) u = clamp;
                if (u < -clamp) u = -clamp;
            }
            const float silu = g / (1.0f + expf(-g));
            mid[(uint64_t)assignment * nrows_x + row] = silu * u * weights[assignment];
        }
    }
}

template <ggml_type type>
int ds4_mmq_moe_gate_up_mid_vec_impl(
        const char    * tag,
        const void    * W_gate,
        const void    * W_up,
        const float   * X_f32,
        const int32_t * ids,
        const float   * weights,
        float         * mid_f32,
        int             M,
        int             K,
        int             n_tokens,
        int             n_experts,
        int             n_expert_used,
        float           clamp,
        cudaStream_t    stream) {

    if (!W_gate || !W_up || !X_f32 || !ids || !weights || !mid_f32) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (M <= 0 || K <= 0 || n_tokens <= 0 || n_experts <= 0 || n_expert_used != 6) {
        fprintf(stderr, "%s: bad shape M=%d K=%d ntok=%d nexp=%d nused=%d\n",
                tag, M, K, n_tokens, n_experts, n_expert_used);
        return -1;
    }
    if (K % 256 != 0) {
        fprintf(stderr, "%s: K=%d must be a multiple of 256\n", tag, K);
        return -1;
    }

    const int dev = ggml_cuda_get_device();
    ggml_backend_cuda_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get cuda context for device %d\n", tag, dev);
        return -1;
    }

    ds4_pool_set_stream(stream);

    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const size_t nbytes_q8_1 = (size_t)n_tokens * ne10_padded *
                               sizeof(block_q8_1) / QK8_1;

    ggml_cuda_pool_alloc<char> src1_q8_1_pool;
    // M2-Inc2a: the fused HC stage may have emitted this activation's q8_1
    // codes already (ffn_norm) -- take them and skip the quantize prelude.
    char *src1_q8_1_ptr = ds4_mmq_folded_q81(X_f32, K, n_tokens, ne10_padded);
    cudaError_t err;
    if (!src1_q8_1_ptr) {
    if (g_q81_scratch_enabled && g_q81_scratch_ptr && g_q81_scratch_bytes >= nbytes_q8_1) {
        src1_q8_1_ptr = (char *)g_q81_scratch_ptr;
    } else {
        src1_q8_1_pool.alloc(ctx->pool(), nbytes_q8_1);
        src1_q8_1_ptr = src1_q8_1_pool.get();
    }

    quantize_row_q8_1_cuda(
        X_f32, /*ids=*/nullptr, (void *)src1_q8_1_ptr,
        type, /*ne00=*/K,
        /*s11=*/(int64_t)K, /*s12=*/(int64_t)K, /*s13=*/(int64_t)K * n_tokens,
        /*ne0=*/ne10_padded, /*ne1=*/1, /*ne2=*/n_tokens, /*ne3=*/1,
        stream);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: quantize_row_q8_1_cuda failed: %s\n",
                tag, cudaGetErrorString(err));
        return -2;
    }
    }

    const int64_t blck = ggml_blck_size(type);
    const uint32_t stride_row_x     = (uint32_t)((int64_t)K / blck);
    const uint32_t stride_col_y     = (uint32_t)(ne10_padded / QK8_1);
    const uint32_t stride_channel_x = (uint32_t)((int64_t)M * stride_row_x);

    const uint32_t row_blocks = (uint32_t)((M + 63) / 64);
    const uint32_t assignments = (uint32_t)n_tokens * (uint32_t)n_expert_used;
    if (ds4_mmq_vec_assignment_major<type>::value && row_blocks > 65535u) {
        fprintf(stderr, "%s: M=%d exceeds the assignment-major grid\n", tag, M);
        return -1;
    }
#ifndef GGML_USE_HIP
    if constexpr (type == GGML_TYPE_MXFP4) {
        /* Staged rows need 16-byte aligned rows: aligned bases and strides
         * that are multiples of 16 blocks (17 * 16 = 272 bytes). */
        if (ds4_mmq_mxfp4_staged_ok(dev, W_gate, W_up, K, stride_row_x, stride_channel_x)) {
            const uint32_t staged = (uint32_t)DS4_MXFP4_STAGED_THREADS;
            const uint32_t blocks_per_row = (uint32_t)K / 32u;
            const uint32_t rows_per_block = staged / 16u * 4u;
            const uint32_t staged_row_blocks = (uint32_t)((M + rows_per_block - 1) / rows_per_block);
            const size_t smem = (size_t)(staged / 16u) *
                (2u * blocks_per_row * sizeof(block_mxfp4) + DS4_STAGE_PAD_U4 * 16u);
            if (staged_row_blocks <= 65535u) {
                ds4_mmq_moe_gate_up_mid_mxfp4_staged_kernel<type>
                    <<<dim3(assignments, staged_row_blocks), dim3(staged), smem, stream>>>(
                    W_gate, W_up, (const block_q8_1 *)src1_q8_1_ptr, ids, weights, mid_f32,
                    (uint32_t)K, (uint32_t)M, (uint32_t)n_tokens, (uint32_t)n_experts,
                    stride_row_x, stride_col_y, stride_channel_x, clamp);
                err = cudaGetLastError();
                if (err != cudaSuccess) {
                    fprintf(stderr, "%s: staged MXFP4 gate+up launch failed: %s\n",
                            tag, cudaGetErrorString(err));
                    return -3;
                }
                return 0;
            }
        }
    }
#endif
    const dim3 block_nums = ds4_mmq_vec_assignment_major<type>::value ?
        dim3(assignments, row_blocks) : dim3(row_blocks, assignments);
    const dim3 block_dims(256);
    ds4_mmq_moe_gate_up_mid_q8_1_qwarp32_kernel<type><<<block_nums, block_dims, 0, stream>>>(
        W_gate, W_up, (const block_q8_1 *)src1_q8_1_ptr, ids, weights, mid_f32,
        (uint32_t)K, (uint32_t)M, (uint32_t)n_tokens, (uint32_t)n_experts,
        stride_row_x, stride_col_y, stride_channel_x, clamp);

    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: fused gate+up qwarp launch failed: %s\n",
                tag, cudaGetErrorString(err));
        return -3;
    }

    return 0;
}

__global__ static void ds4_mmq_q4_K_dense_pair_vec_kernel(
        const void       * __restrict__ W0,
        const void       * __restrict__ W1,
        const block_q8_1 * __restrict__ X_q8,
        float            * __restrict__ out0,
        float            * __restrict__ out1,
        uint32_t                         M,
        uint32_t                         K) {
    constexpr ggml_type type = GGML_TYPE_Q4_K;
    constexpr int qk = ggml_cuda_type_traits<type>::qk;
    constexpr int qi = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = ds4_mmq_vdr_mmvq_value<type>::value;
    constexpr int lanes_per_k = qi / vdr;
    constexpr int blocks_per_iter = vdr * 16 / qi;
    constexpr int q8_per_k = qk / QK8_1;

    const uint32_t lane = threadIdx.x & 15u;
    const uint32_t row_lane = threadIdx.x >> 4u;
    const uint32_t row0 = blockIdx.x * 64u + row_lane;
    const uint32_t blocks_per_row = K / qk;
    const uint32_t kbx0 = lane / lanes_per_k;
    const int kqs = vdr * (lane % lanes_per_k);

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t b = kbx0; b < blocks_per_row; b += blocks_per_iter) {
        const block_q8_1 *xb = X_q8 + (uint64_t)b * q8_per_k;
#pragma unroll
        for (uint32_t rr = 0; rr < 4u; rr++) {
            const uint32_t row = row0 + rr * 16u;
            if (row < M) {
                const int kbx = (int)(row * blocks_per_row + b);
                acc0[rr] += ds4_mmq_vec_dot_q8_1<type>(W0, xb, kbx, kqs);
                acc1[rr] += ds4_mmq_vec_dot_q8_1<type>(W1, xb, kbx, kqs);
            }
        }
    }
#pragma unroll
    for (uint32_t rr = 0; rr < 4u; rr++) {
        acc0[rr] = ds4_mmq_half_warp_sum_f32(acc0[rr]);
        acc1[rr] = ds4_mmq_half_warp_sum_f32(acc1[rr]);
    }
    if (lane == 0u) {
#pragma unroll
        for (uint32_t rr = 0; rr < 4u; rr++) {
            const uint32_t row = row0 + rr * 16u;
            if (row < M) {
                const float a = acc0[rr];
                const float b = acc1[rr];
                out0[row] = isfinite(a) ? a : 0.0f;
                out1[row] = isfinite(b) ? b : 0.0f;
            }
        }
    }
}

static int ds4_mmq_q4_K_dense_pair_vec_impl(
        const void *W0, const void *W1, const float *X,
        float *out0, float *out1, int M, int K, cudaStream_t stream) {
    const char *tag = "ds4_mmq_q4_K_dense_pair_vec";
    if (!W0 || !W1 || !X || !out0 || !out1 || M <= 0 || K <= 0 ||
        K % QK_K != 0) {
        return -1;
    }
    const int dev = ggml_cuda_get_device();
    ggml_backend_cuda_context *ctx = get_ctx_for_device(dev);
    if (!ctx) return -1;
    ds4_pool_set_stream(stream);

    const int64_t padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const size_t qbytes =
        (size_t)padded * sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> q8_pool;
    char *x8 = ds4_mmq_folded_q81(X, K, 1, padded);
    if (!x8) {
        if (void *scratch = ds4_mmq_aligned_q81_scratch(dev, qbytes)) {
            x8 = (char *)scratch;
        } else if (g_q81_scratch_enabled && g_q81_scratch_ptr &&
                   g_q81_scratch_bytes >= qbytes) {
            x8 = (char *)g_q81_scratch_ptr;
        } else {
            q8_pool.alloc(ctx->pool(), qbytes);
            x8 = q8_pool.get();
        }
        quantize_row_q8_1_cuda(
            X, nullptr, x8, GGML_TYPE_Q4_K,
            K, K, K, K, padded, 1, 1, 1, stream);
        const cudaError_t quant_err = cudaGetLastError();
        if (quant_err != cudaSuccess) {
            fprintf(stderr, "%s: activation quantize failed: %s\n",
                    tag, cudaGetErrorString(quant_err));
            return -2;
        }
    }

    ds4_mmq_q4_K_dense_pair_vec_kernel
        <<<((unsigned)M + 63u) / 64u, 256, 0, stream>>>(
            W0, W1, (const block_q8_1 *)x8,
            out0, out1, (uint32_t)M, (uint32_t)K);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: kernel launch failed: %s\n",
                tag, cudaGetErrorString(err));
        return -3;
    }
    return 0;
}

} // anonymous namespace

extern "C" int ds4_mmq_q8_0_moe_vec(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_vec_impl<GGML_TYPE_Q8_0>(
        "ds4_mmq_q8_0_moe_vec", W, X, ids, out, M, K,
        n_tokens, n_experts, n_expert_used, stream);
}

extern "C" int ds4_mmq_q2_K_moe_vec(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_vec_impl<GGML_TYPE_Q2_K>(
        "ds4_mmq_q2_K_moe_vec", W, X, ids, out, M, K,
        n_tokens, n_experts, n_expert_used, stream);
}

extern "C" int ds4_mmq_iq2_xxs_moe_vec(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_vec_impl<GGML_TYPE_IQ2_XXS>(
        "ds4_mmq_iq2_xxs_moe_vec", W, X, ids, out, M, K,
        n_tokens, n_experts, n_expert_used, stream);
}

extern "C" int ds4_mmq_q4_K_moe_vec(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_vec_impl<GGML_TYPE_Q4_K>(
        "ds4_mmq_q4_K_moe_vec", W, X, ids, out, M, K,
        n_tokens, n_experts, n_expert_used, stream);
}

extern "C" int ds4_mmq_mxfp4_moe_vec(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_vec_impl<GGML_TYPE_MXFP4>(
        "ds4_mmq_mxfp4_moe_vec", W, X, ids, out, M, K,
        n_tokens, n_experts, n_expert_used, stream);
}

// M1-Inc2b: exact inverse of the weight-server repack
// (repack_iq2_xxs_aligned_kernel, tools/ds4_weight_server.cu): aligned-SoA
// artifact -> raw block_iq2_xxs byte stream (66B = [half d][8 x uint2
// codes]).  Device->device fill of a raw-layout scratch so the batched/mmq
// consumers keep their layout while the raw spans stay excluded from the
// upload.  One thread per (block, pair); p==0 additionally writes the
// 2-byte scale.  Destination blocks are 66B so stores are byte-granular.
__global__ void iq2_xxs_aligned_derepack_kernel(
        unsigned char     *raw,        // [nblk * 66]
        const uint2       *qs,         // 64B-aligned code pairs
        const __half      *dq,         // block scales
        uint64_t           nblk)
{
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nblk * 8ull) return;
    const uint64_t blk = i >> 3;
    const uint32_t p = (uint32_t)(i & 7u);
    unsigned char *dst = raw + blk * 66ull;
    if (p == 0u) {
        const uint16_t h = __half_as_ushort(dq[blk]);
        memcpy(dst, &h, 2u);
    }
    const uint2 v = qs[blk * 8ull + p];
    memcpy(dst + 2u + (uint64_t)p * 8u, &v, 8u);
}

extern "C" int ds4_mmq_iq2_xxs_aligned_derepack(
        const void * W_aligned, void * raw_out,
        int M, int K, int n_experts, cudaStream_t stream) {
    const char *tag = "ds4_mmq_iq2_xxs_aligned_derepack";
    if (!W_aligned || !raw_out) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (M <= 0 || K <= 0 || n_experts <= 0 || K % 256 != 0) return -1;
    const uint64_t nblk = (uint64_t)n_experts * (uint64_t)M * (uint64_t)(K / 256);
    const uint64_t dq_bytes = (nblk * 2u + 63u) & ~63ull;
    const uint64_t n_threads = nblk * 8ull;
    iq2_xxs_aligned_derepack_kernel<<<(unsigned)((n_threads + 255ull) / 256ull), 256, 0, stream>>>(
        (unsigned char *)raw_out,
        (const uint2 *)((const char *)W_aligned + dq_bytes),
        (const __half *)W_aligned,
        nblk);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: kernel launch failed: %s\n", tag, cudaGetErrorString(err));
        return -3;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Aligned-SoA Q8_0 dense decode matvec (megakernel program M1-Inc3).
//
// block_q8_0 is 34 bytes ([half d][int8 qs[32]]), so the raw code stream is
// only 2-byte aligned — the same misalignment class proto_iq2_aligned proved
// costly.  Artifact layout (weight server --repack-q8-aligned, derived kind
// DERIVED_Q8_0_ALIGNED_DENSE): [__half dq[nblk]][pad to 64B][int8 qs[nblk*32]]
// with nblk = M * (K/32), block order equal to the raw tensor byte order.
// Unlike the IQ2 expert repack, the raw spans stay SERVED (dense tensors are
// ~6 GiB total, affordable to duplicate), so every other consumer is
// unchanged.  proto_q8_aligned.cu A/B (GB10, L2-defeating rotation, double-ref
// parity): attn_q_b 217->235, mid 2048x4096 172->218, out_a 8192x4096
// 199->230, head 224->243 GB/s; the warp-per-row accumulation is also ~1000x
// closer to the double reference than the mmvq tile order at K>=4096.
template <int WARPS_PER_BLOCK>
__global__ void q8_0_aligned_dense_vec_kernel(
        float             *out,        // [M]
        const int4        *qs,         // aligned codes, 2 int4 per block
        const __half      *dq,         // block scales
        const block_q8_1  *x8,         // [K/32] canonical Q8_1 activation
        int                M,
        int                nb)         // blocks per row = K/32
{
    const int warp = threadIdx.x >> 5;
    const int row  = blockIdx.x * WARPS_PER_BLOCK + warp;
    const int lane = threadIdx.x & 31;
    if (row >= M) return;
    const long long rbase = (long long)row * nb;

    float acc = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int b = b0 + lane;
        const int4 w0 = qs[(rbase + b) * 2 + 0];   // aligned 16B loads
        const int4 w1 = qs[(rbase + b) * 2 + 1];
        const int *u = (const int *)x8[b].qs;
        int sumi = 0;
        sumi = ggml_cuda_dp4a(w0.x, u[0], sumi);
        sumi = ggml_cuda_dp4a(w0.y, u[1], sumi);
        sumi = ggml_cuda_dp4a(w0.z, u[2], sumi);
        sumi = ggml_cuda_dp4a(w0.w, u[3], sumi);
        sumi = ggml_cuda_dp4a(w1.x, u[4], sumi);
        sumi = ggml_cuda_dp4a(w1.y, u[5], sumi);
        sumi = ggml_cuda_dp4a(w1.z, u[6], sumi);
        sumi = ggml_cuda_dp4a(w1.w, u[7], sumi);
        acc += __half2float(dq[rbase + b]) * __low2float(x8[b].ds) * (float)sumi;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) out[row] = acc;
}

// Verify-width variant (v0.4 dense chase, proto_q8_aligned_nc): same aligned
// weight stream read ONCE per row, NC output columns accumulated per lane
// against col-strided q8_1 activations (which L1/L2-broadcast across rows).
// Bytes identical to the N=1 kernel, so it holds the aligned tier's rate at
// the spec-verify widths where the raw-block mmvq fallback ran 90-200 GB/s
// (proto: +17..+87% per shape, family within 4% of the weight-bytes floor).
// out is column-major [NC][M], the engine's [n_tok, out_dim] flattening.
template <int NC>
__global__ void q8_0_aligned_dense_vec_nc_kernel(
        float             *out,        // [NC * M]
        const int4        *qs,         // aligned codes, 2 int4 per block
        const __half      *dq,         // block scales
        const block_q8_1  *x8,         // [NC * nb], col stride nb
        int                M,
        int                nb)         // blocks per row = K/32
{
    const int row  = blockIdx.x;
    const int lane = threadIdx.x;
    const long long rbase = (long long)row * nb;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; c++) acc[c] = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int b = b0 + lane;
        const int4 w0 = qs[(rbase + b) * 2 + 0];   // aligned 16B, read once
        const int4 w1 = qs[(rbase + b) * 2 + 1];
        const float dw = __half2float(dq[rbase + b]);
#pragma unroll
        for (int c = 0; c < NC; c++) {
            const block_q8_1 *xb = &x8[(size_t)c * nb + b];
            const int *u = (const int *)xb->qs;
            int sumi = 0;
            sumi = ggml_cuda_dp4a(w0.x, u[0], sumi);
            sumi = ggml_cuda_dp4a(w0.y, u[1], sumi);
            sumi = ggml_cuda_dp4a(w0.z, u[2], sumi);
            sumi = ggml_cuda_dp4a(w0.w, u[3], sumi);
            sumi = ggml_cuda_dp4a(w1.x, u[4], sumi);
            sumi = ggml_cuda_dp4a(w1.y, u[5], sumi);
            sumi = ggml_cuda_dp4a(w1.z, u[6], sumi);
            sumi = ggml_cuda_dp4a(w1.w, u[7], sumi);
            acc[c] += dw * __low2float(xb->ds) * (float)sumi;
        }
    }
#pragma unroll
    for (int c = 0; c < NC; c++) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc[c] += __shfl_down_sync(0xffffffffu, acc[c], off);
        if (lane == 0) out[(size_t)c * M + row] = acc[c];
    }
}

extern "C" uint64_t ds4_mmq_q8_0_aligned_bytes(int M, int K) {
    if (M <= 0 || K <= 0 || K % 1024 != 0) return 0;
    const uint64_t nblk = (uint64_t)M * (uint64_t)(K / 32);
    const uint64_t dq_bytes = (nblk * 2u + 63u) & ~63ull;
    return dq_bytes + nblk * 32u;
}

static int ds4_q8_aligned_warps_per_block(int cc) {
    const char *value = getenv("DS4_CUDA_Q8_ALIGNED_WARPS");
    if (value) {
        const int requested = atoi(value);
        if (requested == 1 || requested == 2 || requested == 4 ||
            requested == 8 || requested == 16) {
            return requested;
        }
    }
    return cc == 1210 ? 16 : 1;
}

template <int WARPS_PER_BLOCK>
__global__ void q8_0_aligned_dense_vec_pair_kernel(
        float             *out0,
        float             *out1,
        const int4        *qs0,
        const int4        *qs1,
        const __half      *dq0,
        const __half      *dq1,
        const block_q8_1  *x8,
        int                M0,
        int                M1,
        int                nb) {
    const int warp = threadIdx.x >> 5;
    const int global_row = blockIdx.x * WARPS_PER_BLOCK + warp;
    const int lane = threadIdx.x & 31;
    if (global_row >= M0 + M1) return;
    const bool second = global_row >= M0;
    const int row = second ? global_row - M0 : global_row;
    const int4 *qs = second ? qs1 : qs0;
    const __half *dq = second ? dq1 : dq0;
    const long long rbase = (long long)row * nb;

    float acc = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += 32) {
        const int b = b0 + lane;
        const int4 w0 = qs[(rbase + b) * 2 + 0];
        const int4 w1 = qs[(rbase + b) * 2 + 1];
        const int *u = (const int *)x8[b].qs;
        int sumi = 0;
        sumi = ggml_cuda_dp4a(w0.x, u[0], sumi);
        sumi = ggml_cuda_dp4a(w0.y, u[1], sumi);
        sumi = ggml_cuda_dp4a(w0.z, u[2], sumi);
        sumi = ggml_cuda_dp4a(w0.w, u[3], sumi);
        sumi = ggml_cuda_dp4a(w1.x, u[4], sumi);
        sumi = ggml_cuda_dp4a(w1.y, u[5], sumi);
        sumi = ggml_cuda_dp4a(w1.z, u[6], sumi);
        sumi = ggml_cuda_dp4a(w1.w, u[7], sumi);
        acc += __half2float(dq[rbase + b]) *
               __low2float(x8[b].ds) * (float)sumi;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) (second ? out1 : out0)[row] = acc;
}

extern "C" int ds4_mmq_q8_0_aligned_dense_vec_pair(
        const void *W0_aligned, const void *W1_aligned,
        const float *X_f32, float *out0_f32, float *out1_f32,
        int M0, int M1, int K, cudaStream_t stream) {
    const char *tag = "ds4_mmq_q8_0_aligned_dense_vec_pair";
    if (!W0_aligned || !W1_aligned || !X_f32 || !out0_f32 || !out1_f32 ||
        M0 <= 0 || M1 <= 0 || K <= 0 || K % 1024 != 0) {
        return -1;
    }
    const int dev = ggml_cuda_get_device();
    ggml_backend_cuda_context *ctx = get_ctx_for_device(dev);
    if (!ctx) return -1;
    ds4_pool_set_stream(stream);

    const int64_t padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const size_t qbytes =
        (size_t)padded * sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> q8_pool;
    char *x8 = ds4_mmq_folded_q81(X_f32, K, 1, padded);
    if (!x8) {
        if (void *scratch = ds4_mmq_aligned_q81_scratch(dev, qbytes)) {
            x8 = (char *)scratch;
        } else if (g_q81_scratch_enabled && g_q81_scratch_ptr &&
            g_q81_scratch_bytes >= qbytes) {
            x8 = (char *)g_q81_scratch_ptr;
        } else {
            q8_pool.alloc(ctx->pool(), qbytes);
            x8 = q8_pool.get();
        }
        quantize_row_q8_1_cuda(
            X_f32, nullptr, (void *)x8, GGML_TYPE_Q8_0,
            K, K, K, K, padded, 1, 1, 1, stream);
        const cudaError_t quant_err = cudaGetLastError();
        if (quant_err != cudaSuccess) {
            fprintf(stderr, "%s: activation quantize failed: %s\n",
                    tag, cudaGetErrorString(quant_err));
            return -2;
        }
    }

    const uint64_t nblk0 = (uint64_t)M0 * (uint64_t)(K / 32);
    const uint64_t nblk1 = (uint64_t)M1 * (uint64_t)(K / 32);
    const uint64_t dq0_bytes = (nblk0 * 2u + 63u) & ~63ull;
    const uint64_t dq1_bytes = (nblk1 * 2u + 63u) & ~63ull;
    const int4 *qs0 =
        (const int4 *)((const char *)W0_aligned + dq0_bytes);
    const int4 *qs1 =
        (const int4 *)((const char *)W1_aligned + dq1_bytes);
    const int rows = M0 + M1;
    const int warps = ds4_q8_aligned_warps_per_block(
        ggml_cuda_info().devices[dev].cc);
#define DS4_LAUNCH_Q8_PAIR(W) \
    q8_0_aligned_dense_vec_pair_kernel<W> \
        <<<(unsigned)(rows + W - 1) / W, W * 32, 0, stream>>>( \
            out0_f32, out1_f32, qs0, qs1, \
            (const __half *)W0_aligned, (const __half *)W1_aligned, \
            (const block_q8_1 *)x8, M0, M1, K / 32)
    switch (warps) {
    case 16: DS4_LAUNCH_Q8_PAIR(16); break;
    case 8: DS4_LAUNCH_Q8_PAIR(8); break;
    case 4: DS4_LAUNCH_Q8_PAIR(4); break;
    case 2: DS4_LAUNCH_Q8_PAIR(2); break;
    default: DS4_LAUNCH_Q8_PAIR(1); break;
    }
#undef DS4_LAUNCH_Q8_PAIR
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: kernel launch failed: %s\n",
                tag, cudaGetErrorString(err));
        return -3;
    }
    return 0;
}

extern "C" int ds4_mmq_q8_0_aligned_dense_vec(
        const void * W_aligned, const float * X_f32, float * out_f32,
        int M, int N, int K, cudaStream_t stream) {
    const char *tag = "ds4_mmq_q8_0_aligned_dense_vec";
    if (!W_aligned || !X_f32 || !out_f32) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    // K % 1024: the kernel's 32-blocks-per-pass loop needs nb % 32 == 0.
    // N covers the decode/verify-width envelope (mmvq batch bound); K % 1024
    // also guarantees ne10_padded == K, so the q8_1 col stride is exactly nb.
    if (N < 1 || N > 8 || M <= 0 || K <= 0 || K % 1024 != 0) return -1;

    const int dev = ggml_cuda_get_device();
    ggml_backend_cuda_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get cuda context for device %d\n", tag, dev);
        return -1;
    }
    ds4_pool_set_stream(stream);
    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const size_t  nbytes_q8_1 = (size_t)N * ne10_padded * sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> q8_pool;
    // M2-Inc2a: producer-emitted q8_1 codes (qr_norm from the qkv-rms
    // kernel) -- take them and skip the quantize prelude.  Single-column
    // producers only; verify widths always quantize.
    char *x8 = N == 1 ? ds4_mmq_folded_q81(X_f32, K, 1, ne10_padded) : NULL;
    cudaError_t err;
    if (!x8) {
    if (void *scratch = ds4_mmq_aligned_q81_scratch(dev, nbytes_q8_1)) {
        x8 = (char *)scratch;
    } else if (g_q81_scratch_enabled && g_q81_scratch_ptr && g_q81_scratch_bytes >= nbytes_q8_1) {
        x8 = (char *)g_q81_scratch_ptr;
    } else {
        q8_pool.alloc(ctx->pool(), nbytes_q8_1);
        x8 = q8_pool.get();
    }
    quantize_row_q8_1_cuda(
        X_f32, /*ids=*/nullptr, (void *)x8,
        GGML_TYPE_Q8_0, /*ne00=*/K,
        /*s11=*/(int64_t)K, /*s12=*/(int64_t)K * N, /*s13=*/(int64_t)K * N,
        /*ne0=*/ne10_padded, /*ne1=*/N, /*ne2=*/1, /*ne3=*/1,
        stream);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: quantize_row_q8_1_cuda failed: %s\n", tag, cudaGetErrorString(err));
        return -2;
    }
    }

    const uint64_t nblk = (uint64_t)M * (uint64_t)(K / 32);
    const uint64_t dq_bytes = (nblk * 2u + 63u) & ~63ull;
    const int4   *qsp = (const int4 *)((const char *)W_aligned + dq_bytes);
    const __half *dqp = (const __half *)W_aligned;
    const block_q8_1 *x8p = (const block_q8_1 *)x8;
    switch (N) {
    case 1:
        switch (ds4_q8_aligned_warps_per_block(
                    ggml_cuda_info().devices[dev].cc)) {
        case 16:
            q8_0_aligned_dense_vec_kernel<16>
                <<<((unsigned)M + 15u) / 16u, 512, 0, stream>>>(
                    out_f32, qsp, dqp, x8p, M, K / 32);
            break;
        case 8:
            q8_0_aligned_dense_vec_kernel<8>
                <<<((unsigned)M + 7u) / 8u, 256, 0, stream>>>(
                    out_f32, qsp, dqp, x8p, M, K / 32);
            break;
        case 4:
            q8_0_aligned_dense_vec_kernel<4>
                <<<((unsigned)M + 3u) / 4u, 128, 0, stream>>>(
                    out_f32, qsp, dqp, x8p, M, K / 32);
            break;
        case 2:
            q8_0_aligned_dense_vec_kernel<2>
                <<<((unsigned)M + 1u) / 2u, 64, 0, stream>>>(
                    out_f32, qsp, dqp, x8p, M, K / 32);
            break;
        default:
            q8_0_aligned_dense_vec_kernel<1>
                <<<(unsigned)M, 32, 0, stream>>>(
                    out_f32, qsp, dqp, x8p, M, K / 32);
            break;
        }
        break;
    case 2: q8_0_aligned_dense_vec_nc_kernel<2><<<(unsigned)M, 32, 0, stream>>>(out_f32, qsp, dqp, x8p, M, K / 32); break;
    case 3: q8_0_aligned_dense_vec_nc_kernel<3><<<(unsigned)M, 32, 0, stream>>>(out_f32, qsp, dqp, x8p, M, K / 32); break;
    case 4: q8_0_aligned_dense_vec_nc_kernel<4><<<(unsigned)M, 32, 0, stream>>>(out_f32, qsp, dqp, x8p, M, K / 32); break;
    case 5: q8_0_aligned_dense_vec_nc_kernel<5><<<(unsigned)M, 32, 0, stream>>>(out_f32, qsp, dqp, x8p, M, K / 32); break;
    case 6: q8_0_aligned_dense_vec_nc_kernel<6><<<(unsigned)M, 32, 0, stream>>>(out_f32, qsp, dqp, x8p, M, K / 32); break;
    case 7: q8_0_aligned_dense_vec_nc_kernel<7><<<(unsigned)M, 32, 0, stream>>>(out_f32, qsp, dqp, x8p, M, K / 32); break;
    case 8: q8_0_aligned_dense_vec_nc_kernel<8><<<(unsigned)M, 32, 0, stream>>>(out_f32, qsp, dqp, x8p, M, K / 32); break;
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: kernel launch failed: %s\n", tag, cudaGetErrorString(err));
        return -3;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Aligned row-pair-SoA Q2_K routed-expert decode matvec (megakernel program
// M2, moe-down increment).  The production down leg runs
// mul_mat_vec_q_moe<GGML_TYPE_Q2_K, 2> over raw 84-byte block_q2_K stacks at
// ~190 GB/s (per-lane loads: one 4B qs int, four scale BYTES, one 4B half2 --
// 12 load instructions per lane-iteration).  W_aligned is a repacked copy of
// the SAME bytes keyed to that kernel's rows_per_block == 2: for the row pair
// (2p, 2p+1) of an expert, each lane-iteration needs exactly one 8B qs load
// (both rows' int), one 16B scales-window load (both rows' 8B half), one 8B
// dm load.  Layout contract (shared with the weight server
// --repack-q2k-aligned, DERIVED_Q2_K_ALIGNED_MOE, and ds4_mmq.h):
//
//   npair = n_experts * (M/2) * (K/256)      pair-blocks, expert-major then
//                                            row-pair then block (raw order)
//   [ uint2 dm2[npair] ]        {row0 half2(d,dmin), row1 half2}
//   [ pad to 64B ]
//   [ int4  sc4[npair*2] ]      half h: {row0 scales[8h..8h+3], row0 [8h+4..
//                               8h+7], row1 [8h..8h+3], row1 [8h+4..8h+7]}
//   [ pad to 64B ]
//   [ uint2 qs2[npair*16] ]     iqs: {row0 qs int[iqs], row1 qs int[iqs]}
//
// Lane mapping, scale-byte values, q8 side and the float accumulation order
// are copied verbatim from mul_mat_vec_q_moe/vec_dot_q2_K_q8_1 -> outputs are
// bit-identical to the raw path (proto_m2_q2k.cu: 240/240 parity + graph
// capture/replay, and 214 GB/s vs 154 raw on the same rotating rig).
// ---------------------------------------------------------------------------

// Same float chain as vec_dot_q2_K_q8_1_impl_mmvq; the four scale bytes come
// from the two pre-loaded 32-bit window words (byte lo+2i of the 8B window ==
// scales[scale_offset + 2i] of the raw block).
static __device__ __forceinline__ float q2_k_vec_dot_windowed(
        const int v, const int * __restrict__ u, const uint32_t w0, const uint32_t w1,
        const int lo, const half2 dm2, const float * __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < QR2_K; ++i) {
        const int bidx = lo + 2*i;
        const uint32_t w = (bidx < 4) ? w0 : w1;
        const int sc = (int)((w >> ((bidx & 3) * 8)) & 0xFFu);

        const int vi = (v >> (2*i)) & 0x03030303;

        sumf_d += d8[i] * (ggml_cuda_dp4a(vi, u[i], 0) * (sc & 0xF));

        int m = sc >> 4;
        m |= m <<  8;
        m |= m << 16;
        sumf_m += d8[i] * ggml_cuda_dp4a(m, u[i], 0);
    }
    const float2 dm2f = __half22float2(dm2);
    return dm2f.x*sumf_d - dm2f.y*sumf_m;
}

// Twin of mul_mat_vec_q_moe<GGML_TYPE_Q2_K, 2> at the down-leg call shape
// (nchannels_dst == 1, ids_stride == 1): grid (M/2, 1), block (32, ncols_dst),
// warp per assignment column.  Keeps the -1 router-id guard (task #23).
__launch_bounds__(8*32, 1)   /* MMVQ_MAX_BATCH_SIZE (mmvq.cuh) * warp; not included here */
__global__ static void q2_k_aligned_moe_vec_kernel(
        const uint2 * __restrict__ dm2_soa,
        const int4  * __restrict__ sc4_soa,
        const uint2 * __restrict__ qs2_soa,
        const block_q8_1 * __restrict__ vy, const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t ncols_dst) {
    constexpr int qi  = 16;   // QI2_K
    constexpr int vdr = 1;    // VDR_Q2_K_Q8_1_MMVQ
    constexpr int warp_size = 32;

    const uint32_t token_idx = threadIdx.y;
    const int      row0      = 2*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / QK_K;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;   // 2

    if (token_idx >= ncols_dst) {
        return;
    }

    const int32_t  id_raw     = ids[token_idx];
    const bool     invalid_id = id_raw < 0;
    const uint32_t channel_x  = invalid_id ? 0u : (uint32_t)id_raw;

    const block_q8_1 * y = vy + token_idx*stride_col_y;
    const size_t pair_base = ((size_t)channel_x * (nrows_x/2u) + (size_t)blockIdx.x)
                           * (size_t)blocks_per_row_x;

    float tmp[2] = {0.0f, 0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); !invalid_id && kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (QK_K/QK8_1);
        const int iqs = vdr * (threadIdx.x % (qi/vdr));

        const int bq8_offset = QR2_K * (iqs / QI8_1);
        const int scale_offset = iqs - iqs % QI8_1 + (iqs % QI8_1) / (QI8_1/2);
        const int whalf = iqs / QI8_1;
        const int lo    = scale_offset - 8*whalf;
        const block_q8_1 * bq8_1 = &y[kby];

        int    u[QR2_K];
        float d8[QR2_K];
#pragma unroll
        for (int i = 0; i < QR2_K; ++i) {
            u[i]  = get_int_b4(bq8_1[bq8_offset + i].qs, iqs % QI8_1);
            d8[i] = __low2float(bq8_1[bq8_offset + i].ds);
        }

        const size_t pblk = pair_base + (size_t)kbx;
        const uint2 v2  = qs2_soa[pblk*16u + (unsigned)iqs];
        const uint2 dmw = dm2_soa[pblk];
        const int4  scw = sc4_soa[pblk*2u + (unsigned)whalf];
        const half2 dm0 = *(const half2 *)&dmw.x;
        const half2 dm1 = *(const half2 *)&dmw.y;

        tmp[0] += q2_k_vec_dot_windowed((int)v2.x, u, (uint32_t)scw.x, (uint32_t)scw.y, lo, dm0, d8);
        tmp[1] += q2_k_vec_dot_windowed((int)v2.y, u, (uint32_t)scw.z, (uint32_t)scw.w, lo, dm1, d8);
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
    }

    if (threadIdx.x < 2 && uint32_t(row0 + threadIdx.x) < nrows_x) {
        dst[token_idx*stride_col_dst + row0 + threadIdx.x] = tmp[threadIdx.x];
    }
}

// Exact inverse of the weight-server repack (repack_q2_k_aligned_kernel,
// tools/ds4_weight_server.cu): pair-SoA -> raw block_q2_K byte stream.  One
// thread per (raw block, qs int); p < 4 additionally restores a scales word,
// p == 0 the dm word.
__global__ static void q2_k_aligned_derepack_kernel(
        unsigned char *raw_out,
        const uint2   * __restrict__ dm2_soa,
        const int4    * __restrict__ sc4_soa,
        const uint2   * __restrict__ qs2_soa,
        uint64_t nblk,       // raw blocks total
        uint32_t nb_row,     // blocks per row = K/256
        uint32_t nrows) {    // rows per expert = M
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nblk * 16ull) return;
    const uint64_t g = i >> 4;
    const uint32_t p = (uint32_t)(i & 15u);
    const uint32_t b = (uint32_t)(g % nb_row);
    const uint32_t r = (uint32_t)((g / nb_row) % nrows);
    const uint64_t e = g / ((uint64_t)nb_row * nrows);
    const uint64_t pblk = ((uint64_t)e * (nrows/2u) + r/2u) * nb_row + b;
    const uint32_t parity = r & 1u;
    unsigned char *dst = raw_out + g * 84ull;
    const uint2 q = qs2_soa[pblk*16u + p];
    const uint32_t qw = parity ? q.y : q.x;
    memcpy(dst + 16u + (uint64_t)p * 4u, &qw, 4u);
    if (p < 4u) {
        const int4 s = sc4_soa[pblk*2u + (p >> 1)];
        const uint32_t sw = parity ? ((p & 1u) ? (uint32_t)s.w : (uint32_t)s.z)
                                   : ((p & 1u) ? (uint32_t)s.y : (uint32_t)s.x);
        memcpy(dst + ((p >> 1) * 8u + (p & 1u) * 4u), &sw, 4u);
    }
    if (p == 0u) {
        const uint2 d = dm2_soa[pblk];
        const uint32_t dw = parity ? d.y : d.x;
        memcpy(dst + 80u, &dw, 4u);
    }
}

extern "C" uint64_t ds4_mmq_q2_k_aligned_bytes(int M, int K, int n_experts) {
    if (M <= 0 || K <= 0 || n_experts <= 0 || K % 256 != 0 || M % 2 != 0) return 0;
    const uint64_t npair = (uint64_t)n_experts * (uint64_t)(M/2) * (uint64_t)(K / 256);
    const uint64_t dm_bytes = (npair * 8u + 63u) & ~63ull;
    const uint64_t sc_bytes = (npair * 32u + 63u) & ~63ull;
    return dm_bytes + sc_bytes + npair * 128u;
}

extern "C" int ds4_mmq_q2_K_aligned_moe_vec(
        const void * W_aligned, const float * X_f32, const int32_t * ids,
        float * out_f32, int M, int K, int n_tokens, int n_experts,
        int n_expert_used, cudaStream_t stream) {
    const char *tag = "ds4_mmq_q2_K_aligned_moe_vec";
    if (!W_aligned || !X_f32 || !ids || !out_f32) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    /* Down-leg call shape only: each (token, slot) assignment arrives as its
     * own "token" with one expert (n_expert_used == 1, ids_stride == 1). */
    if (n_expert_used != 1 || n_tokens < 1 || M <= 0 || M % 2 != 0 || K <= 0 ||
        K % 256 != 0 || n_experts <= 0) {
        return -1;
    }

    const int dev = ggml_cuda_get_device();
    ggml_backend_cuda_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get cuda context for device %d\n", tag, dev);
        return -1;
    }
    ds4_pool_set_stream(stream);

    /* Quantize verbatim from ds4_mmq_moe_vec_impl<GGML_TYPE_Q2_K> so the q8_1
     * codes feeding the twin are bit-identical to the raw path's. */
    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const size_t  nbytes_q8_1 = (size_t)n_tokens * ne10_padded * sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> src1_q8_1_pool;
    char *src1_q8_1_ptr = nullptr;
    if (void *scratch = ds4_mmq_aligned_q81_scratch(dev, nbytes_q8_1)) {
        src1_q8_1_ptr = (char *)scratch;
    } else if (g_q81_scratch_enabled && g_q81_scratch_ptr &&
               g_q81_scratch_bytes >= nbytes_q8_1) {
        src1_q8_1_ptr = (char *)g_q81_scratch_ptr;
    } else {
        src1_q8_1_pool.alloc(ctx->pool(), nbytes_q8_1);
        src1_q8_1_ptr = src1_q8_1_pool.get();
    }
    quantize_row_q8_1_cuda(
        X_f32, /*ids=*/nullptr, (void *)src1_q8_1_ptr,
        GGML_TYPE_Q2_K, /*ne00=*/K,
        /*s11=*/(int64_t)K, /*s12=*/(int64_t)K, /*s13=*/(int64_t)K * n_tokens,
        /*ne0=*/ne10_padded, /*ne1=*/1, /*ne2=*/n_tokens, /*ne3=*/1,
        stream);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: quantize_row_q8_1_cuda failed: %s\n", tag, cudaGetErrorString(err));
        return -2;
    }

    const int64_t s12_y  = ne10_padded / QK8_1;
    const int64_t s2_dst = (int64_t)M;   /* n_expert_used == 1 */

    (void)cudaMemsetAsync(out_f32, 0, (size_t)M * (size_t)n_tokens * sizeof(float), stream);

    const uint64_t npair = (uint64_t)n_experts * (uint64_t)(M/2) * (uint64_t)(K / 256);
    const uint64_t dm_bytes = (npair * 8u + 63u) & ~63ull;
    const uint64_t sc_bytes = (npair * 32u + 63u) & ~63ull;
    const uint2 *dm2 = (const uint2 *)W_aligned;
    const int4  *sc4 = (const int4 *)((const char *)W_aligned + dm_bytes);
    const uint2 *qs2 = (const uint2 *)((const char *)W_aligned + dm_bytes + sc_bytes);

    const int col_cap = 8;   /* MMVQ_MAX_BATCH_SIZE; matches __launch_bounds__ */
    for (int c0 = 0; c0 < n_tokens; c0 += col_cap) {
        const int ncols = (n_tokens - c0 < col_cap) ? (n_tokens - c0) : col_cap;
        dim3 grid((unsigned)(M/2), 1);
        dim3 block(32, (unsigned)ncols);
        q2_k_aligned_moe_vec_kernel<<<grid, block, 0, stream>>>(
            dm2, sc4, qs2,
            (const block_q8_1 *)(src1_q8_1_ptr + (size_t)c0 * s12_y * sizeof(block_q8_1)),
            ids + c0,
            out_f32 + (int64_t)c0 * s2_dst,
            (uint32_t)K, (uint32_t)M,
            (uint32_t)s12_y, (uint32_t)s2_dst,
            (uint32_t)ncols);
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "%s: kernel launch failed: %s (cols %d..%d)\n",
                    tag, cudaGetErrorString(err), c0, c0 + ncols - 1);
            return -3;
        }
    }

    ds4_mmq_sanitize_f32(out_f32, (uint64_t)M * (uint64_t)n_tokens, stream);
    return 0;
}

extern "C" int ds4_mmq_q2_K_aligned_derepack(
        const void * W_aligned, void * raw_out,
        int M, int K, int n_experts, cudaStream_t stream) {
    const char *tag = "ds4_mmq_q2_K_aligned_derepack";
    if (!W_aligned || !raw_out) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (M <= 0 || M % 2 != 0 || K <= 0 || K % 256 != 0 || n_experts <= 0) return -1;
    const uint64_t nblk = (uint64_t)n_experts * (uint64_t)M * (uint64_t)(K / 256);
    const uint64_t npair = nblk / 2u;
    const uint64_t dm_bytes = (npair * 8u + 63u) & ~63ull;
    const uint64_t sc_bytes = (npair * 32u + 63u) & ~63ull;
    const uint64_t n_threads = nblk * 16ull;
    q2_k_aligned_derepack_kernel<<<(unsigned)((n_threads + 255ull) / 256ull), 256, 0, stream>>>(
        (unsigned char *)raw_out,
        (const uint2 *)W_aligned,
        (const int4 *)((const char *)W_aligned + dm_bytes),
        (const uint2 *)((const char *)W_aligned + dm_bytes + sc_bytes),
        nblk, (uint32_t)(K / 256), (uint32_t)M);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: kernel launch failed: %s\n", tag, cudaGetErrorString(err));
        return -3;
    }
    return 0;
}

extern "C" uint64_t ds4_mmq_iq2_xxs_aligned_bytes(int M, int K, int n_experts) {
    if (M <= 0 || K <= 0 || n_experts <= 0 || K % 256 != 0) return 0;
    const uint64_t nblk = (uint64_t)n_experts * (uint64_t)M * (uint64_t)(K / 256);
    const uint64_t dq_bytes = (nblk * 2u + 63u) & ~63ull;
    return dq_bytes + nblk * 64u;
}

// Shared single-token canonical-Q8_1 quantize for the aligned IQ2_XXS
// entries.  Returns the device pointer (persistent scratch when enabled,
// pool otherwise) or nullptr on failure; *pool must outlive the launches.
static char *iq2_aligned_quantize_xn(
        const char *tag, const float *X_f32, int K, int n_tokens,
        ggml_cuda_pool_alloc<char> *pool, cudaStream_t stream) {
    const int dev = ggml_cuda_get_device();
    ggml_backend_cuda_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get cuda context for device %d\n", tag, dev);
        return nullptr;
    }
    ds4_pool_set_stream(stream);
    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const size_t  nbytes_q8_1 = (size_t)n_tokens * ne10_padded * sizeof(block_q8_1) / QK8_1;
    // M2-Inc2a: producer-emitted q8_1 codes (ffn_norm from the fused HC
    // stage) -- take them and skip the quantize prelude.
    char *folded = ds4_mmq_folded_q81(X_f32, K, n_tokens, ne10_padded);
    if (folded) {
        // C3-Inc4 fold twin selftest (DS4_Q8_FOLD_SELFTEST=<call budget>,
        // eager legs only -- syncs the stream): the taken sidecar must be
        // byte-identical to the fresh quantize this prelude would have run.
        // Do NOT combine with DS4_HC_STAGE_BATCH_PARITY (the probe rewrites
        // norm_out after the sidecar was emitted).
        static int fold_st = -1;
        if (fold_st < 0) {
            const char *st = getenv("DS4_Q8_FOLD_SELFTEST");
            fold_st = st && *st ? atoi(st) : 0;
            if (st && *st && fold_st <= 1) fold_st = 512;
        }
        cudaStreamCaptureStatus fold_cs = cudaStreamCaptureStatusNone;
        if (fold_st > 0) (void)cudaStreamIsCapturing(stream, &fold_cs);
        if (fold_st > 0 && fold_cs == cudaStreamCaptureStatusNone &&
            nbytes_q8_1 <= 16384u) {
            fold_st--;
            static char h[2][16384];
            pool->alloc(ctx->pool(), nbytes_q8_1);
            char *fresh = pool->get();
            quantize_row_q8_1_cuda(
                X_f32, /*ids=*/nullptr, (void *)fresh,
                GGML_TYPE_IQ2_XXS, /*ne00=*/K,
                /*s11=*/(int64_t)K, /*s12=*/(int64_t)K, /*s13=*/(int64_t)K * n_tokens,
                /*ne0=*/ne10_padded, /*ne1=*/1, /*ne2=*/n_tokens, /*ne3=*/1,
                stream);
            if (cudaGetLastError() == cudaSuccess &&
                cudaStreamSynchronize(stream) == cudaSuccess &&
                cudaMemcpy(h[0], folded, nbytes_q8_1, cudaMemcpyDeviceToHost) == cudaSuccess &&
                cudaMemcpy(h[1], fresh, nbytes_q8_1, cudaMemcpyDeviceToHost) == cudaSuccess) {
                fprintf(stderr, "ds4: Q8F-SELFTEST(q81 moe) K=%d %s\n", K,
                        memcmp(h[0], h[1], nbytes_q8_1) == 0 ? "PASS" : "FAIL");
            } else {
                fprintf(stderr, "ds4: Q8F-SELFTEST(q81 moe) SKIP (setup failed)\n");
            }
        }
        return folded;
    }
    char *ptr = nullptr;
    if (void *scratch = ds4_mmq_aligned_q81_scratch(dev, nbytes_q8_1)) {
        ptr = (char *)scratch;
    } else if (g_q81_scratch_enabled && g_q81_scratch_ptr &&
               g_q81_scratch_bytes >= nbytes_q8_1) {
        ptr = (char *)g_q81_scratch_ptr;
    } else {
        pool->alloc(ctx->pool(), nbytes_q8_1);
        ptr = pool->get();
    }
    quantize_row_q8_1_cuda(
        X_f32, /*ids=*/nullptr, (void *)ptr,
        GGML_TYPE_IQ2_XXS, /*ne00=*/K,
        /*s11=*/(int64_t)K, /*s12=*/(int64_t)K, /*s13=*/(int64_t)K * n_tokens,
        /*ne0=*/ne10_padded, /*ne1=*/1, /*ne2=*/n_tokens, /*ne3=*/1,
        stream);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: quantize_row_q8_1_cuda failed: %s\n", tag, cudaGetErrorString(err));
        return nullptr;
    }
    return ptr;
}

extern "C" int ds4_mmq_iq2_xxs_aligned_moe_pair_vec(
        const void * W_gate_aligned, const void * W_up_aligned,
        const float * X_f32, const int32_t * ids,
        float * gate_out, float * up_out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    const char *tag = "ds4_mmq_iq2_xxs_aligned_moe_pair_vec";
    if (!W_gate_aligned || !W_up_aligned || !X_f32 || !ids || !gate_out || !up_out) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (n_tokens < 1 || n_tokens > 16 || M <= 0 || K <= 0 || n_experts <= 0 ||
        n_expert_used <= 0 || n_expert_used > n_experts || K % 1024 != 0) {
        return -1;
    }
    ggml_cuda_pool_alloc<char> q8_pool;
    char *x8 = iq2_aligned_quantize_xn(tag, X_f32, K, n_tokens, &q8_pool, stream);
    if (!x8) return -2;

    const uint64_t nblk = (uint64_t)n_experts * (uint64_t)M * (uint64_t)(K / 256);
    const uint64_t dq_bytes = (nblk * 2u + 63u) & ~63ull;
    dim3 grid((unsigned)M, (unsigned)(n_tokens * n_expert_used), 2);
    iq2_xxs_aligned_moe_pair_vec_kernel<<<grid, 32, 0, stream>>>(
        gate_out, up_out,
        (const uint2 *)((const char *)W_gate_aligned + dq_bytes),
        (const __half *)W_gate_aligned,
        (const uint2 *)((const char *)W_up_aligned + dq_bytes),
        (const __half *)W_up_aligned,
        (const block_q8_1 *)x8, ids, M, K / 256, K / 32, n_expert_used);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: kernel launch failed: %s\n", tag, cudaGetErrorString(err));
        return -3;
    }
    return 0;
}

extern "C" int ds4_mmq_iq2_xxs_aligned_moe_gate_up_mid_vec(
        const void * W_gate_aligned, const void * W_up_aligned,
        const float * X_f32, const int32_t * ids, const float * weights,
        float * mid_f32,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        float clamp, cudaStream_t stream) {
    const char *tag = "ds4_mmq_iq2_xxs_aligned_moe_gate_up_mid_vec";
    if (!W_gate_aligned || !W_up_aligned || !X_f32 || !ids || !weights || !mid_f32) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    if (n_tokens < 1 || n_tokens > 16 || M <= 0 || K <= 0 || n_experts <= 0 ||
        n_expert_used <= 0 || n_expert_used > n_experts || K % 1024 != 0) {
        return -1;
    }
    ggml_cuda_pool_alloc<char> q8_pool;
    char *x8 = iq2_aligned_quantize_xn(tag, X_f32, K, n_tokens, &q8_pool, stream);
    if (!x8) return -2;

    const uint64_t nblk = (uint64_t)n_experts * (uint64_t)M * (uint64_t)(K / 256);
    const uint64_t dq_bytes = (nblk * 2u + 63u) & ~63ull;
    dim3 grid((unsigned)M, (unsigned)(n_tokens * n_expert_used), 1);
    const uint2  *qs_g = (const uint2 *)((const char *)W_gate_aligned + dq_bytes);
    const __half *dq_g = (const __half *)W_gate_aligned;
    const uint2  *qs_u = (const uint2 *)((const char *)W_up_aligned + dq_bytes);
    const __half *dq_u = (const __half *)W_up_aligned;
    /* v0.4 V6: verify widths dedup expert overlap (see the dedup kernel's
     * header comment).  n_tokens==1 has no cross-token overlap and keeps
     * the per-slot kernel; widths beyond the verify envelope likewise.
     * DS4_CUDA_NO_MOE_DEDUP restores the per-slot kernel (diagnostic). */
    static int moe_dedup_en = -1;
    if (moe_dedup_en < 0) moe_dedup_en = getenv("DS4_CUDA_NO_MOE_DEDUP") == NULL;
    if (moe_dedup_en && n_tokens >= 2 && n_tokens <= 8) {
        const int n_slots = n_tokens * n_expert_used;
        switch (n_tokens) {
#define DS4_GATEUP_DEDUP_CASE(NT) \
        case NT: \
            iq2_xxs_aligned_moe_gate_up_mid_dedup_kernel<NT><<<grid, 32, 0, stream>>>( \
                mid_f32, qs_g, dq_g, qs_u, dq_u, \
                (const block_q8_1 *)x8, ids, weights, M, K / 256, K / 32, \
                n_expert_used, n_slots, clamp); \
            break;
        DS4_GATEUP_DEDUP_CASE(2)
        DS4_GATEUP_DEDUP_CASE(3)
        DS4_GATEUP_DEDUP_CASE(4)
        DS4_GATEUP_DEDUP_CASE(5)
        DS4_GATEUP_DEDUP_CASE(6)
        DS4_GATEUP_DEDUP_CASE(7)
        DS4_GATEUP_DEDUP_CASE(8)
#undef DS4_GATEUP_DEDUP_CASE
        }
    } else {
        iq2_xxs_aligned_moe_gate_up_mid_kernel<<<grid, 32, 0, stream>>>(
            mid_f32, qs_g, dq_g, qs_u, dq_u,
            (const block_q8_1 *)x8, ids, weights, M, K / 256, K / 32, n_expert_used, clamp);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: kernel launch failed: %s\n", tag, cudaGetErrorString(err));
        return -3;
    }
    return 0;
}

extern "C" int ds4_mmq_iq2_xxs_aligned_moe_vec(
        const void * W_aligned, const float * X_f32, const int32_t * ids, float * out_f32,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    const char *tag = "ds4_mmq_iq2_xxs_aligned_moe_vec";
    if (!W_aligned || !X_f32 || !ids || !out_f32) {
        fprintf(stderr, "%s: null pointer\n", tag);
        return -1;
    }
    // n_tokens 1..16 (the vec-tier envelope; each warp reads one activation
    // row selected by assignment/n_expert_used).
    // K % 1024: the lane->(block,pair) mapping covers 4 blocks per pass.
    if (n_tokens < 1 || n_tokens > 16 || M <= 0 || K <= 0 || n_experts <= 0 ||
        n_expert_used <= 0 || n_expert_used > n_experts || K % 1024 != 0) {
        return -1;
    }

    const int dev = ggml_cuda_get_device();
    ggml_backend_cuda_context * ctx = get_ctx_for_device(dev);
    if (!ctx) {
        fprintf(stderr, "%s: failed to get cuda context for device %d\n", tag, dev);
        return -1;
    }
    ds4_pool_set_stream(stream);

    // Quantize X into canonical Q8_1, exactly as ds4_mmq_moe_vec_impl does, so
    // the aligned path shares its activation numerics (and its persistent
    // scratch when enabled).
    const int64_t ne10_padded = GGML_PAD((int64_t)K, MATRIX_ROW_PADDING);
    const size_t  nbytes_q8_1 = (size_t)n_tokens * ne10_padded * sizeof(block_q8_1) / QK8_1;
    ggml_cuda_pool_alloc<char> src1_q8_1_pool;
    char *src1_q8_1_ptr = nullptr;
    if (g_q81_scratch_enabled && g_q81_scratch_ptr && g_q81_scratch_bytes >= nbytes_q8_1) {
        src1_q8_1_ptr = (char *)g_q81_scratch_ptr;
    } else {
        src1_q8_1_pool.alloc(ctx->pool(), nbytes_q8_1);
        src1_q8_1_ptr = src1_q8_1_pool.get();
    }
    quantize_row_q8_1_cuda(
        X_f32, /*ids=*/nullptr, (void *)src1_q8_1_ptr,
        GGML_TYPE_IQ2_XXS, /*ne00=*/K,
        /*s11=*/(int64_t)K, /*s12=*/(int64_t)K, /*s13=*/(int64_t)K * n_tokens,
        /*ne0=*/ne10_padded, /*ne1=*/1, /*ne2=*/n_tokens, /*ne3=*/1,
        stream);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: quantize_row_q8_1_cuda failed: %s\n", tag, cudaGetErrorString(err));
        return -2;
    }

    const uint64_t nblk = (uint64_t)n_experts * (uint64_t)M * (uint64_t)(K / 256);
    const uint64_t dq_bytes = (nblk * 2u + 63u) & ~63ull;
    const __half *dq = (const __half *)W_aligned;
    const uint2  *qs = (const uint2 *)((const char *)W_aligned + dq_bytes);

    dim3 grid((unsigned)M, (unsigned)(n_tokens * n_expert_used), 1);
    iq2_xxs_aligned_moe_vec_kernel<<<grid, 32, 0, stream>>>(
        out_f32, qs, dq, (const block_q8_1 *)src1_q8_1_ptr, ids, M, K / 256,
        K / 32, n_expert_used);
    err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "%s: kernel launch failed: %s\n", tag, cudaGetErrorString(err));
        return -3;
    }

    ds4_mmq_sanitize_f32(out_f32, (uint64_t)n_tokens * (uint64_t)M * (uint64_t)n_expert_used, stream);
    return 0;
}

extern "C" int ds4_mmq_q2_K_moe_down_sum6_vec(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_down_sum6_vec_impl<GGML_TYPE_Q2_K>(
        "ds4_mmq_q2_K_moe_down_sum6_vec", W, X, ids, out, M, K,
        n_tokens, n_experts, n_expert_used, stream);
}

extern "C" int ds4_mmq_q4_K_moe_down_sum6_vec(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_down_sum6_vec_impl<GGML_TYPE_Q4_K>(
        "ds4_mmq_q4_K_moe_down_sum6_vec", W, X, ids, out, M, K,
        n_tokens, n_experts, n_expert_used, stream);
}

extern "C" int ds4_mmq_mxfp4_moe_down_sum6_vec(
        const void * W, const float * X, const int32_t * ids, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_down_sum6_vec_impl<GGML_TYPE_MXFP4>(
        "ds4_mmq_mxfp4_moe_down_sum6_vec", W, X, ids, out, M, K,
        n_tokens, n_experts, n_expert_used, stream);
}

extern "C" int ds4_mmq_mxfp4_moe_down_sum_vec(
        const void * W, const float * X, const int32_t * ids, const float * weights, float * out,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_down_sum_vec_impl<GGML_TYPE_MXFP4>(
        "ds4_mmq_mxfp4_moe_down_sum_vec", W, X, ids, weights, out, M, K,
        n_tokens, n_experts, n_expert_used, stream);
}

extern "C" int ds4_mmq_iq2_xxs_moe_gate_up_mid_vec(
        const void * W_gate, const void * W_up,
        const float * X, const int32_t * ids, const float * weights, float * mid,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        float clamp, cudaStream_t stream) {
    return ds4_mmq_moe_gate_up_mid_vec_impl<GGML_TYPE_IQ2_XXS>(
        "ds4_mmq_iq2_xxs_moe_gate_up_mid_vec", W_gate, W_up, X, ids, weights, mid,
        M, K, n_tokens, n_experts, n_expert_used, clamp, stream);
}

extern "C" int ds4_mmq_q4_K_moe_gate_up_mid_vec(
        const void * W_gate, const void * W_up,
        const float * X, const int32_t * ids, const float * weights, float * mid,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        float clamp, cudaStream_t stream) {
    return ds4_mmq_moe_gate_up_mid_vec_impl<GGML_TYPE_Q4_K>(
        "ds4_mmq_q4_K_moe_gate_up_mid_vec", W_gate, W_up, X, ids, weights, mid,
        M, K, n_tokens, n_experts, n_expert_used, clamp, stream);
}

extern "C" int ds4_mmq_mxfp4_moe_gate_up_mid_vec(
        const void * W_gate, const void * W_up,
        const float * X, const int32_t * ids, const float * weights, float * mid,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        float clamp, cudaStream_t stream) {
    return ds4_mmq_moe_gate_up_mid_vec_impl<GGML_TYPE_MXFP4>(
        "ds4_mmq_mxfp4_moe_gate_up_mid_vec", W_gate, W_up, X, ids, weights, mid,
        M, K, n_tokens, n_experts, n_expert_used, clamp, stream);
}

extern "C" int ds4_mmq_iq2_xxs_moe_pair_vec(
        const void * W_a, const void * W_b,
        const float * X, const int32_t * ids, float * out_silu,
        int M, int K, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_pair_vec_impl<GGML_TYPE_IQ2_XXS>(
        "ds4_mmq_iq2_xxs_moe_pair_vec", W_a, W_b, X, ids, out_silu,
        M, K, n_experts, n_expert_used, stream);
}

extern "C" int ds4_mmq_q4_K_moe_pair_vec(
        const void * W_a, const void * W_b,
        const float * X, const int32_t * ids, float * out_silu,
        int M, int K, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_pair_vec_impl<GGML_TYPE_Q4_K>(
        "ds4_mmq_q4_K_moe_pair_vec", W_a, W_b, X, ids, out_silu,
        M, K, n_experts, n_expert_used, stream);
}

extern "C" int ds4_mmq_iq2_xxs_moe_pair_raw_vec(
        const void * W_a, const void * W_b,
        const float * X, const int32_t * ids, float * out_a, float * out_b,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_pair_raw_vec_impl<GGML_TYPE_IQ2_XXS>(
        "ds4_mmq_iq2_xxs_moe_pair_raw_vec", W_a, W_b, X, ids, out_a, out_b,
        M, K, n_tokens, n_experts, n_expert_used, stream);
}

extern "C" int ds4_mmq_q4_K_moe_pair_raw_vec(
        const void * W_a, const void * W_b,
        const float * X, const int32_t * ids, float * out_a, float * out_b,
        int M, int K, int n_tokens, int n_experts, int n_expert_used,
        cudaStream_t stream) {
    return ds4_mmq_moe_pair_raw_vec_impl<GGML_TYPE_Q4_K>(
        "ds4_mmq_q4_K_moe_pair_raw_vec", W_a, W_b, X, ids, out_a, out_b,
        M, K, n_tokens, n_experts, n_expert_used, stream);
}

extern "C" int ds4_mmq_q8_0_project(const ds4_mmq_projection *proj, int count,
                         const float *x, int n, int k, int prompt, cudaStream_t stream) {
    if (!proj || count < 1) return -1;
    return ds4_mmq_dense_vec_impl<GGML_TYPE_Q8_0>(
        "ds4_mmq_q8_0_project", proj->w, x, proj->out, proj->rows, n, k, stream, proj, count, prompt);
}

extern "C" int ds4_mmq_q8_0_dense_vec(
        const void * W, const float * X, float * out,
        int M, int N, int K, cudaStream_t stream) {
    return ds4_mmq_dense_vec_impl<GGML_TYPE_Q8_0>(
        "ds4_mmq_q8_0_dense_vec", W, X, out, M, N, K, stream);
}

extern "C" int ds4_mmq_q4_K_dense_pair_vec(
        const void *W0, const void *W1, const float *X,
        float *out0, float *out1, int M, int K, cudaStream_t stream) {
    return ds4_mmq_q4_K_dense_pair_vec_impl(
        W0, W1, X, out0, out1, M, K, stream);
}

// Explicit instantiations. One per quant type the public API exposes.
// Each instantiation drags in the load_tiles_<type> + vec_dot_<type>_*
// device functions from mmq.cuh, so the .o objects below contain everything
// needed to link against the public C entries.
template void mul_mat_q_case<GGML_TYPE_Q8_0>(
    ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_Q2_K>(
    ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_IQ2_XXS>(
    ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_Q4_K>(
    ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
template void mul_mat_q_case<GGML_TYPE_MXFP4>(
    ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);
