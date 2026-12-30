#ifndef DS4_GPU_TP_H
#define DS4_GPU_TP_H

#include <stdint.h>
#ifndef DS4_GPU_TENSOR_DEFINED
#define DS4_GPU_TENSOR_DEFINED
typedef struct ds4_gpu_tensor ds4_gpu_tensor;
#endif
#ifdef __cplusplus
extern "C" {
#endif

/* Metal queues each gate on its service thread and orders GPU arrival/release
 * with events or flags. CUDA waits for its local stream and calls the exchange
 * synchronously. Callbacks return nonzero on success; both ranks must issue
 * the same gate sequence. Shutdown precedes transport/slab destruction. */
/* Keep the reference Stream-K reduction boundaries even when the
 * expert kernels consume several complete prompt tiles together. */
#define DS4_M5_TP_PROMPT_ROWS 512u
/* Bytes per row, used to address whole block-major MMQ tiles. */
#define DS4_M5_TP_Q8_STRIDE(cols) ((cols) / 32u * 36u)

typedef int (*ds4_gpu_tp_exchange_fn)(void *ud, uint32_t layer, uint32_t gate, uint64_t seq);
typedef int (*ds4_gpu_tp_batch_exchange_fn)(void *ud, uint32_t layer,
                                          uint32_t rows, uint64_t seq);
typedef int (*ds4_gpu_tp_big_exchange_fn)(void *ud, uint32_t layer,
                                        uint64_t seq, const void *out,
                                        void *in, uint64_t bytes);

/* CUDA: optional pinned slab shared by an integrated GPU and the transport.
 * NULL requests the ordinary device tensor plus host staging fallback. */
ds4_gpu_tensor *ds4_gpu_tp_slab_alloc(uint64_t bytes);

int ds4_gpu_tp_init(uint32_t rank, ds4_gpu_tensor *slab,
                    uint64_t gpu_flags_off, uint64_t out_off, uint64_t vec_bytes,
                    ds4_gpu_tp_exchange_fn fn, void *ud);
void ds4_gpu_tp_shutdown(void);
int ds4_gpu_tp_failed(void);

/* The first cut rows of the shared projection live on the left, the
 * rest on the right. Both start at the same byte offset. */
typedef struct {
    const ds4_gpu_tensor *left, *right;
    uint32_t cut, offset;
} ds4_m5_tp_add;

#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD)
int ds4_gpu_tp_mark_ready(void);
int ds4_gpu_tp_wait_ready(void);
/* A visiting expert keeps both original Q2_K matrices and the up-row
 * permutation. Its outputs return as unweighted 1536-float rows. */
#define DS4_M5_TP_EXPERT_BYTES (2u * 7168u * (1536u / 256u * 84u) + 7168u)
int ds4_gpu_m5_tp_pack_expert(ds4_gpu_tensor *out, uint32_t offset,
        const void *map, uint64_t size, uint64_t up, uint64_t down, uint32_t ne, uint32_t expert);
int ds4_gpu_m5_tp_guest_expert(ds4_gpu_tensor *out, uint32_t offset,
        const ds4_gpu_tensor *in, uint32_t weights, ds4_gpu_tensor *partial, ds4_gpu_tensor *hidden,
        const ds4_gpu_tensor *x, const ds4_gpu_tensor *slots, ds4_gpu_tensor *counts,
        uint32_t tokens, uint32_t top_k, uint32_t first, uint32_t n, float clamp);
int ds4_gpu_m5_tp_finish_experts(ds4_gpu_tensor *out, const ds4_gpu_tensor *in, uint32_t offset,
        ds4_gpu_tensor *partial, const ds4_gpu_tensor *slots, const ds4_gpu_tensor *ids,
        const ds4_gpu_tensor *weights, uint32_t tokens, uint32_t top_k, uint32_t n);
/* Reuse the registered verify windows for non-overlapping prompt exchanges. */
int ds4_gpu_tp_set_bulk_slab(ds4_gpu_tensor *slab, uint64_t out_off, uint64_t in_off);
/* Borrowed until shutdown. Use only outside verify blocks, in stream order. */
int ds4_gpu_tp_bulk_views(uint64_t bytes, ds4_gpu_tensor **out, ds4_gpu_tensor **in);
/* ids are local expert indices or -1. Only local slots in partial are valid.
 * counts has 3*ne + 1 + tokens*top_k/16 ints for lengths, offsets and jobs. */
/* A null output defers reduction until the visiting experts return. */
int ds4_gpu_m5_tp_q2_prompt(ds4_gpu_tensor *out, ds4_gpu_tensor *partial, ds4_gpu_tensor *hidden,
        const ds4_gpu_tensor *x, const ds4_gpu_tensor *lists, ds4_gpu_tensor *counts,
        const ds4_gpu_tensor *ids, const ds4_gpu_tensor *weights,
        const void *map, uint64_t size, uint64_t up, uint64_t down, uint32_t ne,
        uint32_t tokens, uint32_t top_k, uint32_t latent, uint32_t width, float clamp);
int ds4_gpu_m5_tp_prepare(const void *map, uint64_t size, uint64_t offset,
                           uint32_t type, uint32_t cols, uint32_t rows);
int ds4_gpu_m5_tp_local_q8(void);
/* Pack 9 to 8192 rows into disjoint storage for transfer or projection. */
int ds4_gpu_m5_tp_pack_prompt(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        uint32_t tokens, uint32_t cols, int sqrelu, float clamp);
/* Optional scratch must be disjoint from all inputs and outputs. A
 * single full projection may use it for staging the original Q8 blocks.
 * Prequantized inputs use 512-row tiles when divisible, otherwise
 * one tile spanning the batch. Include writable MMQ tail padding. */
int ds4_gpu_m5_prompt_q8(ds4_gpu_tensor *const *out, const ds4_gpu_tensor *x,
        const void *map, uint64_t size, const uint64_t *offsets, const uint32_t *rows,
        uint32_t count, uint32_t tokens, uint32_t cols, uint32_t half_mask, ds4_gpu_tensor *scratch,
        int prequantized);
#endif
int ds4_gpu_tp_gate_encode(uint32_t layer, uint32_t gate);
void ds4_gpu_tp_set_batch_exchange(ds4_gpu_tp_batch_exchange_fn fn);
int ds4_gpu_tp_batch_gate_encode(uint32_t layer, uint32_t rows);
void ds4_gpu_tp_set_big_exchange(ds4_gpu_tp_big_exchange_fn fn);
int ds4_gpu_tp_big_gate_encode(uint32_t layer, uint32_t rows,
                              const ds4_gpu_tensor *out_t,
                              ds4_gpu_tensor *in_t, uint64_t bytes);

/* Metal multi-session tapes reuse slab slots and therefore require event
 * arrival. Single-session flag gates may flush in layer order. */
void ds4_gpu_tp_set_session_batch_mode(int enabled);
/* Metal decode gates publish and wait inside the command buffer (no flush per gate). */
int ds4_gpu_tp_decode_inline_gates(void);
int ds4_gpu_tp_decode_split_flush_safe(void);
/* Weight ranges consumed by the next Metal poll gate of the given kind. */
int ds4_gpu_tp_gate_prefetch_plan(uint32_t gate,
                                const void *model_map, uint64_t model_size,
                                const uint64_t *offsets, const uint64_t *bytes,
                                uint32_t count);
/* Interleaved groups nominate two tokens each. Keep the best
 * estimates per bucket for Q8_0 rescoring, only in the proposer. */
#define DS4_M5_PCA_NOMINEES 8192
#define DS4_M5_PCA_COUNT 2048
#define DS4_M5_PCA_SAMPLE_COUNT 4096
#define DS4_M5_PCA_RECENT 4
/* A local superset of every token that can survive min-p >= 0.02
 * at temperature 1. Overflow or exceptional values require a full row. */
#define DS4_M5_TP_CANDIDATES 256
typedef struct {
    uint32_t count;
    int32_t id[DS4_M5_TP_CANDIDATES];
    float logits[DS4_M5_TP_CANDIDATES];
} ds4_m5_tp_candidates;
int ds4_gpu_m5_tp_candidates(ds4_gpu_tensor *out, const ds4_gpu_tensor *scores,
                             uint32_t rows, uint32_t width);
typedef struct {
    ds4_gpu_tensor *out, *hist, *snap;
    const ds4_gpu_tensor *x;
    uint64_t weight_offset;
} ds4_m5_tp_conv;
int ds4_gpu_m5_tp_conv4(const ds4_m5_tp_conv qkv[3], const void *map, uint64_t size,
                         uint32_t rows);
/* A paired mixer prepares the FFN input without writing the residual.
 * When the shared result arrives, replay its update before the FFN's. */
typedef struct {
    const ds4_gpu_tensor *u;
    uint64_t write, retain;
} ds4_m5_tp_mixer;
int ds4_gpu_m5_tp_wr_write_read(ds4_gpu_tensor *out, ds4_gpu_tensor *R,
        const ds4_gpu_tensor *u, const ds4_m5_tp_add *add, const void *map, uint64_t size,
        uint64_t write, uint64_t retain, uint64_t read, uint64_t norm, uint32_t T,
        float eps, float forget, ds4_gpu_tensor *route, uint64_t sc_read, uint64_t sc_norm,
        const ds4_m5_tp_mixer *mixer, int quantize);
/* Uses qkv[].out, dec and beta as scratch. A non-null snap stores state
 * and qkv[].snap history at each interior 512-row boundary. */
int ds4_gpu_m5_tp_prompt_gdp(const ds4_m5_tp_conv qkv[3], ds4_gpu_tensor *out,
        ds4_gpu_tensor *state, ds4_gpu_tensor *snap, ds4_gpu_tensor *dec, ds4_gpu_tensor *beta,
        const void *map, uint64_t size, uint64_t a_offset, uint64_t dt_offset, uint32_t rows, float lower);
/* Join a 20/20 GDP scan and a gate projection shifted by complete
 * 64-channel groups. Normalize all 40 groups in their original order. */
int ds4_gpu_m5_tp_gdp_join(ds4_gpu_tensor *out, const ds4_gpu_tensor *left,
                           const ds4_gpu_tensor *right, const void *map, uint64_t size,
                           uint64_t offset, uint32_t rows, uint32_t shift, float eps);
/* Use decode reductions for wider blocks. For a nonzero sibling
 * the last physical row resumes the prefix just before that row. */
void ds4_gpu_m5_tp_verify(int wide, uint32_t sibling);
/* Both ranks derive the same row split from the router IDs. The
 * shared expert may give extra work to the less busy rank. */
int ds4_gpu_m5_tp_shared_q8(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
                            ds4_gpu_tensor *plan, const ds4_gpu_tensor *ids,
                            const void *map, uint64_t size, uint64_t offset,
                            uint32_t rows, uint32_t rank, int down);
int ds4_gpu_m5_tp_publish(ds4_gpu_tensor *out, const ds4_gpu_tensor *proj,
                          uint32_t rows, uint32_t pitch, const ds4_gpu_tensor *tail,
                          const ds4_gpu_tensor *tail2, uint32_t extra,
                          const ds4_gpu_tensor *plan, float clamp);
int ds4_gpu_m5_tp_join(ds4_gpu_tensor *out, ds4_gpu_tensor *routed,
                       const ds4_gpu_tensor *left, const ds4_gpu_tensor *right,
                       uint32_t rows, uint32_t half_width, uint32_t shift, uint32_t latent,
                       const ds4_gpu_tensor *plan, ds4_gpu_tensor *tail,
                       ds4_gpu_tensor *tail2, uint32_t tail_width);

/* Coordinator-only drafting is replicated; verification remains sharded. */
void ds4_gpu_tp_suspend_expert_sharding(int suspend);
/* No-op when TP is not bound. */
void ds4_gpu_tp_keepalive_pause(int paused);
/* GLM attention head ownership; the caller zeros unowned heads and exchanges
 * the output-projection partials at the big gate. */
void ds4_gpu_tp_set_attn_head_split(int enabled);

#ifdef __cplusplus
}
#endif
#endif
