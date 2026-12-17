#ifndef DS4_VULKAN_H
#define DS4_VULKAN_H

/* Backend scheduling configuration; tensor operations use ds4_gpu.h.
 * Target GPU duty cycle, 1..100. Returns zero on success. This paces queue
 * submissions, not clocks or electrical power. Changes apply between batches. */
int ds4_vulkan_set_power(int percent);

#include <stddef.h>
#include <stdint.h>
#include "ds4_gpu.h"

/* A bounded cache of explicit disk-read buffers, shared by all sessions. */
int ds4_vulkan_streaming_configure(int fd, uint64_t budget, uint64_t slot_bytes,
                                  uint32_t max_experts, int cold);
int ds4_vulkan_streaming_enabled(void);
int ds4_vulkan_streaming_seed(uint64_t go, uint64_t uo, uint64_t dw,
        uint64_t gate_bytes, uint64_t down_bytes, uint32_t expert);
int ds4_vulkan_qwen4_stream_moe(ds4_gpu_tensor *mid, ds4_gpu_tensor *part,
        const ds4_gpu_tensor *x, const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts,
        const void *map, uint64_t size, uint64_t go, uint64_t uo, uint64_t dw,
        uint32_t gt, uint32_t dt, uint32_t NE, uint32_t T, uint32_t NS,
        uint32_t E, uint32_t FF, uint32_t cap);
/* Write directly to a host-coherent tensor known not to be read/written by
 * any in-flight command buffer (e.g. ple_emb while Layer 0 executes). */
int ds4_vulkan_tensor_write_unsync(ds4_gpu_tensor *t, uint64_t offset,
                                   const void *data, uint64_t bytes);
/* Host pointer into the resident Vulkan model slab when mapped, avoiding
 * page faults against an evicted file mmap (e.g. token_embd staging). */
const void *ds4_vulkan_model_host_ptr(const void *map, uint64_t size,
                                      uint64_t offset, uint64_t bytes);
/* Writable only for a private, fully resident model slab. */
uint8_t *ds4_vulkan_resident_weights(const void *map, uint64_t size);
/* Transfer one Qwen4-35B expert between the live slab and GGUF-format blocks. */
void ds4_vulkan_refit_q2_transfer(const void *map, uint8_t *resident, const uint64_t offsets[3],
        uint32_t expert, uint8_t *gate, uint8_t *up, uint8_t *down, bool publish);
int ds4_vulkan_refit_apply(const ds4_gpu_tensor *index, const ds4_gpu_tensor *q4,
        const ds4_gpu_tensor *factors, uint32_t slots, uint32_t layer, uint32_t tokens,
        const ds4_gpu_tensor *x, ds4_gpu_tensor *mid, ds4_gpu_tensor *part,
        const ds4_gpu_tensor *selected, const ds4_gpu_tensor *lists,
        const ds4_gpu_tensor *counts, uint32_t capacity);
int ds4_vulkan_refit_energy(ds4_gpu_tensor *stats, ds4_gpu_tensor *samples, uint32_t layer, uint32_t tokens,
        const ds4_gpu_tensor *x, const ds4_gpu_tensor *mid, const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *lists, const ds4_gpu_tensor *counts, uint32_t capacity);
/* Fused decode MoE down (Q2_K) + shared down (Q8_0) + weighted reduce + HC combine. */
int ds4_vulkan_qwen4_moe_down_reduce_tensor(
        ds4_gpu_tensor *blk_out, ds4_gpu_tensor *R,
        const ds4_gpu_tensor *mid, const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights, const ds4_gpu_tensor *sh_gate,
        const ds4_gpu_tensor *inj, const void *model_map, uint64_t model_size,
        uint64_t down_offset, uint32_t weight_type,
        uint64_t shared_down_offset, uint32_t shared_type,
        uint32_t n_total_expert, uint32_t n_tokens, uint32_t n_slots,
        uint32_t ff_dim, uint32_t out_dim, uint32_t n_hc);
/* Fused decode GDN recurrence scan + head RMSNorm + SiLU(z) gate. */
int ds4_vulkan_qwen4_gdn_scan_out_tensor(
        ds4_gpu_tensor *out, ds4_gpu_tensor *state, const ds4_gpu_tensor *qkv,
        const ds4_gpu_tensor *a, const ds4_gpu_tensor *b, const ds4_gpu_tensor *z,
        const void *model_map, uint64_t model_size, uint64_t norm_weight_offset,
        uint32_t n_tokens, uint32_t n_k_head, uint32_t n_v_head, uint32_t head_dim,
        float eps, ds4_gpu_tensor *snap_state, uint32_t snap_tok,
        ds4_gpu_tensor *snap2_state, uint32_t snap2_tok);
/* In-place load-time repacking of resident Qwen4 MoE tensors:
 * - Q2_K down -> Compact224 (16B aligned, drops 640->768 padding, -11% active bytes)
 * - IQ2_XXS gate+up -> Byte-Neutral aligned-interleaved split-half (0% extra RAM) */
typedef struct {
    uint64_t gate_offset, up_offset, down_offset;
    uint32_t gate_type, down_type;
    uint32_t n_expert, in_dim, ff_dim, out_dim;
} ds4_vulkan_moe_repack_layer;
int ds4_vulkan_repack_qwen4_moe(const void *model_map, uint64_t model_size,
                                const ds4_vulkan_moe_repack_layer *layers,
                                uint32_t n_layers);
/* Copies the reason for the last failed GPU allocation into buf and clears
 * it. Returns zero when no allocation failed since the last call. A NULL buf
 * only clears it. */
int ds4_vulkan_take_alloc_error(char *buf, size_t len);
#endif
