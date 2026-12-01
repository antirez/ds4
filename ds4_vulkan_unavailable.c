/* APIs outside Qwen text / single-device execution are unavailable on Vulkan. */

#include <stdio.h>
#include <stdlib.h>
#include "ds4_gpu.h"
#include "ds4_gpu_mgpu.h"
#include "ds4_gpu_tp.h"
#include "ds4_gpu_args.h"

ds4_gpu_ctx g_gpu[DS4_MAX_GPUS];

int g_n_gpus = 1;

int g_gpu_peer_ok[DS4_MAX_GPUS][DS4_MAX_GPUS];

static void unavailable(const char *name) { fprintf(stderr, "ds4 vulkan: unsupported operation %s\n", name); exit(1); }

int ds4_gpu_add3_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *a,
        const ds4_gpu_tensor *b,
        const ds4_gpu_tensor *c,
        uint32_t n) { unavailable(__func__); return 0; }

int ds4_gpu_add_rms_norm_weight_tensor(ds4_gpu_tensor *norm_out,
        ds4_gpu_tensor *sum_out,
        const ds4_gpu_tensor *a,
        const ds4_gpu_tensor *b,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint32_t n,
        float eps) { unavailable(__func__); return 0; }

int ds4_gpu_add_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *a,
        const ds4_gpu_tensor *b,
        uint32_t n) { unavailable(__func__); return 0; }

int ds4_gpu_add_xdev_tensor(ds4_gpu_tensor *out,
                             const ds4_gpu_tensor *local,
                             const ds4_gpu_tensor *remote,
                             ds4_gpu_tensor *remote_tmp,
                             uint32_t n) { unavailable(__func__); return 0; }

int ds4_gpu_argmax_tensor(ds4_gpu_tensor *out_idx,
        const ds4_gpu_tensor *logits,
        uint32_t n_vocab) { unavailable(__func__); return 0; }

int ds4_gpu_attention_decode_heads_tensor(ds4_gpu_tensor *heads,
        const void *model_map,
        uint64_t model_size,
        uint64_t sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t n_raw,
        uint32_t raw_cap,
        uint32_t raw_start,
        const ds4_gpu_tensor *comp_kv,
        uint32_t comp_kv_f16,
        uint32_t n_comp,
        const ds4_gpu_tensor *comp_mask,
        uint32_t use_mask,
        uint32_t n_head,
        uint32_t head_dim) { unavailable(__func__); return 0; }

int ds4_gpu_attention_decode_mixed_batch_heads_tensor(ds4_gpu_tensor *heads,
        const void *model_map,
        uint64_t model_size,
        uint64_t sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t comp_kv_f16,
        const ds4_gpu_tensor *comp_mask,
        uint32_t use_comp_mask,
        uint32_t n_tokens,
        uint32_t pos0,
        uint32_t n_raw,
        uint32_t raw_cap,
        uint32_t raw_start,
        uint32_t n_comp,
        uint32_t window,
        uint32_t ratio,
        uint32_t n_head,
        uint32_t head_dim) { unavailable(__func__); return 0; }

int ds4_gpu_attention_decode_raw_batch_heads_tensor(ds4_gpu_tensor *heads,
        const void *model_map,
        uint64_t model_size,
        uint64_t sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t n_tokens,
        uint32_t pos0,
        uint32_t n_raw,
        uint32_t raw_cap,
        uint32_t raw_start,
        uint32_t window,
        uint32_t n_head,
        uint32_t head_dim) { unavailable(__func__); return 0; }

int ds4_gpu_attention_decode_rows_rope_tensor(ds4_gpu_tensor *heads,
        const void *model_map,
        uint64_t model_size,
        uint64_t sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_attention_decode_row *rows,
        uint32_t n_rows,
        uint32_t n_head,
        uint32_t head_dim,
        uint32_t n_rot,
        uint32_t n_ctx_orig,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow) { unavailable(__func__); return 0; }

int ds4_gpu_attention_indexed_mixed_batch_heads_tensor(ds4_gpu_tensor *heads,
        const void *model_map,
        uint64_t model_size,
        uint64_t sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t comp_kv_f16,
        const ds4_gpu_tensor *topk,
        uint32_t n_tokens,
        uint32_t pos0,
        uint32_t n_raw,
        uint32_t raw_cap,
        uint32_t raw_start,
        uint32_t n_comp,
        uint32_t top_k,
        uint32_t window,
        uint32_t ratio,
        uint32_t n_head,
        uint32_t head_dim) { unavailable(__func__); return 0; }

int ds4_gpu_attention_noncausal_raw_batch_heads_tensor(ds4_gpu_tensor *heads,
        const void *model_map,
        uint64_t model_size,
        uint64_t sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t n_tokens,
        uint32_t n_raw,
        uint32_t raw_cap,
        uint32_t raw_start,
        uint32_t n_head,
        uint32_t head_dim) { unavailable(__func__); return 0; }

int ds4_gpu_attention_output_low_q4_K_slice_tensor(ds4_gpu_tensor *low,
        const void *model_map,
        uint64_t model_size,
        uint64_t out_a_offset,
        uint64_t group_dim,
        uint64_t rank,
        uint32_t group0,
        uint32_t group_cnt,
        const ds4_gpu_tensor *heads) { unavailable(__func__); return 0; }

int ds4_gpu_attention_output_low_q8_rows_exact_tensor(ds4_gpu_tensor *low,
        const void *model_map,
        uint64_t model_size,
        uint64_t out_a_offset,
        uint64_t group_dim,
        uint64_t rank,
        uint32_t n_groups_total,
        uint32_t group0,
        uint32_t group_cnt,
        const ds4_gpu_tensor *heads,
        uint32_t n_rows) { unavailable(__func__); return 0; }

int ds4_gpu_attention_output_low_q8_tensor(ds4_gpu_tensor *low,
        const void *model_map,
        uint64_t model_size,
        uint64_t out_a_offset,
        uint64_t group_dim,
        uint64_t rank,
        uint32_t n_groups,
        const ds4_gpu_tensor *heads) { unavailable(__func__); return 0; }

int ds4_gpu_attention_output_q4_K_batch_tensor(ds4_gpu_tensor *out,
        ds4_gpu_tensor *low,
        ds4_gpu_tensor *group_tmp,
        ds4_gpu_tensor *low_tmp,
        const void *model_map,
        uint64_t model_size,
        uint64_t out_a_offset,
        uint64_t out_b_offset,
        uint32_t out_b_type,
        uint64_t group_dim,
        uint64_t rank,
        uint32_t n_groups,
        uint64_t out_dim,
        const ds4_gpu_tensor *heads,
        uint32_t n_tokens) { unavailable(__func__); return 0; }

int ds4_gpu_attention_output_q8_batch_f16_tensor(ds4_gpu_tensor *out_h,
        ds4_gpu_tensor *low,
        const void *model_map,
        uint64_t model_size,
        uint64_t out_a_offset,
        uint64_t out_b_offset,
        uint64_t group_dim,
        uint64_t rank,
        uint32_t n_groups,
        uint64_t out_dim,
        const ds4_gpu_tensor *heads,
        uint32_t n_tokens) { unavailable(__func__); return 0; }

int ds4_gpu_attention_output_q8_batch_tensor(ds4_gpu_tensor *out,
        ds4_gpu_tensor *low,
        ds4_gpu_tensor *group_tmp,
        ds4_gpu_tensor *low_tmp,
        const void *model_map,
        uint64_t model_size,
        uint64_t out_a_offset,
        uint64_t out_b_offset,
        uint64_t group_dim,
        uint64_t rank,
        uint32_t n_groups,
        uint64_t out_dim,
        const ds4_gpu_tensor *heads,
        uint32_t n_tokens) { unavailable(__func__); return 0; }

int ds4_gpu_attention_output_q8_tp_tensor(ds4_gpu_tensor *out,
        ds4_gpu_tensor *low,
        const void *model_map,
        uint64_t model_size,
        uint64_t out_a_offset,
        uint64_t out_b_offset,
        uint64_t group_dim,
        uint64_t rank,
        uint32_t n_groups_total,
        uint32_t group0,
        uint32_t group_cnt,
        uint64_t out_dim,
        const ds4_gpu_tensor *heads) { unavailable(__func__); return 0; }

int ds4_gpu_attention_prefill_raw_heads_range_tensor(ds4_gpu_tensor *heads,
        const void *model_map,
        uint64_t model_size,
        uint64_t sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t q_row0,
        uint32_t n_q,
        uint32_t n_kv,
        uint32_t window,
        uint32_t n_head,
        uint32_t head_dim) { unavailable(__func__); return 0; }

int ds4_gpu_attention_prefill_raw_heads_tensor(ds4_gpu_tensor *heads,
        const void *model_map,
        uint64_t model_size,
        uint64_t sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        uint32_t n_tokens,
        uint32_t window,
        uint32_t n_head,
        uint32_t head_dim) { unavailable(__func__); return 0; }

int ds4_gpu_attention_prefill_static_mixed_heads_range_tensor(ds4_gpu_tensor *heads,
        const void *model_map,
        uint64_t model_size,
        uint64_t sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t comp_kv_f16,
        uint32_t q_row0,
        uint32_t n_q,
        uint32_t n_tokens,
        uint32_t n_comp,
        uint32_t window,
        uint32_t ratio,
        uint32_t n_head,
        uint32_t head_dim) { unavailable(__func__); return 0; }

int ds4_gpu_attention_prefill_static_mixed_heads_tensor(ds4_gpu_tensor *heads,
        const void *model_map,
        uint64_t model_size,
        uint64_t sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t comp_kv_f16,
        uint32_t n_tokens,
        uint32_t n_comp,
        uint32_t window,
        uint32_t ratio,
        uint32_t n_head,
        uint32_t head_dim) { unavailable(__func__); return 0; }

int ds4_gpu_attention_visual_mixed_batch_heads_tensor(ds4_gpu_tensor *heads,
        const void *model_map,
        uint64_t model_size,
        uint64_t sinks_offset,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *raw_kv,
        const ds4_gpu_tensor *comp_kv,
        uint32_t comp_kv_f16,
        const ds4_gpu_tensor *comp_mask,
        uint32_t use_comp_mask,
        const int32_t *tokens,
        uint32_t vocab_size,
        uint32_t n_tokens,
        uint32_t pos0,
        uint32_t n_raw,
        uint32_t raw_cap,
        uint32_t raw_start,
        uint32_t n_comp,
        uint32_t window,
        uint32_t ratio,
        uint32_t n_head,
        uint32_t head_dim) { unavailable(__func__); return 0; }

int ds4_gpu_attn_q_b_f16_head_rms_rope_tail_tensor(ds4_gpu_tensor *out,
        ds4_gpu_tensor *q_half,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t in_dim,
        uint64_t out_dim,
        const ds4_gpu_tensor *x,
        uint32_t n_tok,
        uint32_t n_head,
        uint32_t head_dim,
        uint32_t n_rot,
        uint32_t pos0,
        uint32_t n_ctx_orig,
        bool inverse,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow,
        float eps) { unavailable(__func__); return 0; }

int ds4_gpu_build_derived_artifacts(const void *model_map, uint64_t model_size,
                                  const char *model_path) { unavailable(__func__); return 0; }

int ds4_gpu_build_derived_artifacts_shard(const void *model_map, uint64_t model_size,
                                        uint64_t file_size,
                                        const char *model_path, uint32_t rank) { unavailable(__func__); return 0; }

uint64_t ds4_gpu_build_dspark_tp_split(const void *model_map,
        uint64_t model_size,
        uint64_t file_size,
        const char *model_path,
        uint32_t rank,
        const uint64_t *offsets,
        const uint32_t *is_down,
        const uint32_t *in_dims,
        const uint32_t *out_dims,
        const uint32_t *n_experts,
        const uint32_t *types,
        uint32_t count) { unavailable(__func__); return 0; }

uint64_t ds4_gpu_build_mxfp4_tp_split(const void *model_map,
        uint64_t model_size,
        uint64_t file_size,
        const char *model_path,
        uint32_t rank,
        const uint64_t *offsets,
        const uint32_t *is_down,
        const uint32_t *in_dims,
        const uint32_t *out_dims,
        const uint32_t *n_experts,
        uint32_t count) { unavailable(__func__); return 0; }

int ds4_gpu_cache_model_range(const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes, const char *label) { unavailable(__func__); return 0; }

int ds4_gpu_cache_q8_f16_range(const void *model_map, uint64_t model_size, uint64_t offset, uint64_t bytes, uint64_t in_dim, uint64_t out_dim, const char *label) { unavailable(__func__); return 0; }

int ds4_gpu_commit_and_wait_selected_readback(uint64_t event_value, const char *label) { unavailable(__func__); return 0; }

int ds4_gpu_compressor_prefill_ratio4_replay_tensor(ds4_gpu_tensor *comp_cache,
        ds4_gpu_tensor *state_kv,
        ds4_gpu_tensor *state_score,
        const ds4_gpu_tensor *kv,
        const ds4_gpu_tensor *sc,
        const void *model_map,
        uint64_t model_size,
        uint64_t ape_offset,
        uint32_t ape_type,
        uint64_t norm_offset,
        uint32_t norm_type,
        uint32_t head_dim,
        uint32_t pos0,
        uint32_t n_tokens,
        uint32_t n_rot,
        uint32_t n_ctx_orig,
        bool quantize_fp8,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow,
        float rms_eps) { unavailable(__func__); return 0; }

int ds4_gpu_compressor_prefill_state_ratio4_tensor(ds4_gpu_tensor *state_kv,
        ds4_gpu_tensor *state_score,
        const ds4_gpu_tensor *kv_tail,
        const ds4_gpu_tensor *sc_tail,
        const void *model_map,
        uint64_t model_size,
        uint64_t ape_offset,
        uint32_t ape_type,
        uint32_t head_dim,
        uint32_t pos0) { unavailable(__func__); return 0; }

int ds4_gpu_compressor_prefill_tensor(ds4_gpu_tensor *comp_cache,
        ds4_gpu_tensor *state_kv,
        ds4_gpu_tensor *state_score,
        const ds4_gpu_tensor *kv,
        const ds4_gpu_tensor *sc,
        const void *model_map,
        uint64_t model_size,
        uint64_t ape_offset,
        uint32_t ape_type,
        uint64_t norm_offset,
        uint32_t norm_type,
        uint32_t head_dim,
        uint32_t ratio,
        uint32_t pos0,
        uint32_t n_tokens,
        uint32_t n_rot,
        uint32_t n_ctx_orig,
        bool quantize_fp8,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow,
        float rms_eps) { unavailable(__func__); return 0; }

int ds4_gpu_compressor_update_tensor(const ds4_gpu_tensor *kv_cur,
        const ds4_gpu_tensor *sc_cur,
        ds4_gpu_tensor *state_kv,
        ds4_gpu_tensor *state_score,
        ds4_gpu_tensor *comp_cache,
        const void *model_map,
        uint64_t model_size,
        uint64_t ape_offset,
        uint32_t ape_type,
        uint64_t norm_offset,
        uint32_t norm_type,
        uint32_t head_dim,
        uint32_t ratio,
        uint32_t pos,
        uint32_t comp_row,
        uint32_t n_rot,
        uint32_t n_ctx_orig,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow,
        float rms_eps,
        bool state_already_stored,
        bool decode_one_token,
        bool defer_finalize) { unavailable(__func__); return 0; }

int ds4_gpu_compressor_verify_rows_tensor(const ds4_gpu_tensor *kv_rows,
        const ds4_gpu_tensor *sc_rows,
        ds4_gpu_tensor *state_kv,
        ds4_gpu_tensor *state_score,
        ds4_gpu_tensor *comp_cache,
        uint32_t comp_row0,
        ds4_gpu_tensor *snap_kv,
        ds4_gpu_tensor *snap_score,
        uint32_t n_snap,
        const void *model_map,
        uint64_t model_size,
        uint64_t ape_offset,
        uint32_t ape_type,
        uint32_t head_dim,
        uint32_t ratio,
        uint32_t pos0,
        uint32_t n_rows) { unavailable(__func__); return 0; }

void ds4_gpu_decode_graph_abort(const ds4_decode_graph_key *key) { unavailable(__func__); }

int ds4_gpu_decode_graph_begin(const ds4_decode_graph_key *key) { unavailable(__func__); return 0; }

int ds4_gpu_decode_graph_end(const ds4_decode_graph_key *key) { unavailable(__func__); return 0; }

void ds4_gpu_decode_graphs_invalidate(void) {  }

int ds4_gpu_decode_graphs_supported(void) { return 0; }

int ds4_gpu_deepseek4_vision_encode(float *out,
        const float *patches,
        uint32_t grid_h,
        uint32_t grid_w,
        const void *model_map,
        uint64_t model_size,
        const ds4_deepseek4_vision_weights *weights) { unavailable(__func__); return 0; }

int ds4_gpu_device_cache_support_tensors(int device_id,
                                         int entry_device_id,
                                         const ds4_tensor_range *ranges,
                                         int n_ranges,
                                         int from_main_map) { unavailable(__func__); return 0; }

int ds4_gpu_device_cache_tensors(int device_id,
                                 const ds4_tensor_range *ranges,
                                 int n_ranges) { unavailable(__func__); return 0; }

int ds4_gpu_device_is_spark(void) { return 0; }

int ds4_gpu_dspark_markov_argmax_range_tensor(ds4_gpu_tensor *out_idx,
                                              const ds4_gpu_tensor *logits_row,
                                              const void *model_map,
                                              uint64_t model_size,
                                              uint64_t w1_offset,
                                              uint64_t w2_offset,
                                              uint32_t prev_token,
                                              uint32_t vocab,
                                              uint32_t row0,
                                              uint32_t rows,
                                              uint32_t rank) { unavailable(__func__); return 0; }

int ds4_gpu_dspark_markov_argmax_tensor(ds4_gpu_tensor *out_idx,
                                        const ds4_gpu_tensor *logits_row,
                                        const void *model_map,
                                        uint64_t model_size,
                                        uint64_t w1_offset,
                                        uint64_t w2_offset,
                                        uint32_t prev_token,
                                        uint32_t vocab,
                                        uint32_t rank) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_attention_output_batch(ds4_gpu_tensor *out, ds4_gpu_tensor *low,
        const void *model_map, uint64_t model_size,
        uint64_t out_a_offset, uint64_t out_b_offset,
        const ds4_gpu_tensor *heads, uint32_t n_tokens) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_attention_output_tp_batch(ds4_gpu_tensor *out, ds4_gpu_tensor *low,
        const void *model_map, uint64_t model_size,
        uint64_t out_a_offset, uint64_t out_b_offset,
        const ds4_gpu_tensor *heads, uint32_t n_tokens, uint32_t tp_rank) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_candidate_blocks(ds4_gpu_tensor *blocks,
                                  const ds4_gpu_tensor *scores,
                                  uint32_t width, uint32_t rows,
                                  uint32_t start, uint32_t ratio) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_candidate_filter(ds4_gpu_tensor *scores,
                                  const ds4_gpu_tensor *block_mask,
                                  uint32_t width, uint32_t rows,
                                  uint32_t start, uint32_t ratio,
                                  uint32_t mask_stride) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_carry_copy(ds4_gpu_tensor *packed, uint32_t row_offset,
                            ds4_gpu_tensor *plain, uint32_t width, uint32_t rows,
                            uint32_t format, bool pack) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_engram_add(ds4_gpu_tensor *residual,
                           const ds4_gpu_tensor *kv,
                           const ds4_gpu_tensor *q_weight,
                           const ds4_gpu_tensor *k_weight,
                           const ds4_gpu_tensor *mask,
                           uint32_t width, uint32_t rows, float eps) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_gather_kv(ds4_gpu_tensor *out, const ds4_gpu_tensor *source,
                           const ds4_gpu_tensor *ids, uint32_t source_rows,
                           uint32_t selected_rows) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_hc_expand(ds4_gpu_tensor *out, const ds4_gpu_tensor *block,
        const ds4_gpu_tensor *residual, const ds4_gpu_tensor *split,
        uint32_t width, uint32_t rows) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_hc_sum(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *weights, uint32_t width, uint32_t rows,
        uint32_t weight_stride) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_indexer_pack(ds4_gpu_tensor *packed,
                              const ds4_gpu_tensor *q, const ds4_gpu_tensor *keys,
                              uint32_t source_rows, uint32_t rows) { unavailable(__func__); return 0; }

uint64_t ds4_gpu_dsv41_indexer_packed_bytes(uint32_t source_rows, uint32_t rows) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_indexer_scores_batch(ds4_gpu_tensor *scores,
                                     const ds4_gpu_tensor *q,
                                     const ds4_gpu_tensor *weights,
                                     const ds4_gpu_tensor *keys,
                                     uint32_t source_rows, uint32_t rows,
                                     uint32_t start, uint32_t ratio) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_indexer_scores_packed(ds4_gpu_tensor *scores,
                                      const ds4_gpu_tensor *q,
                                      const ds4_gpu_tensor *weights,
                                      const ds4_gpu_tensor *keys,
                                      const ds4_gpu_tensor *packed,
                                      uint32_t source_rows, uint32_t rows,
                                      uint32_t start, uint32_t ratio,
                                      uint32_t packed_rows, uint32_t offset) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_indexer_topk_batch(ds4_gpu_tensor *selected,
                                    const ds4_gpu_tensor *scores,
                                    uint32_t width, uint32_t rows,
                                    uint32_t start, uint32_t ratio) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_norm(ds4_gpu_tensor *out, const ds4_gpu_tensor *x,
        const void *map, uint64_t size, uint64_t offset,
        uint32_t width, uint32_t rows, float eps) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_pool2(ds4_gpu_tensor *out,
                      const ds4_gpu_tensor *kv, const ds4_gpu_tensor *scores,
                      ds4_gpu_tensor *previous_kv, ds4_gpu_tensor *previous_scores,
                       uint32_t width, uint32_t rows, uint32_t start) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_projection_rows(ds4_gpu_tensor *out,
                                 const void *model_map, uint64_t model_size,
                                 uint64_t weight_offset, uint32_t width,
                                 uint32_t outputs, uint32_t rows,
                                 const ds4_gpu_tensor *in) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_quantize(ds4_gpu_tensor *x, uint32_t width, uint32_t rows,
                          ds4_v41_activation_format format) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_rope(ds4_gpu_tensor *x, uint32_t width, uint32_t heads,
                      uint32_t rows, uint32_t start, bool compressed, bool inverse) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_rope_stride(ds4_gpu_tensor *x, uint32_t width, uint32_t heads,
                             uint32_t rows, uint32_t start, uint32_t stride,
                             bool compressed, bool inverse) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_shared_join(void) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_shared_mask(ds4_gpu_tensor *shared, const ds4_gpu_tensor *selected,
        uint32_t width, uint32_t rows, uint32_t experts, uint32_t active,
        uint32_t rank, uint32_t tie_owner) { unavailable(__func__); return 0; }

#ifndef __APPLE__
int ds4_gpu_dsv41_shared_start(ds4_gpu_tensor *out, ds4_gpu_tensor *gate, ds4_gpu_tensor *up,
        ds4_gpu_tensor *mid, const ds4_gpu_tensor *x,
        const void *model_map, uint64_t model_size,
        uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
        uint32_t width, uint32_t hidden, float clamp,
        const ds4_v41_shared_owner *owner) { unavailable(__func__); return 0; }
#endif

int ds4_gpu_dsv41_tensor_ops_available(void) { unavailable(__func__); return 0; }

int ds4_gpu_dsv4_fp8_kv_quantize_tensor(ds4_gpu_tensor *x,
        uint32_t n_tok,
        uint32_t head_dim,
        uint32_t n_rot) { unavailable(__func__); return 0; }

int ds4_gpu_dsv4_indexer_qat_tensor(ds4_gpu_tensor *x,
        uint32_t n_rows,
        uint32_t head_dim) { unavailable(__func__); return 0; }

int ds4_gpu_dsv4_qkv_rms_norm_rows_kv_rope_tensor(ds4_gpu_tensor *q_out,
        const ds4_gpu_tensor *q,
        const void *model_map,
        uint64_t model_size,
        uint64_t q_weight_offset,
        uint32_t q_n,
        ds4_gpu_tensor *kv_out,
        const ds4_gpu_tensor *kv,
        uint64_t kv_weight_offset,
        uint32_t kv_n,
        uint32_t rows,
        uint32_t kv_n_head,
        uint32_t kv_head_dim,
        uint32_t n_rot,
        uint32_t pos0,
        uint32_t n_ctx_orig,
        bool inverse,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow,
        float eps) { unavailable(__func__); return 0; }

int ds4_gpu_dsv4_qkv_rms_norm_rows_tensor(ds4_gpu_tensor *q_out,
        const ds4_gpu_tensor *q,
        const void *model_map,
        uint64_t model_size,
        uint64_t q_weight_offset,
        uint32_t q_n,
        ds4_gpu_tensor *kv_out,
        const ds4_gpu_tensor *kv,
        uint64_t kv_weight_offset,
        uint32_t kv_n,
        uint32_t rows,
        float eps) { unavailable(__func__); return 0; }

int ds4_gpu_dsv4_topk_mask_tensor(ds4_gpu_tensor *mask,
        const ds4_gpu_tensor *topk,
        uint32_t n_comp,
        uint32_t n_tokens,
        uint32_t top_k) { unavailable(__func__); return 0; }

int ds4_gpu_embed_token_hc_tensor(ds4_gpu_tensor *out_hc,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint32_t n_vocab,
        uint32_t token,
        uint32_t n_embd,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_embed_token_q8_0_tensor(ds4_gpu_tensor *out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint32_t n_vocab,
        uint32_t token,
        uint32_t n_embd) { unavailable(__func__); return 0; }

int ds4_gpu_embed_token_quant_tensor(ds4_gpu_tensor *out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint32_t weight_type,
        uint32_t n_vocab,
        uint32_t token,
        uint32_t n_embd) { unavailable(__func__); return 0; }

int ds4_gpu_embed_tokens_hc_tensor(ds4_gpu_tensor *out_hc,
        const ds4_gpu_tensor *tokens,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint32_t n_vocab,
        uint32_t n_tokens,
        uint32_t n_embd,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_embed_tokens_q8_0_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *tokens,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint32_t n_vocab,
        uint32_t n_tokens,
        uint32_t n_embd) { unavailable(__func__); return 0; }

int ds4_gpu_embed_tokens_quant_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *tokens,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint32_t weight_type,
        uint32_t n_vocab,
        uint32_t n_tokens,
        uint32_t n_embd) { unavailable(__func__); return 0; }

void ds4_gpu_enable_q8_dequant_gemm(void) { unavailable(__func__); }

int ds4_gpu_glm53_embedding_bf16(ds4_gpu_tensor *out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        const ds4_gpu_tensor *token_ids,
        uint32_t n_tokens,
        uint32_t n_embd,
        uint32_t n_vocab) { unavailable(__func__); return 0; }

int ds4_gpu_glm53_expand_pool_selection_tensor(ds4_gpu_tensor *raw_selected,
        const ds4_gpu_tensor *pool_selected,
        uint32_t n_tokens,
        uint32_t pos0,
        uint32_t selected_pools,
        uint32_t index_topk,
        uint32_t pool_size,
        uint32_t output_width) { unavailable(__func__); return 0; }

int ds4_gpu_glm53_indexer_pool_update_tensor(ds4_gpu_tensor *pool_cache,
        ds4_gpu_tensor *tail_k,
        ds4_gpu_tensor *tail_gate,
        const ds4_gpu_tensor *raw_k,
        const ds4_gpu_tensor *gate,
        const void *model_map,
        uint64_t model_size,
        uint64_t norm_weight_offset,
        uint64_t norm_bias_offset,
        uint64_t ape_offset,
        uint32_t pos0,
        uint32_t n_tokens,
        uint32_t cache_cap,
        uint32_t head_dim,
        uint32_t pool_size,
        float eps,
        bool cache_f16) { unavailable(__func__); return 0; }

int ds4_gpu_glm53_indexer_scores_batch_tensor(ds4_gpu_tensor *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *indexer_key_cache,
        uint32_t n_rows,
        uint32_t n_tokens,
        uint32_t pos0,
        uint32_t pool_size,
        uint32_t n_head,
        uint32_t head_dim,
        float scale,
        bool cache_f16) { unavailable(__func__); return 0; }

int ds4_gpu_glm53_kda_decode(ds4_gpu_tensor *out,
        ds4_gpu_tensor *conv_state,
        ds4_gpu_tensor *recurrent_state,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *k,
        const ds4_gpu_tensor *v,
        const ds4_gpu_tensor *raw_gate,
        const ds4_gpu_tensor *raw_beta,
        const ds4_gpu_tensor *output_gate,
        const void *model_map,
        uint64_t model_size,
        uint64_t q_conv_offset,
        uint64_t k_conv_offset,
        uint64_t v_conv_offset,
        uint64_t a_log_offset,
        uint64_t dt_bias_offset,
        uint64_t output_norm_offset,
        uint32_t n_heads,
        uint32_t n_rows,
        float gate_lower_bound,
        float norm_eps) { unavailable(__func__); return 0; }

int ds4_gpu_glm53_kda_prefill(ds4_gpu_tensor *out,
        ds4_gpu_tensor *conv_state,
        ds4_gpu_tensor *recurrent_state,
        ds4_gpu_tensor *q,
        ds4_gpu_tensor *k,
        ds4_gpu_tensor *v,
        ds4_gpu_tensor *raw_gate,
        const ds4_gpu_tensor *raw_beta,
        const ds4_gpu_tensor *output_gate,
        const void *model_map,
        uint64_t model_size,
        uint64_t q_conv_offset,
        uint64_t k_conv_offset,
        uint64_t v_conv_offset,
        uint64_t a_log_offset,
        uint64_t dt_bias_offset,
        uint64_t output_norm_offset,
        uint32_t n_heads,
        uint32_t n_tokens,
        float gate_lower_bound,
        float norm_eps) { unavailable(__func__); return 0; }

int ds4_gpu_glm53_matmul_bf16(ds4_gpu_tensor *out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint32_t in_dim,
        uint32_t out_dim,
        const ds4_gpu_tensor *x,
        uint32_t n_rows) { unavailable(__func__); return 0; }

int ds4_gpu_glm53_scatter_image_hc(ds4_gpu_tensor *hc,
        const ds4_gpu_tensor *image,
        uint32_t dst_row,
        uint32_t image_row,
        uint32_t rows,
        uint32_t total_rows,
        uint32_t n_embd,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_glm53_vision_encode(float *out,
        const float *patches,
        uint32_t grid_h,
        uint32_t grid_w,
        const void *model_map,
        uint64_t model_size,
        const ds4_glm53_vision_weights *weights) { unavailable(__func__); return 0; }

int ds4_gpu_glm_attention_dense_compact_lora_causal_tensor(ds4_gpu_tensor *lora_out,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        uint32_t q_row0,
        uint32_t n_q,
        uint32_t n_kv,
        uint32_t cache_cap,
        bool cache_f16,
        uint32_t n_head,
        uint32_t kv_lora_dim,
        uint32_t qk_dim) { unavailable(__func__); return 0; }

int ds4_gpu_glm_attention_flash_staged_tensor(ds4_gpu_tensor *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *key_cache,
        const ds4_gpu_tensor *value_cache,
        uint32_t pos0,
        uint32_t n_tokens,
        uint32_t cache_len,
        uint32_t cache_cap,
        uint32_t n_head,
        uint32_t qk_dim,
        uint32_t value_dim,
        bool cache_f16) { unavailable(__func__); return 0; }

int ds4_gpu_glm_attention_flash_tensor(ds4_gpu_tensor *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *key_cache,
        const ds4_gpu_tensor *value_cache,
        uint32_t pos0,
        uint32_t n_tokens,
        uint32_t cache_len,
        uint32_t cache_cap,
        uint32_t n_head,
        uint32_t qk_dim,
        uint32_t value_dim,
        bool cache_f16) { unavailable(__func__); return 0; }

int ds4_gpu_glm_attention_full_tensor(ds4_gpu_tensor *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *key_cache,
        const ds4_gpu_tensor *value_cache,
        uint32_t pos0,
        uint32_t n_tokens,
        uint32_t cache_len,
        uint32_t cache_cap,
        uint32_t n_head,
        uint32_t qk_dim,
        uint32_t value_dim,
        bool cache_f16) { unavailable(__func__); return 0; }

int ds4_gpu_glm_attention_indexed_batch_lora_causal_tensor(ds4_gpu_tensor *lora_out,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        uint32_t n_tokens,
        uint32_t pos0,
        uint32_t n_selected,
        uint32_t cache_cap,
        bool cache_f16,
        uint32_t n_head,
        uint32_t kv_lora_dim,
        uint32_t qk_nope,
        uint32_t qk_rope,
        uint32_t n_ctx_orig,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow) { unavailable(__func__); return 0; }

int ds4_gpu_glm_attention_indexed_batch_lora_tensor(ds4_gpu_tensor *lora_out,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const ds4_gpu_tensor *selected,
        uint32_t n_tokens,
        uint32_t n_selected,
        uint32_t cache_cap,
        bool cache_f16,
        uint32_t n_head,
        uint32_t kv_lora_dim,
        uint32_t qk_nope,
        uint32_t qk_rope,
        uint32_t n_ctx_orig,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow) { unavailable(__func__); return 0; }

int ds4_gpu_glm_attention_indexed_batch_lora_valid_tensor(ds4_gpu_tensor *lora_out,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const ds4_gpu_tensor *selected,
        uint32_t n_tokens,
        uint32_t n_selected,
        uint32_t cache_cap,
        bool cache_f16,
        uint32_t n_head,
        uint32_t kv_lora_dim,
        uint32_t qk_nope,
        uint32_t qk_rope,
        uint32_t n_ctx_orig,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow) { unavailable(__func__); return 0; }

int ds4_gpu_glm_attention_indexed_batch_typed_tensor(ds4_gpu_tensor *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const void *model_map,
        uint64_t model_size,
        uint64_t value_weight_offset,
        uint32_t value_weight_type,
        const ds4_gpu_tensor *selected,
        uint32_t n_tokens,
        uint32_t n_selected,
        uint32_t cache_cap,
        bool cache_f16,
        uint32_t n_head,
        uint32_t kv_lora_dim,
        uint32_t qk_nope,
        uint32_t qk_rope,
        uint32_t value_dim,
        uint32_t n_ctx_orig,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow) { unavailable(__func__); return 0; }

int ds4_gpu_glm_attention_indexed_decode_typed_tensor(ds4_gpu_tensor *heads,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache,
        const ds4_gpu_tensor *k_rope_cache,
        const void *model_map,
        uint64_t model_size,
        uint64_t value_weight_offset,
        uint32_t value_weight_type,
        const ds4_gpu_tensor *selected,
        uint32_t n_selected,
        uint32_t cache_cap,
        bool cache_f16,
        uint32_t n_head,
        uint32_t kv_lora_dim,
        uint32_t qk_nope,
        uint32_t qk_rope,
        uint32_t value_dim,
        uint32_t n_ctx_orig,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow) { unavailable(__func__); return 0; }

int ds4_gpu_glm_build_kv_cache_flash_tensor(ds4_gpu_tensor *key_cache,
        ds4_gpu_tensor *value_cache,
        const ds4_gpu_tensor *kv_raw,
        const ds4_gpu_tensor *k_nope,
        const ds4_gpu_tensor *value,
        uint32_t pos0,
        uint32_t n_tokens,
        uint32_t cache_cap,
        uint32_t n_head,
        uint32_t kv_raw_dim,
        uint32_t kv_lora_dim,
        uint32_t qk_nope,
        uint32_t qk_rope,
        uint32_t value_dim,
        uint32_t n_ctx_orig,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow,
        bool cache_f16) { unavailable(__func__); return 0; }

int ds4_gpu_glm_build_kv_cache_tensor(ds4_gpu_tensor *key_cache,
        ds4_gpu_tensor *value_cache,
        const ds4_gpu_tensor *kv_raw,
        const ds4_gpu_tensor *k_nope,
        const ds4_gpu_tensor *value,
        uint32_t pos0,
        uint32_t n_tokens,
        uint32_t cache_cap,
        uint32_t n_head,
        uint32_t kv_raw_dim,
        uint32_t kv_lora_dim,
        uint32_t qk_nope,
        uint32_t qk_rope,
        uint32_t value_dim,
        uint32_t n_ctx_orig,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow,
        bool cache_f16) { unavailable(__func__); return 0; }

int ds4_gpu_glm_fill_selected_range_tensor(ds4_gpu_tensor *selected,
        uint32_t n_selected) { unavailable(__func__); return 0; }

int ds4_gpu_glm_indexer_rope_tail_tensor(ds4_gpu_tensor *x,
        uint32_t n_tokens,
        uint32_t n_head,
        uint32_t head_dim,
        uint32_t rot_dim,
        uint32_t pos0,
        uint32_t n_ctx_orig,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow) { unavailable(__func__); return 0; }

int ds4_gpu_glm_indexer_score_one_tensor(ds4_gpu_tensor *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *indexer_key_cache,
        uint32_t n_rows,
        uint32_t n_head,
        uint32_t head_dim,
        float scale,
        bool cache_f16) { unavailable(__func__); return 0; }

int ds4_gpu_glm_indexer_scores_batch_tensor(ds4_gpu_tensor *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *indexer_key_cache,
        uint32_t n_rows,
        uint32_t n_tokens,
        uint32_t pos0,
        uint32_t n_head,
        uint32_t head_dim,
        float scale,
        bool cache_f16) { unavailable(__func__); return 0; }

int ds4_gpu_glm_k_b_project_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *kv_norm,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint32_t n_tokens,
        uint32_t kv_lora_dim,
        uint32_t qk_nope,
        uint32_t n_head) { unavailable(__func__); return 0; }

int ds4_gpu_glm_k_b_project_typed_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *kv_norm,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint32_t weight_type,
        uint32_t n_tokens,
        uint32_t kv_lora_dim,
        uint32_t qk_nope,
        uint32_t n_head) { unavailable(__func__); return 0; }

int ds4_gpu_glm_kv_lora_rms_norm_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *kv_raw,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint32_t n_tokens,
        uint32_t kv_raw_dim,
        uint32_t kv_lora_dim,
        float eps) { unavailable(__func__); return 0; }

int ds4_gpu_glm_qk_lowrank_typed_batch_tensor(ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *q,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint32_t weight_type,
        uint32_t n_tokens,
        uint32_t n_head,
        uint32_t kv_lora_dim,
        uint32_t qk_nope,
        uint32_t qk_dim) { unavailable(__func__); return 0; }

int ds4_gpu_glm_qk_lowrank_typed_tensor(ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *q,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint32_t weight_type,
        uint32_t n_head,
        uint32_t kv_lora_dim,
        uint32_t qk_nope,
        uint32_t qk_dim) { unavailable(__func__); return 0; }

int ds4_gpu_glm_qkv_norm_store_compact_kv_tensor(ds4_gpu_tensor *q_out,
        const ds4_gpu_tensor *q,
        const void *model_map,
        uint64_t model_size,
        uint64_t q_weight_offset,
        uint32_t q_n,
        ds4_gpu_tensor *kv_lora_cache,
        ds4_gpu_tensor *k_rope_cache,
        const ds4_gpu_tensor *kv_raw,
        uint64_t kv_weight_offset,
        uint32_t pos0,
        uint32_t n_tokens,
        uint32_t cache_cap,
        uint32_t kv_raw_dim,
        uint32_t kv_lora_dim,
        uint32_t qk_rope,
        bool cache_f16,
        float eps) { unavailable(__func__); return 0; }

int ds4_gpu_glm_rope_tail_tensor(ds4_gpu_tensor *x,
        uint32_t n_tokens,
        uint32_t n_head,
        uint32_t head_dim,
        uint32_t rot_dim,
        uint32_t pos0,
        uint32_t n_ctx_orig,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow) { unavailable(__func__); return 0; }

int ds4_gpu_glm_routed_moe_batch_tensor(ds4_gpu_tensor *out,
        ds4_gpu_tensor *mid,
        const void *model_map,
        uint64_t model_size,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint32_t gate_type,
        uint32_t up_type,
        uint32_t down_type,
        uint64_t gate_expert_bytes,
        uint64_t gate_row_bytes,
        uint64_t up_expert_bytes,
        uint64_t up_row_bytes,
        uint64_t down_expert_bytes,
        uint64_t down_row_bytes,
        uint32_t expert_in_dim,
        uint32_t expert_mid_dim,
        uint32_t out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t n_total_expert,
        uint32_t n_expert,
        float swiglu_clamp,
        uint32_t layer_index,
        const ds4_gpu_tensor *x,
        uint32_t n_tokens,
        uint32_t mid_token_stride,
        bool force_resident) { unavailable(__func__); return 0; }

int ds4_gpu_glm_routed_moe_one_tensor(ds4_gpu_tensor *out,
        ds4_gpu_tensor *mid,
        const void *model_map,
        uint64_t model_size,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint32_t gate_type,
        uint32_t up_type,
        uint32_t down_type,
        uint64_t gate_expert_bytes,
        uint64_t gate_row_bytes,
        uint64_t up_expert_bytes,
        uint64_t up_row_bytes,
        uint64_t down_expert_bytes,
        uint64_t down_row_bytes,
        uint32_t expert_in_dim,
        uint32_t expert_mid_dim,
        uint32_t out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t n_total_expert,
        uint32_t n_expert,
        float swiglu_clamp,
        uint32_t layer_index,
        const ds4_gpu_tensor *x,
        bool force_resident) { unavailable(__func__); return 0; }

int ds4_gpu_glm_router_select_batch_tensor(ds4_gpu_tensor *selected,
        ds4_gpu_tensor *weights,
        ds4_gpu_tensor *probs,
        const void *model_map,
        uint64_t model_size,
        uint64_t bias_offset,
        const ds4_gpu_tensor *logits,
        uint32_t n_expert,
        uint32_t n_expert_used,
        float expert_weight_scale,
        uint32_t n_tokens) { unavailable(__func__); return 0; }

int ds4_gpu_glm_router_select_tensor(ds4_gpu_tensor *selected,
        ds4_gpu_tensor *weights,
        ds4_gpu_tensor *probs,
        const void *model_map,
        uint64_t model_size,
        uint64_t bias_offset,
        const ds4_gpu_tensor *logits,
        uint32_t n_expert,
        uint32_t n_expert_used,
        float expert_weight_scale) { unavailable(__func__); return 0; }

int ds4_gpu_glm_store_compact_kv_tensor(ds4_gpu_tensor *kv_lora_cache,
        ds4_gpu_tensor *k_rope_cache,
        const ds4_gpu_tensor *kv_norm,
        const ds4_gpu_tensor *kv_raw,
        uint32_t pos0,
        uint32_t n_tokens,
        uint32_t cache_cap,
        uint32_t kv_raw_dim,
        uint32_t kv_lora_dim,
        uint32_t qk_rope,
        bool cache_f16) { unavailable(__func__); return 0; }

int ds4_gpu_glm_store_indexer_k_tensor(ds4_gpu_tensor *indexer_key_cache,
        const ds4_gpu_tensor *raw_k,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t bias_offset,
        uint32_t pos0,
        uint32_t n_tokens,
        uint32_t cache_cap,
        uint32_t head_dim,
        uint32_t rot_dim,
        uint32_t n_ctx_orig,
        float eps,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow,
        bool cache_f16) { unavailable(__func__); return 0; }

int ds4_gpu_glm_stream_expert_cache_begin_selected_load_tensor(const ds4_gpu_stream_expert_table *table,
        const ds4_gpu_tensor *selected,
        uint32_t n_selected) { unavailable(__func__); return 0; }

int ds4_gpu_glm_value_project_typed_batch_heads_tensor(ds4_gpu_tensor *heads,
        const ds4_gpu_tensor *lora,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint32_t weight_type,
        uint32_t n_tokens,
        uint32_t n_head,
        uint32_t kv_lora_dim,
        uint32_t value_dim) { unavailable(__func__); return 0; }

int ds4_gpu_hc_expand_add_split_half_add_tensor(ds4_gpu_tensor *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add_h,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t n_embd,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_hc_expand_add_split_tensor(ds4_gpu_tensor *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t n_embd,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_hc_expand_add_tensor(ds4_gpu_tensor *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *post,
        const ds4_gpu_tensor *comb,
        uint32_t n_embd,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_hc_expand_split_half_tensor(ds4_gpu_tensor *out_hc,
        const ds4_gpu_tensor *block_out_h,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t n_embd,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_hc_expand_split_tensor(ds4_gpu_tensor *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t n_embd,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_hc_expand_tensor(ds4_gpu_tensor *out_hc,
        const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *post,
        const ds4_gpu_tensor *comb,
        uint32_t n_embd,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_hc_pre_f32_mix_split_norm_tensor(ds4_gpu_tensor *mix,
        ds4_gpu_tensor *out,
        ds4_gpu_tensor *norm_out,
        ds4_gpu_tensor *split,
        ds4_gpu_tensor *scratch,
        const ds4_gpu_tensor *residual_hc,
        const void *model_map,
        uint64_t model_size,
        uint64_t mix_weight_offset,
        uint64_t scale_offset,
        uint64_t base_offset,
        uint64_t norm_weight_offset,
        uint32_t n_embd,
        uint32_t n_hc,
        uint32_t n_rows,
        uint32_t sinkhorn_iters,
        float eps,
        float hc_eps,
        float norm_eps) { unavailable(__func__); return 0; }

int ds4_gpu_hc_split_sinkhorn_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *mix,
        const void *model_map,
        uint64_t model_size,
        uint64_t scale_offset,
        uint64_t base_offset,
        uint32_t n_hc,
        uint32_t sinkhorn_iters,
        float eps) { unavailable(__func__); return 0; }

int ds4_gpu_hc_split_weighted_sum_norm_tensor(ds4_gpu_tensor *out,
        ds4_gpu_tensor *norm_out,
        ds4_gpu_tensor *split,
        const ds4_gpu_tensor *mix,
        const ds4_gpu_tensor *residual_hc,
        const void *model_map,
        uint64_t model_size,
        uint64_t scale_offset,
        uint64_t base_offset,
        uint64_t norm_weight_offset,
        uint32_t n_embd,
        uint32_t n_hc,
        uint32_t sinkhorn_iters,
        float eps,
        float norm_eps) { unavailable(__func__); return 0; }

int ds4_gpu_hc_split_weighted_sum_tensor(ds4_gpu_tensor *out,
        ds4_gpu_tensor *split,
        const ds4_gpu_tensor *mix,
        const ds4_gpu_tensor *residual_hc,
        const void *model_map,
        uint64_t model_size,
        uint64_t scale_offset,
        uint64_t base_offset,
        uint32_t n_embd,
        uint32_t n_hc,
        uint32_t sinkhorn_iters,
        float eps) { unavailable(__func__); return 0; }

int ds4_gpu_hc_weighted_sum_split_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t n_embd,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_hc_weighted_sum_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *weights,
        uint32_t n_embd,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_head_rms_norm_rope_tail_tensor(ds4_gpu_tensor *x,
        uint32_t n_tok,
        uint32_t n_head,
        uint32_t head_dim,
        uint32_t n_rot,
        uint32_t pos0,
        uint32_t n_ctx_orig,
        bool inverse,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow,
        float eps) { unavailable(__func__); return 0; }

int ds4_gpu_head_rms_norm_tensor(ds4_gpu_tensor *x,
        uint32_t n_tok,
        uint32_t n_head,
        uint32_t head_dim,
        float eps) { unavailable(__func__); return 0; }

int ds4_gpu_indexer_score_one_tensor(ds4_gpu_tensor *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *index_comp,
        uint32_t n_comp,
        uint32_t n_head,
        uint32_t head_dim,
        float scale) { unavailable(__func__); return 0; }

int ds4_gpu_indexer_scores_decode_batch_tensor(ds4_gpu_tensor *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *index_comp,
        uint32_t n_comp,
        uint32_t n_tokens,
        uint32_t pos0,
        uint32_t n_head,
        uint32_t head_dim,
        uint32_t ratio,
        float scale) { unavailable(__func__); return 0; }

int ds4_gpu_indexer_scores_prefill_tensor(ds4_gpu_tensor *scores,
        const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights,
        const ds4_gpu_tensor *index_comp,
        uint32_t n_comp,
        uint32_t n_tokens,
        uint32_t n_head,
        uint32_t head_dim,
        uint32_t ratio,
        float scale) { unavailable(__func__); return 0; }

int ds4_gpu_indexer_top1_value_tensor(ds4_gpu_tensor *selected,
        ds4_gpu_tensor *values,
        const ds4_gpu_tensor *scores,
        uint32_t n_comp,
        uint32_t n_tokens,
        uint32_t index_offset) { unavailable(__func__); return 0; }

int ds4_gpu_init_multi(const ds4_gpu_config *cfg) { unavailable(__func__); return 0; }

int ds4_gpu_kv_fp8_store_raw_decode_rows_tensor(ds4_gpu_tensor *kv,
        ds4_gpu_tensor *const *raw_caches,
        const uint32_t *raw_caps,
        const uint32_t *raw_rows,
        uint32_t n_rows,
        uint32_t head_dim,
        uint32_t n_rot) { unavailable(__func__); return 0; }

int ds4_gpu_kv_fp8_store_raw_tensor(ds4_gpu_tensor *kv,
        ds4_gpu_tensor *raw_cache,
        uint32_t raw_cap,
        uint32_t row,
        uint32_t head_dim,
        uint32_t n_rot) { unavailable(__func__); return 0; }

int ds4_gpu_matmul_f16_pair_compressor_store_tensor(ds4_gpu_tensor *out_kv,
        ds4_gpu_tensor *out_score,
        ds4_gpu_tensor *state_kv,
        ds4_gpu_tensor *state_score,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_kv_offset,
        uint64_t weight_score_offset,
        uint64_t ape_offset,
        uint32_t ape_type,
        uint64_t in_dim,
        uint32_t width,
        const ds4_gpu_tensor *x,
        uint32_t ratio,
        uint32_t pos) { unavailable(__func__); return 0; }

int ds4_gpu_matmul_f16_pair_tensor(ds4_gpu_tensor *out_a,
        ds4_gpu_tensor *out_b,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_a_offset,
        uint64_t weight_b_offset,
        uint64_t in_dim,
        uint64_t out_dim,
        const ds4_gpu_tensor *x,
        uint64_t n_tok) { unavailable(__func__); return 0; }

int ds4_gpu_matmul_f16_rms_fold_tensor(ds4_gpu_tensor *out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t in_dim,
        uint64_t out_dim,
        const ds4_gpu_tensor *x,
        uint64_t n_tok,
        float norm_eps) { unavailable(__func__); return 0; }

int ds4_gpu_matmul_f16_router_rows_exact_tensor(ds4_gpu_tensor *out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        const ds4_gpu_tensor *x,
        uint32_t n_rows) { unavailable(__func__); return 0; }

int ds4_gpu_matmul_q4_K_pair_decode_tensor(ds4_gpu_tensor *out0,
        ds4_gpu_tensor *out1,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight0_offset,
        uint64_t weight1_offset,
        uint64_t in_dim,
        uint64_t out_dim,
        const ds4_gpu_tensor *x) { unavailable(__func__); return 0; }

int ds4_gpu_matmul_q8_0_decode_rows_exact_tensor(ds4_gpu_tensor *out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t in_dim,
        uint64_t out_dim,
        const ds4_gpu_tensor *x,
        uint32_t n_rows) { unavailable(__func__); return 0; }

int ds4_gpu_matmul_q8_0_f16_out_tensor(ds4_gpu_tensor *out_h,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t in_dim,
        uint64_t out_dim,
        const ds4_gpu_tensor *x,
        uint64_t n_tok) { unavailable(__func__); return 0; }

int ds4_gpu_matmul_q8_0_hc_expand_tensor(ds4_gpu_tensor *out_hc,
        ds4_gpu_tensor *block_out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t in_dim,
        uint64_t out_dim,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t n_embd,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_matmul_q8_0_kslice_hc_expand_add_tensor(ds4_gpu_tensor *out_hc,
        ds4_gpu_tensor *block_out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t in_dim,
        uint64_t out_dim,
        uint64_t in_start,
        uint64_t in_count,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *block_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t n_embd,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_matmul_q8_0_kslice_rows_tensor(ds4_gpu_tensor *out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t full_in_dim,
        uint64_t out_dim,
        uint64_t k_off,
        uint64_t k_cnt,
        const ds4_gpu_tensor *x,
        uint64_t n_rows) { unavailable(__func__); return 0; }

int ds4_gpu_matmul_q8_0_pair_decode_rows_exact_tensor(ds4_gpu_tensor *out0,
        ds4_gpu_tensor *out1,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight0_offset,
        uint64_t weight1_offset,
        uint64_t in_dim,
        uint64_t out0_dim,
        uint64_t out1_dim,
        const ds4_gpu_tensor *x,
        uint32_t n_rows) { unavailable(__func__); return 0; }

int ds4_gpu_matmul_q8_0_pair_tensor(ds4_gpu_tensor *out0,
        ds4_gpu_tensor *out1,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight0_offset,
        uint64_t weight1_offset,
        uint64_t in_dim,
        uint64_t out0_dim,
        uint64_t out1_dim,
        const ds4_gpu_tensor *x,
        uint64_t n_tok) { unavailable(__func__); return 0; }

int ds4_gpu_matmul_q8_0_top1_tensor(ds4_gpu_tensor *selected,
        ds4_gpu_tensor *values,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t in_dim,
        uint64_t out_dim,
        const ds4_gpu_tensor *x,
        uint32_t index_offset) { unavailable(__func__); return 0; }

int ds4_gpu_matmul_quant_decode_mpp_model_view_tensor(ds4_gpu_tensor *out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint32_t weight_type,
        uint64_t in_dim,
        uint64_t out_dim,
        const ds4_gpu_tensor *x,
        uint64_t n_tok) { unavailable(__func__); return 0; }

int ds4_gpu_matmul_quant_kslice_tensor(ds4_gpu_tensor *out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint32_t weight_type,
        uint64_t full_in_dim,
        uint64_t k_off,
        uint64_t k_cnt,
        uint64_t out_dim,
        const ds4_gpu_tensor *x,
        uint64_t x_elem_off) { unavailable(__func__); return 0; }

int ds4_gpu_model_range_replaced(const void *model_map, uint64_t offset,
                                 uint64_t bytes) { return 0; }

int ds4_gpu_moe_handoff_pack_tensor(ds4_gpu_tensor *packed,
        const ds4_gpu_tensor *ffn_norm,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t n_embd,
        uint32_t n_expert) { unavailable(__func__); return 0; }

int ds4_gpu_output_hc_weights_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *pre,
        const void *model_map,
        uint64_t model_size,
        uint64_t scale_offset,
        uint64_t base_offset,
        uint32_t n_hc,
        float eps) { unavailable(__func__); return 0; }

int ds4_gpu_pack_slot_rows_f32_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *slots,
        uint32_t n_rows,
        uint32_t width,
        uint32_t n_slots,
        uint32_t slot_cap) { unavailable(__func__); return 0; }

int ds4_gpu_preload_q4_expert_tables(const void *model_map, uint64_t model_size,
                                     uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
                                     uint64_t gate_expert_bytes, uint64_t down_expert_bytes,
                                     uint32_t n_total_expert) { unavailable(__func__); return 0; }

int ds4_gpu_pro_q4_expert_table_auto_available(void) { return 0; }

int ds4_gpu_q8_cache_suppressed(void) { return 0; }

int ds4_gpu_register_model_map_no_copy(const void *model_map, uint64_t model_size) { unavailable(__func__); return 0; }

int ds4_gpu_register_support_map(const void *map, uint64_t size, uint64_t bias) { unavailable(__func__); return 0; }

void ds4_gpu_release_dspark_tp_split(void) {  }

int ds4_gpu_repeat_hc_rows_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *rows,
        uint32_t n_tokens,
        uint32_t n_embd,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_repeat_hc_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *row,
        uint32_t n_embd,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_rms_norm_plain_rows_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *x,
        uint32_t n,
        uint32_t rows,
        float eps) { unavailable(__func__); return 0; }

int ds4_gpu_rms_norm_plain_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *x,
        uint32_t n,
        float eps) { unavailable(__func__); return 0; }

int ds4_gpu_rms_norm_weight_rows_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *x,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint32_t n,
        uint32_t rows,
        float eps) { unavailable(__func__); return 0; }

int ds4_gpu_rms_norm_weight_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *x,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint32_t n,
        float eps) { unavailable(__func__); return 0; }

int ds4_gpu_rope_tail_decode_rows_tensor(ds4_gpu_tensor *x,
        const ds4_gpu_attention_decode_row *rows,
        uint32_t n_rows,
        uint32_t n_head,
        uint32_t head_dim,
        uint32_t n_rot,
        uint32_t n_ctx_orig,
        bool inverse,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow) { unavailable(__func__); return 0; }

int ds4_gpu_rope_tail_tensor(ds4_gpu_tensor *x,
        uint32_t n_tok,
        uint32_t n_head,
        uint32_t head_dim,
        uint32_t n_rot,
        uint32_t pos0,
        uint32_t n_ctx_orig,
        bool inverse,
        float freq_base,
        float freq_scale,
        float ext_factor,
        float attn_factor,
        float beta_fast,
        float beta_slow) { unavailable(__func__); return 0; }

int ds4_gpu_routed_moe_batch_owned_tensor(ds4_gpu_tensor *out,
        ds4_gpu_tensor *gate,
        ds4_gpu_tensor *up,
        ds4_gpu_tensor *mid,
        ds4_gpu_tensor *experts,
        const void *model_map,
        uint64_t model_size,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint32_t gate_type,
        uint32_t down_type,
        uint64_t gate_expert_bytes,
        uint64_t gate_row_bytes,
        uint64_t down_expert_bytes,
        uint64_t down_row_bytes,
        uint32_t expert_in_dim,
        uint32_t expert_mid_dim,
        uint32_t out_dim,
        ds4_gpu_tensor *selected,
        ds4_gpu_tensor *weights,
        uint32_t n_total_expert,
        uint32_t n_expert,
        uint32_t resident_expert_base,
        uint32_t resident_expert_count,
        float clamp,
        const ds4_gpu_tensor *x,
        uint32_t layer_index,
        uint32_t n_tokens,
        bool *mid_is_f16) { unavailable(__func__); return 0; }

int ds4_gpu_routed_moe_batch_tensor(ds4_gpu_tensor *out,
        ds4_gpu_tensor *gate,
        ds4_gpu_tensor *up,
        ds4_gpu_tensor *mid,
        ds4_gpu_tensor *experts,
        const void *model_map,
        uint64_t model_size,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint32_t gate_type,
        uint32_t down_type,
        uint64_t gate_expert_bytes,
        uint64_t gate_row_bytes,
        uint64_t down_expert_bytes,
        uint64_t down_row_bytes,
        uint32_t expert_in_dim,
        uint32_t expert_mid_dim,
        uint32_t out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t n_total_expert,
        uint32_t n_expert,
        float clamp,
        const ds4_gpu_tensor *x,
        uint32_t layer_index,
        uint32_t n_tokens,
        bool *mid_is_f16,
        bool force_resident) { unavailable(__func__); return 0; }

int ds4_gpu_routed_moe_one_owned_tensor(ds4_gpu_tensor *out,
        ds4_gpu_tensor *gate,
        ds4_gpu_tensor *up,
        ds4_gpu_tensor *mid,
        ds4_gpu_tensor *experts,
        const void *model_map,
        uint64_t model_size,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint32_t gate_type,
        uint32_t down_type,
        uint64_t gate_expert_bytes,
        uint64_t gate_row_bytes,
        uint64_t down_expert_bytes,
        uint64_t down_row_bytes,
        uint32_t expert_in_dim,
        uint32_t expert_mid_dim,
        uint32_t out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t n_total_expert,
        uint32_t n_expert,
        uint32_t resident_expert_base,
        uint32_t resident_expert_count,
        float clamp,
        const ds4_gpu_tensor *x,
        ds4_gpu_tensor *down_output,
        bool pack_fixed3,
        ds4_gpu_tensor *shared_prequant) { unavailable(__func__); return 0; }

int ds4_gpu_routed_moe_one_tensor(ds4_gpu_tensor *out,
        ds4_gpu_tensor *gate,
        ds4_gpu_tensor *up,
        ds4_gpu_tensor *mid,
        ds4_gpu_tensor *experts,
        const void *model_map,
        uint64_t model_size,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t down_offset,
        uint32_t gate_type,
        uint32_t down_type,
        uint64_t gate_expert_bytes,
        uint64_t gate_row_bytes,
        uint64_t down_expert_bytes,
        uint64_t down_row_bytes,
        uint32_t expert_in_dim,
        uint32_t expert_mid_dim,
        uint32_t out_dim,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights,
        uint32_t n_total_expert,
        uint32_t n_expert,
        float clamp,
        const ds4_gpu_tensor *x,
        const ds4_gpu_tensor *add_in,
        uint32_t layer_index,
        bool force_resident) { unavailable(__func__); return 0; }

int ds4_gpu_routed_moe_owned_packed_combine_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *home_slots,
        const ds4_gpu_tensor *peer_packed,
        const ds4_gpu_tensor *selected,
        uint32_t out_dim,
        uint32_t expert_split) { unavailable(__func__); return 0; }

int ds4_gpu_routed_moe_owned_slots_combine_rows_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *home_slots,
        const ds4_gpu_tensor *peer_slots,
        const ds4_gpu_tensor *selected,
        uint32_t out_dim,
        uint32_t expert_split,
        uint32_t rows) { unavailable(__func__); return 0; }

int ds4_gpu_routed_moe_owned_slots_combine_tensor(ds4_gpu_tensor *out,
        const ds4_gpu_tensor *home_slots,
        const ds4_gpu_tensor *peer_slots,
        const ds4_gpu_tensor *selected,
        uint32_t out_dim,
        uint32_t expert_split) { unavailable(__func__); return 0; }

int ds4_gpu_routed_moe_set_selected_override(const int32_t *selected, uint32_t n_selected) { unavailable(__func__); return 0; }

int ds4_gpu_router_select_batch_tensor(ds4_gpu_tensor *selected,
        ds4_gpu_tensor *weights,
        ds4_gpu_tensor *probs,
        const void *model_map,
        uint64_t model_size,
        uint64_t bias_offset,
        uint64_t hash_offset,
        uint32_t hash_rows,
        uint32_t n_expert_groups,
        uint32_t n_group_used,
        bool has_bias,
        bool hash_mode,
        const ds4_gpu_tensor *logits,
        const ds4_gpu_tensor *tokens,
        uint32_t n_expert,
        uint32_t n_expert_used,
        float expert_weight_scale,
        uint32_t n_tokens) { unavailable(__func__); return 0; }

int ds4_gpu_router_select_batch_visual_tensor(ds4_gpu_tensor *selected,
        ds4_gpu_tensor *weights,
        ds4_gpu_tensor *probs,
        const void *model_map,
        uint64_t model_size,
        uint64_t bias_offset,
        uint64_t hash_offset,
        uint32_t hash_rows,
        bool has_bias,
        bool hash_mode,
        const void *vision_map,
        uint64_t vision_size,
        uint64_t visual_bias_offset,
        const ds4_gpu_tensor *logits,
        const ds4_gpu_tensor *tokens,
        uint32_t vocab_size,
        uint32_t n_expert,
        uint32_t n_expert_used,
        float expert_weight_scale,
        uint32_t n_tokens) { unavailable(__func__); return 0; }

int ds4_gpu_router_select_tensor(ds4_gpu_tensor *selected,
        ds4_gpu_tensor *weights,
        ds4_gpu_tensor *probs,
        const void *model_map,
        uint64_t model_size,
        uint64_t bias_offset,
        uint64_t hash_offset,
        uint32_t hash_rows,
        uint32_t token,
        uint32_t n_expert,
        uint32_t n_expert_used,
        float expert_weight_scale,
        uint32_t n_expert_groups,
        uint32_t n_group_used,
        bool has_bias,
        bool hash_mode,
        const ds4_gpu_tensor *logits) { unavailable(__func__); return 0; }

int ds4_gpu_set_current_device(int logical_tier) { unavailable(__func__); return 0; }

int ds4_gpu_set_current_device_fenced(int logical_tier) { unavailable(__func__); return 0; }

int ds4_gpu_set_decode_fast_attention(int enabled) { unavailable(__func__); return 0; }

int ds4_gpu_set_decode_score_vec4(int enabled) { unavailable(__func__); return 0; }

void ds4_gpu_set_glm_model(bool enabled) {  }

void ds4_gpu_set_glm_streaming_prefill_full_layer(bool enabled) {  }


void ds4_gpu_set_q8_cache_suppressed(int suppressed) {  }

void ds4_gpu_set_quality(bool quality) {  }

void ds4_gpu_set_ssd_streaming(bool enabled) {  }

void ds4_gpu_set_streaming_expert_cache_budget(uint32_t experts) {  }

void ds4_gpu_set_streaming_expert_cache_expert_bytes(uint64_t bytes) {  }

int ds4_gpu_shared_down_hc_expand_add_q8_0_tensor(ds4_gpu_tensor *out_hc,
        ds4_gpu_tensor *shared_out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t in_dim,
        uint64_t out_dim,
        const ds4_gpu_tensor *shared_mid,
        const ds4_gpu_tensor *routed_out,
        const ds4_gpu_tensor *routed_add,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t n_embd,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_shared_down_hc_expand_owned_q8_0_tensor(ds4_gpu_tensor *out_hc,
        ds4_gpu_tensor *shared_out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t in_dim,
        uint64_t out_dim,
        const ds4_gpu_tensor *shared_mid,
        const ds4_gpu_tensor *home_slots,
        const ds4_gpu_tensor *peer_packed,
        const ds4_gpu_tensor *selected,
        uint32_t expert_split,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t n_embd,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_shared_down_hc_expand_q8_0_tensor(ds4_gpu_tensor *out_hc,
        ds4_gpu_tensor *shared_out,
        const void *model_map,
        uint64_t model_size,
        uint64_t weight_offset,
        uint64_t in_dim,
        uint64_t out_dim,
        const ds4_gpu_tensor *shared_mid,
        const ds4_gpu_tensor *routed_out,
        const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split,
        uint32_t n_embd,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_shared_gate_up_swiglu_q8_0_model_view_tensor(ds4_gpu_tensor *gate,
        ds4_gpu_tensor *up,
        ds4_gpu_tensor *mid,
        const void *model_map,
        uint64_t model_size,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t in_dim,
        uint64_t out_dim,
        const ds4_gpu_tensor *x,
        float clamp) { unavailable(__func__); return 0; }

int ds4_gpu_shared_gate_up_swiglu_q8_0_rows_scalar_tensor(ds4_gpu_tensor *gate,
        ds4_gpu_tensor *up,
        ds4_gpu_tensor *mid,
        const void *model_map,
        uint64_t model_size,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t in_dim,
        uint64_t out_dim,
        const ds4_gpu_tensor *x,
        uint64_t n_tok,
        float clamp) { unavailable(__func__); return 0; }

int ds4_gpu_shared_gate_up_swiglu_q8_0_rows_tensor(ds4_gpu_tensor *gate,
        ds4_gpu_tensor *up,
        ds4_gpu_tensor *mid,
        const void *model_map,
        uint64_t model_size,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t in_dim,
        uint64_t out_dim,
        const ds4_gpu_tensor *x,
        uint64_t n_tok,
        float clamp) { unavailable(__func__); return 0; }

int ds4_gpu_shared_gate_up_swiglu_q8_0_tensor(ds4_gpu_tensor *gate,
        ds4_gpu_tensor *up,
        ds4_gpu_tensor *mid,
        const void *model_map,
        uint64_t model_size,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t in_dim,
        uint64_t out_dim,
        const ds4_gpu_tensor *x,
        float clamp) { unavailable(__func__); return 0; }

int ds4_gpu_shared_mid_swiglu_q8_0_decode_exact_tensor(ds4_gpu_tensor *mid,
        const void *model_map,
        uint64_t model_size,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t in_dim,
        uint64_t out_dim,
        const ds4_gpu_tensor *x,
        float clamp,
        const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *prequant,
        uint32_t expert_split,
        bool home_rank) { unavailable(__func__); return 0; }

int ds4_gpu_shared_mid_swiglu_q8_0_tensor(ds4_gpu_tensor *mid,
        const void *model_map,
        uint64_t model_size,
        uint64_t gate_offset,
        uint64_t up_offset,
        uint64_t in_dim,
        uint64_t out_dim,
        const ds4_gpu_tensor *x,
        float clamp) { unavailable(__func__); return 0; }

int ds4_gpu_should_use_managed_kv_cache(uint64_t kv_cache_bytes, uint64_t context_bytes) { return 0; }

int ds4_gpu_side_begin(void) { return 0; }

int ds4_gpu_side_dense_q8_ok(void) { return 0; }

int ds4_gpu_side_end(void) { unavailable(__func__); return 0; }

int ds4_gpu_side_join(void) { unavailable(__func__); return 0; }

int ds4_gpu_signal_selected_readback_ready(uint64_t *event_value) { unavailable(__func__); return 0; }

int ds4_gpu_store_raw_kv_batch_tensor(ds4_gpu_tensor *raw_cache,
        const ds4_gpu_tensor *kv,
        uint32_t raw_cap,
        uint32_t pos0,
        uint32_t n_tokens,
        uint32_t head_dim) { unavailable(__func__); return 0; }

int ds4_gpu_store_raw_kv_tensor(ds4_gpu_tensor *raw_cache,
        const ds4_gpu_tensor *kv,
        uint32_t raw_cap,
        uint32_t row,
        uint32_t head_dim) { unavailable(__func__); return 0; }

int ds4_gpu_stream_expert_cache_begin_selected_load(const ds4_gpu_stream_expert_table *table,
        const int32_t *selected_ids,
        uint32_t n_selected) { unavailable(__func__); return 0; }

uint32_t ds4_gpu_stream_expert_cache_budget_for_expert_size(uint64_t gate_expert_bytes,
        uint64_t down_expert_bytes) { unavailable(__func__); return 0; }

uint32_t ds4_gpu_stream_expert_cache_configured_count(void) { unavailable(__func__); return 0; }

uint32_t ds4_gpu_stream_expert_cache_current_count(void) { unavailable(__func__); return 0; }

int ds4_gpu_stream_expert_cache_prefetch(const ds4_gpu_stream_expert_table *current,
        const ds4_gpu_stream_expert_table *next) { unavailable(__func__); return 0; }

void ds4_gpu_stream_expert_cache_prefetch_finish(bool cancel) { unavailable(__func__); }

int ds4_gpu_stream_expert_cache_prepare_selected_batch(const ds4_gpu_stream_expert_table *table,
        const int32_t *selected_ids,
        uint32_t n_tokens,
        uint32_t n_selected) { unavailable(__func__); return 0; }

void ds4_gpu_stream_expert_cache_reset_route_hotness(void) { unavailable(__func__); }

int ds4_gpu_stream_expert_cache_seed_experts(const ds4_gpu_stream_expert_table *table,
        const int32_t *expert_ids,
        const uint32_t *expert_priorities,
        uint32_t n_experts) { unavailable(__func__); return 0; }

int ds4_gpu_stream_expert_cache_seed_selected(const ds4_gpu_stream_expert_table *table,
        const int32_t *selected_ids,
        uint32_t n_selected) { unavailable(__func__); return 0; }

ds4_gpu_tensor * ds4_gpu_tensor_alloc_managed_on(int tier, uint64_t bytes) { unavailable(__func__); return 0; }

ds4_gpu_tensor * ds4_gpu_tensor_alloc_ptr_on(int tier, uint64_t bytes) { unavailable(__func__); return 0; }

int ds4_gpu_tensor_copy_async(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint64_t bytes) { unavailable(__func__); return 0; }

int ds4_gpu_tensor_copy_spans(const ds4_gpu_copy_span *spans, uint32_t n) { unavailable(__func__); return 0; }

int ds4_gpu_tensor_copy_xdev(ds4_gpu_tensor *dst,
                              const ds4_gpu_tensor *src,
                              uint64_t bytes) { unavailable(__func__); return 0; }

int ds4_gpu_tensor_copy_xdev3(ds4_gpu_tensor *dst0,
                              const ds4_gpu_tensor *src0,
                              uint64_t bytes0,
                              ds4_gpu_tensor *dst1,
                              const ds4_gpu_tensor *src1,
                              uint64_t bytes1,
                              ds4_gpu_tensor *dst2,
                              const ds4_gpu_tensor *src2,
                              uint64_t bytes2) { unavailable(__func__); return 0; }

int ds4_gpu_tensor_copy_xdev3_default_dst(ds4_gpu_tensor *dst0,
        const ds4_gpu_tensor *src0,
        uint64_t bytes0,
        ds4_gpu_tensor *dst1,
        const ds4_gpu_tensor *src1,
        uint64_t bytes1,
        ds4_gpu_tensor *dst2,
        const ds4_gpu_tensor *src2,
        uint64_t bytes2) { unavailable(__func__); return 0; }

int ds4_gpu_tensor_copy_xdev_default(ds4_gpu_tensor *dst,
                                      const ds4_gpu_tensor *src,
                                      uint64_t bytes) { unavailable(__func__); return 0; }

int ds4_gpu_tensor_copy_xdev_ordered(ds4_gpu_tensor *dst,
                                      const ds4_gpu_tensor *src,
                                      uint64_t bytes) { unavailable(__func__); return 0; }

int ds4_gpu_tensor_device(const ds4_gpu_tensor *t) { unavailable(__func__); return 0; }

int ds4_gpu_tensor_wait_xdev(const ds4_gpu_tensor *src, int dst_tier) { unavailable(__func__); return 0; }

int ds4_gpu_tensor_wait_xdev_default(const ds4_gpu_tensor *src, int dst_tier) { unavailable(__func__); return 0; }

uint64_t ds4_gpu_tier_free_vram(int logical_tier) { unavailable(__func__); return 0; }

int ds4_gpu_tp_batch_gate_encode(uint32_t layer, uint32_t rows) { unavailable(__func__); return 0; }

int ds4_gpu_tp_big_gate_encode(uint32_t layer, uint32_t rows,
                              const ds4_gpu_tensor *out_t,
                              ds4_gpu_tensor *in_t, uint64_t bytes) { unavailable(__func__); return 0; }

int ds4_gpu_tp_failed(void) { return 0; }

int ds4_gpu_tp_gate_encode(uint32_t layer, uint32_t gate) { unavailable(__func__); return 0; }

int ds4_gpu_tp_init(uint32_t rank, ds4_gpu_tensor *slab,
                    uint64_t gpu_flags_off, uint64_t out_off, uint64_t vec_bytes,
                    ds4_gpu_tp_exchange_fn fn, void *ud) { unavailable(__func__); return 0; }

void ds4_gpu_tp_keepalive_pause(int paused) { unavailable(__func__); }

void ds4_gpu_tp_set_attn_head_split(int enabled) { unavailable(__func__); }

void ds4_gpu_tp_set_batch_exchange(ds4_gpu_tp_batch_exchange_fn fn) { unavailable(__func__); }

void ds4_gpu_tp_set_big_exchange(ds4_gpu_tp_big_exchange_fn fn) { unavailable(__func__); }

void ds4_gpu_tp_shutdown(void) {  }

ds4_gpu_tensor * ds4_gpu_tp_slab_alloc(uint64_t bytes) { unavailable(__func__); return 0; }

void ds4_gpu_tp_suspend_expert_sharding(int suspend) { unavailable(__func__); }

int ds4_gpu_wait_selected_readback_ready(uint64_t event_value, const char *label) { unavailable(__func__); return 0; }

int ds4_gpu_args_probe_auto_cuda(const int *device_filter, int filter_count, ds4_gpu_config *out, size_t safety_margin_bytes, char *errbuf, size_t errbuflen) {
    (void)out; (void)device_filter; (void)filter_count; (void)safety_margin_bytes;
    snprintf(errbuf, errbuflen, "--gpu-vram auto is CUDA-only; Vulkan uses the device heap");
    return 1;
}

int ds4_gpu_parallel_ffn_start_bf16(
        ds4_gpu_tensor *gate, ds4_gpu_tensor *up, ds4_gpu_tensor *mid,
        ds4_gpu_tensor *shared_out, const void *model_map, uint64_t model_size,
        uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
        uint32_t model_dim, uint32_t shared_dim, const ds4_gpu_tensor *x,
        float clamp) { unavailable(__func__); return 0; }

int ds4_gpu_parallel_ffn_start_bf16_kslice(
        ds4_gpu_tensor *gate, ds4_gpu_tensor *up, ds4_gpu_tensor *mid,
        ds4_gpu_tensor *shared_out, const void *model_map, uint64_t model_size,
        uint64_t gate_offset, uint64_t up_offset, uint64_t down_offset,
        uint32_t model_dim, uint32_t shared_dim, uint32_t shared_lane_offset,
        uint32_t shared_lane_count, const ds4_gpu_tensor *x,
        float clamp) { unavailable(__func__); return 0; }

void ds4_gpu_tp_full_expert_bind(int on) { unavailable(__func__); }

int ds4_gpu_matmul_q8_0_kslice_bf16in_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint64_t full_in_dim, uint64_t k_off,
        uint64_t k_cnt, uint64_t out_dim,
        const ds4_gpu_tensor *x) { unavailable(__func__); return 0; }

int ds4_gpu_matmul_e4m3_bf16_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *codes,
                                    const ds4_gpu_tensor *scales, uint64_t in_dim, uint64_t out_dim,
                                    const ds4_gpu_tensor *x) { unavailable(__func__); return 0; }

int ds4_gpu_matmul_bf16_weights_tensor(ds4_gpu_tensor *out, const ds4_gpu_tensor *weights,
                                       uint64_t in_dim, uint64_t out_dim,
                                       const ds4_gpu_tensor *x) { unavailable(__func__); return 0; }

int ds4_gpu_matmul_f32_plan_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
        const ds4_gpu_tensor *x, uint64_t n_tok,
        uint64_t plan_tok) { unavailable(__func__); return 0; }

int ds4_gpu_rms_norm_weight_bf16_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *x, const void *model_map,
        uint64_t model_size, uint64_t weight_offset, uint32_t n,
        float eps) { unavailable(__func__); return 0; }

int ds4_gpu_matmul_q8_0_bf16_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
        const ds4_gpu_tensor *x, uint64_t n_tok) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_indexer_score_blocks(ds4_gpu_tensor *scores, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights, const ds4_gpu_tensor *keys,
        const ds4_gpu_tensor *blocks, uint32_t visible_rows,
        uint32_t block_count) { unavailable(__func__); return 0; }

int ds4_gpu_glm_attention_indexed_decode_exact_typed_tensor(
        ds4_gpu_tensor *heads, ds4_gpu_tensor *scores, ds4_gpu_tensor *lora,
        ds4_gpu_tensor *denom, const ds4_gpu_tensor *qk_low,
        const ds4_gpu_tensor *kv_lora_cache, const void *model_map,
        uint64_t model_size, uint64_t value_weight_offset,
        uint32_t value_weight_type, const ds4_gpu_tensor *selected,
        uint32_t n_selected, uint32_t cache_cap, bool cache_f16,
        uint32_t n_head, uint32_t kv_lora_dim, uint32_t qk_nope,
        uint32_t qk_rope, uint32_t value_dim) { unavailable(__func__); return 0; }

int ds4_gpu_hc_weighted_sum_bf16_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *weights, uint32_t n_embd,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_matmul_q8_0_bf16io_tensor(
        ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
        uint64_t weight_offset, uint64_t in_dim, uint64_t out_dim,
        ds4_gpu_tensor *x, uint64_t n_tok) { unavailable(__func__); return 0; }

int ds4_gpu_hc_expand_split_add_bf16_tensor(
        ds4_gpu_tensor *out_hc, const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *block_add, const ds4_gpu_tensor *residual_hc,
        const ds4_gpu_tensor *split, uint32_t n_embd,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_hc_expand_split_bf16_tensor(
        ds4_gpu_tensor *out_hc, const ds4_gpu_tensor *block_out,
        const ds4_gpu_tensor *residual_hc, const ds4_gpu_tensor *split,
        uint32_t n_embd, uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_qwen4_moe_down_reduce_tensor(
        ds4_gpu_tensor *out, const ds4_gpu_tensor *mid, const ds4_gpu_tensor *selected,
        const ds4_gpu_tensor *weights, const ds4_gpu_tensor *shared_gate, ds4_gpu_tensor *R,
        const ds4_gpu_tensor *inj, const void *model_map, uint64_t model_size, uint64_t down_offset,
        uint32_t weight_type, uint32_t n_total_expert, uint32_t n_slots, uint32_t ff_dim, uint32_t out_dim,
        uint64_t shared_down_offset, uint32_t shared_type,
        uint32_t n_hc) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_router_one(ds4_gpu_tensor *selected, ds4_gpu_tensor *weights,
                             ds4_gpu_tensor *probs, const ds4_gpu_tensor *logits,
                             const void *model_map, uint64_t model_size, uint64_t bias_offset,
                             uint32_t n_expert, uint32_t top_k,
                             float scale) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_router_rows(ds4_gpu_tensor *selected, ds4_gpu_tensor *weights,
                              ds4_gpu_tensor *probs, const ds4_gpu_tensor *logits,
                              const void *model_map, uint64_t model_size, uint64_t bias_offset,
                              uint32_t n_expert, uint32_t top_k, float scale,
                              uint32_t rows) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_matmul_f32_rows(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                  uint64_t weight_offset, uint32_t in_dim, uint32_t out_dim,
                                  const ds4_gpu_tensor *x,
                                  uint32_t rows) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_rope_bf16(ds4_gpu_tensor *x, uint32_t width, uint32_t heads,
                            uint32_t rows, uint32_t start, bool compressed,
                            bool inverse) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_candidate_topk_batch(ds4_gpu_tensor *selected,
                                      const ds4_gpu_tensor *blocks,
                                      uint32_t width, uint32_t rows,
                                      uint32_t start) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_candidate_mask_batch(ds4_gpu_tensor *mask,
                                      const ds4_gpu_tensor *selected,
                                      uint32_t width, uint32_t rows,
                                      uint32_t mask_stride) { unavailable(__func__); return 0; }

#ifndef __APPLE__
int ds4_gpu_dsv41_indexer_scores_masked_one(ds4_gpu_tensor *scores,
        const ds4_gpu_tensor *q, const ds4_gpu_tensor *weights, const ds4_gpu_tensor *keys,
        const ds4_gpu_tensor *block_mask, uint32_t width) { unavailable(__func__); return 0; }
#endif

int ds4_gpu_dsv41_indexer_score_one_tensor(ds4_gpu_tensor *scores,
                                           const ds4_gpu_tensor *q,
                                           const ds4_gpu_tensor *weights,
                                           const ds4_gpu_tensor *indexer_key_cache,
                                           uint32_t n_rows, uint32_t n_head,
                                           uint32_t head_dim, float scale,
                                           bool cache_f16) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_index_keys_bf16(ds4_gpu_tensor *view, const ds4_gpu_tensor *cache,
        uint32_t first, uint32_t rows, ds4_gpu_tensor *flag) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_indexer_score_row(ds4_gpu_tensor *scores, const ds4_gpu_tensor *q,
        const ds4_gpu_tensor *weights, const ds4_gpu_tensor *cache,
        const ds4_gpu_tensor *view, uint32_t rows) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_indexer_candidates_tensor(ds4_gpu_tensor *selected, ds4_gpu_tensor *scores,
                                           ds4_gpu_tensor *list, const ds4_gpu_tensor *q,
                                           const ds4_gpu_tensor *weights, const ds4_gpu_tensor *keys,
                                           const ds4_gpu_tensor *block_mask, uint32_t n_comp,
                                           float scale, uint32_t top_k,
                                           int list_ready) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_indexer_topk_tensor(ds4_gpu_tensor *selected,
                                      const ds4_gpu_tensor *scores,
                                      uint32_t n_comp, uint32_t n_tokens,
                                      uint32_t top_k) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_indexer_all_batch(ds4_gpu_tensor *selected, uint32_t rows,
                                   uint32_t start, uint32_t ratio) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_hc_project(ds4_gpu_tensor *mix, const ds4_gpu_tensor *residual,
                             const void *model_map, uint64_t model_size, uint64_t fn_offset,
                             uint32_t n, uint32_t mix_dim,
                             float eps) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_hc_block_input_rows(ds4_gpu_tensor *mix, ds4_gpu_tensor *x, ds4_gpu_tensor *norm,
                                      ds4_gpu_tensor *split, const ds4_gpu_tensor *stream,
                                      const ds4_gpu_tensor *pre, const void *model_map, uint64_t model_size,
                                      uint64_t fn_offset, uint64_t scale_offset, uint64_t base_offset,
                                      uint64_t norm_offset, uint32_t n, uint32_t mix_dim, uint32_t n_embd,
                                      uint32_t n_hc, uint32_t sinkhorn_iters, float hc_eps, float norm_eps,
                                      uint32_t rows,
                                      uint32_t pre_stride) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_hc_input(ds4_gpu_tensor *x, ds4_gpu_tensor *norm, ds4_gpu_tensor *split,
                           const ds4_gpu_tensor *mix, const ds4_gpu_tensor *residual,
                           const ds4_gpu_tensor *pre, const void *model_map, uint64_t model_size,
                           uint64_t scale_offset, uint64_t base_offset, uint64_t norm_offset,
                           uint32_t n_embd, uint32_t n_hc, uint32_t sinkhorn_iters,
                           float hc_eps, float norm_eps) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_project_pair_q8(ds4_gpu_tensor *out_a, ds4_gpu_tensor *out_b,
                                  const void *model_map, uint64_t model_size,
                                  uint64_t offset_a, uint64_t offset_b, uint32_t in_dim,
                                  uint32_t out_a_dim, uint32_t out_b_dim,
                                  const ds4_gpu_tensor *x) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_shared_swiglu(ds4_gpu_tensor *mid, ds4_gpu_tensor *gate, ds4_gpu_tensor *up,
                                const void *model_map, uint64_t model_size, uint64_t gate_offset,
                                uint64_t up_offset, uint32_t in_dim, uint32_t out_dim,
                                const ds4_gpu_tensor *x, float clamp,
                                uint32_t rows) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_rope_quantize(const ds4_gpu_tensor *x, ds4_gpu_tensor *dst, uint64_t dst_offset,
                                uint32_t width, uint32_t start, bool compressed,
                                ds4_v41_activation_format format) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_project_f16_bf16(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                                   uint64_t weight_offset, uint32_t in_dim, uint32_t out_dim,
                                   const ds4_gpu_tensor *x) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_attention_decode(ds4_gpu_tensor *heads, const void *model_map, uint64_t model_size,
                                   uint64_t sinks_offset, const ds4_gpu_tensor *q,
                                   const ds4_gpu_tensor *raw_kv, uint32_t n_raw, uint32_t raw_cap,
                                   uint32_t raw_start, const ds4_gpu_tensor *comp_cache,
                                   const ds4_gpu_tensor *ids, ds4_gpu_tensor *selected,
                                   uint32_t n_comp, uint32_t attended, uint32_t n_head,
                                   uint32_t head_dim) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_deferred_collapse(ds4_gpu_tensor *x, ds4_gpu_tensor *norm,
        const ds4_gpu_tensor *residual, const ds4_gpu_tensor *pre,
        const void *model_map, uint64_t model_size, uint64_t norm_offset,
        float eps) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_query_deferred_hc(ds4_gpu_tensor *q, ds4_gpu_tensor *mix, ds4_gpu_tensor *split,
        const ds4_gpu_tensor *qr, const ds4_gpu_tensor *residual,
        const void *model_map, uint64_t model_size, uint64_t q_offset, uint64_t fn_offset,
        uint64_t scale_offset, uint64_t base_offset, uint32_t pos, bool compressed,
        uint32_t iters, float hc_eps, float norm_eps, ds4_gpu_tensor *x, ds4_gpu_tensor *norm,
        const ds4_gpu_tensor *pre, uint64_t norm_offset,
        const ds4_gpu_tensor *kv, ds4_gpu_tensor *cache,
        uint64_t cache_offset) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_project_q(ds4_gpu_tensor *out, const void *model_map, uint64_t model_size,
                            uint64_t weight_offset, uint32_t in_dim, uint32_t out_dim,
                            const ds4_gpu_tensor *x, uint32_t pos,
                            bool compressed) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_matmul_expand_rows(ds4_gpu_tensor *out_hc, const void *model_map, uint64_t model_size,
                                     uint64_t weight_offset, uint32_t in_dim, uint32_t out_dim,
                                     const ds4_gpu_tensor *x, const ds4_gpu_tensor *add,
                                     const ds4_gpu_tensor *residual_hc, const ds4_gpu_tensor *split,
                                     uint32_t n_hc, uint32_t rows) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_attention_low(ds4_gpu_tensor *low, const void *model_map, uint64_t model_size,
                                uint64_t out_a_offset, uint32_t group_dim, uint32_t rank,
                                uint32_t n_groups, ds4_gpu_tensor *heads, uint32_t pos,
                                bool compressed) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_rope_coeff_table(ds4_gpu_tensor *tab,
                                   uint32_t pos) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_rope_quantize_heads_tab(ds4_gpu_tensor *x, uint32_t width, uint32_t heads,
                                          uint32_t start, bool compressed,
                                          ds4_v41_activation_format format,
                                          const ds4_gpu_tensor *tab) { unavailable(__func__); return 0; }

void ds4_gpu_dsv41_heads_once_arm(const ds4_gpu_tensor *tab,
                                  bool compressed) { unavailable(__func__); }

int ds4_gpu_dsv41_heads_once_take(void) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_attention_low_plain(ds4_gpu_tensor *low, const void *model_map, uint64_t model_size,
                                      uint64_t out_a_offset, uint32_t group_dim, uint32_t rank,
                                      uint32_t n_groups,
                                      const ds4_gpu_tensor *heads) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_flash_attn_reduce_check(ds4_gpu_tensor *heads, const ds4_gpu_tensor *tmp,
                                          uint32_t nrows, int transform, const ds4_gpu_tensor *tab,
                                          bool compressed) { unavailable(__func__); return 0; }

int ds4_gpu_dsv41_norm_pair_rows(ds4_gpu_tensor *out0, const ds4_gpu_tensor *x0,
                                 uint64_t weight0_offset, uint32_t n0,
                                 ds4_gpu_tensor *out1, const ds4_gpu_tensor *x1,
                                 uint64_t weight1_offset, uint32_t n1,
                                 const void *model_map, uint64_t model_size, float eps,
                                 uint32_t rows) { unavailable(__func__); return 0; }
