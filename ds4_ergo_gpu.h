#ifndef DS4_ERGO_GPU_H
#define DS4_ERGO_GPU_H
#include <stdint.h>
#ifndef DS4_GPU_TENSOR_DEFINED
#define DS4_GPU_TENSOR_DEFINED
typedef struct ds4_gpu_tensor ds4_gpu_tensor;
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* GPU selection is thread-local on CUDA and HIP. The server may allocate a
 * session and execute it on different threads. */
int ds4_gpu_ergo_bind_device(int device);

/* BF16 resident and Q2 staged expert matrices are row-major. Accumulate in
 * F32. Branch rounding takes place between projections, never in the dot. */
int ds4_gpu_ergo_project(ds4_gpu_tensor *out, const ds4_gpu_tensor *weight, const ds4_gpu_tensor *input,
                         uint32_t type, uint32_t width, uint32_t rows, uint32_t batch);
int ds4_gpu_ergo_project_relu2(ds4_gpu_tensor *out, const ds4_gpu_tensor *weight,
                               const ds4_gpu_tensor *input, uint32_t type, uint32_t width,
                               uint32_t rows, uint32_t batch);
enum { DS4_ERGO_MULTI_MAX = 8 };
int ds4_gpu_ergo_project_multi_b1(ds4_gpu_tensor *const *outs, const ds4_gpu_tensor *const *weights,
                                  const ds4_gpu_tensor *const *inputs, uint32_t count,
                                  uint32_t type, uint32_t width, uint32_t rows, int relu2,
                                  int shared_input);
void *ds4_gpu_ergo_host_alloc(uint64_t bytes);
void ds4_gpu_ergo_host_free(void *ptr);
int ds4_gpu_ergo_tensor_write_async(ds4_gpu_tensor *dst, uint64_t offset,
                                    const void *src, uint64_t bytes);
/* Each subgroup owns a row. The graph supplies valid buffer spans and indices.
 * For ROUTE, map[2*r:2*r+2] contains the source token and destination slot. */
enum ds4_ergo_op { ERGO_NORM, ERGO_MIX, ERGO_RELU2, ERGO_GATHER, ERGO_ROUTE, ERGO_SUM, ERGO_PREP, ERGO_ATTN };
typedef struct {
    uint32_t op, dim, rows, heads, kv_heads, head_dim, pos, cap, window, used, expert;
    float eps, theta;
    uint32_t kv_dtype; /* 0 = F32, 1 = BF16, 2 = FP8_E4M3 */
} ds4_ergo_args;

int ds4_gpu_ergo_rows(const ds4_ergo_args *args, ds4_gpu_tensor *out, ds4_gpu_tensor *aux,
                      const ds4_gpu_tensor *x, const ds4_gpu_tensor *w, const ds4_gpu_tensor *v,
                      const ds4_gpu_tensor *map);
int ds4_gpu_ergo_mix_norm(ds4_gpu_tensor *state, ds4_gpu_tensor *norm_out, const ds4_gpu_tensor *branch,
                          const ds4_gpu_tensor *w_post, const ds4_gpu_tensor *w_res,
                          const ds4_gpu_tensor *w_next_norm, uint32_t dim, uint32_t rows, float eps);
int ds4_gpu_ergo_route_batch_b1(ds4_gpu_tensor *routes, const ds4_gpu_tensor *w_expn,
                                const ds4_gpu_tensor *prob, const ds4_gpu_tensor *route_exps,
                                uint32_t dim, uint32_t used, float eps);
int ds4_gpu_ergo_sum_mix_norm_b1(ds4_gpu_tensor *state, ds4_gpu_tensor *norm_out,
                                 const ds4_gpu_tensor *routes, const ds4_gpu_tensor *shared,
                                 const ds4_gpu_tensor *w_post, const ds4_gpu_tensor *w_res,
                                 const ds4_gpu_tensor *w_next_norm, uint32_t dim, uint32_t used,
                                 float eps);
int ds4_gpu_ergo_read_async(const ds4_gpu_tensor *src, uint64_t offset, void *dst, uint64_t bytes);
int ds4_gpu_ergo_read_async2(const ds4_gpu_tensor *src1, uint64_t off1, void *dst1, uint64_t bytes1,
                             const ds4_gpu_tensor *src2, uint64_t off2, void *dst2, uint64_t bytes2);
int ds4_gpu_ergo_read_sync(void);

typedef struct ds4_ergo_uploader ds4_ergo_uploader;
ds4_ergo_uploader *ds4_gpu_ergo_uploader_create(int device, uint64_t staging_bytes);
void ds4_gpu_ergo_uploader_free(ds4_ergo_uploader *u);
void *ds4_gpu_ergo_uploader_buf(ds4_ergo_uploader *u);
uint64_t ds4_gpu_ergo_uploader_cap(const ds4_ergo_uploader *u);
int ds4_gpu_ergo_uploader_copy(ds4_ergo_uploader *u, ds4_gpu_tensor *dst, uint64_t dst_offset,
                               uint64_t bytes);
void *ds4_gpu_ergo_uploader_buf_slot(ds4_ergo_uploader *u, unsigned slot); /* slot 0 or 1 */
int ds4_gpu_ergo_uploader_queue(ds4_ergo_uploader *u, unsigned slot, ds4_gpu_tensor *dst,
                                uint64_t dst_offset, uint64_t bytes);
int ds4_gpu_ergo_uploader_sync(ds4_ergo_uploader *u);

typedef struct ds4_ergo_dma ds4_ergo_dma;
enum { DS4_ERGO_DMA_EVENTS = 32 };

void *ds4_gpu_ergo_host_alloc_raw(uint64_t bytes);
int ds4_gpu_ergo_uploader_copy_from(ds4_ergo_uploader *u, ds4_gpu_tensor *dst, uint64_t dst_offset,
                                    const void *pinned_src, uint64_t bytes);

ds4_ergo_dma *ds4_gpu_ergo_dma_create(int device);
void ds4_gpu_ergo_dma_free(ds4_ergo_dma *dma);
int ds4_gpu_ergo_dma_enqueue_pair(ds4_ergo_dma *dma, uint32_t event_idx,
                                  ds4_gpu_tensor *up_dst, const void *up_src, uint64_t up_bytes,
                                  ds4_gpu_tensor *down_dst, const void *down_src, uint64_t down_bytes);
int ds4_gpu_ergo_dma_enqueue_one(ds4_ergo_dma *dma, uint32_t event_idx,
                                 ds4_gpu_tensor *dst, const void *src, uint64_t bytes);
int ds4_gpu_ergo_dma_record_compute_guard(ds4_ergo_dma *dma, uint32_t buf_idx);
int ds4_gpu_ergo_dma_wait_compute_guard(ds4_ergo_dma *dma, uint32_t buf_idx);
int ds4_gpu_ergo_dma_wait_event(ds4_ergo_dma *dma, uint32_t event_idx);
int ds4_gpu_ergo_dma_sync(ds4_ergo_dma *dma);
int ds4_gpu_ergo_dma_copy_d2d_pair(ds4_gpu_tensor *up_dst, const ds4_gpu_tensor *up_src, uint64_t up_bytes,
                                   ds4_gpu_tensor *down_dst, const ds4_gpu_tensor *down_src, uint64_t down_bytes);

typedef struct ds4_ergo_router_ctx ds4_ergo_router_ctx;
ds4_ergo_router_ctx *ds4_gpu_ergo_router_create(int device, uint32_t total_pinned,
                                                ds4_gpu_tensor *const *pinned_up,
                                                ds4_gpu_tensor *const *pinned_down,
                                                ds4_gpu_tensor *const *mid_views,
                                                ds4_gpu_tensor *const *route_views,
                                                const ds4_gpu_tensor *norm_tensor);
void ds4_gpu_ergo_router_free(ds4_ergo_router_ctx *ctx);
int ds4_gpu_ergo_router_topk_b1(ds4_ergo_router_ctx *ctx,
                                const ds4_gpu_tensor *scores, const ds4_gpu_tensor *bias,
                                ds4_gpu_tensor *prob_out, ds4_gpu_tensor *route_exps_out,
                                uint32_t n_experts, uint32_t used, float weight_scale,
                                const ds4_gpu_tensor *spec_scores, const ds4_gpu_tensor *spec_bias,
                                uint32_t spec_n_experts, uint32_t spec_k,
                                int signal_host, uint64_t *seq_out);
int ds4_gpu_ergo_router_wait_mapped(ds4_ergo_router_ctx *ctx, uint64_t seq,
                                    uint32_t *top8_out, uint32_t *spec_top8_out, uint32_t spec_k);
int ds4_gpu_ergo_pinned_multi_b1(ds4_ergo_router_ctx *ctx, uint32_t expert_base,
                                 const ds4_gpu_tensor *route_exps,
                                 uint32_t up_type, uint32_t down_type,
                                 uint32_t dim, uint32_t ff_dim, uint32_t count,
                                 uint32_t hadamard_block_size);

typedef enum {
    DS4_ERGO_PROF_ATTN_QKV = 0,
    DS4_ERGO_PROF_ATTN_PREP_FLASH,
    DS4_ERGO_PROF_ATTN_O_MIX,
    DS4_ERGO_PROF_ROUTER_PROJ,
    DS4_ERGO_PROF_SHARED,
    DS4_ERGO_PROF_HIT_UP,
    DS4_ERGO_PROF_HIT_DOWN,
    DS4_ERGO_PROF_DMA_WAIT,
    DS4_ERGO_PROF_D2D_PROMOTE,
    DS4_ERGO_PROF_MISS_UP,
    DS4_ERGO_PROF_MISS_DOWN,
    DS4_ERGO_PROF_ROUTE_SUM_MIX,
    DS4_ERGO_PROF_LM_HEAD,
    DS4_ERGO_PROF_NUM_BUCKETS
} ds4_ergo_prof_bucket;

typedef struct ds4_ergo_prof ds4_ergo_prof;
ds4_ergo_prof *ds4_gpu_ergo_prof_create(int device);
void ds4_gpu_ergo_prof_free(ds4_ergo_prof *p);
void ds4_gpu_ergo_prof_begin_token(ds4_ergo_prof *p);
int ds4_gpu_ergo_prof_mark(ds4_ergo_prof *p);
int ds4_gpu_ergo_prof_span(ds4_ergo_prof *p, int bucket, int start_mark);
void ds4_gpu_ergo_prof_end_token(ds4_ergo_prof *p, double *buckets_ms, int num_buckets);

int ds4_gpu_ergo_compute_sync(void);
void ds4_gpu_ergo_shared_fork(void);
void ds4_gpu_ergo_shared_end(void);
void ds4_gpu_ergo_shared_join(void);
void ds4_gpu_ergo_shared_cleanup(void);

typedef struct ds4_ergo_graph_exec ds4_ergo_graph_exec;
int ds4_gpu_ergo_graph_begin_capture(int device);
ds4_ergo_graph_exec *ds4_gpu_ergo_graph_end_capture(int device);
int ds4_gpu_ergo_graph_launch(ds4_ergo_graph_exec *g);
void ds4_gpu_ergo_graph_free(ds4_ergo_graph_exec *g);
int ds4_gpu_ergo_write_u32_async(ds4_gpu_tensor *dst, uint32_t val);
int ds4_gpu_ergo_prep_attn_b1_dpos(const ds4_ergo_args *p_prep, ds4_gpu_tensor *q, ds4_gpu_tensor *kv,
                                   const ds4_gpu_tensor *qkv, const ds4_gpu_tensor *qn,
                                   const ds4_gpu_tensor *kn, const ds4_gpu_tensor *rope,
                                   const ds4_gpu_tensor *d_pos, ds4_gpu_tensor *attn_out,
                                   ds4_gpu_tensor *attn_scratch, uint32_t fixed_splits);
int ds4_gpu_ergo_fwht128_f32(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint32_t n_elems);
#ifdef __cplusplus
}
#endif
#endif
