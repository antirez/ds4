/* Native Ergo graph shared by Metal, CUDA and ROCm. Only the resident tensors
 * are copied to the accelerator. The two routed matrices come from explicit
 * pread calls into host-accessible GPU buffers owned by the expert cache. */
#include "ds4_ergo_gpu.h"
enum ergo_weight {
    E_AN,
    E_QKV,
    E_QN,
    E_KN,
    E_O,
    E_AP,
    E_AR,
    E_FN,
    E_FP,
    E_FR,
    E_UP,
    E_DOWN,
    E_ROUTER,
    E_BIAS,
    E_EXPN,
    E_SHARED,
    E_UPX,
    E_DOWNX,
    E_WEIGHT_COUNT
};
typedef struct {
    ds4_gpu_tensor *w[E_WEIGHT_COUNT];
    uint32_t wtype[E_WEIGHT_COUNT];
    const ds4_tensor *up, *down;
    const float *bias;
    uint32_t n_experts, expert_base;
    uint32_t up_type, down_type;
    uint64_t up_bytes, down_bytes;
} ergo_layer;
typedef struct ergo_model {
    pthread_mutex_t budget_lock;
    ergo_layer *layers;
    ds4_gpu_tensor *output, *norm;
    const ds4_tensor *embedding;
    uint32_t shared, total_experts;
    uint32_t emb_type, output_type;
    bool dense_resident;
    uint64_t budget, resident, emb_row_bytes;
    uint64_t max_up_bytes, max_down_bytes, total_expert_bytes;
} ergo_model;
typedef struct {
    ds4_gpu_tensor *up, *down;
    void *up_ptr, *down_ptr;
    uint64_t age;
    int key;
    int32_t lru_prev, lru_next;
    uint8_t slru_seg; /* 0 = probation, 1 = protected */
} ergo_slot;
typedef struct {
    void *up, *down;
    uint64_t age;
    int key;
    uint8_t ref;
} ergo_host_slot;
typedef struct {
    unsigned j;
    uint32_t ev;
    const ergo_slot *wslot;
    unsigned e;
    int32_t promote_l1_slot;
    bool is_demand;
    const void *h_up_src;
    const void *h_down_src;
} ergo_dma_item;
/* A normal miss reads one pair. Layer prefill partitions contiguous pairs
 * between the same readers without another copy or another worker pool. */
typedef struct {
    uint64_t up_off, down_off;
    uint64_t up_bytes, down_bytes;
    void *up_ptr, *down_ptr;
    void *host_dst;
    const void *host_up_src, *host_down_src;
    void *host_up_dst, *host_down_dst;
    ds4_gpu_tensor *up_tensor, *down_tensor;
    uint64_t up_dst_off, down_dst_off;
    uint32_t pairs, index;
} ergo_job;
enum { ERGO_IO_WORKERS = 16 };
typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t work, finished;
    pthread_t workers[ERGO_IO_WORKERS];
    int started, fd, direct_fd, device_id;
    const uint8_t *map;
    uint64_t map_size;
    bool use_direct, direct_decode, direct_failed, use_device;
    uint64_t direct_bytes;
    bool stop, error, striped;
    ergo_job *jobs;
    uint32_t *done, *miss_rem, head, end, completed, miss_count;
    ergo_slot *slots;
} ergo_io;
static inline bool ergo_env_on(const char *name) {
    const char *v = getenv(name);
    return !(v && v[0] == '0' && v[1] == '\0');
}

typedef struct ergo_session {
    ergo_model *m;
    ds4_gpu_tensor **kv;
    ds4_gpu_tensor *rope, *state, *norm, *norm_had, *qkv, *q, *attn, *branch, *mid, *shared,
        *sh_mid, *sh_branch, *expert_x, *expert_y;
    ds4_gpu_tensor *routes, *map, *scores, *prob, *head;
    ds4_gpu_tensor *map_row_views[64];
    ds4_gpu_tensor *routes_row_views[64];
    ds4_gpu_tensor *mid_row_views[DS4_ERGO_MULTI_MAX];
    ds4_gpu_tensor *route_exps;
    ds4_gpu_tensor *slot_up_slab, *slot_down_slab;
    ergo_io io;
    ergo_slot banks[2]; /* Last 2*n cache entries are views when allocated. */
    uint32_t batch, nslots, pinned_slots, ctx, kv_dtype;
    uint32_t tier0_begin, tier0_end, tier1_begin, tier1_end;
    uint32_t planned_pin_layers, planned_pin_slots, planned_pin_count;
    uint32_t planned_pin_order[DS4_MAX_LAYER];
    int32_t pinned_layer_base[DS4_MAX_LAYER];
    uint64_t small_up, small_down;
    bool two_tier;
    int32_t prob_head[2], prob_tail[2], prot_head[2], prot_tail[2];
    uint32_t prot_count[2], prot_limit[2];
    bool use_slru;
    bool failed, all_resident, disable_reuse_gating;
    float reuse_gating_alpha;
    uint64_t reserved;
    int *directory, *map_host, *router_ids;
    uint32_t *router_cursor, *route_exps_host;
    float *scores_host, *prob_host, *emb_host, *rope_host;
    uint8_t *emb_raw;
    const uint8_t *emb_map;
    uint64_t emb_map_size;
    uint32_t *last_experts, *last_count;
    uint32_t *pf_issued_layer, *pf_hits_layer;
    bool pf_active;
    unsigned pf_count, pf_layer;
    uint32_t pf_slots[64], pf_keys[64];
    uint64_t epoch, read_bytes, hits, misses, staged_reads, staged_used;
    uint64_t prefetch_issued, prefetch_hits;
    ds4_ergo_dma *dma;
    void **host_slabs;
    uint32_t host_nslabs, host_slab_cap;
    ergo_host_slot *host_slots;
    int *host_directory;
    uint32_t host_nslots;
    uint32_t host_t0_begin, host_t0_end, host_t1_begin, host_t1_end;
    uint32_t host_clock[2];
    uint64_t host_cache_bytes, host_hits, host_misses;
    int32_t miss_host_slot[1024];
    uint32_t miss_host_key[1024];
    ds4_gpu_tensor *scratch_up_slab, *scratch_down_slab;
    ds4_gpu_tensor *scratch_t1_up_slab, *scratch_t1_down_slab;
    ergo_slot spec_scratch[2][4];
    ergo_slot spec_scratch_t1[2][4];
    uint8_t spec_tier[2];
    ds4_gpu_tensor *spec_norm, *spec_scores;
    float *spec_scores_host;
    uint32_t spec_layer[2];
    uint32_t spec_count[2];
    uint32_t spec_keys[2][4];
    uint64_t spec_hits, spec_issued;
    uint32_t spec_k, spec_max_dma;
    ds4_ergo_router_ctx *router_ctx;
    uint64_t router_seq;
    uint32_t router_top8[8];
    uint32_t router_spec_top8[8];
    bool opt_zero_copy_spec, opt_split_dma, opt_gpu_router, opt_emb_mmap, opt_cuda_graph,
        opt_batch_misses, opt_shared_overlap;
    ds4_ergo_graph_exec **pinned_graphs;
    bool *pinned_graph_fused_tail;
    bool *pinned_graph_norm_ready;
    uint32_t pinned_graph_count;
    ds4_gpu_tensor *d_pos;
    ds4_gpu_tensor *attn_scratch;
    ds4_ergo_prof *prof;
    bool prof_enabled;
    bool prof_active;
    int prof_expert_kind;
    uint32_t prof_every;
    uint64_t prof_decode_seen;
    uint64_t prof_tokens_profiled;
    uint64_t prof_last_printed_tokens;
    double prof_total_ms;
    double prof_emb_rope_ms;
    double prof_router_d2h_sync_ms;
    double prof_router_cpu_h2d_ms;
    double prof_final_fence_ms;
    double prof_buckets_ms[DS4_ERGO_PROF_NUM_BUCKETS];
    uint64_t prof_l1_hits_start, prof_l1_misses_start;
    uint64_t prof_l2_hits_start, prof_spec_hits_start, prof_spec_issued_start;
    uint64_t prof_l1_hits_acc, prof_l1_misses_acc;
    uint64_t prof_l2_hits_acc, prof_spec_hits_acc, prof_spec_issued_acc;
    uint64_t prof_pcie_bytes;
    uint64_t prof_d2d_bytes;
    uint64_t prof_cpu_syncs;
} ergo_session;

static bool ergo_read(int fd, uint64_t off, uint64_t bytes, void *target) {
    char *p = target;
    while (bytes) {
        size_t chunk = (size_t)(bytes < (16u << 20) ? bytes : (16u << 20));
        ssize_t got = pread(fd, p, chunk, (off_t)off);
        if (got < 0 && errno == EINTR)
            continue;
        if (got <= 0)
            return false;
        p += got;
        off += (uint64_t)got;
        bytes -= (uint64_t)got;
    }
    return true;
}

/* Keep macOS file reads in ordinary pageable memory. Each SSD worker
 * reuses one bounded buffer, then publishes the completed Metal allocation.
 * The resident weights are copied once before inference starts. */
/* A complete routed projection fits in one buffered read on the production model. */
enum { ERGO_FILE_BUFFER = 16 * 1024 * 1024 };
static bool ergo_read_weights(int fd, uint64_t off, uint64_t bytes, void *target, void *staging) {
#ifdef __APPLE__
    size_t cap = bytes < ERGO_FILE_BUFFER ? (size_t)bytes : ERGO_FILE_BUFFER;
    void *buffer = staging ? staging : malloc(cap);
    if (!buffer)
        return false;
    unsigned char *dst = target;
    bool ok = true;
    while (bytes) {
        size_t n = bytes < cap ? (size_t)bytes : cap;
        if (!ergo_read(fd, off, n, buffer)) {
            ok = false;
            break;
        }
        memcpy(dst, buffer, n);
        dst += n;
        off += n;
        bytes -= n;
    }
    if (!staging)
        free(buffer);
    return ok;
#else
    (void)staging;
    return ergo_read(fd, off, bytes, target);
#endif
}

/* An aligned pread can fill the GPU-visible expert slot directly. Filesystems
 * and allocations that decline direct I/O still use the ordinary model fd. */
static bool ergo_read_expert(int fd, int *direct, uint64_t off, uint64_t bytes, void *target,
                             uint64_t *from_direct, void *staging) {
    if (*direct >= 0 && !((off | bytes | (uintptr_t)target) & 4095)) {
        if (ergo_read(*direct, off, bytes, target)) {
            *from_direct += bytes;
            return true;
        }
        *direct = -1;
    }
    return ergo_read_weights(fd, off, bytes, target, staging);
}

static bool ergo_use_device_weights(void) {
#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD)
    return !ds4_gpu_device_is_spark() && !getenv("DS4_ERGO_FORCE_MANAGED");
#else
    return false;
#endif
}

static ds4_gpu_tensor *ergo_alloc_slot_tensor(bool use_device, uint64_t bytes) {
    return use_device ? ds4_gpu_tensor_alloc(bytes) : ds4_gpu_tensor_alloc_managed(bytes);
}

static bool ergo_alloc_slot(ergo_slot *slot, bool use_device, uint64_t up_sz, uint64_t down_sz) {
    slot->up = ergo_alloc_slot_tensor(use_device, up_sz);
    slot->down = ergo_alloc_slot_tensor(use_device, down_sz);
    if (use_device) {
        slot->up_ptr = NULL;
        slot->down_ptr = NULL;
        if (!slot->up || !slot->down)
            goto fail;
    } else {
        slot->up_ptr = slot->up ? ds4_gpu_tensor_contents(slot->up) : NULL;
        slot->down_ptr = slot->down ? ds4_gpu_tensor_contents(slot->down) : NULL;
        if (!slot->up_ptr || !slot->down_ptr)
            goto fail;
    }
    return true;
fail:
    ds4_gpu_tensor_free(slot->up);
    ds4_gpu_tensor_free(slot->down);
    slot->up = NULL;
    slot->down = NULL;
    slot->up_ptr = NULL;
    slot->down_ptr = NULL;
    return false;
}

static bool ergo_copy_source(int fd, int *direct, const uint8_t *map, uint64_t map_size,
                             uint64_t off, uint64_t bytes, void *dst, uint64_t *from_direct) {
    if (direct && *direct >= 0)
        return ergo_read_expert(fd, direct, off, bytes, dst, from_direct, NULL);
    if (map && off <= map_size && bytes <= map_size - off) {
        memcpy(dst, map + off, (size_t)bytes);
        return true;
    }
    return ergo_read(fd, off, bytes, dst);
}

static bool ergo_read_to_tensor(int fd, int *direct, const uint8_t *map, uint64_t map_size,
                                uint64_t off, uint64_t bytes, ds4_gpu_tensor *dst, uint64_t dst_off,
                                uint64_t *from_direct, ds4_ergo_uploader *u, void *host_dst,
                                const void *host_src) {
    if (!u || !dst)
        return false;
    if (host_src)
        return ds4_gpu_ergo_uploader_copy_from(u, dst, dst_off, host_src, bytes) != 0;
    if (host_dst) {
        int local_direct = direct ? *direct : -1;
        if (!ergo_copy_source(fd, &local_direct, map, map_size, off, bytes, host_dst, from_direct))
            return false;
        if (direct)
            *direct = local_direct;
        return ds4_gpu_ergo_uploader_copy_from(u, dst, dst_off, host_dst, bytes) != 0;
    }
    uint64_t cap = ds4_gpu_ergo_uploader_cap(u);
    void *buf = ds4_gpu_ergo_uploader_buf(u);
    if (!cap || !buf)
        return false;
    while (bytes) {
        uint64_t n = bytes < cap ? bytes : cap;
        int local_direct = direct ? *direct : -1;
        if (!ergo_copy_source(fd, &local_direct, map, map_size, off, n, buf, from_direct))
            return false;
        if (direct)
            *direct = local_direct;
        if (!ds4_gpu_ergo_uploader_copy(u, dst, dst_off, n))
            return false;
        off += n;
        dst_off += n;
        bytes -= n;
    }
    return true;
}

static bool ergo_read_pair_to_tensors(const ergo_io *io, int *direct, const ergo_job *job,
                                      uint64_t *from_direct, ds4_ergo_uploader *u) {
    if (!u || !job || !job->up_tensor || (job->down_bytes && !job->down_tensor))
        return false;
    uint64_t up_total = job->pairs * job->up_bytes;
    uint64_t down_total = job->pairs * job->down_bytes;
    if (down_total == 0) {
        void *hdst = job->host_dst ? job->host_dst : job->host_up_dst;
        return ergo_read_to_tensor(io->fd, direct, io->map, io->map_size, job->up_off, up_total,
                                   job->up_tensor, job->up_dst_off, from_direct, u, hdst,
                                   job->host_up_src);
    }
    if (job->host_up_src != NULL || job->host_down_src != NULL ||
        job->host_up_dst != NULL || job->host_down_dst != NULL) {
        return ergo_read_to_tensor(io->fd, direct, io->map, io->map_size, job->up_off, up_total,
                                   job->up_tensor, job->up_dst_off, from_direct, u,
                                   job->host_up_dst, job->host_up_src) &&
               ergo_read_to_tensor(io->fd, direct, io->map, io->map_size, job->down_off, down_total,
                                   job->down_tensor, job->down_dst_off, from_direct, u,
                                   job->host_down_dst, job->host_down_src);
    }
    uint64_t cap = ds4_gpu_ergo_uploader_cap(u);
    void *buf0 = ds4_gpu_ergo_uploader_buf_slot(u, 0);
    void *buf1 = ds4_gpu_ergo_uploader_buf_slot(u, 1);
    if (up_total <= cap && down_total <= cap && buf0 && buf1) {
        int local_direct = direct ? *direct : -1;
        if (!ergo_copy_source(io->fd, &local_direct, io->map, io->map_size, job->up_off, up_total,
                              buf0, from_direct))
            return false;
        if (!ds4_gpu_ergo_uploader_queue(u, 0, job->up_tensor, job->up_dst_off, up_total))
            return false;
        if (!ergo_copy_source(io->fd, &local_direct, io->map, io->map_size, job->down_off, down_total,
                              buf1, from_direct)) {
            (void)ds4_gpu_ergo_uploader_sync(u);
            return false;
        }
        if (direct)
            *direct = local_direct;
        return ds4_gpu_ergo_uploader_queue(u, 1, job->down_tensor, job->down_dst_off, down_total) &&
               ds4_gpu_ergo_uploader_sync(u);
    }
    return ergo_read_to_tensor(io->fd, direct, io->map, io->map_size, job->up_off, up_total,
                               job->up_tensor, job->up_dst_off, from_direct, u, NULL, NULL) &&
           ergo_read_to_tensor(io->fd, direct, io->map, io->map_size, job->down_off, down_total,
                               job->down_tensor, job->down_dst_off, from_direct, u, NULL, NULL);
}

static void *ergo_reader(void *arg) {
    ergo_io *io = arg;
    void *staging = NULL;
    ds4_ergo_uploader *uploader = NULL;
#ifdef __APPLE__
    staging = malloc(ERGO_FILE_BUFFER);
#endif
    if (io->use_device)
        uploader = ds4_gpu_ergo_uploader_create(io->device_id, ERGO_FILE_BUFFER);
    for (;;) {
        pthread_mutex_lock(&io->lock);
        while (io->head == io->end && !io->stop)
            pthread_cond_wait(&io->work, &io->lock);
        if (io->stop) {
            pthread_mutex_unlock(&io->lock);
            ds4_gpu_ergo_uploader_free(uploader);
            free(staging);
            return NULL;
        }
        ergo_job job = io->jobs[io->head++];
        uint64_t from_direct = 0;
        int preferred = io->use_direct && !io->direct_failed ? io->direct_fd : -1;
        int direct = preferred;
        pthread_mutex_unlock(&io->lock);
        bool ok;
        if (io->use_device) {
            ok = uploader != NULL &&
                 ergo_read_pair_to_tensors(io, &direct, &job, &from_direct, uploader);
        } else {
            ok = ergo_read_expert(io->fd, &direct, job.up_off, job.pairs * job.up_bytes,
                                  job.up_ptr, &from_direct, staging) &&
                 (!job.down_bytes ||
                  ergo_read_expert(io->fd, &direct, job.down_off, job.pairs * job.down_bytes,
                                   job.down_ptr, &from_direct, staging));
        }
        pthread_mutex_lock(&io->lock);
        io->direct_bytes += from_direct;
        if (preferred >= 0 && direct < 0)
            io->direct_failed = true;
        io->error |= !ok;
        if (!io->striped || --io->miss_rem[job.index] == 0) {
            io->done[io->completed++] = job.index;
            pthread_cond_broadcast(&io->finished);
        }
        pthread_mutex_unlock(&io->lock);
    }
}

/* A new batch is published only after every previous read has completed.
 * A worker owns its destination until it reports the completion under lock. */
static void ergo_start_reads(ergo_io *io, unsigned count) {
    pthread_mutex_lock(&io->lock);
    io->head = io->completed = 0;
    io->end = count;
    io->miss_count = count;
    io->striped = false;
    io->error = false;
    pthread_cond_broadcast(&io->work);
    pthread_mutex_unlock(&io->lock);
}

static void ergo_start_reads_striped(ergo_io *io, unsigned job_count, unsigned miss_count) {
    pthread_mutex_lock(&io->lock);
    io->head = io->completed = 0;
    io->end = job_count;
    io->miss_count = miss_count;
    io->striped = true;
    io->error = false;
    pthread_cond_broadcast(&io->work);
    pthread_mutex_unlock(&io->lock);
}

static bool ergo_wait_reads(ergo_io *io, unsigned count, unsigned *index) {
    pthread_mutex_lock(&io->lock);
    while (io->completed < count)
        pthread_cond_wait(&io->finished, &io->lock);
    if (index)
        *index = io->done[count - 1];
    bool ok = !io->error;
    pthread_mutex_unlock(&io->lock);
    return ok;
}

static ds4_gpu_tensor *ergo_load_tensor(const ds4_model *model, const ds4_tensor *t,
                                        ds4_ergo_uploader *uploader) {
    if (uploader) {
        ds4_gpu_tensor *buf = ds4_gpu_tensor_alloc(t->bytes);
        int no_direct = -1;
        uint64_t dummy = 0;
        if (buf && ergo_read_to_tensor(model->fd, &no_direct, NULL, 0, t->abs_offset, t->bytes, buf, 0,
                                       &dummy, uploader, NULL, NULL))
            return buf;
        ds4_gpu_tensor_free(buf);
        return NULL;
    }
    ds4_gpu_tensor *buf = ds4_gpu_tensor_alloc_managed(t->bytes);
    void *ptr = buf ? ds4_gpu_tensor_contents(buf) : NULL;
    if (ptr && ergo_read_weights(model->fd, t->abs_offset, t->bytes, ptr, NULL))
        return buf;
    ds4_gpu_tensor_free(buf);
    return NULL;
}

static uint64_t ergo_tensor_expected_bytes(uint32_t qt, uint32_t x, uint32_t y, uint32_t z, bool *ok) {
    uint64_t rows = (uint64_t)(y ? y : 1) * (z ? z : 1);
    *ok = true;
    switch (qt) {
    case DS4_TENSOR_F32:
        return (uint64_t)x * 4u * rows;
    case DS4_TENSOR_BF16:
        return (uint64_t)x * 2u * rows;
    case DS4_TENSOR_Q8_0:
        if (x % 32u) {
            *ok = false;
            return 0;
        }
        return ((uint64_t)x / 32u) * 34u * rows;
    case DS4_TENSOR_Q4_K:
        if (x % 256u) {
            *ok = false;
            return 0;
        }
        return ((uint64_t)x / 256u) * 144u * rows;
    case DS4_TENSOR_Q2_K:
        if (x % 256u) {
            *ok = false;
            return 0;
        }
        return ((uint64_t)x / 256u) * sizeof(block_q2_K) * rows;
    case DS4_TENSOR_Q3_K:
        if (x % 256u) {
            *ok = false;
            return 0;
        }
        return ((uint64_t)x / 256u) * 110u * rows;
    case DS4_TENSOR_IQ2_XXS:
        if (x % 256u) {
            *ok = false;
            return 0;
        }
        return ((uint64_t)x / 256u) * sizeof(block_iq2_xxs) * rows;
    case DS4_TENSOR_IQ2_XS:
        if (x % 256u) {
            *ok = false;
            return 0;
        }
        return ((uint64_t)x / 256u) * 74u * rows;
    case DS4_TENSOR_IQ1_S:
        if (x % 256u) {
            *ok = false;
            return 0;
        }
        return ((uint64_t)x / 256u) * 50u * rows;
    case DS4_TENSOR_IQ1_M:
        if (x % 256u) {
            *ok = false;
            return 0;
        }
        return ((uint64_t)x / 256u) * 56u * rows;
    default:
        *ok = false;
        return 0;
    }
}

static const ds4_tensor *ergo_weight_desc_mask(const ds4_model *m, const char *name, uint64_t qt_mask,
                                               uint32_t x, uint32_t y, uint32_t z) {
    const ds4_tensor *t = model_find_tensor(m, name);
    if (!t || t->type >= 64 || !(qt_mask & (UINT64_C(1) << t->type)) ||
        t->ndim != (z   ? 3u
                    : y ? 2u
                        : 1u) ||
        t->dim[0] != x || (y && t->dim[1] != y) || (z && t->dim[2] != z)) {
        fprintf(stderr, "ds4: wrong or missing Ergo tensor %s\n", name);
        return NULL;
    }
    bool ok_bytes = false;
    uint64_t expected_bytes = ergo_tensor_expected_bytes(t->type, x, y, z, &ok_bytes);
    if (!ok_bytes || t->bytes != expected_bytes) {
        fprintf(stderr, "ds4: wrong byte size for Ergo tensor %s\n", name);
        return NULL;
    }
    return t;
}

static const ds4_tensor *ergo_weight_desc(const ds4_model *m, const char *name, uint32_t qt, uint32_t x,
                                          uint32_t y, uint32_t z) {
    return ergo_weight_desc_mask(m, name, UINT64_C(1) << qt, x, y, z);
}

static void ergo_model_free(ergo_model *m) {
    if (!m)
        return;
#ifdef __APPLE__
    if (m->dense_resident)
        ds4_gpu_weight_residency(NULL, 0);
#endif
    if (m->layers)
        for (uint32_t l = 0; l < DS4_N_LAYER; l++)
            for (int i = 0; i < E_WEIGHT_COUNT; i++)
                ds4_gpu_tensor_free(m->layers[l].w[i]);
    ds4_gpu_tensor_free(m->norm);
    ds4_gpu_tensor_free(m->output);
    pthread_mutex_destroy(&m->budget_lock);
    free(m->layers);
    free(m);
}

static bool ergo_gpu_open(ds4_engine *e, const ds4_gpu_config *cfg) {
    if (cfg) {
        if (cfg->n_gpus != 1 || cfg->device_indices[0] < 0 || cfg->vram_bytes[0] <= cfg->safety_margin_bytes)
            return false;
        e->gpu_cfg = *cfg;
    }
#ifdef __APPLE__
    if (e->backend != DS4_BACKEND_METAL || (cfg && cfg->device_indices[0] != 0) || !ds4_gpu_init())
        return false;
#else
    if (e->backend != DS4_BACKEND_CUDA || !(cfg ? ds4_gpu_init_multi(cfg) : ds4_gpu_init()))
        return false;
#endif
    ds4_gpu_set_quality(e->quality);
    ds4_gpu_set_glm_model(false);
    ds4_gpu_set_ssd_streaming(e->ssd_streaming);
    return true;
}

static uint64_t ergo_memory_budget(const ds4_engine *e) {
    uint64_t recommended = ds4_gpu_recommended_working_set_size();
#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD)
    /* The general CUDA recommendation sums all visible devices. Ergo uses
     * one GPU. Take its free VRAM before allocating any resident weights.
     * On a Spark the OS page cache is reclaimable unified memory. */
    if (!ds4_gpu_device_is_spark()) {
        recommended = ds4_gpu_tier_free_vram(0);
        if (!recommended)
            return 0;
    }
#endif
    uint64_t host = glm_graph_host_memory_bytes();
#ifdef __linux__
    if (!host) {
        long pages = sysconf(_SC_PHYS_PAGES), size = sysconf(_SC_PAGESIZE);
        if (pages > 0 && size > 0)
            host = (uint64_t)pages * size;
    }
#endif
    if (!host)
        host = recommended;
    if (!recommended)
        recommended = host;
    uint64_t budget = qwen4_streaming_memory_budget(host, recommended);
    bool device_weights = ergo_use_device_weights();
    uint64_t margin = device_weights ? UINT64_C(2684354560) : (UINT64_C(2) << 30);
    uint64_t used = e->simulated_memory.bytes + margin;
    budget = budget > used ? budget - used : 0;
    if (device_weights) {
        uint64_t dev_limit = recommended > used ? recommended - used : 0;
        if (dev_limit < budget)
            budget = dev_limit;
    }
    if (e->gpu_cfg.n_gpus == 1) {
        uint64_t limit = e->gpu_cfg.vram_bytes[0] > e->gpu_cfg.safety_margin_bytes
                             ? e->gpu_cfg.vram_bytes[0] - e->gpu_cfg.safety_margin_bytes
                             : 0;
        if (limit < budget)
            budget = limit;
    }
    return budget;
}

static bool ergo_model_load(ds4_engine *e, bool inspect) {
    const ds4_model *model = &e->model;
    ergo_model *m = calloc(1, sizeof(*m));
    if (!m)
        return false;
    if (pthread_mutex_init(&m->budget_lock, NULL)) {
        free(m);
        return false;
    }
    e->ergo = m;
    m->layers = calloc(DS4_N_LAYER, sizeof(*m->layers));
    if (!m->layers)
        return false;
    ds4_array_ref expert_counts = {0};
    bool has_expert_counts = model_get_array(model, "ergo.layer_expert_counts", &expert_counts);
    if (has_expert_counts) {
        if (expert_counts.type != GGUF_VALUE_UINT32 || expert_counts.len != DS4_N_LAYER) {
            fprintf(stderr, "ds4: invalid ergo.layer_expert_counts\n");
            return false;
        }
        ds4_cursor c = cursor_at(model, expert_counts.data_pos);
        for (uint32_t l = 0; l < DS4_N_LAYER; l++) {
            uint32_t nl = 0;
            if (!cursor_u32(&c, &nl))
                return false;
            if (l < g_ds4_shape.n_leading_dense) {
                if (nl != 0)
                    return false;
            } else {
                if (nl < DS4_N_EXPERT_USED || nl > DS4_N_EXPERT)
                    return false;
            }
            m->layers[l].n_experts = nl;
        }
    } else {
        for (uint32_t l = 0; l < DS4_N_LAYER; l++)
            m->layers[l].n_experts = l < g_ds4_shape.n_leading_dense ? 0u : DS4_N_EXPERT;
    }
    uint32_t prefix = 0;
    for (uint32_t l = 0; l < DS4_N_LAYER; l++) {
        m->layers[l].expert_base = prefix;
        prefix += m->layers[l].n_experts;
    }
    m->total_experts = prefix;
    uint32_t d = DS4_N_EMBD, hd = DS4_N_HEAD_DIM, inter = DS4_N_FF_EXP;
    uint32_t qkv = (DS4_N_HEAD + 2 * DS4_N_HEAD_KV) * hd;
    m->shared = g_ds4_shape.n_ff_shared;
    const uint64_t emb_mask = (UINT64_C(1) << DS4_TENSOR_F32) | (UINT64_C(1) << DS4_TENSOR_Q8_0) |
                              (UINT64_C(1) << DS4_TENSOR_Q4_K);
    const uint64_t proj_mask = (UINT64_C(1) << DS4_TENSOR_BF16) | (UINT64_C(1) << DS4_TENSOR_Q8_0) |
                               (UINT64_C(1) << DS4_TENSOR_Q4_K);
    const uint64_t exps_mask = (UINT64_C(1) << DS4_TENSOR_IQ1_S) | (UINT64_C(1) << DS4_TENSOR_IQ1_M) |
                               (UINT64_C(1) << DS4_TENSOR_IQ2_XXS) | (UINT64_C(1) << DS4_TENSOR_IQ2_XS) |
                               (UINT64_C(1) << DS4_TENSOR_Q2_K) | (UINT64_C(1) << DS4_TENSOR_Q3_K);
    m->embedding = ergo_weight_desc_mask(model, "token_embd.weight", emb_mask, d, DS4_N_VOCAB, 0);
    const ds4_tensor *head = ergo_weight_desc_mask(model, "output.weight", proj_mask, d, DS4_N_VOCAB, 0);
    const ds4_tensor *norm = ergo_weight_desc(model, "output_norm.weight", DS4_TENSOR_F32, d, 0, 0);
    if (!m->embedding || !head || !norm)
        return false;
    m->emb_type = m->embedding->type;
    m->emb_row_bytes = m->embedding->bytes / DS4_N_VOCAB;
    m->output_type = head->type;
    const ds4_tensor **layer_tensors = calloc((size_t)DS4_N_LAYER * E_WEIGHT_COUNT, sizeof(*layer_tensors));
    if (!layer_tensors)
        return false;
    uint64_t minimum = head->bytes + norm->bytes;
    for (uint32_t l = 0; l < DS4_N_LAYER; l++) {
        ergo_layer *layer = m->layers + l;
        bool moe = l >= g_ds4_shape.n_leading_dense;
        uint32_t ff = moe ? m->shared : g_ds4_shape.n_ff_dense;
        uint32_t nl = layer->n_experts;
        struct {
            const char *name;
            uint64_t qt_mask;
            uint32_t x, y, z;
        } spec[E_WEIGHT_COUNT] = {
            [E_AN] = {"attn_norm", UINT64_C(1) << DS4_TENSOR_F32, d, 0, 0},
            [E_QKV] = {"attn_qkv", proj_mask, d, qkv, 0},
            [E_QN] = {"attn_q_norm", UINT64_C(1) << DS4_TENSOR_F32, hd, 0, 0},
            [E_KN] = {"attn_k_norm", UINT64_C(1) << DS4_TENSOR_F32, hd, 0, 0},
            [E_O] = {"attn_output", proj_mask, d, d, 0},
            [E_AP] = {"post_attn_norm", UINT64_C(1) << DS4_TENSOR_F32, d, 0, 0},
            [E_AR] = {"attn_residual", UINT64_C(1) << DS4_TENSOR_F32, d, 0, 0},
            [E_FN] = {"ffn_norm", UINT64_C(1) << DS4_TENSOR_F32, d, 0, 0},
            [E_FP] = {"post_ffn_norm", UINT64_C(1) << DS4_TENSOR_F32, d, 0, 0},
            [E_FR] = {"ffn_residual", UINT64_C(1) << DS4_TENSOR_F32, d, 0, 0},
            [E_UP] = {moe ? "ffn_up_shexp" : "ffn_up", proj_mask, d, ff, 0},
            [E_DOWN] = {moe ? "ffn_down_shexp" : "ffn_down", proj_mask, ff, d, 0},
            [E_ROUTER] = {"ffn_gate_inp", UINT64_C(1) << DS4_TENSOR_BF16, d, nl, 0},
            [E_BIAS] = {"exp_probs_b", UINT64_C(1) << DS4_TENSOR_F32, nl, 0, 0},
            [E_EXPN] = {"ffn_exp_norm", UINT64_C(1) << DS4_TENSOR_F32, d, nl, 0},
            [E_SHARED] = {"ffn_shexp_norm", UINT64_C(1) << DS4_TENSOR_F32, d, 0, 0},
            [E_UPX] = {"ffn_up_exps", exps_mask, d, inter, nl},
            [E_DOWNX] = {"ffn_down_exps", exps_mask, inter, d, nl},
        };
        for (int i = 0; i < (moe ? E_WEIGHT_COUNT : E_ROUTER); i++) {
            char name[96];
            snprintf(name, sizeof(name), "blk.%u.%s.weight", l, spec[i].name);
            const ds4_tensor *t =
                ergo_weight_desc_mask(model, name, spec[i].qt_mask, spec[i].x, spec[i].y, spec[i].z);
            if (!t) {
                free(layer_tensors);
                return false;
            }
            if (i == E_UPX) {
                layer->up = t;
                layer->up_type = t->type;
                layer->up_bytes = t->bytes / nl;
                if (layer->up_bytes > m->max_up_bytes)
                    m->max_up_bytes = layer->up_bytes;
                m->total_expert_bytes += t->bytes;
                continue;
            }
            if (i == E_DOWNX) {
                layer->down = t;
                layer->down_type = t->type;
                layer->down_bytes = t->bytes / nl;
                if (layer->down_bytes > m->max_down_bytes)
                    m->max_down_bytes = layer->down_bytes;
                m->total_expert_bytes += t->bytes;
                continue;
            }
            layer->wtype[i] = t->type;
            minimum += t->bytes;
            layer_tensors[(size_t)l * E_WEIGHT_COUNT + (size_t)i] = t;
        }
    }
    m->resident = minimum;
    ds4_ergo_uploader *uploader = NULL;
    if (!inspect) {
        m->budget = ergo_memory_budget(e);
        if (minimum > m->budget) {
            fprintf(stderr, "ds4: Ergo needs %.2f GiB for resident weights before the expert cache\n",
                    ds4_bytes_to_gib(minimum));
            free(layer_tensors);
            return false;
        }
        if (ergo_use_device_weights()) {
            uploader = ds4_gpu_ergo_uploader_create(e->gpu_cfg.device_indices[0], ERGO_FILE_BUFFER);
            if (!uploader) {
                free(layer_tensors);
                return false;
            }
        }
        if (!(m->output = ergo_load_tensor(model, head, uploader)) ||
            !(m->norm = ergo_load_tensor(model, norm, uploader))) {
            ds4_gpu_ergo_uploader_free(uploader);
            free(layer_tensors);
            return false;
        }
    }
    for (uint32_t l = 0; l < DS4_N_LAYER; l++) {
        ergo_layer *layer = m->layers + l;
        bool moe = l >= g_ds4_shape.n_leading_dense;
        for (int i = 0; i < (moe ? E_WEIGHT_COUNT : E_ROUTER); i++) {
            const ds4_tensor *t = layer_tensors[(size_t)l * E_WEIGHT_COUNT + (size_t)i];
            if (!t)
                continue;
            if (i == E_BIAS) {
                layer->bias = tensor_data(model, t);
                if (!inspect && !(layer->w[i] = ergo_load_tensor(model, t, uploader))) {
                    ds4_gpu_ergo_uploader_free(uploader);
                    free(layer_tensors);
                    return false;
                }
                continue;
            }
            if (!inspect && !(layer->w[i] = ergo_load_tensor(model, t, uploader))) {
                ds4_gpu_ergo_uploader_free(uploader);
                free(layer_tensors);
                return false;
            }
        }
    }
    ds4_gpu_ergo_uploader_free(uploader);
#ifdef __linux__
    if (!inspect && uploader) {
        (void)posix_fadvise(model->fd, (off_t)head->abs_offset, (off_t)head->bytes, POSIX_FADV_DONTNEED);
        (void)posix_fadvise(model->fd, (off_t)norm->abs_offset, (off_t)norm->bytes, POSIX_FADV_DONTNEED);
        for (uint32_t l = 0; l < DS4_N_LAYER; l++) {
            bool moe = l >= g_ds4_shape.n_leading_dense;
            for (int i = 0; i < (moe ? E_WEIGHT_COUNT : E_ROUTER); i++) {
                if (i == E_BIAS)
                    continue;
                const ds4_tensor *t = layer_tensors[(size_t)l * E_WEIGHT_COUNT + (size_t)i];
                if (t)
                    (void)posix_fadvise(model->fd, (off_t)t->abs_offset, (off_t)t->bytes,
                                        POSIX_FADV_DONTNEED);
            }
        }
    }
#endif
    free(layer_tensors);
#ifdef __APPLE__
    if (!inspect && e->ssd_streaming && e->model.size > m->budget) {
        /* These weights are needed on every token. Keeping them resident also
         * bounds the GPU working set while the SSD readers turn over pages. */
        ds4_gpu_tensor **resident = calloc(2 + DS4_N_LAYER * E_WEIGHT_COUNT, sizeof(*resident));
        if (!resident)
            return false;
        uint32_t nresident = 0;
        resident[nresident++] = m->norm;
        resident[nresident++] = m->output;
        for (uint32_t l = 0; l < DS4_N_LAYER; l++)
            for (int w = 0; w < E_WEIGHT_COUNT; w++)
                if (m->layers[l].w[w])
                    resident[nresident++] = m->layers[l].w[w];
        m->dense_resident = ds4_gpu_streaming_weight_residency(resident, nresident);
        free(resident);
        if (!m->dense_resident)
            return false;
    }
#endif
    return true;
}

static uint32_t ergo_kv_capacity(const ergo_session *s, uint32_t layer) {
    uint64_t limit = (uint64_t)g_ds4_shape.n_swa + s->batch;
    return (layer + 1) % g_ds4_shape.n_full_attn_interval && limit < s->ctx ? (uint32_t)limit : s->ctx;
}

static bool ergo_finish_prefetch(ergo_session *s) {
    if (!s->pf_active)
        return true;
    bool ok = ergo_wait_reads(&s->io, s->pf_count, NULL);
    s->pf_active = false;
    const ergo_layer *next_l = s->m->layers + s->pf_layer;
    for (unsigned i = 0; i < s->pf_count; i++) {
        ergo_slot *slot = &s->io.slots[s->pf_slots[i]];
        uint32_t key = s->pf_keys[i];
        if (ok) {
            slot->key = (int)key;
            s->directory[key] = (int)s->pf_slots[i];
            slot->age = s->epoch;
            s->prefetch_issued++;
            s->pf_issued_layer[s->pf_layer]++;
            s->read_bytes += next_l->up_bytes + next_l->down_bytes;
        } else {
            slot->key = -1;
            slot->age = 0;
        }
    }
    return ok;
}

static void ergo_session_disable_reuse_gating(ds4_session *s) {
    if (s && s->ergo)
        s->ergo->disable_reuse_gating = true;
}

static void ergo_prof_report(const ergo_session *s) {
    if (!s || s->prof_tokens_profiled == 0)
        return;
    double n = (double)s->prof_tokens_profiled;
    double total_ms = s->prof_total_ms / n;
    double tok_s = total_ms > 0.0 ? 1000.0 / total_ms : 0.0;
    double emb_rope = s->prof_emb_rope_ms / n;
    double attn_qkv = s->prof_buckets_ms[DS4_ERGO_PROF_ATTN_QKV] / n;
    double attn_prep = s->prof_buckets_ms[DS4_ERGO_PROF_ATTN_PREP_FLASH] / n;
    double attn_o_mix = s->prof_buckets_ms[DS4_ERGO_PROF_ATTN_O_MIX] / n;
    double router_proj = s->prof_buckets_ms[DS4_ERGO_PROF_ROUTER_PROJ] / n;
    double router_d2h = s->prof_router_d2h_sync_ms / n;
    double router_cpu = s->prof_router_cpu_h2d_ms / n;
    double shared = s->prof_buckets_ms[DS4_ERGO_PROF_SHARED] / n;
    double hit_up = s->prof_buckets_ms[DS4_ERGO_PROF_HIT_UP] / n;
    double hit_dn = s->prof_buckets_ms[DS4_ERGO_PROF_HIT_DOWN] / n;
    double dma_wait = s->prof_buckets_ms[DS4_ERGO_PROF_DMA_WAIT] / n;
    double d2d_prom = s->prof_buckets_ms[DS4_ERGO_PROF_D2D_PROMOTE] / n;
    double miss_up = s->prof_buckets_ms[DS4_ERGO_PROF_MISS_UP] / n;
    double miss_dn = s->prof_buckets_ms[DS4_ERGO_PROF_MISS_DOWN] / n;
    double route_sum = s->prof_buckets_ms[DS4_ERGO_PROF_ROUTE_SUM_MIX] / n;
    double lm_head = s->prof_buckets_ms[DS4_ERGO_PROF_LM_HEAD] / n;
    double final_fence = s->prof_final_fence_ms / n;

    double l1_hits = (double)s->prof_l1_hits_acc / n;
    double l1_misses = (double)s->prof_l1_misses_acc / n;
    double l1_tot = l1_hits + l1_misses;
    double l1_rate = l1_tot > 0.0 ? l1_hits / l1_tot : 0.0;
    double l2_hits = (double)s->prof_l2_hits_acc / n;
    double spec_hits = (double)s->prof_spec_hits_acc / n;
    double spec_issued = (double)s->prof_spec_issued_acc / n;
    double pcie_mb = (double)s->prof_pcie_bytes / (1048576.0 * n);
    double d2d_mb = (double)s->prof_d2d_bytes / (1048576.0 * n);
    double cpu_syncs = (double)s->prof_cpu_syncs / n;

    fprintf(stderr,
            "=== Ergo Phase 2 Runtime Profile (%" PRIu64 " tokens, b=1 decode) ===\n"
            "  total_ms_per_tok     : %8.3f ms  (%.2f tok/s)\n"
            "  emb_rope_ms          : %8.3f ms\n"
            "  attn_qkv_ms          : %8.3f ms\n"
            "  attn_prep_flash_ms   : %8.3f ms\n"
            "  attn_o_mix_ms        : %8.3f ms\n"
            "  router_proj_ms       : %8.3f ms\n"
            "  router_d2h_sync_ms   : %8.3f ms\n"
            "  router_cpu_h2d_ms    : %8.3f ms\n"
            "  shared_ms            : %8.3f ms\n"
            "  hit_experts_up_ms    : %8.3f ms\n"
            "  hit_experts_down_ms  : %8.3f ms\n"
            "  dma_wait_ms          : %8.3f ms\n"
            "  d2d_promote_ms       : %8.3f ms\n"
            "  miss_experts_up_ms   : %8.3f ms\n"
            "  miss_experts_down_ms : %8.3f ms\n"
            "  route_sum_mix_ms     : %8.3f ms\n"
            "  lm_head_ms           : %8.3f ms\n"
            "  final_fence_ms       : %8.3f ms\n"
            "  l1_hits / misses     : %8.2f / %.2f (hit_rate %.4f)\n"
            "  l2_hits / tok        : %8.2f\n"
            "  spec_hits / issued   : %8.2f / %.2f\n"
            "  pcie_mb_per_tok      : %8.2f MB\n"
            "  d2d_mb_per_tok       : %8.2f MB\n"
            "  cpu_syncs_per_tok    : %8.2f\n",
            s->prof_tokens_profiled, total_ms, tok_s, emb_rope, attn_qkv, attn_prep, attn_o_mix,
            router_proj, router_d2h, router_cpu, shared, hit_up, hit_dn, dma_wait, d2d_prom,
            miss_up, miss_dn, route_sum, lm_head, final_fence, l1_hits, l1_misses, l1_rate,
            l2_hits, spec_hits, spec_issued, pcie_mb, d2d_mb, cpu_syncs);
    fprintf(stderr,
            "ERGO_PROFILE_JSON: {\"tokens_profiled\":%" PRIu64 ",\"total_ms_per_tok\":%.4f,"
            "\"tok_per_sec\":%.4f,\"emb_rope_ms\":%.4f,\"attn_qkv_ms\":%.4f,"
            "\"attn_prep_flash_ms\":%.4f,\"attn_o_mix_ms\":%.4f,\"router_proj_ms\":%.4f,"
            "\"router_d2h_sync_ms\":%.4f,\"router_cpu_h2d_ms\":%.4f,\"shared_ms\":%.4f,"
            "\"hit_experts_up_ms\":%.4f,\"hit_experts_down_ms\":%.4f,\"dma_wait_ms\":%.4f,"
            "\"d2d_promote_ms\":%.4f,\"miss_experts_up_ms\":%.4f,\"miss_experts_down_ms\":%.4f,"
            "\"route_sum_mix_ms\":%.4f,\"lm_head_ms\":%.4f,\"final_fence_ms\":%.4f,"
            "\"l1_hits_per_tok\":%.4f,\"l1_misses_per_tok\":%.4f,\"l1_hit_rate\":%.6f,"
            "\"l2_hits_per_tok\":%.4f,\"spec_hits_per_tok\":%.4f,\"spec_issued_per_tok\":%.4f,"
            "\"pcie_mb_per_tok\":%.4f,\"d2d_mb_per_tok\":%.4f,\"cpu_syncs_per_tok\":%.4f}\n",
            s->prof_tokens_profiled, total_ms, tok_s, emb_rope, attn_qkv, attn_prep, attn_o_mix,
            router_proj, router_d2h, router_cpu, shared, hit_up, hit_dn, dma_wait, d2d_prom,
            miss_up, miss_dn, route_sum, lm_head, final_fence, l1_hits, l1_misses, l1_rate,
            l2_hits, spec_hits, spec_issued, pcie_mb, d2d_mb, cpu_syncs);
}

static void ergo_session_free(ergo_session *s) {
    if (!s)
        return;
    ergo_finish_prefetch(s);
    if (s->prof_enabled && s->prof_tokens_profiled > 0 &&
        s->prof_tokens_profiled != s->prof_last_printed_tokens) {
        ergo_prof_report(s);
        s->prof_last_printed_tokens = s->prof_tokens_profiled;
    }
    if (s->prof) {
        ds4_gpu_ergo_prof_free(s->prof);
        s->prof = NULL;
    }
    if (getenv("DS4_ERGO_SSD_STATS")) {
        fprintf(stderr,
                "ds4: Ergo expert I/O %.2f GiB, %" PRIu64 " cache hits, %" PRIu64
                " misses, %" PRIu64 "/%" PRIu64 " staged pairs used, %" PRIu64 "/%" PRIu64
                " prefetch hits\n",
                ds4_bytes_to_gib(s->read_bytes), s->hits, s->misses, s->staged_used, s->staged_reads,
                s->prefetch_hits, s->prefetch_issued);
        if (s->host_nslots > 0)
            fprintf(stderr,
                    "ds4: Ergo L2 host cache: %" PRIu64 " hits, %" PRIu64 " misses, %" PRIu64
                    "/%" PRIu64 " spec_hits\n",
                    s->host_hits, s->host_misses, s->spec_hits, s->spec_issued);
    }
    ergo_io *io = &s->io;
    pthread_mutex_lock(&io->lock);
    io->stop = true;
    pthread_cond_broadcast(&io->work);
    pthread_mutex_unlock(&io->lock);
    for (int i = 0; i < io->started; i++)
        pthread_join(io->workers[i], NULL);
    if (io->direct_fd >= 0) {
        if (getenv("DS4_ERGO_SSD_STATS"))
            fprintf(stderr, "ds4: Ergo direct SSD reads %.2f GiB%s\n", ds4_bytes_to_gib(io->direct_bytes),
                    io->direct_failed ? " (buffered fallback)" : "");
        close(io->direct_fd);
    }
    pthread_cond_destroy(&io->finished);
    pthread_cond_destroy(&io->work);
    pthread_mutex_destroy(&io->lock);
    if (s->router_ctx) {
        ds4_gpu_ergo_router_free(s->router_ctx);
        s->router_ctx = NULL;
    }
    if (s->pinned_graphs) {
        for (uint32_t il = 0; il < s->pinned_graph_count; il++) {
            if (s->pinned_graphs[il]) {
                ds4_gpu_ergo_graph_free(s->pinned_graphs[il]);
                s->pinned_graphs[il] = NULL;
            }
        }
        free(s->pinned_graphs);
        s->pinned_graphs = NULL;
    }
    if (s->pinned_graph_fused_tail) {
        free(s->pinned_graph_fused_tail);
        s->pinned_graph_fused_tail = NULL;
    }
    if (s->pinned_graph_norm_ready) {
        free(s->pinned_graph_norm_ready);
        s->pinned_graph_norm_ready = NULL;
    }
    if (s->dma) {
        (void)ds4_gpu_ergo_dma_sync(s->dma);
        ds4_gpu_ergo_dma_free(s->dma);
        s->dma = NULL;
    }
    ds4_gpu_ergo_shared_cleanup();
    for (uint32_t j = 0; io->slots && j < s->nslots; j++) {
        ds4_gpu_tensor_free(io->slots[j].up);
        ds4_gpu_tensor_free(io->slots[j].down);
    }
    ds4_gpu_tensor_free(s->slot_up_slab);
    ds4_gpu_tensor_free(s->slot_down_slab);
    for (unsigned buf = 0; buf < 2; buf++) {
        for (unsigned j = 0; j < 4; j++) {
            ds4_gpu_tensor_free(s->spec_scratch[buf][j].up);
            ds4_gpu_tensor_free(s->spec_scratch[buf][j].down);
            ds4_gpu_tensor_free(s->spec_scratch_t1[buf][j].up);
            ds4_gpu_tensor_free(s->spec_scratch_t1[buf][j].down);
        }
    }
    ds4_gpu_tensor_free(s->scratch_up_slab);
    ds4_gpu_tensor_free(s->scratch_down_slab);
    ds4_gpu_tensor_free(s->scratch_t1_up_slab);
    ds4_gpu_tensor_free(s->scratch_t1_down_slab);
    for (uint32_t l = 0; s->kv && l < DS4_N_LAYER; l++)
        ds4_gpu_tensor_free(s->kv[l]);
    for (unsigned j = 0; j < 64; j++) {
        ds4_gpu_tensor_free(s->map_row_views[j]);
        ds4_gpu_tensor_free(s->routes_row_views[j]);
    }
    for (unsigned j = 0; j < DS4_ERGO_MULTI_MAX; j++)
        ds4_gpu_tensor_free(s->mid_row_views[j]);
    ds4_gpu_tensor *buffers[] = {s->rope,      s->state,  s->norm,     s->norm_had, s->qkv,      s->q,
                                 s->attn,      s->branch, s->mid,      s->shared,   s->sh_mid,   s->sh_branch,
                                 s->expert_x,  s->expert_y, s->routes, s->map,      s->scores,   s->prob,
                                 s->route_exps, s->head,  s->spec_norm, s->spec_scores, s->d_pos, s->attn_scratch};
    for (size_t j = 0; j < sizeof(buffers) / sizeof(*buffers); j++)
        ds4_gpu_tensor_free(buffers[j]);
    free(s->directory);
    free(s->host_directory);
    free(s->host_slots);
    for (uint32_t i = 0; s->host_slabs && i < s->host_nslabs; i++)
        ds4_gpu_ergo_host_free(s->host_slabs[i]);
    free(s->host_slabs);
    for (unsigned j = 0; j < 2; j++) {
        ds4_gpu_tensor_free(s->banks[j].up);
        ds4_gpu_tensor_free(s->banks[j].down);
    }
    free(io->slots);
    free(io->miss_rem);
    free(io->done);
    free(io->jobs);
    free(s->kv);
    ds4_gpu_ergo_host_free(s->map_host);
    free(s->router_ids);
    free(s->router_cursor);
    ds4_gpu_ergo_host_free(s->route_exps_host);
    ds4_gpu_ergo_host_free(s->prob_host);
    ds4_gpu_ergo_host_free(s->scores_host);
    ds4_gpu_ergo_host_free(s->spec_scores_host);
    ds4_gpu_ergo_host_free(s->emb_host);
    ds4_gpu_ergo_host_free(s->rope_host);
    free(s->emb_raw);
    free(s->last_experts);
    free(s->last_count);
    free(s->pf_issued_layer);
    free(s->pf_hits_layer);
    free(s);
}

static ds4_gpu_tensor *ergo_alloc(uint64_t elements) {
    return ds4_gpu_tensor_alloc(elements * sizeof(float));
}

static uint64_t ergo_kv_scale_offset(uint64_t cap, uint64_t kv_heads, uint64_t head_dim) {
    return (2ull * cap * kv_heads * head_dim + 15ull) & ~15ull;
}

static uint64_t ergo_kv_bytes(uint32_t kv_dtype, uint64_t cap, uint64_t kv_heads, uint64_t head_dim) {
    if (kv_dtype == 1u)
        return 2ull * cap * kv_heads * head_dim * sizeof(uint16_t);
    if (kv_dtype == 2u)
        return ergo_kv_scale_offset(cap, kv_heads, head_dim) + 2ull * cap * kv_heads * sizeof(float);
    return 2ull * cap * kv_heads * head_dim * sizeof(float);
}

static ds4_context_memory ergo_session_context_memory(const ergo_session *s, uint32_t ctx, uint32_t chunk) {
    ds4_context_memory m = ergo_context_memory(ctx, chunk);
    if (s->kv_dtype != 0u) {
        uint32_t global = DS4_N_LAYER / g_ds4_shape.n_full_attn_interval;
        uint64_t local_cap = (uint64_t)g_ds4_shape.n_swa + m.prefill_cap;
        if (local_cap > ctx)
            local_cap = ctx;
        uint64_t global_kv = ergo_kv_bytes(s->kv_dtype, ctx, DS4_N_HEAD_KV, DS4_N_HEAD_DIM);
        uint64_t local_kv = ergo_kv_bytes(s->kv_dtype, local_cap, DS4_N_HEAD_KV, DS4_N_HEAD_DIM);
        m.raw_bytes = (uint64_t)global * global_kv + (uint64_t)(DS4_N_LAYER - global) * local_kv;
        m.total_bytes = m.raw_bytes + m.scratch_bytes;
    }
    return m;
}

static bool ergo_preload(ergo_session *s, const ds4_engine *e);

static inline int ergo_slot_tier(const ergo_session *s, uint32_t slot_idx) {
    if (s->all_resident || slot_idx < s->pinned_slots || slot_idx >= s->nslots)
        return -1;
    if (s->two_tier) {
        if (slot_idx >= s->tier0_begin && slot_idx < s->tier0_end)
            return 0;
        if (slot_idx >= s->tier1_begin && slot_idx < s->tier1_end)
            return 1;
        return -1;
    }
    return 0;
}

static inline void ergo_lru_init(ergo_session *s) {
    for (int t = 0; t < 2; t++) {
        s->prob_head[t] = s->prob_tail[t] = -1;
        s->prot_head[t] = s->prot_tail[t] = -1;
        s->prot_count[t] = 0;
        s->prot_limit[t] = 0;
    }
    ergo_slot *slots = s->io.slots;
    for (uint32_t i = 0; i < s->nslots; i++) {
        slots[i].lru_prev = -1;
        slots[i].lru_next = -1;
        slots[i].slru_seg = 0;
    }
    if (s->all_resident)
        return;
    int n_tiers = s->two_tier ? 2 : 1;
    for (int t = 0; t < n_tiers; t++) {
        uint32_t lo = s->two_tier ? (t == 0 ? s->tier0_begin : s->tier1_begin) : s->pinned_slots;
        uint32_t hi = s->two_tier ? (t == 0 ? s->tier0_end : s->tier1_end) : s->nslots;
        if (lo >= hi)
            continue;
        s->prot_limit[t] = s->use_slru ? (((hi - lo) * 3u) / 4u) : 0u;
        s->prob_head[t] = (int32_t)lo;
        s->prob_tail[t] = (int32_t)(hi - 1);
        for (uint32_t i = lo; i < hi; i++) {
            slots[i].slru_seg = 0;
            slots[i].lru_prev = (i == lo) ? -1 : (int32_t)(i - 1);
            slots[i].lru_next = (i + 1 == hi) ? -1 : (int32_t)(i + 1);
        }
    }
}

static inline void ergo_slru_unlink(ergo_session *s, int t, int32_t idx) {
    ergo_slot *slots = s->io.slots;
    int32_t *head = slots[idx].slru_seg ? &s->prot_head[t] : &s->prob_head[t];
    int32_t *tail = slots[idx].slru_seg ? &s->prot_tail[t] : &s->prob_tail[t];
    int32_t prev = slots[idx].lru_prev;
    int32_t next = slots[idx].lru_next;
    if (prev >= 0)
        slots[prev].lru_next = next;
    else if (*head == idx)
        *head = next;
    if (next >= 0)
        slots[next].lru_prev = prev;
    else if (*tail == idx)
        *tail = prev;
    slots[idx].lru_prev = -1;
    slots[idx].lru_next = -1;
    if (slots[idx].slru_seg) {
        if (s->prot_count[t] > 0)
            s->prot_count[t]--;
        slots[idx].slru_seg = 0;
    }
}

static inline void ergo_slru_push_head(ergo_session *s, int t, int32_t idx, uint8_t seg) {
    ergo_slot *slots = s->io.slots;
    int32_t *head = seg ? &s->prot_head[t] : &s->prob_head[t];
    int32_t *tail = seg ? &s->prot_tail[t] : &s->prob_tail[t];
    int32_t old_head = *head;
    slots[idx].slru_seg = seg;
    slots[idx].lru_prev = -1;
    slots[idx].lru_next = old_head;
    if (old_head >= 0)
        slots[old_head].lru_prev = idx;
    else
        *tail = idx;
    *head = idx;
    if (seg)
        s->prot_count[t]++;
}

static inline void ergo_cache_on_miss_insert(ergo_session *s, uint32_t slot_idx) {
    int t = ergo_slot_tier(s, slot_idx);
    if (t < 0)
        return;
    int32_t idx = (int32_t)slot_idx;
    if (s->prob_head[t] == idx && s->io.slots[idx].slru_seg == 0)
        return;
    ergo_slru_unlink(s, t, idx);
    ergo_slru_push_head(s, t, idx, 0);
}

static inline void ergo_cache_on_hit(ergo_session *s, uint32_t slot_idx) {
    int t = ergo_slot_tier(s, slot_idx);
    if (t < 0)
        return;
    int32_t idx = (int32_t)slot_idx;
    ergo_slot *slots = s->io.slots;
    if (s->prot_limit[t] == 0) {
        if (s->prob_head[t] != idx) {
            ergo_slru_unlink(s, t, idx);
            ergo_slru_push_head(s, t, idx, 0);
        }
        return;
    }
    if (slots[idx].slru_seg == 0) {
        ergo_slru_unlink(s, t, idx);
        ergo_slru_push_head(s, t, idx, 1);
        if (s->prot_count[t] > s->prot_limit[t]) {
            int32_t demote = s->prot_tail[t];
            if (demote >= 0) {
                ergo_slru_unlink(s, t, demote);
                ergo_slru_push_head(s, t, demote, 0);
            }
        }
    } else if (s->prot_head[t] != idx) {
        ergo_slru_unlink(s, t, idx);
        ergo_slru_push_head(s, t, idx, 1);
    }
}

static inline int32_t ergo_lru_evict_candidate(const ergo_session *s, int tier, uint64_t min_age_excl) {
    if (tier < 0 || tier > 1)
        return -1;
    const ergo_slot *slots = s->io.slots;
    int32_t idx = s->prob_tail[tier];
    while (idx >= 0) {
        if (slots[idx].age < min_age_excl)
            return idx;
        idx = slots[idx].lru_prev;
    }
    idx = s->prot_tail[tier];
    while (idx >= 0) {
        if (slots[idx].age < min_age_excl)
            return idx;
        idx = slots[idx].lru_prev;
    }
    return -1;
}

static inline int32_t ergo_host_evict_candidate(ergo_session *s, int tier, uint64_t min_age_excl) {
    if (tier < 0 || tier > 1)
        return -1;
    uint32_t lo = (tier == 1 && s->two_tier) ? s->host_t1_begin : s->host_t0_begin;
    uint32_t hi = (tier == 1 && s->two_tier) ? s->host_t1_end : s->host_t0_end;
    if (lo >= hi)
        return -1;
    uint32_t len = hi - lo;
    uint32_t hand = s->host_clock[tier];
    if (hand < lo || hand >= hi)
        hand = lo;
    for (uint32_t step = 0; step < 2u * len; step++) {
        ergo_host_slot *hs = &s->host_slots[hand];
        uint32_t next = (hand + 1u < hi) ? hand + 1u : lo;
        if (hs->age < min_age_excl) {
            if (hs->ref == 0) {
                s->host_clock[tier] = next;
                return (int32_t)hand;
            }
            hs->ref = 0;
        }
        hand = next;
    }
    s->host_clock[tier] = hand;
    return -1;
}

typedef struct {
    uint64_t up_off, down_off;
    uint64_t up_bytes, down_bytes;
    uint32_t key, hidx;
    uint8_t ok;
} ergo_host_preload_item;

typedef struct {
    ergo_session *s;
    ergo_host_preload_item *items;
    uint32_t count;
    uint32_t cursor;
    pthread_mutex_t lock;
} ergo_host_preload_ctx;

static void *ergo_host_preload_worker(void *arg) {
    ergo_host_preload_ctx *ctx = arg;
    const ergo_io *io = &ctx->s->io;
    for (;;) {
        pthread_mutex_lock(&ctx->lock);
        uint32_t idx = ctx->cursor < ctx->count ? ctx->cursor++ : ctx->count;
        pthread_mutex_unlock(&ctx->lock);
        if (idx >= ctx->count)
            return NULL;
        ergo_host_preload_item *it = &ctx->items[idx];
        ergo_host_slot *hs = &ctx->s->host_slots[it->hidx];
        bool ok = ergo_copy_source(io->fd, NULL, io->map, io->map_size, it->up_off, it->up_bytes,
                                   hs->up, NULL) &&
                  (!it->down_bytes || ergo_copy_source(io->fd, NULL, io->map, io->map_size, it->down_off,
                                                       it->down_bytes, hs->down, NULL));
        if (ok) {
            hs->key = (int)it->key;
            hs->age = 0;
            hs->ref = 1;
            it->ok = 1;
        }
    }
}

static void ergo_host_cache_init(ergo_session *s, uint64_t host_bytes, uint64_t large_up,
                                 uint64_t large_down) {
    if (!s->io.use_device || s->all_resident)
        return;
    const char *env = getenv("DS4_ERGO_HOST_CACHE_GB");
    if (!env || !env[0] || strcmp(env, "0") == 0)
        return;
    uint64_t unpinned_bytes = 0;
    uint64_t total_small_experts = 0, total_large_experts = 0, total_unpinned_experts = 0;
    for (uint32_t l = g_ds4_shape.n_leading_dense; l < DS4_N_LAYER; l++) {
        const ergo_layer *layer = &s->m->layers[l];
        if (s->pinned_layer_base[l] >= 0)
            continue;
        unpinned_bytes += layer->up->bytes + layer->down->bytes;
        total_unpinned_experts += layer->n_experts;
        if (s->two_tier && layer->up_bytes <= s->small_up && layer->down_bytes <= s->small_down)
            total_small_experts += layer->n_experts;
        else if (s->two_tier)
            total_large_experts += layer->n_experts;
    }
    if (unpinned_bytes == 0 || total_unpinned_experts == 0)
        return;
    uint64_t target_bytes = 0;
    if (strcmp(env, "auto") == 0) {
        uint64_t avail_ram = 0;
#ifdef __linux__
        avail_ram = glm_graph_host_memory_bytes();
#endif
        if (!avail_ram)
            avail_ram = host_bytes;
        const uint64_t headroom = UINT64_C(20) << 30;
        if (avail_ram > headroom)
            target_bytes = avail_ram - headroom;
    } else {
        char *endp = NULL;
        unsigned long long gb = strtoull(env, &endp, 10);
        if (endp != env && *endp == '\0' && gb > 0 && gb < 4096)
            target_bytes = (uint64_t)gb << 30;
    }
    uint64_t small_up_sz = s->two_tier ? s->small_up : s->m->max_up_bytes;
    uint64_t small_dn_sz = s->two_tier ? s->small_down : s->m->max_down_bytes;
    uint64_t small_per = small_up_sz + small_dn_sz;
    uint64_t large_per = s->two_tier ? (large_up + large_down) : small_per;
    if (!small_per || target_bytes < small_per)
        return;
    const uint64_t chunk = UINT64_C(256) << 20;
    uint64_t full_bytes = 0;
    if (s->two_tier && total_small_experts > 0 && total_large_experts > 0) {
        uint64_t small_per_slab = chunk / small_per;
        uint64_t large_per_slab = chunk / large_per;
        uint64_t slabs_t0 = small_per_slab ? (total_small_experts + small_per_slab - 1) / small_per_slab : 0;
        uint64_t rem_t0_slots = small_per_slab ? (total_small_experts % small_per_slab) : 0;
        uint64_t rem_t0_bytes = rem_t0_slots ? (chunk - rem_t0_slots * small_per) : 0;
        uint64_t large_in_last_t0 = large_per ? (rem_t0_bytes / large_per) : 0;
        uint64_t rem_large = total_large_experts > large_in_last_t0 ? total_large_experts - large_in_last_t0 : 0;
        uint64_t slabs_t1 = (large_per_slab && rem_large) ? (rem_large + large_per_slab - 1) / large_per_slab : 0;
        full_bytes = (slabs_t0 + slabs_t1) * chunk;
    } else if (s->two_tier && total_large_experts > 0) {
        uint64_t large_per_slab = chunk / large_per;
        uint64_t slabs_t1 = large_per_slab ? (total_large_experts + large_per_slab - 1) / large_per_slab : 0;
        full_bytes = slabs_t1 * chunk;
    } else {
        uint64_t small_per_slab = chunk / small_per;
        uint64_t slabs_t0 = small_per_slab ? (total_unpinned_experts + small_per_slab - 1) / small_per_slab : 0;
        full_bytes = slabs_t0 * chunk;
    }
    if (full_bytes < unpinned_bytes)
        full_bytes = unpinned_bytes;
    if (target_bytes > full_bytes)
        target_bytes = full_bytes;
    s->dma = ds4_gpu_ergo_dma_create(s->io.device_id);
    if (!s->dma)
        return;
    uint32_t max_slabs = (uint32_t)((target_bytes + chunk - 1) / chunk);
    if (max_slabs == 0)
        max_slabs = 1;
    s->host_slabs = calloc(max_slabs, sizeof(*s->host_slabs));
    uint64_t *slab_sizes = calloc(max_slabs, sizeof(*slab_sizes));
    if (!s->host_slabs || !slab_sizes) {
        free(slab_sizes);
        free(s->host_slabs);
        s->host_slabs = NULL;
        ds4_gpu_ergo_dma_free(s->dma);
        s->dma = NULL;
        return;
    }
    s->host_slab_cap = max_slabs;
    uint64_t actual_bytes = 0;
    while (actual_bytes < target_bytes && s->host_nslabs < s->host_slab_cap) {
        uint64_t sz = target_bytes - actual_bytes;
        if (sz > chunk)
            sz = chunk;
        void *ptr = ds4_gpu_ergo_host_alloc_raw(sz);
        if (!ptr)
            break;
        s->host_slabs[s->host_nslabs] = ptr;
        slab_sizes[s->host_nslabs] = sz;
        s->host_nslabs++;
        actual_bytes += sz;
    }
    if (actual_bytes < small_per || s->host_nslabs == 0) {
        free(slab_sizes);
        for (uint32_t i = 0; i < s->host_nslabs; i++)
            ds4_gpu_ergo_host_free(s->host_slabs[i]);
        free(s->host_slabs);
        s->host_slabs = NULL;
        s->host_nslabs = s->host_slab_cap = 0;
        ds4_gpu_ergo_dma_free(s->dma);
        s->dma = NULL;
        return;
    }
    uint64_t t0_target = 0, t1_target = 0;
    if (actual_bytes >= full_bytes) {
        if (s->two_tier) {
            t0_target = total_small_experts;
            t1_target = total_large_experts;
        } else {
            t0_target = total_unpinned_experts;
            t1_target = 0;
        }
    } else if (s->two_tier && total_small_experts > 0 && total_large_experts > 0) {
        double small_w = (double)total_small_experts * (double)small_per;
        double large_w = (double)total_large_experts * (double)large_per;
        double w1 = large_w / (small_w + large_w);
        t1_target = (uint64_t)((double)actual_bytes * w1) / large_per;
        if (t1_target > total_large_experts)
            t1_target = total_large_experts;
        t0_target = (actual_bytes - t1_target * large_per) / small_per;
        if (t0_target > total_small_experts) {
            t0_target = total_small_experts;
            uint64_t extra_t1 = (actual_bytes - t0_target * small_per) / large_per;
            if (extra_t1 > total_large_experts)
                extra_t1 = total_large_experts;
            if (extra_t1 > t1_target)
                t1_target = extra_t1;
        }
    } else if (s->two_tier && total_large_experts > 0) {
        t1_target = actual_bytes / large_per;
        if (t1_target > total_large_experts)
            t1_target = total_large_experts;
    } else {
        t0_target = actual_bytes / small_per;
        if (t0_target > total_unpinned_experts)
            t0_target = total_unpinned_experts;
    }
    uint64_t max_slots = actual_bytes / small_per + 1;
    s->host_slots = calloc((size_t)max_slots, sizeof(*s->host_slots));
    s->host_directory = malloc((size_t)s->m->total_experts * sizeof(*s->host_directory));
    uint64_t *slab_off = calloc(s->host_nslabs, sizeof(*slab_off));
    if (!s->host_slots || !s->host_directory || !slab_off) {
        free(slab_off);
        free(slab_sizes);
        free(s->host_directory);
        free(s->host_slots);
        s->host_directory = NULL;
        s->host_slots = NULL;
        for (uint32_t i = 0; i < s->host_nslabs; i++)
            ds4_gpu_ergo_host_free(s->host_slabs[i]);
        free(s->host_slabs);
        s->host_slabs = NULL;
        s->host_nslabs = s->host_slab_cap = 0;
        ds4_gpu_ergo_dma_free(s->dma);
        s->dma = NULL;
        return;
    }
    memset(s->host_directory, -1, (size_t)s->m->total_experts * sizeof(*s->host_directory));
    uint32_t n_t0 = 0, n_t1 = 0;
    for (uint32_t i = 0; i < s->host_nslabs && n_t0 < t0_target; i++) {
        uint8_t *base = (uint8_t *)s->host_slabs[i];
        while (n_t0 < t0_target && slab_sizes[i] - slab_off[i] >= small_per) {
            ergo_host_slot *hs = &s->host_slots[n_t0++];
            hs->up = base + slab_off[i];
            hs->down = base + slab_off[i] + small_up_sz;
            hs->key = -1;
            slab_off[i] += small_per;
        }
    }
    for (uint32_t i = 0; i < s->host_nslabs && n_t1 < t1_target; i++) {
        uint8_t *base = (uint8_t *)s->host_slabs[i];
        while (n_t1 < t1_target && slab_sizes[i] - slab_off[i] >= large_per) {
            ergo_host_slot *hs = &s->host_slots[n_t0 + n_t1];
            hs->up = base + slab_off[i];
            hs->down = base + slab_off[i] + large_up;
            hs->key = -1;
            n_t1++;
            slab_off[i] += large_per;
        }
    }
    free(slab_off);
    free(slab_sizes);
    if (n_t0 + n_t1 == 0) {
        free(s->host_directory);
        free(s->host_slots);
        s->host_directory = NULL;
        s->host_slots = NULL;
        for (uint32_t i = 0; i < s->host_nslabs; i++)
            ds4_gpu_ergo_host_free(s->host_slabs[i]);
        free(s->host_slabs);
        s->host_slabs = NULL;
        s->host_nslabs = s->host_slab_cap = 0;
        ds4_gpu_ergo_dma_free(s->dma);
        s->dma = NULL;
        return;
    }
    s->host_t0_begin = 0;
    s->host_t0_end = n_t0;
    s->host_t1_begin = n_t0;
    s->host_t1_end = n_t0 + n_t1;
    s->host_nslots = n_t0 + n_t1;
    s->host_clock[0] = s->host_t0_begin;
    s->host_clock[1] = s->host_t1_begin;
    s->host_cache_bytes = actual_bytes;
    for (uint32_t i = 0; i < 1024; i++)
        s->miss_host_slot[i] = -1;
    fprintf(stderr,
            "ds4: Ergo L2 pinned host cache: %u small + %u large = %u slots (%.2f GiB pinned RAM)\n",
            n_t0, n_t1, s->host_nslots, (double)s->host_cache_bytes / (double)(UINT64_C(1) << 30));
    const char *preload_env = getenv("DS4_ERGO_HOST_PRELOAD");
    if (preload_env && preload_env[0] && strcmp(preload_env, "0") != 0) {
        ergo_host_preload_item *items = calloc(s->host_nslots, sizeof(*items));
        if (items) {
            uint32_t next_t0 = s->host_t0_begin;
            uint32_t next_t1 = s->host_t1_begin;
            uint32_t n_items = 0;
            for (uint32_t l = g_ds4_shape.n_leading_dense; l < DS4_N_LAYER; l++) {
                const ergo_layer *layer = &s->m->layers[l];
                if (s->pinned_layer_base[l] >= 0)
                    continue;
                int htier =
                    (s->two_tier && !(layer->up_bytes <= s->small_up && layer->down_bytes <= s->small_down))
                        ? 1
                        : 0;
                for (uint32_t e = 0; e < layer->n_experts; e++) {
                    uint32_t hidx;
                    if (htier == 1) {
                        if (next_t1 >= s->host_t1_end)
                            continue;
                        hidx = next_t1++;
                    } else {
                        if (next_t0 >= s->host_t0_end)
                            continue;
                        hidx = next_t0++;
                    }
                    items[n_items++] = (ergo_host_preload_item){
                        .up_off = layer->up->abs_offset + (uint64_t)e * layer->up_bytes,
                        .down_off = layer->down->abs_offset + (uint64_t)e * layer->down_bytes,
                        .up_bytes = layer->up_bytes,
                        .down_bytes = layer->down_bytes,
                        .key = layer->expert_base + e,
                        .hidx = hidx,
                        .ok = 0};
                }
            }
            if (n_items > 0) {
                struct timespec t0, t1;
                clock_gettime(CLOCK_MONOTONIC, &t0);
                ergo_host_preload_ctx ctx = {.s = s, .items = items, .count = n_items, .cursor = 0};
                pthread_mutex_init(&ctx.lock, NULL);
                pthread_t threads[ERGO_IO_WORKERS];
                int started = 0;
                int nthreads = n_items < (uint32_t)ERGO_IO_WORKERS ? (int)n_items : (int)ERGO_IO_WORKERS;
                for (int t = 0; t < nthreads; t++) {
                    if (pthread_create(&threads[t], NULL, ergo_host_preload_worker, &ctx) == 0)
                        started++;
                    else
                        break;
                }
                if (started == 0)
                    ergo_host_preload_worker(&ctx);
                for (int t = 0; t < started; t++)
                    pthread_join(threads[t], NULL);
                pthread_mutex_destroy(&ctx.lock);
                uint32_t loaded = 0;
                uint64_t loaded_bytes = 0;
                for (uint32_t i = 0; i < n_items; i++) {
                    if (items[i].ok) {
                        s->host_directory[items[i].key] = (int)items[i].hidx;
                        loaded++;
                        loaded_bytes += items[i].up_bytes + items[i].down_bytes;
                    }
                }
                clock_gettime(CLOCK_MONOTONIC, &t1);
                double dt = (double)(t1.tv_sec - t0.tv_sec) + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-9;
                if (dt <= 0.0)
                    dt = 1e-6;
                fprintf(stderr,
                        "ds4: preloaded %u/%u Ergo experts into L2 pinned RAM (%.2f GiB in %.1fs, %.2f GB/s)\n",
                        loaded, (unsigned)total_unpinned_experts,
                        (double)loaded_bytes / (double)(UINT64_C(1) << 30), dt,
                        (double)loaded_bytes / (dt * 1e9));
            }
            free(items);
        }
    }
}

static void ergo_layer_slot_range(const ergo_session *s, const ergo_layer *l,
                                  uint32_t *lo, uint32_t *hi) {
    if (s->all_resident) {
        *lo = 0;
        *hi = s->nslots;
        return;
    }
    if (s->two_tier) {
        if (l->up_bytes <= s->small_up && l->down_bytes <= s->small_down) {
            *lo = s->tier0_begin;
            *hi = s->tier0_end;
        } else {
            *lo = s->tier1_begin;
            *hi = s->tier1_end;
        }
        return;
    }
    *lo = s->pinned_slots;
    *hi = s->nslots;
}

static uint64_t ergo_host_pin_reserve(uint64_t host_bytes) {
    const char *env = getenv("DS4_ERGO_PIN_RESERVE_GB");
    if (env && env[0]) {
        unsigned long long gb = strtoull(env, NULL, 10);
        if (gb > 0 && gb < 1024)
            return (uint64_t)gb << 30;
    }
    return host_bytes >= (UINT64_C(128) << 30) ? (UINT64_C(24) << 30) : (UINT64_C(20) << 30);
}

static bool ergo_parse_pin_max_layers(uint32_t *out) {
    const char *env = getenv("DS4_ERGO_PIN_MAX_LAYERS");
    if (!env || !env[0])
        return false;
    char *end = NULL;
    errno = 0;
    long val = strtol(env, &end, 10);
    if (errno != 0 || end == env || *end != '\0' || val < 0)
        return false;
    *out = (uint64_t)val > UINT32_MAX ? UINT32_MAX : (uint32_t)val;
    return true;
}

static bool ergo_pin_is_smallest(void) {
    const char *env = getenv("DS4_ERGO_PIN_POLICY");
    if (env && strcmp(env, "leading") == 0)
        return false;
    return true;
}

static double ergo_parse_pin_frac(bool smallest) {
    double def = smallest ? 0.55 : 0.50;
    const char *env = getenv("DS4_ERGO_PIN_FRAC");
    if (!env || !env[0])
        return def;
    char *end = NULL;
    errno = 0;
    double val = strtod(env, &end);
    if (errno != 0 || end == env || *end != '\0' || val != val)
        return def;
    if (val <= 0.0)
        return 0.0;
    if (val > 0.90)
        return 0.90;
    return val;
}

typedef struct ergo_pin_cand {
    uint32_t layer;
    uint64_t bytes;
} ergo_pin_cand;

static int ergo_pin_cand_cmp(const void *a, const void *b) {
    const ergo_pin_cand *ca = (const ergo_pin_cand *)a;
    const ergo_pin_cand *cb = (const ergo_pin_cand *)b;
    if (ca->bytes < cb->bytes)
        return -1;
    if (ca->bytes > cb->bytes)
        return 1;
    if (ca->layer < cb->layer)
        return -1;
    if (ca->layer > cb->layer)
        return 1;
    return 0;
}

static void ergo_plan_pin_order(const ergo_session *s, bool pin_smallest, uint64_t max_pin_bytes,
                                uint32_t max_pin_slots, uint64_t need_pin, uint32_t pin_max_layers,
                                uint32_t *out_order, uint32_t *out_count, uint32_t *out_slots,
                                uint64_t *out_bytes, uint64_t *out_up_bytes,
                                uint64_t *out_down_bytes) {
    *out_count = 0;
    *out_slots = 0;
    *out_bytes = 0;
    *out_up_bytes = 0;
    *out_down_bytes = 0;
    ergo_pin_cand cands[DS4_MAX_LAYER];
    uint32_t n_cand = 0;
    for (uint32_t l = g_ds4_shape.n_leading_dense; l < DS4_N_LAYER && l < DS4_MAX_LAYER; l++) {
        const ergo_layer *layer = &s->m->layers[l];
        if (layer->n_experts == 0)
            continue;
        uint64_t l_bytes = (uint64_t)layer->n_experts * (layer->up_bytes + layer->down_bytes);
        cands[n_cand++] = (ergo_pin_cand){.layer = l, .bytes = l_bytes};
    }
    if (pin_smallest && n_cand > 1)
        qsort(cands, n_cand, sizeof(cands[0]), ergo_pin_cand_cmp);
    for (uint32_t i = 0; i < n_cand; i++) {
        if (*out_count >= pin_max_layers)
            break;
        if (!pin_smallest && *out_bytes >= need_pin)
            break;
        uint32_t l = cands[i].layer;
        const ergo_layer *layer = &s->m->layers[l];
        uint32_t nl = layer->n_experts;
        uint64_t l_up = (uint64_t)nl * layer->up_bytes;
        uint64_t l_down = (uint64_t)nl * layer->down_bytes;
        uint64_t l_bytes = l_up + l_down;
        if (*out_bytes + l_bytes > max_pin_bytes || *out_slots + nl > max_pin_slots) {
            if (pin_smallest)
                continue;
            break;
        }
        out_order[(*out_count)++] = l;
        *out_slots += nl;
        *out_bytes += l_bytes;
        *out_up_bytes += l_up;
        *out_down_bytes += l_down;
    }
}

static bool ergo_pin_layer_range(ergo_session *s, uint32_t l, uint32_t slot_base) {
    const ergo_layer *layer = &s->m->layers[l];
    uint32_t nl = layer->n_experts;
    for (uint32_t e = 0; e < nl; e++) {
        uint32_t slot_idx = slot_base + e;
        ergo_slot *slot = &s->io.slots[slot_idx];
        uint32_t key = layer->expert_base + e;
        slot->key = (int)key;
        slot->age = UINT64_MAX;
        s->directory[key] = (int)slot_idx;
        s->io.jobs[e] = (ergo_job){
            .up_off = layer->up->abs_offset + (uint64_t)e * layer->up_bytes,
            .down_off = layer->down->abs_offset + (uint64_t)e * layer->down_bytes,
            .up_bytes = layer->up_bytes,
            .down_bytes = layer->down_bytes,
            .up_ptr = slot->up_ptr,
            .down_ptr = slot->down_ptr,
            .up_tensor = slot->up,
            .down_tensor = slot->down,
            .up_dst_off = 0,
            .down_dst_off = 0,
            .pairs = 1,
            .index = e};
    }
    ergo_start_reads(&s->io, nl);
    if (!ergo_wait_reads(&s->io, nl, NULL))
        return false;
#ifdef __linux__
    (void)posix_fadvise(s->io.fd, (off_t)layer->up->abs_offset, (off_t)layer->up->bytes,
                        POSIX_FADV_DONTNEED);
    (void)posix_fadvise(s->io.fd, (off_t)layer->down->abs_offset, (off_t)layer->down->bytes,
                        POSIX_FADV_DONTNEED);
#endif
    s->pinned_layer_base[l] = (int32_t)slot_base;
    return true;
}

static bool ergo_pin_leading_layers(ergo_session *s, uint64_t host_bytes) {
    if (!s->io.use_device || getenv("DS4_ERGO_NO_PIN"))
        return true;
    if (s->all_resident) {
        uint32_t pinned_slots = 0;
        uint64_t pinned_bytes = 0;
        uint32_t n_pinned_layers = 0;
        for (uint32_t l = g_ds4_shape.n_leading_dense; l < DS4_N_LAYER && l < DS4_MAX_LAYER; l++) {
            const ergo_layer *layer = &s->m->layers[l];
            if (layer->n_experts == 0)
                continue;
            if (!ergo_pin_layer_range(s, l, layer->expert_base))
                return false;
            pinned_slots += layer->n_experts;
            pinned_bytes += layer->up->bytes + layer->down->bytes;
            n_pinned_layers++;
        }
        s->pinned_slots = pinned_slots;
        if (pinned_slots > 0)
            fprintf(stderr,
                    "ds4: pinned %u Ergo expert pairs (policy=all-resident, %u layers, %.2f GiB) in VRAM, "
                    "0.00 GiB remaining for page cache\n",
                    pinned_slots, n_pinned_layers, ds4_bytes_to_gib(pinned_bytes));
        return true;
    }
#ifdef __linux__
    uint64_t reserve = ergo_host_pin_reserve(host_bytes);
    if (host_bytes <= reserve)
        return true;
    bool pin_smallest = ergo_pin_is_smallest();
    double pin_frac = ergo_parse_pin_frac(pin_smallest);
    if (pin_frac <= 0.0)
        return true;
    uint32_t pin_max_layers = UINT32_MAX;
    bool has_pin_max = ergo_parse_pin_max_layers(&pin_max_layers);
    if (has_pin_max && pin_max_layers == 0)
        return true;
    uint64_t target_ram = host_bytes - reserve;
    if (!pin_smallest && s->m->total_expert_bytes <= target_ram)
        return true;
    if (s->two_tier) {
        if (s->planned_pin_count == 0)
            return true;
    } else {
        if (s->nslots <= DS4_N_EXPERT_USED * 4)
            return true;
        uint32_t max_pin_slots = (uint32_t)((double)s->nslots * pin_frac);
        if (max_pin_slots > s->nslots - DS4_N_EXPERT_USED * 4)
            max_pin_slots = s->nslots - DS4_N_EXPERT_USED * 4;
        uint64_t need_pin = (!pin_smallest && s->m->total_expert_bytes > target_ram)
                                ? (s->m->total_expert_bytes - target_ram)
                                : 0;
        uint32_t dummy_slots = 0;
        uint64_t dummy_bytes = 0, dummy_up = 0, dummy_down = 0;
        ergo_plan_pin_order(s, pin_smallest, UINT64_MAX, max_pin_slots, need_pin, pin_max_layers,
                            s->planned_pin_order, &s->planned_pin_count, &dummy_slots,
                            &dummy_bytes, &dummy_up, &dummy_down);
        if (s->planned_pin_count == 0)
            return true;
    }
    uint32_t pinned_slots = 0;
    uint64_t pinned_bytes = 0;
    for (uint32_t i = 0; i < s->planned_pin_count; i++) {
        uint32_t l = s->planned_pin_order[i];
        const ergo_layer *layer = &s->m->layers[l];
        if (!ergo_pin_layer_range(s, l, pinned_slots))
            return false;
        pinned_slots += layer->n_experts;
        pinned_bytes += layer->up->bytes + layer->down->bytes;
    }
    s->pinned_slots = pinned_slots;
    if (pinned_slots > 0)
        fprintf(stderr,
                "ds4: pinned %u Ergo expert pairs (policy=%s, %u layers, %.2f GiB) in VRAM, %.2f GiB "
                "remaining for page cache\n",
                pinned_slots, pin_smallest ? "smallest" : "leading", s->planned_pin_count,
                ds4_bytes_to_gib(pinned_bytes),
                ds4_bytes_to_gib(s->m->total_expert_bytes > pinned_bytes
                                     ? s->m->total_expert_bytes - pinned_bytes
                                     : 0));
    return true;
#else
    (void)host_bytes;
    return true;
#endif
}

static bool ergo_session_create(ds4_session *session, ds4_engine *e, uint32_t ctx) {
    if (!ds4_gpu_ergo_bind_device(e->gpu_cfg.device_indices[0]))
        return false;
    ergo_session *s = calloc(1, sizeof(*s));
    if (!s)
        return false;
    session->ergo = s;
    s->m = e->ergo;
    s->ctx = ctx;
    for (uint32_t l = 0; l < DS4_MAX_LAYER; l++)
        s->pinned_layer_base[l] = -1;
    for (unsigned i = 0; i < 1024u; i++)
        s->miss_host_slot[i] = -1;
#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD)
    if (e->backend == DS4_BACKEND_CUDA) {
        const char *kv_dtype_env = getenv("DS4_ERGO_KV_DTYPE");
        if (kv_dtype_env && kv_dtype_env[0]) {
            if (strcmp(kv_dtype_env, "fp8") == 0 || strcmp(kv_dtype_env, "e4m3") == 0)
                s->kv_dtype = 2u;
            else if (strcmp(kv_dtype_env, "bf16") == 0)
                s->kv_dtype = 1u;
            else if (strcmp(kv_dtype_env, "f32") == 0 || strcmp(kv_dtype_env, "fp32") == 0)
                s->kv_dtype = 0u;
        } else if (ergo_env_on("DS4_ERGO_KV_FP8")) {
            s->kv_dtype = 2u;
        }
    }
#endif
    s->reuse_gating_alpha = e->reuse_gating_alpha;
    s->disable_reuse_gating = false;
    const char *cache_policy = getenv("DS4_ERGO_CACHE_POLICY");
    s->use_slru = !(cache_policy && strcmp(cache_policy, "lru") == 0);
    ergo_io *io = &s->io;
    pthread_mutex_init(&io->lock, NULL);
    pthread_cond_init(&io->work, NULL);
    pthread_cond_init(&io->finished, NULL);
    io->fd = e->model.fd;
    io->direct_fd = -1;
    /* Default to pread (sequential readahead, lock-free page-cache reads);
     * opt-in to mmap memcpy via DS4_ERGO_MMAP_COPY because cold-page
     * MAP_PRIVATE faults serialize under mmap_lock. */
    if (getenv("DS4_ERGO_MMAP_COPY") != NULL) {
        io->map = e->model.map;
        io->map_size = e->model.size;
    }
    s->emb_map = e->model.map;
    s->emb_map_size = e->model.size;
    s->opt_zero_copy_spec = ergo_env_on("DS4_ERGO_ZERO_COPY_SPEC");
    s->opt_split_dma = ergo_env_on("DS4_ERGO_SPLIT_DMA");
    s->opt_gpu_router = ergo_env_on("DS4_ERGO_GPU_ROUTER");
    s->opt_cuda_graph = ergo_env_on("DS4_ERGO_CUDA_GRAPH");
#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD)
    s->opt_shared_overlap = ergo_env_on("DS4_ERGO_SHARED_OVERLAP");
#else
    s->opt_shared_overlap = false;
#endif
    {
        const char *batch_misses_env = getenv("DS4_ERGO_BATCH_MISSES");
        s->opt_batch_misses = !(batch_misses_env && batch_misses_env[0] != '\0' &&
                                strcmp(batch_misses_env, "0") == 0);
    }
    if (s->opt_cuda_graph) {
        s->pinned_graphs = (ds4_ergo_graph_exec **)calloc(DS4_N_LAYER, sizeof(*s->pinned_graphs));
        s->pinned_graph_fused_tail = (bool *)calloc(DS4_N_LAYER, sizeof(*s->pinned_graph_fused_tail));
        s->pinned_graph_norm_ready = (bool *)calloc(DS4_N_LAYER, sizeof(*s->pinned_graph_norm_ready));
        if (s->pinned_graphs && s->pinned_graph_fused_tail && s->pinned_graph_norm_ready) {
            s->pinned_graph_count = DS4_N_LAYER;
        } else {
            free(s->pinned_graphs);
            free(s->pinned_graph_fused_tail);
            free(s->pinned_graph_norm_ready);
            s->pinned_graphs = NULL;
            s->pinned_graph_fused_tail = NULL;
            s->pinned_graph_norm_ready = NULL;
            s->opt_cuda_graph = false;
        }
    }
    s->opt_emb_mmap = ergo_env_on("DS4_ERGO_EMB_MMAP");
    io->use_device = ergo_use_device_weights();
    io->device_id = e->gpu_cfg.device_indices[0];
    const char *prof_env = getenv("DS4_ERGO_PROFILE");
    if (prof_env && prof_env[0] != '\0' && strcmp(prof_env, "0") != 0) {
        s->prof = ds4_gpu_ergo_prof_create(io->device_id);
        if (s->prof) {
            s->prof_enabled = true;
            const char *every_env = getenv("DS4_ERGO_PROFILE_EVERY");
            if (every_env && every_env[0] != '\0') {
                int ev = atoi(every_env);
                if (ev > 0)
                    s->prof_every = (uint32_t)ev;
            }
        }
    }
    uint64_t host_bytes = 0;
#ifdef __linux__
    host_bytes = glm_graph_host_memory_bytes();
    if (!host_bytes) {
        long pages = sysconf(_SC_PHYS_PAGES), size = sysconf(_SC_PAGESIZE);
        if (pages > 0 && size > 0)
            host_bytes = (uint64_t)pages * (uint64_t)size;
    }
#endif
#if defined(__linux__) && defined(O_DIRECT)
    bool any_aligned = false;
    for (uint32_t l = g_ds4_shape.n_leading_dense; l < DS4_N_LAYER; l++) {
        if (!((s->m->layers[l].up_bytes | s->m->layers[l].down_bytes) & 4095)) {
            any_aligned = true;
            break;
        }
    }
    bool skip_direct = false;
    if (io->use_device && host_bytes && !getenv("DS4_ERGO_FORCE_DIRECT") &&
        (host_bytes >= e->model.size || s->m->budget >= e->model.size - host_bytes))
        skip_direct = true;
    if (!skip_direct && e->ssd_streaming && e->model.size > s->m->budget && any_aligned) {
        char file[64];
        snprintf(file, sizeof(file), "/proc/self/fd/%d", io->fd);
        io->direct_fd = open(file, O_RDONLY | O_DIRECT | O_CLOEXEC);
#ifndef DS4_ROCM_BUILD
        io->direct_decode = ds4_gpu_device_is_spark() != 0;
        io->use_direct = io->direct_decode;
#endif
    }
#endif
    ds4_context_memory memory = ergo_session_context_memory(s, ctx, e->prefill_chunk);
    uint64_t d = DS4_N_EMBD, k = DS4_N_EXPERT_USED, n = DS4_N_EXPERT;
    uint64_t kvd = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    uint64_t maxmid = g_ds4_shape.n_ff_shared > g_ds4_shape.n_ff_dense ? g_ds4_shape.n_ff_shared
                                                                       : g_ds4_shape.n_ff_dense;
    if (maxmid < DS4_N_FF_EXP)
        maxmid = DS4_N_FF_EXP;
    uint64_t logical_slots = s->m->total_experts;
    uint64_t per = s->m->max_up_bytes + s->m->max_down_bytes;
    uint64_t full_bytes = s->m->total_expert_bytes;
    uint64_t budget = s->m->budget;
    pthread_mutex_lock(&s->m->budget_lock);
    uint64_t current = budget > s->m->resident ? budget - s->m->resident : 0;
    uint64_t share =
        e->placement_session_count_hint > 1 ? current / e->placement_session_count_hint : current;
    current = current > e->ergo_session_bytes ? current - e->ergo_session_bytes : 0;
    if (share < current)
        current = share;
    /* The default chunk is a throughput target. Fit its temporary buffers
     * after reserving the permanent KV history and at least one expert pair. */
    uint64_t minimum_cache = e->ssd_streaming ? per : full_bytes;
    if (!e->prefill_chunk && current >= minimum_cache) {
        while (memory.prefill_cap > 1 && memory.total_bytes > current - minimum_cache)
            memory = ergo_session_context_memory(s, ctx, memory.prefill_cap / 2);
    }
    bool metal_over_budget = e->backend == DS4_BACKEND_METAL && e->model.size > budget;
    bool has_smaller_cap = (e->ssd_streaming_cache_bytes && e->ssd_streaming_cache_bytes < full_bytes) ||
                           (e->ssd_streaming_cache_experts && e->ssd_streaming_cache_experts < logical_slots);
    bool fits_all = current >= memory.total_bytes && current - memory.total_bytes >= full_bytes;
    bool use_all_resident = fits_all && (!e->ssd_streaming || (!has_smaller_cap && !metal_over_budget));
    uint64_t avail_bytes = current > memory.total_bytes ? current - memory.total_bytes : 0;
    const char *hc_env = getenv("DS4_ERGO_HOST_CACHE_GB");
    bool want_host_cache = io->use_device && hc_env && hc_env[0] && strcmp(hc_env, "0") != 0;
    uint64_t scratch_reserve = 0;
    if (!use_all_resident && e->ssd_streaming && want_host_cache && avail_bytes > 8ull * per + per) {
        scratch_reserve = 8ull * per;
        avail_bytes -= scratch_reserve;
    }
    uint64_t available = avail_bytes / per;
    uint64_t wanted = logical_slots;
    uint32_t plan_pin_layers = 0, plan_pin_slots = 0;
    uint64_t plan_pin_up_bytes = 0, plan_pin_down_bytes = 0;
    uint64_t tier0_slots = 0, tier1_slots = 0;
    uint64_t small_up = 0, small_down = 0, large_up = 0, large_down = 0;
    if (use_all_resident) {
        s->all_resident = true;
        s->reserved = full_bytes + memory.total_bytes;
    } else if (e->ssd_streaming) {
        wanted = available;
        if (e->ssd_streaming_cache_bytes) {
            wanted = e->ssd_streaming_cache_bytes / per;
            if (!wanted) {
                pthread_mutex_unlock(&s->m->budget_lock);
                fprintf(stderr, "ds4: the Ergo SSD cache needs at least one expert pair (%" PRIu64 " bytes)\n",
                        per);
                return false;
            }
        } else if (e->ssd_streaming_cache_experts) {
            wanted = e->ssd_streaming_cache_experts;
        } else if (metal_over_budget) {
            /* Buffered expert reads also populate the macOS file cache. Filling
             * the entire remaining working set with private Metal buffers can
             * force the weights used every token into the VM compressor. On a
             * 128 GiB M5 Max, about 14 GiB of expert pairs sustains decode. */
            wanted = (available + 4) / 5;
        } else if (io->use_device && avail_bytes >= per) {
            uint64_t plan_pin_bytes = 0;
            uint32_t plan_order[DS4_MAX_LAYER];
            uint32_t plan_count = 0;
#ifdef __linux__
            uint64_t reserve = ergo_host_pin_reserve(host_bytes);
            bool pin_smallest = ergo_pin_is_smallest();
            double pin_frac = ergo_parse_pin_frac(pin_smallest);
            uint32_t pin_max_layers = UINT32_MAX;
            bool has_pin_max = ergo_parse_pin_max_layers(&pin_max_layers);
            if (host_bytes > reserve && !getenv("DS4_ERGO_NO_PIN") && pin_frac > 0.0 &&
                !(has_pin_max && pin_max_layers == 0) &&
                (pin_smallest || full_bytes > host_bytes - reserve)) {
                uint64_t need_pin = (!pin_smallest && full_bytes > host_bytes - reserve)
                                        ? (full_bytes - (host_bytes - reserve))
                                        : 0;
                uint64_t max_pin_bytes = (uint64_t)((double)avail_bytes * pin_frac);
                uint64_t min_dyn_bytes = (uint64_t)DS4_N_EXPERT_USED * 4 * per;
                if (avail_bytes > min_dyn_bytes && max_pin_bytes > avail_bytes - min_dyn_bytes)
                    max_pin_bytes = avail_bytes - min_dyn_bytes;
                uint32_t max_pin_slots = available > DS4_N_EXPERT_USED * 4
                                             ? (uint32_t)(available - DS4_N_EXPERT_USED * 4)
                                             : 0;
                ergo_plan_pin_order(s, pin_smallest, max_pin_bytes, max_pin_slots, need_pin,
                                    pin_max_layers, plan_order, &plan_count, &plan_pin_slots,
                                    &plan_pin_bytes, &plan_pin_up_bytes, &plan_pin_down_bytes);
                plan_pin_layers = plan_count;
            }
#endif
            bool is_pinned[DS4_MAX_LAYER] = {0};
            for (uint32_t i = 0; i < plan_count; i++)
                is_pinned[plan_order[i]] = true;
            small_up = UINT64_MAX;
            small_down = UINT64_MAX;
            for (uint32_t l = g_ds4_shape.n_leading_dense; l < DS4_N_LAYER && l < DS4_MAX_LAYER; l++) {
                if (is_pinned[l])
                    continue;
                const ergo_layer *layer = &s->m->layers[l];
                if (layer->up_bytes < small_up)
                    small_up = layer->up_bytes;
                if (layer->down_bytes < small_down)
                    small_down = layer->down_bytes;
                if (layer->up_bytes > large_up)
                    large_up = layer->up_bytes;
                if (layer->down_bytes > large_down)
                    large_down = layer->down_bytes;
            }
            uint32_t n_small_layers = 0, n_large_layers = 0;
            uint64_t total_small_experts = 0, total_large_experts = 0;
            for (uint32_t l = g_ds4_shape.n_leading_dense; l < DS4_N_LAYER && l < DS4_MAX_LAYER; l++) {
                if (is_pinned[l])
                    continue;
                const ergo_layer *layer = &s->m->layers[l];
                if (layer->up_bytes <= small_up && layer->down_bytes <= small_down) {
                    n_small_layers++;
                    total_small_experts += layer->n_experts;
                } else {
                    n_large_layers++;
                    total_large_experts += layer->n_experts;
                }
            }
            uint64_t small_per = small_up + small_down;
            uint64_t large_per = large_up + large_down;
            uint64_t rem_bytes = avail_bytes - plan_pin_bytes;
            uint64_t min_tier = (uint64_t)DS4_N_EXPERT_USED * 4;
            if (n_small_layers > 0 && n_large_layers > 0 && small_per < large_per &&
                rem_bytes >= min_tier * small_per + min_tier * large_per) {
                double small_w = (double)total_small_experts * (double)small_per;
                double large_w = (double)total_large_experts * (double)large_per;
                double w1 = large_w / (small_w + large_w);
                tier1_slots = (uint64_t)((double)rem_bytes * w1) / large_per;
                if (tier1_slots < min_tier)
                    tier1_slots = min_tier;
                if (tier1_slots > total_large_experts)
                    tier1_slots = total_large_experts;
                uint64_t max_t1 = (rem_bytes - min_tier * small_per) / large_per;
                if (tier1_slots > max_t1)
                    tier1_slots = max_t1;
                tier0_slots = (rem_bytes - tier1_slots * large_per) / small_per;
                if (tier0_slots > total_small_experts) {
                    tier0_slots = total_small_experts;
                    uint64_t extra_t1 = (rem_bytes - tier0_slots * small_per) / large_per;
                    if (extra_t1 > total_large_experts)
                        extra_t1 = total_large_experts;
                    if (extra_t1 > tier1_slots)
                        tier1_slots = extra_t1;
                }
                s->two_tier = true;
                s->planned_pin_layers = plan_pin_layers;
                s->planned_pin_slots = plan_pin_slots;
                s->planned_pin_count = plan_count;
                for (uint32_t i = 0; i < plan_count; i++)
                    s->planned_pin_order[i] = plan_order[i];
                s->tier0_begin = plan_pin_slots;
                s->tier0_end = plan_pin_slots + (uint32_t)tier0_slots;
                s->tier1_begin = s->tier0_end;
                s->tier1_end = plan_pin_slots + (uint32_t)tier0_slots + (uint32_t)tier1_slots;
                s->small_up = small_up;
                s->small_down = small_down;
                wanted = (uint64_t)s->tier1_end;
                s->reserved = plan_pin_bytes + tier0_slots * small_per + tier1_slots * large_per +
                              memory.total_bytes;
            }
        }
        if (!s->two_tier) {
            if (wanted > logical_slots)
                wanted = logical_slots;
            if (wanted > available)
                wanted = available;
            if (!wanted || wanted > available) {
                pthread_mutex_unlock(&s->m->budget_lock);
                fprintf(stderr, "ds4: Ergo context and expert cache exceed the GPU budget; use --ssd-streaming or "
                                "reduce --ctx\n");
                return false;
            }
            s->reserved = wanted * per + memory.total_bytes;
        }
    } else {
        pthread_mutex_unlock(&s->m->budget_lock);
        fprintf(stderr, "ds4: Ergo context and expert cache exceed the GPU budget; use --ssd-streaming or "
                        "reduce --ctx\n");
        return false;
    }
    s->reserved += scratch_reserve;
    e->ergo_session_bytes += s->reserved;
    pthread_mutex_unlock(&s->m->budget_lock);
    s->batch = memory.prefill_cap;
    uint64_t b = s->batch;
    s->nslots = (uint32_t)wanted;
    io->jobs = calloc((size_t)n * 4, sizeof(*io->jobs));
    io->done = calloc(n, sizeof(*io->done));
    io->miss_rem = calloc(n, sizeof(*io->miss_rem));
    io->slots = calloc(wanted, sizeof(*io->slots));
    s->directory = malloc(logical_slots * sizeof(*s->directory));
    s->kv = calloc(DS4_N_LAYER, sizeof(*s->kv));
    s->last_experts = calloc((size_t)DS4_N_LAYER * k, sizeof(*s->last_experts));
    s->last_count = calloc(DS4_N_LAYER, sizeof(*s->last_count));
    s->pf_issued_layer = calloc(DS4_N_LAYER, sizeof(*s->pf_issued_layer));
    s->pf_hits_layer = calloc(DS4_N_LAYER, sizeof(*s->pf_hits_layer));
    if (s->m->emb_type != DS4_TENSOR_F32)
        s->emb_raw = malloc(s->m->emb_row_bytes);
    if (!io->jobs || !io->done || !io->miss_rem || !io->slots || !s->directory || !s->kv || !s->last_experts ||
        !s->last_count || !s->pf_issued_layer || !s->pf_hits_layer ||
        (s->m->emb_type != DS4_TENSOR_F32 && !s->emb_raw))
        return false;
    memset(s->directory, -1, logical_slots * sizeof(*s->directory));
    for (uint32_t j = 0; j < wanted; j++)
        io->slots[j].key = -1;
    for (uint32_t l = 0; l < DS4_N_LAYER; l++) {
        uint64_t kv_bytes =
            ergo_kv_bytes(s->kv_dtype, ergo_kv_capacity(s, l), DS4_N_HEAD_KV, DS4_N_HEAD_DIM);
        if (!(s->kv[l] = ds4_gpu_tensor_alloc(kv_bytes)))
            return false;
    }
    s->rope = ergo_alloc(b * DS4_N_HEAD_DIM);
    s->state = ergo_alloc(b * d);
    s->norm = ergo_alloc(b * d);
    if (DS4_HADAMARD_BLOCK_SIZE == 128u) {
        s->norm_had = ergo_alloc(b * d);
        if (!s->norm_had)
            return false;
    }
    s->qkv = ergo_alloc(b * (d + 2 * kvd));
    s->q = ergo_alloc(b * d);
    s->attn = ergo_alloc(b * d);
    s->branch = ergo_alloc(b * d);
    s->mid = ergo_alloc(b * maxmid);
    uint64_t sh_maxmid = g_ds4_shape.n_ff_shared > g_ds4_shape.n_ff_dense ? g_ds4_shape.n_ff_shared
                                                                           : g_ds4_shape.n_ff_dense;
    if (sh_maxmid == 0)
        sh_maxmid = maxmid;
    s->shared = ergo_alloc(b * d);
    s->sh_mid = ergo_alloc(b * sh_maxmid);
    s->sh_branch = ergo_alloc(b * d);
    s->expert_x = ergo_alloc(b * d);
    s->expert_y = ergo_alloc(b * d);
    s->routes = ergo_alloc(b * k * d);
    s->map = ergo_alloc(2 * b * k);
    s->prob = ergo_alloc(b * k);
    s->route_exps = ds4_gpu_tensor_alloc((uint64_t)k * sizeof(uint32_t));
    s->scores = ergo_alloc(b * n);
    s->head = ergo_alloc(DS4_N_VOCAB);
    s->map_host = ds4_gpu_ergo_host_alloc((uint64_t)2 * b * k * sizeof(int));
    s->router_ids = calloc((size_t)b * k, sizeof(*s->router_ids));
    s->router_cursor = calloc(n, sizeof(*s->router_cursor));
    s->route_exps_host = ds4_gpu_ergo_host_alloc((uint64_t)k * sizeof(uint32_t));
    s->scores_host = ds4_gpu_ergo_host_alloc((uint64_t)b * n * sizeof(float));
    s->prob_host = ds4_gpu_ergo_host_alloc((uint64_t)b * k * sizeof(float));
    s->emb_host = ds4_gpu_ergo_host_alloc((uint64_t)b * d * sizeof(float));
    s->rope_host = ds4_gpu_ergo_host_alloc((uint64_t)b * DS4_N_HEAD_DIM * sizeof(float));
    if (!s->rope || !s->state || !s->norm || !s->qkv || !s->q || !s->attn || !s->branch || !s->mid ||
        !s->shared || !s->sh_mid || !s->sh_branch || !s->expert_x || !s->expert_y || !s->routes || !s->map || !s->prob ||
        !s->route_exps || !s->scores || !s->head || !s->map_host || !s->router_ids || !s->router_cursor ||
        !s->route_exps_host || !s->scores_host || !s->prob_host || !s->emb_host || !s->rope_host)
        return false;
    if (s->opt_cuda_graph) {
        s->d_pos = ds4_gpu_tensor_alloc(sizeof(uint32_t));
        s->attn_scratch = ds4_gpu_tensor_alloc((uint64_t)DS4_N_HEAD * 16u * 132u * sizeof(float));
        if (!s->d_pos || !s->attn_scratch) {
            ds4_gpu_tensor_free(s->d_pos);
            ds4_gpu_tensor_free(s->attn_scratch);
            s->d_pos = NULL;
            s->attn_scratch = NULL;
            s->opt_cuda_graph = false;
        }
    }
    if (io->use_device && !s->all_resident) {
        s->spec_norm = ergo_alloc(d);
        s->spec_scores = ergo_alloc(n);
        s->spec_scores_host = ds4_gpu_ergo_host_alloc(n * sizeof(float));
        if (!s->spec_norm || !s->spec_scores || !s->spec_scores_host)
            return false;
    }
    uint32_t n_map_views = b * k < 64u ? b * k : 64u;
    for (uint32_t i = 0; i < n_map_views; i++) {
        if (!(s->map_row_views[i] = ds4_gpu_tensor_view(s->map, (uint64_t)i * 8, 8)))
            return false;
    }
    uint32_t n_route_views = k < 64u ? k : 64u;
    for (uint32_t i = 0; i < n_route_views; i++) {
        if (!(s->routes_row_views[i] = ds4_gpu_tensor_view(s->routes, (uint64_t)i * d * sizeof(float),
                                                           (uint64_t)d * sizeof(float))))
            return false;
    }
    if (s->batch >= DS4_ERGO_MULTI_MAX) {
        for (uint32_t i = 0; i < DS4_ERGO_MULTI_MAX; i++) {
            if (!(s->mid_row_views[i] = ds4_gpu_tensor_view(s->mid, (uint64_t)i * DS4_N_FF_EXP * sizeof(float),
                                                            (uint64_t)DS4_N_FF_EXP * sizeof(float))))
                return false;
        }
    }
    if (io->use_device) {
        uint64_t up_slab_bytes = 0, down_slab_bytes = 0;
        if (s->all_resident) {
            for (uint32_t l = g_ds4_shape.n_leading_dense; l < DS4_N_LAYER; l++) {
                const ergo_layer *layer = &s->m->layers[l];
                up_slab_bytes += (uint64_t)layer->n_experts * layer->up_bytes;
                down_slab_bytes += (uint64_t)layer->n_experts * layer->down_bytes;
            }
        } else if (s->two_tier) {
            up_slab_bytes = plan_pin_up_bytes + tier0_slots * small_up + tier1_slots * large_up;
            down_slab_bytes = plan_pin_down_bytes + tier0_slots * small_down + tier1_slots * large_down;
        } else {
            up_slab_bytes = (uint64_t)wanted * s->m->max_up_bytes;
            down_slab_bytes = (uint64_t)wanted * s->m->max_down_bytes;
        }
        s->slot_up_slab = ds4_gpu_tensor_alloc(up_slab_bytes);
        s->slot_down_slab = ds4_gpu_tensor_alloc(down_slab_bytes);
        if (!s->slot_up_slab || !s->slot_down_slab)
            return false;
        if (s->all_resident) {
            uint64_t up_off = 0, down_off = 0;
            for (uint32_t l = g_ds4_shape.n_leading_dense; l < DS4_N_LAYER; l++) {
                const ergo_layer *layer = &s->m->layers[l];
                for (uint32_t j = 0; j < layer->n_experts; j++) {
                    ergo_slot *slot = &io->slots[layer->expert_base + j];
                    slot->up = ds4_gpu_tensor_view(s->slot_up_slab, up_off, layer->up_bytes);
                    slot->down = ds4_gpu_tensor_view(s->slot_down_slab, down_off, layer->down_bytes);
                    slot->up_ptr = slot->down_ptr = NULL;
                    if (!slot->up || !slot->down)
                        return false;
                    up_off += layer->up_bytes;
                    down_off += layer->down_bytes;
                }
            }
        } else if (s->two_tier) {
            uint64_t up_off = 0, down_off = 0;
            uint32_t slot_idx = 0;
            for (uint32_t li = 0; li < s->planned_pin_count; li++) {
                const ergo_layer *layer = &s->m->layers[s->planned_pin_order[li]];
                for (uint32_t j = 0; j < layer->n_experts; j++, slot_idx++) {
                    ergo_slot *slot = &io->slots[slot_idx];
                    slot->up = ds4_gpu_tensor_view(s->slot_up_slab, up_off, layer->up_bytes);
                    slot->down = ds4_gpu_tensor_view(s->slot_down_slab, down_off, layer->down_bytes);
                    slot->up_ptr = slot->down_ptr = NULL;
                    if (!slot->up || !slot->down)
                        return false;
                    up_off += layer->up_bytes;
                    down_off += layer->down_bytes;
                }
            }
            for (uint64_t j = 0; j < tier0_slots; j++, slot_idx++) {
                ergo_slot *slot = &io->slots[slot_idx];
                slot->up = ds4_gpu_tensor_view(s->slot_up_slab, up_off, small_up);
                slot->down = ds4_gpu_tensor_view(s->slot_down_slab, down_off, small_down);
                slot->up_ptr = slot->down_ptr = NULL;
                if (!slot->up || !slot->down)
                    return false;
                up_off += small_up;
                down_off += small_down;
            }
            for (uint64_t j = 0; j < tier1_slots; j++, slot_idx++) {
                ergo_slot *slot = &io->slots[slot_idx];
                slot->up = ds4_gpu_tensor_view(s->slot_up_slab, up_off, large_up);
                slot->down = ds4_gpu_tensor_view(s->slot_down_slab, down_off, large_down);
                slot->up_ptr = slot->down_ptr = NULL;
                if (!slot->up || !slot->down)
                    return false;
                up_off += large_up;
                down_off += large_down;
            }
        } else {
            for (uint64_t j = 0; j < wanted; j++) {
                ergo_slot *slot = &io->slots[j];
                slot->up = ds4_gpu_tensor_view(s->slot_up_slab, j * s->m->max_up_bytes, s->m->max_up_bytes);
                slot->down = ds4_gpu_tensor_view(s->slot_down_slab, j * s->m->max_down_bytes, s->m->max_down_bytes);
                slot->up_ptr = slot->down_ptr = NULL;
                if (!slot->up || !slot->down)
                    return false;
            }
        }
    }
    for (int t = 0; t < ERGO_IO_WORKERS; t++) {
        if (pthread_create(io->workers + t, NULL, ergo_reader, io) != 0)
            return false;
        io->started++;
    }
    double cache_gib = s->all_resident ? (double)full_bytes / (1ull << 30)
                                       : (double)(s->reserved - memory.total_bytes) / (1ull << 30);
    fprintf(stderr,
            "ds4: Ergo SSD capacity %u expert pairs (%.2f GiB), KV %.2f GiB, prefill chunk %u, %s, O_DIRECT %s\n",
            s->nslots, cache_gib, (double)memory.raw_bytes / (1ull << 30), s->batch,
            io->use_device ? "device-vram" : "managed",
            io->direct_fd >= 0 ? "enabled" : "disabled");
    if (!ergo_pin_leading_layers(s, host_bytes))
        return false;
    if (s->two_tier)
        fprintf(stderr,
                "ds4: Ergo 2-tier VRAM cache: %u pinned + %u small (%.2f MiB) + %u large (%.2f MiB) = %u slots "
                "(%.2f GiB)\n",
                s->pinned_slots, s->tier0_end - s->tier0_begin,
                (double)(s->small_up + s->small_down) / (1024.0 * 1024.0), s->tier1_end - s->tier1_begin,
                (double)(large_up + large_down) / (1024.0 * 1024.0), s->nslots, cache_gib);
    ergo_lru_init(s);
    ergo_host_cache_init(s, host_bytes, large_up, large_down);
    if (io->use_device && !s->all_resident && s->dma != NULL && s->host_nslots > 0) {
        uint64_t up_per = s->two_tier ? s->small_up : s->m->max_up_bytes;
        uint64_t down_per = s->two_tier ? s->small_down : s->m->max_down_bytes;
        s->scratch_up_slab = ds4_gpu_tensor_alloc(8ull * up_per);
        s->scratch_down_slab = ds4_gpu_tensor_alloc(8ull * down_per);
        if (!s->scratch_up_slab || !s->scratch_down_slab)
            return false;
        for (unsigned buf = 0; buf < 2u; buf++) {
            for (unsigned i = 0; i < 4u; i++) {
                uint64_t idx = (uint64_t)buf * 4ull + i;
                s->spec_scratch[buf][i] = (ergo_slot){
                    .up = ds4_gpu_tensor_view(s->scratch_up_slab, idx * up_per, up_per),
                    .down = ds4_gpu_tensor_view(s->scratch_down_slab, idx * down_per, down_per),
                    .key = -1};
                if (!s->spec_scratch[buf][i].up || !s->spec_scratch[buf][i].down)
                    return false;
            }
        }
        if (s->two_tier) {
            s->scratch_t1_up_slab = ds4_gpu_tensor_alloc(8ull * large_up);
            s->scratch_t1_down_slab = ds4_gpu_tensor_alloc(8ull * large_down);
            if (!s->scratch_t1_up_slab || !s->scratch_t1_down_slab)
                return false;
            for (unsigned buf = 0; buf < 2u; buf++) {
                for (unsigned i = 0; i < 4u; i++) {
                    uint64_t idx = (uint64_t)buf * 4ull + i;
                    s->spec_scratch_t1[buf][i] = (ergo_slot){
                        .up = ds4_gpu_tensor_view(s->scratch_t1_up_slab, idx * large_up, large_up),
                        .down = ds4_gpu_tensor_view(s->scratch_t1_down_slab, idx * large_down, large_down),
                        .key = -1};
                    if (!s->spec_scratch_t1[buf][i].up || !s->spec_scratch_t1[buf][i].down)
                        return false;
                }
            }
        }
    }
    s->spec_k = 6u;
    const char *no_spec_env = getenv("DS4_ERGO_NO_SPEC");
    if (no_spec_env && no_spec_env[0] && strcmp(no_spec_env, "0") != 0) {
        s->spec_k = 0u;
    } else {
        const char *sk_env = getenv("DS4_ERGO_SPEC_K");
        if (sk_env && sk_env[0]) {
            int sk = atoi(sk_env);
            if (sk < 0) sk = 0;
            if (sk > 8) sk = 8;
            s->spec_k = (uint32_t)sk;
        }
    }
    s->spec_max_dma = 2u;
    {
        const char *smd_env = getenv("DS4_ERGO_SPEC_MAX_DMA");
        if (smd_env && smd_env[0]) {
            int smd = atoi(smd_env);
            if (smd < 0) smd = 0;
            if (smd > 4) smd = 4;
            s->spec_max_dma = (uint32_t)smd;
        }
    }
    if (!ergo_preload(s, e))
        return false;
#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD)
    if (s->opt_gpu_router && io->use_device) {
        uint32_t total_pinned = s->pinned_slots;
        ds4_gpu_tensor **pup = NULL, **pdn = NULL;
        if (total_pinned > 0) {
            pup = malloc(total_pinned * sizeof(*pup));
            pdn = malloc(total_pinned * sizeof(*pdn));
            if (!pup || !pdn) {
                free(pup);
                free(pdn);
                return false;
            }
            for (uint32_t i = 0; i < total_pinned; i++) {
                pup[i] = io->slots[i].up;
                pdn[i] = io->slots[i].down;
            }
        }
        s->router_ctx = ds4_gpu_ergo_router_create(
            io->device_id, total_pinned, pup, pdn,
            s->mid_row_views, s->routes_row_views,
            DS4_HADAMARD_BLOCK_SIZE == 128u ? s->norm_had : s->norm);
        free(pup);
        free(pdn);
    }
#endif
    return true;
}

static float ergo_bf_host(float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    memcpy(&x, &bits, 4);
    return x;
}

static bool ergo_router(ergo_session *s, const ergo_layer *l, uint32_t b, uint32_t *offsets) {
    const uint32_t n = l->n_experts, k = DS4_N_EXPERT_USED;
    const float alpha = (!s->all_resident && !s->disable_reuse_gating && s->reuse_gating_alpha > 0.0f)
                            ? s->reuse_gating_alpha
                            : 0.0f;
    int *ids = s->router_ids;
    memset(offsets, 0, (n + 1) * sizeof(*offsets));
    for (unsigned row = 0; row < b; row++) {
        float *score = s->scores_host + (size_t)row * n;
        int *selected = ids + row * k;
        for (unsigned j = 0; j < k; j++)
            selected[j] = -1;
        for (unsigned i = 0; i < n; i++) {
            score[i] = 1.f / (1.f + expf(-score[i]));
            float v = score[i] + l->bias[i];
            if (alpha > 0.0f && s->directory[l->expert_base + i] >= 0)
                v += alpha;
            unsigned j = 0;
            while (j < k && selected[j] >= 0) {
                float sj = score[selected[j]] + l->bias[selected[j]];
                if (alpha > 0.0f && s->directory[l->expert_base + (uint32_t)selected[j]] >= 0)
                    sj += alpha;
                if (v <= sj)
                    j++;
                else
                    break;
            }
            if (j < k) {
                memmove(selected + j + 1, selected + j, (k - 1 - j) * sizeof(*selected));
                selected[j] = (int)i;
            }
        }
        float sum = 0;
        for (unsigned j = 0; j < k; j++) {
            sum += score[selected[j]];
            offsets[selected[j] + 1]++;
        }
        if (!(sum > 0) || !isfinite(sum))
            return false;
        for (unsigned j = 0; j < k; j++)
            s->prob_host[row * k + j] =
                ergo_bf_host(score[selected[j]] / (sum + 1e-20f) * g_ds4_shape.expert_weight_scale);
    }
    for (unsigned i = 0; i < n; i++)
        offsets[i + 1] += offsets[i];
    uint32_t *cursor = s->router_cursor;
    memcpy(cursor, offsets, n * sizeof(*cursor));
    for (unsigned r = 0; r < b * k; r++) {
        unsigned idx = cursor[ids[r]]++;
        s->map_host[2 * idx] = (int)(r / k);
        s->map_host[2 * idx + 1] = (int)r;
    }
    if (b == 1) {
        for (unsigned r = 0; r < k; r++)
            s->route_exps_host[r] = (uint32_t)ids[r];
        if (!ds4_gpu_ergo_tensor_write_async(s->route_exps, 0, s->route_exps_host,
                                             (uint64_t)k * sizeof(uint32_t)))
            return false;
    }
    return ds4_gpu_ergo_tensor_write_async(s->map, 0, s->map_host, (uint64_t)b * k * 8) &&
           ds4_gpu_ergo_tensor_write_async(s->prob, 0, s->prob_host, (uint64_t)b * k * 4);
}

static bool ergo_rows(ergo_session *s, uint32_t op, uint32_t rows, uint32_t dim, ds4_gpu_tensor *out,
                      ds4_gpu_tensor *aux, const ds4_gpu_tensor *x, const ds4_gpu_tensor *w,
                      const ds4_gpu_tensor *v, const ds4_gpu_tensor *map, unsigned expert, unsigned used) {
    (void)s;
    const ds4_ergo_args p = {
        .op = op, .dim = dim, .rows = rows, .used = used, .expert = expert, .eps = g_ds4_shape.rms_eps};
    return ds4_gpu_ergo_rows(&p, out, aux, x, w, v, map) != 0;
}

static bool ergo_shared(ergo_session *s, ergo_layer *l, unsigned b, unsigned width, bool moe) {
    unsigned d = DS4_N_EMBD;
    ds4_gpu_tensor *mid_buf = moe ? s->sh_mid : s->mid;
    ds4_gpu_tensor *br_buf = moe ? s->sh_branch : s->branch;
    if (!ds4_gpu_ergo_project_relu2(mid_buf, l->w[E_UP], s->norm, l->wtype[E_UP], d, width, b) ||
        !ds4_gpu_ergo_project(br_buf, l->w[E_DOWN], mid_buf, l->wtype[E_DOWN], width, d, b))
        return false;
    return !moe ||
           ergo_rows(s, ERGO_NORM, b, d, s->shared, NULL, br_buf, l->w[E_SHARED], NULL, NULL, 0, 1);
}

static bool ergo_shared_run(ergo_session *s, ergo_layer *l, unsigned b, unsigned width, bool moe,
                            bool overlap) {
    if (overlap)
        ds4_gpu_ergo_shared_fork();
    bool ok = ergo_shared(s, l, b, width, moe);
    if (overlap)
        ds4_gpu_ergo_shared_end();
    return ok;
}

static bool ergo_reserve_l2(ergo_session *s, ergo_layer *l, unsigned layer, const uint32_t *experts,
                            unsigned count, int *slots, bool *hit, ergo_dma_item *dma_list,
                            unsigned *dma_count, bool is_decode) {
    ergo_io *io = &s->io;
    ++s->epoch;
    bool has_l2 = (s->host_nslots > 0 && !s->all_resident && s->host_directory != NULL && s->host_slots != NULL);
    bool use_l2_dma = (has_l2 && dma_list != NULL && dma_count != NULL && s->dma != NULL);
    if (dma_count)
        *dma_count = 0;
    if (has_l2) {
        for (unsigned j = 0; j < count && j < 1024u; j++)
            s->miss_host_slot[j] = -1;
    }
    /* Pin the complete hit set before choosing any victim. Otherwise an
     * early miss can evict a hit needed later in this very batch. */
    for (unsigned j = 0; j < count; j++) {
        uint32_t key = l->expert_base + experts[j];
        slots[j] = s->directory[key];
        hit[j] = slots[j] >= 0;
        if (hit[j]) {
            io->slots[slots[j]].age = s->epoch;
            if (!s->banks[0].up)
                ergo_cache_on_hit(s, (uint32_t)slots[j]);
            s->hits++;
        } else if (has_l2) {
            int hidx = s->host_directory[key];
            if (hidx >= 0) {
                s->host_slots[hidx].age = s->epoch;
                s->host_slots[hidx].ref = 1;
            }
        }
    }
    uint32_t lo, hi;
    ergo_layer_slot_range(s, l, &lo, &hi);
    if (lo >= hi)
        return false;
    unsigned missing = 0, demand_ev = 0;
    for (unsigned j = 0; j < count; j++)
        if (!hit[j]) {
            uint32_t key = l->expert_base + experts[j];
            if (is_decode && use_l2_dma && *dma_count < DS4_ERGO_DMA_EVENTS) {
                unsigned spec_buf = layer & 1u;
                if (s->spec_layer[spec_buf] == layer) {
                    int found_si = -1;
                    for (unsigned si = 0; si < s->spec_count[spec_buf]; si++) {
                        if (s->spec_keys[spec_buf][si] == key) {
                            found_si = (int)si;
                            break;
                        }
                    }
                    if (found_si >= 0) {
                        unsigned si = (unsigned)found_si;
                        s->spec_hits++;
                        s->host_hits++;
                        s->misses++;
                        int32_t promote_slot = -1;
                        if (!s->banks[0].up) {
                            int tier = ergo_slot_tier(s, lo);
                            int32_t cand = ergo_lru_evict_candidate(s, tier, s->epoch);
                            if (cand >= 0) {
                                ergo_slot *cand_slot = io->slots + cand;
                                if (cand_slot->age < s->epoch && cand_slot->up != NULL &&
                                    cand_slot->down != NULL) {
                                    if (cand_slot->key >= 0)
                                        s->directory[cand_slot->key] = -1;
                                    cand_slot->key = (int)key;
                                    cand_slot->age = s->epoch;
                                    ergo_cache_on_miss_insert(s, (uint32_t)cand);
                                    s->directory[key] = cand;
                                    promote_slot = cand;
                                }
                            }
                        }
                        ergo_slot *sp_slot = (s->two_tier && s->spec_tier[spec_buf] == 1)
                                                 ? &s->spec_scratch_t1[spec_buf][si]
                                                 : &s->spec_scratch[spec_buf][si];
                        const ergo_slot *wslot = sp_slot;
                        int32_t dma_promote_slot = promote_slot;
                        if (promote_slot >= 0 && s->opt_zero_copy_spec) {
                            ergo_slot *cand_slot = io->slots + promote_slot;
                            if (ds4_gpu_tensor_bytes(cand_slot->up) == ds4_gpu_tensor_bytes(sp_slot->up) &&
                                ds4_gpu_tensor_bytes(cand_slot->down) == ds4_gpu_tensor_bytes(sp_slot->down)) {
                                ds4_gpu_tensor *tmp_up = cand_slot->up;
                                ds4_gpu_tensor *tmp_dn = cand_slot->down;
                                void *tmp_up_ptr = cand_slot->up_ptr;
                                void *tmp_dn_ptr = cand_slot->down_ptr;
                                cand_slot->up = sp_slot->up;
                                cand_slot->down = sp_slot->down;
                                cand_slot->up_ptr = sp_slot->up_ptr;
                                cand_slot->down_ptr = sp_slot->down_ptr;
                                sp_slot->up = tmp_up;
                                sp_slot->down = tmp_dn;
                                sp_slot->up_ptr = tmp_up_ptr;
                                sp_slot->down_ptr = tmp_dn_ptr;
                                wslot = cand_slot;
                                dma_promote_slot = -1;
                            }
                        }
                        slots[j] = promote_slot;
                        dma_list[*dma_count] = (ergo_dma_item){.j = j,
                                                               .ev = 16u + spec_buf * 4u + si,
                                                               .wslot = wslot,
                                                               .e = experts[j],
                                                               .promote_l1_slot = dma_promote_slot,
                                                               .is_demand = false,
                                                               .h_up_src = NULL,
                                                               .h_down_src = NULL};
                        (*dma_count)++;
                        continue;
                    }
                }
            }
            unsigned best = lo;
            if (s->all_resident) {
                best = key;
            } else if (!s->banks[0].up) {
                int tier = ergo_slot_tier(s, lo);
                int32_t cand = ergo_lru_evict_candidate(s, tier, s->epoch);
                if (cand < 0)
                    return false;
                best = (unsigned)cand;
            } else {
                for (unsigned k = lo + 1; k < hi; k++)
                    if (io->slots[k].age < io->slots[best].age)
                        best = k;
            }
            ergo_slot *slot = io->slots + best;
            if (!s->all_resident && slot->age == s->epoch)
                return false;
            if (!slot->up) {
                uint64_t up_sz = s->all_resident ? l->up_bytes : s->m->max_up_bytes;
                uint64_t down_sz = s->all_resident ? l->down_bytes : s->m->max_down_bytes;
                if (!ergo_alloc_slot(slot, io->use_device, up_sz, down_sz))
                    return false;
            }
            if (slot->key >= 0)
                s->directory[slot->key] = -1;
            slot->key = (int)key;
            slot->age = s->epoch;
            if (!s->all_resident && !s->banks[0].up)
                ergo_cache_on_miss_insert(s, best);
            slots[j] = (int)best;
            s->directory[slot->key] = (int)best;
            s->misses++;
            const void *h_up_src = NULL, *h_down_src = NULL;
            void *h_up_dst = NULL, *h_down_dst = NULL;
            if (has_l2) {
                int hidx = s->host_directory[key];
                if (hidx >= 0) {
                    ergo_host_slot *hslot = &s->host_slots[hidx];
                    hslot->age = s->epoch;
                    hslot->ref = 1;
                    s->host_hits++;
                    if (use_l2_dma && *dma_count < DS4_ERGO_DMA_EVENTS && demand_ev < 16u) {
                        if (is_decode && s->opt_split_dma) {
                            if (s->prof_active)
                                s->prof_pcie_bytes += l->up_bytes + l->down_bytes;
                            dma_list[*dma_count] = (ergo_dma_item){.j = j,
                                                                   .ev = 0u,
                                                                   .wslot = slot,
                                                                   .e = experts[j],
                                                                   .promote_l1_slot = -1,
                                                                   .is_demand = true,
                                                                   .h_up_src = hslot->up,
                                                                   .h_down_src = hslot->down};
                            demand_ev++;
                            (*dma_count)++;
                            continue;
                        }
                        if (!ds4_gpu_ergo_dma_enqueue_pair(s->dma, demand_ev, slot->up, hslot->up,
                                                           l->up_bytes, slot->down, hslot->down,
                                                           l->down_bytes))
                            return false;
                        if (s->prof_active)
                            s->prof_pcie_bytes += l->up_bytes + l->down_bytes;
                        dma_list[*dma_count] = (ergo_dma_item){.j = j,
                                                               .ev = demand_ev,
                                                               .wslot = slot,
                                                               .e = experts[j],
                                                               .promote_l1_slot = -1,
                                                               .is_demand = false,
                                                               .h_up_src = NULL,
                                                               .h_down_src = NULL};
                        demand_ev++;
                        (*dma_count)++;
                        continue;
                    }
                    h_up_src = hslot->up;
                    h_down_src = hslot->down;
                } else {
                    s->host_misses++;
                    int htier =
                        (s->two_tier && !(l->up_bytes <= s->small_up && l->down_bytes <= s->small_down))
                            ? 1
                            : 0;
                    int32_t cand_h = ergo_host_evict_candidate(s, htier, s->epoch);
                    if (cand_h >= 0 && j < 1024u) {
                        ergo_host_slot *hslot = &s->host_slots[cand_h];
                        if (hslot->key >= 0)
                            s->host_directory[hslot->key] = -1;
                        hslot->key = -1;
                        hslot->age = s->epoch;
                        hslot->ref = 0;
                        s->miss_host_slot[j] = cand_h;
                        s->miss_host_key[j] = key;
                        h_up_dst = hslot->up;
                        h_down_dst = hslot->down;
                    }
                }
            }
            io->jobs[missing++] =
                (ergo_job){.up_off = l->up->abs_offset + (uint64_t)experts[j] * l->up_bytes,
                           .down_off = l->down->abs_offset + (uint64_t)experts[j] * l->down_bytes,
                           .up_bytes = l->up_bytes,
                           .down_bytes = l->down_bytes,
                           .up_ptr = slot->up_ptr,
                           .down_ptr = slot->down_ptr,
                           .host_up_src = h_up_src,
                           .host_down_src = h_down_src,
                           .host_up_dst = h_up_dst,
                           .host_down_dst = h_down_dst,
                           .up_tensor = slot->up,
                           .down_tensor = slot->down,
                           .up_dst_off = 0,
                           .down_dst_off = 0,
                           .pairs = 1,
                           .index = j};
            if (!h_up_src)
                s->read_bytes += l->up_bytes + l->down_bytes;
            if (s->prof_active)
                s->prof_pcie_bytes += l->up_bytes + l->down_bytes;
        }
    if (is_decode && s->opt_split_dma && demand_ev > 0 && dma_list != NULL && dma_count != NULL) {
        unsigned last_demand = 0;
        for (unsigned m = 0; m < *dma_count; m++) {
            if (dma_list[m].is_demand)
                last_demand = m;
        }
        for (unsigned m = 0; m < *dma_count; m++) {
            if (!dma_list[m].is_demand)
                continue;
            uint32_t ev = (m == last_demand) ? 0u : UINT32_MAX;
            if (!ds4_gpu_ergo_dma_enqueue_one(s->dma, ev, dma_list[m].wslot->up,
                                              dma_list[m].h_up_src, l->up_bytes))
                return false;
        }
        for (unsigned m = 0; m < *dma_count; m++) {
            if (!dma_list[m].is_demand)
                continue;
            uint32_t ev = (m == last_demand) ? 1u : UINT32_MAX;
            if (!ds4_gpu_ergo_dma_enqueue_one(s->dma, ev, dma_list[m].wslot->down,
                                              dma_list[m].h_down_src, l->down_bytes))
                return false;
        }
    }
    if (missing == 0) {
        pthread_mutex_lock(&io->lock);
        io->head = io->end = io->completed = io->miss_count = 0;
        io->striped = false;
        io->error = false;
        pthread_mutex_unlock(&io->lock);
        return true;
    }
    if (io->use_device && missing > 0 && missing <= 8 && !s->all_resident) {
        ergo_job base_jobs[8];
        memcpy(base_jobs, io->jobs, missing * sizeof(base_jobs[0]));
        unsigned slices_per_mat = missing == 1 ? 4u : missing == 2 ? 3u : missing == 3 ? 2u : 1u;
        unsigned job_count = 0;
        for (unsigned m = 0; m < missing; m++) {
            const ergo_job *bj = &base_jobs[m];
            unsigned sub = 0;
            const uint64_t offs[2] = {bj->up_off, bj->down_off};
            const uint64_t sizes[2] = {bj->up_bytes, bj->down_bytes};
            ds4_gpu_tensor *const tensors[2] = {bj->up_tensor, bj->down_tensor};
            for (int mat = 0; mat < 2; mat++) {
                uint64_t sz = sizes[mat];
                uint64_t off = offs[mat];
                ds4_gpu_tensor *t = tensors[mat];
                unsigned n_slices =
                    (slices_per_mat > 1 && sz >= (uint64_t)slices_per_mat * 4096ull) ? slices_per_mat : 1u;
                uint64_t pos = 0;
                for (unsigned sl = 0; sl < n_slices; sl++) {
                    uint64_t len;
                    if (sl + 1 == n_slices) {
                        len = sz - pos;
                    } else {
                        uint64_t target = ((sz - pos) / (n_slices - sl) + 4095ull) & ~4095ull;
                        uint64_t min_rem = (uint64_t)(n_slices - sl - 1) * 4096ull;
                        if (target > sz - pos - min_rem)
                            target = (sz - pos - min_rem) & ~4095ull;
                        if (target < 4096ull)
                            target = 4096ull;
                        len = target;
                    }
                    const void *hsrc = NULL;
                    void *hdst = NULL;
                    const void *mat_src = (mat == 0 ? bj->host_up_src : bj->host_down_src);
                    if (mat_src != NULL) {
                        hsrc = (const char *)mat_src + pos;
                    } else if (has_l2 && bj->index < 1024u && s->miss_host_slot[bj->index] >= 0) {
                        const ergo_host_slot *hs = &s->host_slots[s->miss_host_slot[bj->index]];
                        hdst = (char *)(mat == 0 ? hs->up : hs->down) + pos;
                    }
                    io->jobs[job_count++] = (ergo_job){.up_off = off + pos,
                                                       .up_bytes = len,
                                                       .host_dst = hdst,
                                                       .host_up_src = hsrc,
                                                       .up_tensor = t,
                                                       .up_dst_off = pos,
                                                       .pairs = 1,
                                                       .index = bj->index};
                    pos += len;
                    sub++;
                }
            }
            io->miss_rem[bj->index] = sub;
        }
        ergo_start_reads_striped(io, job_count, missing);
        return true;
    }
    ergo_start_reads(io, missing);
    return true;
}

static bool ergo_reserve(ergo_session *s, ergo_layer *l, unsigned layer, const uint32_t *experts,
                         unsigned count, int *slots, bool *hit) {
    return ergo_reserve_l2(s, l, layer, experts, count, slots, hit, NULL, NULL, false);
}

/* Select by measured routing frequency, then read the selected pairs in disk
 * order. Older files without calibration counts keep demand-filling. */
static bool ergo_preload(ergo_session *s, const ds4_engine *e) {
    uint32_t limit = e->ssd_streaming_preload_experts;
    if (!e->ssd_streaming || e->ssd_streaming_cold || !limit)
        return true;
    ds4_array_ref order = {0};
    if (!model_get_array(&e->model, "ergo.expert_preload_order", &order))
        return true;
    if (order.type != GGUF_VALUE_UINT32)
        return false;
    uint32_t dyn_slots = s->nslots > s->pinned_slots ? s->nslots - s->pinned_slots : 0;
    if (limit > dyn_slots)
        limit = dyn_slots;
    uint32_t t0_left = s->two_tier ? (s->tier0_end - s->tier0_begin) : 0;
    uint32_t t1_left = s->two_tier ? (s->tier1_end - s->tier1_begin) : 0;
    const unsigned n = DS4_N_EXPERT, layers = DS4_N_LAYER;
    bool *selected = calloc(s->m->total_experts, sizeof(*selected));
    if (!selected)
        return false;
    ds4_cursor c = cursor_at(&e->model, order.data_pos);
    uint32_t loaded = 0;
    bool ok = true;
    for (uint64_t i = 0; i < order.len && loaded < limit; i++) {
        uint32_t key;
        if (!cursor_u32(&c, &key)) {
            ok = false;
            break;
        }
        if (key == UINT32_MAX)
            break;
        uint32_t layer = key / n, expert = key % n;
        if (layer >= layers || layer < g_ds4_shape.n_leading_dense ||
            expert >= s->m->layers[layer].n_experts) {
            ok = false;
            break;
        }
        uint32_t flat_key = s->m->layers[layer].expert_base + expert;
        if (s->directory[flat_key] >= 0)
            continue;
        if (selected[flat_key]) {
            ok = false;
            break;
        }
        if (s->two_tier) {
            const ergo_layer *pl = &s->m->layers[layer];
            if (pl->up_bytes <= s->small_up && pl->down_bytes <= s->small_down) {
                if (!t0_left)
                    continue;
                t0_left--;
            } else {
                if (!t1_left)
                    continue;
                t1_left--;
            }
        }
        selected[flat_key] = true;
        loaded++;
    }
    for (unsigned l = g_ds4_shape.n_leading_dense; ok && l < layers; l++) {
        uint32_t nl = s->m->layers[l].n_experts;
        uint32_t experts[1024], count = 0;
        int slots[1024];
        bool hit[1024];
        for (unsigned j = 0; j < nl; j++)
            if (selected[s->m->layers[l].expert_base + j])
                experts[count++] = j;
        if (!count)
            continue;
        ok = ergo_reserve(s, s->m->layers + l, l, experts, count, slots, hit);
        if (ok)
            ok = ergo_wait_reads(&s->io, s->io.miss_count, NULL);
    }
    free(selected);
    if (ok)
        fprintf(stderr, "ds4: preloaded %u calibrated Ergo expert pairs\n", loaded);
    return ok;
}

static bool ergo_expert_slot(ergo_session *s, ergo_layer *l, unsigned expert, const ergo_slot *weights,
                             unsigned first, unsigned rows, bool batch_route) {
    unsigned d = DS4_N_EMBD, inter = DS4_N_FF_EXP;
    bool cached_view = (rows == 1u && first < 64u && s->map_row_views[first] != NULL);
    ds4_gpu_tensor *map = cached_view
                              ? s->map_row_views[first]
                              : ds4_gpu_tensor_view(s->map, (uint64_t)first * 8, (uint64_t)rows * 8);
    bool direct_norm = (rows == 1u && s->map_host[2u * first] == 0);
    const ds4_gpu_tensor *norm_src = (DS4_HADAMARD_BLOCK_SIZE == 128u) ? s->norm_had : s->norm;
    const ds4_gpu_tensor *ex_in = direct_norm ? norm_src : s->expert_x;
    ds4_gpu_tensor *down_out = s->expert_y;
    bool do_route = true;
    if (batch_route && rows == 1u && first < 64u) {
        unsigned route_slot = (unsigned)s->map_host[2u * first + 1];
        if (route_slot < 64u && s->routes_row_views[route_slot] != NULL) {
            down_out = s->routes_row_views[route_slot];
            do_route = false;
        }
    }
    int p_mark = (s->prof_active && s->prof_expert_kind != 0) ? ds4_gpu_ergo_prof_mark(s->prof) : -1;
    bool ok = map &&
              (direct_norm ||
               ergo_rows(s, ERGO_GATHER, rows, d, s->expert_x, NULL, norm_src, NULL, NULL, map, 0, 0));
    if (ok) {
        if (p_mark >= 0)
            p_mark = ds4_gpu_ergo_prof_mark(s->prof);
        ok = ds4_gpu_ergo_project_relu2(s->mid, weights->up, ex_in, l->up_type, d, inter, rows);
        if (ok && DS4_HADAMARD_BLOCK_SIZE == 128u)
            ok = ds4_gpu_ergo_fwht128_f32(s->mid, s->mid, rows * inter) != 0;
        if (ok && p_mark >= 0)
            p_mark = ds4_gpu_ergo_prof_span(
                s->prof, s->prof_expert_kind == 1 ? DS4_ERGO_PROF_HIT_UP : DS4_ERGO_PROF_MISS_UP,
                p_mark);
    }
    if (ok) {
        ok = ds4_gpu_ergo_project(down_out, weights->down, s->mid, l->down_type, inter, d, rows);
        if (ok && p_mark >= 0)
            p_mark = ds4_gpu_ergo_prof_span(
                s->prof, s->prof_expert_kind == 1 ? DS4_ERGO_PROF_HIT_DOWN : DS4_ERGO_PROF_MISS_DOWN,
                p_mark);
    }
    if (ok && do_route) {
        ok = ergo_rows(s, ERGO_ROUTE, rows, d, s->routes, NULL, s->expert_y, l->w[E_EXPN], s->prob, map,
                       expert, 0);
        if (ok && p_mark >= 0)
            (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_ROUTE_SUM_MIX, p_mark);
    }
    if (!cached_view)
        ds4_gpu_tensor_free(map);
    return ok;
}

static bool ergo_expert(ergo_session *s, ergo_layer *l, unsigned expert, unsigned slot, unsigned first,
                        unsigned rows, bool batch_route) {
    return ergo_expert_slot(s, l, expert, s->io.slots + slot, first, rows, batch_route);
}

static bool ergo_submit(void) {
#ifdef __APPLE__
    return ds4_gpu_flush_commands();
#else
    return true; /* CUDA and HIP launch asynchronously. */
#endif
}

static bool ergo_fence(void) { return ds4_gpu_end_commands() && ds4_gpu_synchronize(); }

/* Replace the last two layers' worth of independent allocations with views
 * into two contiguous pairs of buffers. These slots remain normal LRU cache
 * entries during decode. Both modes use the same configured memory budget. */
static bool ergo_banks(ergo_session *s) {
    if (s->banks[0].up)
        return true;
    unsigned n = DS4_N_EXPERT, first = s->nslots - 2 * n;
    ergo_io *io = &s->io;
    uint64_t up_sz = s->m->max_up_bytes, down_sz = s->m->max_down_bytes;
    for (unsigned i = first; i < s->nslots; i++) {
        ergo_slot *slot = &io->slots[i];
        if (slot->key >= 0)
            s->directory[slot->key] = -1;
        ds4_gpu_tensor_free(slot->up);
        ds4_gpu_tensor_free(slot->down);
        *slot = (ergo_slot){.key = -1};
    }
    for (unsigned j = 0; j < 2; j++) {
        ergo_slot *bank = &s->banks[j];
        bank->up = ergo_alloc_slot_tensor(io->use_device, n * up_sz);
        bank->down = ergo_alloc_slot_tensor(io->use_device, n * down_sz);
        if (io->use_device) {
            bank->up_ptr = NULL;
            bank->down_ptr = NULL;
            if (!bank->up || !bank->down)
                goto fail;
        } else {
            bank->up_ptr = bank->up ? ds4_gpu_tensor_contents(bank->up) : NULL;
            bank->down_ptr = bank->down ? ds4_gpu_tensor_contents(bank->down) : NULL;
            if (!bank->up_ptr || !bank->down_ptr)
                goto fail;
        }
        for (unsigned i = 0; i < n; i++) {
            ergo_slot *slot = &io->slots[first + j * n + i];
            slot->up = ds4_gpu_tensor_view(bank->up, i * up_sz, up_sz);
            slot->down = ds4_gpu_tensor_view(bank->down, i * down_sz, down_sz);
            if (!slot->up || !slot->down)
                goto fail;
            slot->up_ptr = io->use_device ? NULL : (char *)bank->up_ptr + i * up_sz;
            slot->down_ptr = io->use_device ? NULL : (char *)bank->down_ptr + i * down_sz;
        }
    }
    return true;
fail:
    for (unsigned i = first; i < s->nslots; i++) {
        ds4_gpu_tensor_free(io->slots[i].up);
        ds4_gpu_tensor_free(io->slots[i].down);
        io->slots[i] = (ergo_slot){.key = -1};
    }
    for (unsigned j = 0; j < 2; j++) {
        ds4_gpu_tensor_free(s->banks[j].up);
        ds4_gpu_tensor_free(s->banks[j].down);
        s->banks[j] = (ergo_slot){0};
    }
    return false;
}

static void ergo_stage_layer(ergo_session *s, unsigned layer) {
    ergo_io *io = &s->io;
    unsigned n_max = DS4_N_EXPERT, first = s->nslots - 2 * n_max + (layer % 2) * n_max;
    ergo_layer *l = &s->m->layers[layer];
    unsigned nl = l->n_experts;
    /* Each reader owns a contiguous stripe. The active GPU bank never changes
     * until its final fence, and later decode can find the staged experts. */
    ++s->epoch;
    for (unsigned i = 0; i < n_max; i++) {
        ergo_slot *slot = &io->slots[first + i];
        if (slot->key >= 0)
            s->directory[slot->key] = -1;
        slot->key = -1;
        slot->age = 0;
    }
    for (unsigned i = 0; i < nl; i++) {
        unsigned key = l->expert_base + i;
        ergo_slot *slot = &io->slots[first + i];
        /* The GPU reads this bank by position. Keep a preloaded hot expert's
         * independent LRU entry for subsequent generation. */
        if (s->directory[key] < 0) {
            slot->key = (int)key;
            slot->age = s->epoch;
            s->directory[key] = (int)(first + i);
        } else {
            slot->age = 0;
        }
    }
    unsigned jobs;
    if (l->up_bytes == s->m->max_up_bytes && l->down_bytes == s->m->max_down_bytes) {
        ergo_slot *bank = &s->banks[layer % 2];
        jobs = nl < 4 ? nl : 4;
        for (unsigned j = 0; j < jobs; j++) {
            unsigned start = nl * j / jobs, end = nl * (j + 1) / jobs;
            ergo_slot *slot = &io->slots[first + start];
            io->jobs[j] = (ergo_job){.up_off = l->up->abs_offset + start * l->up_bytes,
                                     .down_off = l->down->abs_offset + start * l->down_bytes,
                                     .up_bytes = l->up_bytes,
                                     .down_bytes = l->down_bytes,
                                     .up_ptr = slot->up_ptr,
                                     .down_ptr = slot->down_ptr,
                                     .up_tensor = bank->up,
                                     .down_tensor = bank->down,
                                     .up_dst_off = (uint64_t)start * s->m->max_up_bytes,
                                     .down_dst_off = (uint64_t)start * s->m->max_down_bytes,
                                     .pairs = end - start,
                                     .index = j};
        }
    } else {
        jobs = nl;
        for (unsigned j = 0; j < jobs; j++) {
            ergo_slot *slot = &io->slots[first + j];
            io->jobs[j] = (ergo_job){.up_off = l->up->abs_offset + j * l->up_bytes,
                                     .down_off = l->down->abs_offset + j * l->down_bytes,
                                     .up_bytes = l->up_bytes,
                                     .down_bytes = l->down_bytes,
                                     .up_ptr = slot->up_ptr,
                                     .down_ptr = slot->down_ptr,
                                     .up_tensor = slot->up,
                                     .down_tensor = slot->down,
                                     .up_dst_off = 0,
                                     .down_dst_off = 0,
                                     .pairs = 1,
                                     .index = j};
        }
    }
    s->read_bytes += nl * (l->up_bytes + l->down_bytes);
    s->staged_reads += nl;
    ergo_start_reads(io, jobs);
}

static void ergo_start_prefetch(ergo_session *s, unsigned next_layer) {
    if (next_layer >= DS4_N_LAYER || !s->last_count[next_layer])
        return;
    if (s->pf_issued_layer[next_layer] >= 16 &&
        s->pf_hits_layer[next_layer] * 4 < s->pf_issued_layer[next_layer])
        return;
    const ergo_layer *next_l = s->m->layers + next_layer;
    uint32_t lo, hi;
    ergo_layer_slot_range(s, next_l, &lo, &hi);
    unsigned max_pf = s->last_count[next_layer];
    unsigned dyn_slots = hi > lo ? hi - lo : 0;
    unsigned cap = dyn_slots / 4;
    if (cap > 64)
        cap = 64;
    if (max_pf > cap)
        max_pf = cap;
    ergo_io *io = &s->io;
    const uint32_t *pred = s->last_experts + (size_t)next_layer * DS4_N_EXPERT_USED;
    unsigned m = 0;
    for (unsigned idx = 0; idx < s->last_count[next_layer] && m < max_pf; idx++) {
        uint32_t e = pred[idx];
        if (e >= next_l->n_experts)
            continue;
        uint32_t key = next_l->expert_base + e;
        if (s->directory[key] >= 0)
            continue;
        int best = -1;
        if (!s->banks[0].up) {
            int tier = ergo_slot_tier(s, lo);
            best = ergo_lru_evict_candidate(s, tier, s->epoch);
        } else {
            for (unsigned k = lo; k < hi; k++) {
                if (io->slots[k].age < s->epoch && (best < 0 || io->slots[k].age < io->slots[best].age))
                    best = (int)k;
            }
        }
        if (best < 0)
            break;
        ergo_slot *slot = io->slots + best;
        if (!slot->up && !ergo_alloc_slot(slot, io->use_device, s->m->max_up_bytes, s->m->max_down_bytes))
            break;
        if (slot->key >= 0)
            s->directory[slot->key] = -1;
        slot->key = -1;
        slot->age = s->epoch;
        if (!s->banks[0].up)
            ergo_cache_on_miss_insert(s, (uint32_t)best);
        io->jobs[m] = (ergo_job){.up_off = next_l->up->abs_offset + (uint64_t)e * next_l->up_bytes,
                                 .down_off = next_l->down->abs_offset + (uint64_t)e * next_l->down_bytes,
                                 .up_bytes = next_l->up_bytes,
                                 .down_bytes = next_l->down_bytes,
                                 .up_ptr = slot->up_ptr,
                                 .down_ptr = slot->down_ptr,
                                 .up_tensor = slot->up,
                                 .down_tensor = slot->down,
                                 .up_dst_off = 0,
                                 .down_dst_off = 0,
                                 .pairs = 1,
                                 .index = m};
        s->pf_slots[m] = (uint32_t)best;
        s->pf_keys[m] = key;
        m++;
    }
    if (m > 0) {
        s->pf_active = true;
        s->pf_count = m;
        s->pf_layer = next_layer;
        ergo_start_reads(io, m);
    }
}

static bool ergo_enqueue_spec_dma(ergo_session *s, unsigned next_layer,
                                  const uint32_t *top_idx, unsigned found) {
    const ergo_layer *next_l = &s->m->layers[next_layer];
    unsigned next_buf = next_layer & 1u;
    if (s->opt_zero_copy_spec && s->dma)
        (void)ds4_gpu_ergo_dma_wait_compute_guard(s->dma, next_buf);
    uint8_t next_tier = (s->two_tier && !(next_l->up_bytes <= s->small_up && next_l->down_bytes <= s->small_down))
                            ? 1u
                            : 0u;
    s->spec_tier[next_buf] = next_tier;
    s->spec_layer[next_buf] = next_layer;
    s->spec_count[next_buf] = 0;
    unsigned sc = 0;
    for (unsigned i = 0; i < found && sc < s->spec_max_dma && sc < 4u; i++) {
        uint32_t pe = top_idx[i];
        uint32_t nkey = next_l->expert_base + pe;
        if (s->directory[nkey] < 0 && s->host_directory[nkey] >= 0) {
            const ergo_host_slot *hslot = &s->host_slots[s->host_directory[nkey]];
            ergo_slot *sp_dst = next_tier ? &s->spec_scratch_t1[next_buf][sc]
                                          : &s->spec_scratch[next_buf][sc];
            uint32_t ev_idx = 16u + next_buf * 4u + sc;
            if (!ds4_gpu_ergo_dma_enqueue_pair(s->dma, ev_idx, sp_dst->up, hslot->up, next_l->up_bytes,
                                               sp_dst->down, hslot->down, next_l->down_bytes))
                return false;
            if (s->prof_active)
                s->prof_pcie_bytes += next_l->up_bytes + next_l->down_bytes;
            s->spec_keys[next_buf][sc] = nkey;
            sc++;
            s->spec_issued++;
        }
    }
    s->spec_count[next_buf] = sc;
    return true;
}

static void ergo_gpu_router_reconstruct_b1(ergo_session *s, const ergo_layer *l, uint32_t *offsets) {
    const uint32_t n = l->n_experts, k = DS4_N_EXPERT_USED;
    memset(offsets, 0, (n + 1) * sizeof(*offsets));
    for (unsigned r = 0; r < k; r++)
        offsets[s->router_top8[r] + 1]++;
    for (unsigned i = 0; i < n; i++)
        offsets[i + 1] += offsets[i];
    uint32_t *cursor = s->router_cursor;
    memcpy(cursor, offsets, n * sizeof(*cursor));
    for (unsigned r = 0; r < k; r++) {
        unsigned idx = cursor[s->router_top8[r]]++;
        s->map_host[2 * idx] = 0;
        s->map_host[2 * idx + 1] = (int)r;
    }
}

/* Scatter each result to the original token and top-k slot. This preserves
 * reduction order when cached experts run ahead of outstanding disk reads. */
static bool ergo_moe(ergo_session *s, unsigned layer, unsigned b, bool staged, bool prefetch,
                     bool shared_done, bool spec_ready, bool use_gpu_router,
                     const ds4_gpu_tensor *next_an, bool *fused_out) {
    if (fused_out)
        *fused_out = false;
    ergo_layer *l = s->m->layers + layer;
    unsigned n = l->n_experts, d = DS4_N_EMBD;
    uint32_t offsets[1025], experts[1024], ne = 0;
    int slots[1024];
    bool hit[1024];
    bool had_pf = s->pf_active && s->pf_layer == layer;
    unsigned n_pf = s->pf_count;
    if (!ergo_finish_prefetch(s))
        return false;
    if (use_gpu_router) {
        if (s->prof_active) {
            double t0 = now_sec();
            bool r_ok = ds4_gpu_ergo_router_wait_mapped(
                s->router_ctx, s->router_seq, s->router_top8,
                spec_ready ? s->router_spec_top8 : NULL, s->spec_k);
            double t1 = now_sec();
            s->prof_router_d2h_sync_ms += (t1 - t0) * 1000.0;
            s->prof_cpu_syncs++;
            if (!r_ok)
                return false;
            double t2 = now_sec();
            ergo_gpu_router_reconstruct_b1(s, l, offsets);
            s->prof_router_cpu_h2d_ms += (now_sec() - t2) * 1000.0;
        } else {
            if (!ds4_gpu_ergo_router_wait_mapped(
                    s->router_ctx, s->router_seq, s->router_top8,
                    spec_ready ? s->router_spec_top8 : NULL, s->spec_k))
                return false;
            ergo_gpu_router_reconstruct_b1(s, l, offsets);
        }
    } else if (shared_done) {
        if (s->prof_active) {
            double t0 = now_sec();
            bool r_ok = ds4_gpu_ergo_read_sync();
            double t1 = now_sec();
            s->prof_router_d2h_sync_ms += (t1 - t0) * 1000.0;
            s->prof_cpu_syncs++;
            if (!r_ok)
                return false;
            double t2 = now_sec();
            bool rt_ok = ergo_router(s, l, b, offsets);
            s->prof_router_cpu_h2d_ms += (now_sec() - t2) * 1000.0;
            if (!rt_ok)
                return false;
        } else {
            if (!ds4_gpu_ergo_read_sync() || !ergo_router(s, l, b, offsets))
                return false;
        }
    } else {
        if (!ds4_gpu_ergo_compute_sync() ||
            !ds4_gpu_tensor_read(s->scores, 0, s->scores_host, (uint64_t)b * n * 4) ||
            !ergo_router(s, l, b, offsets))
            return false;
    }
    for (unsigned i = 0; i < n; i++)
        if (offsets[i + 1] != offsets[i])
            experts[ne++] = i;
    if (had_pf) {
        for (unsigned j = 0; j < ne; j++) {
            uint32_t key = l->expert_base + experts[j];
            for (unsigned p = 0; p < n_pf; p++) {
                if (s->pf_keys[p] == key) {
                    s->prefetch_hits++;
                    s->pf_hits_layer[layer]++;
                    break;
                }
            }
        }
    }
    if (prefetch) {
        unsigned rec = ne < DS4_N_EXPERT_USED ? ne : DS4_N_EXPERT_USED;
        uint32_t *dst = s->last_experts + (size_t)layer * DS4_N_EXPERT_USED;
        for (unsigned j = 0; j < rec; j++)
            dst[j] = experts[j];
        s->last_count[layer] = rec;
    }
#if !defined(__APPLE__)
    bool batch_route = (!staged && b == 1 && ne == DS4_N_EXPERT_USED && (d & 3u) == 0);
#else
    bool batch_route = false;
#endif
    if (staged) {
        s->staged_used += ne;
        /* The router fence has completed all GPU work from the previous
         * layer, so its bank can now receive the following layer. */
        if (!ergo_wait_reads(&s->io, s->io.end, NULL))
            return false;
        if (layer + 1 < DS4_N_LAYER)
            ergo_stage_layer(s, layer + 1);
        if (!ds4_gpu_begin_commands() || !ergo_shared(s, l, b, s->m->shared, true))
            return false;
        for (unsigned j = 0; j < ne; j++) {
            unsigned e = experts[j], slot = s->nslots - 2 * DS4_N_EXPERT + (layer % 2) * DS4_N_EXPERT + e;
            if (!ergo_expert(s, l, e, slot, offsets[e], offsets[e + 1] - offsets[e], batch_route))
                return false;
        }
    }
    for (unsigned base = 0; !staged && base < ne;) {
        unsigned count = ne - base;
        uint32_t lo, hi;
        ergo_layer_slot_range(s, l, &lo, &hi);
        unsigned dyn_slots = hi > lo ? hi - lo : 0;
        if (count > dyn_slots)
            count = dyn_slots;
        bool use_l2_dma = (b == 1 && !staged && shared_done && s->dma != NULL && s->host_nslots > 0);
        ergo_dma_item dma_list[DS4_ERGO_DMA_EVENTS];
        unsigned dma_count = 0;
        if (s->prof_active) {
            double t0 = now_sec();
            bool res_ok = ergo_reserve_l2(s, l, layer, experts + base, count, slots, hit,
                                          use_l2_dma ? dma_list : NULL, use_l2_dma ? &dma_count : NULL,
                                          b == 1);
            s->prof_router_cpu_h2d_ms += (now_sec() - t0) * 1000.0;
            if (!res_ok || !ds4_gpu_begin_commands())
                return false;
        } else {
            if (!ergo_reserve_l2(s, l, layer, experts + base, count, slots, hit,
                                 use_l2_dma ? dma_list : NULL, use_l2_dma ? &dma_count : NULL, b == 1) ||
                !ds4_gpu_begin_commands())
                return false;
        }
        if (base == 0 && spec_ready && layer + 1u < DS4_N_LAYER &&
            s->spec_k > 0 && s->spec_max_dma > 0) {
            unsigned spec_k = s->spec_k > 8u ? 8u : s->spec_k;
            if (use_gpu_router) {
                if (!ergo_enqueue_spec_dma(s, layer + 1u, s->router_spec_top8, spec_k))
                    return false;
            } else {
                const ergo_layer *next_l = &s->m->layers[layer + 1u];
                unsigned next_n = next_l->n_experts;
                uint32_t top_idx[8];
                float top_val[8];
                unsigned found = 0;
                for (unsigned i = 0; i < next_n; i++) {
                    float sig = 1.f / (1.f + expf(-s->spec_scores_host[i]));
                    float v = sig + next_l->bias[i];
                    if (found < spec_k) {
                        unsigned pos_i = found++;
                        while (pos_i > 0 && v > top_val[pos_i - 1]) {
                            top_val[pos_i] = top_val[pos_i - 1];
                            top_idx[pos_i] = top_idx[pos_i - 1];
                            pos_i--;
                        }
                        top_val[pos_i] = v;
                        top_idx[pos_i] = i;
                    } else if (v > top_val[spec_k - 1]) {
                        unsigned pos_i = spec_k - 1;
                        while (pos_i > 0 && v > top_val[pos_i - 1]) {
                            top_val[pos_i] = top_val[pos_i - 1];
                            top_idx[pos_i] = top_idx[pos_i - 1];
                            pos_i--;
                        }
                        top_val[pos_i] = v;
                        top_idx[pos_i] = i;
                    }
                }
                if (!ergo_enqueue_spec_dma(s, layer + 1u, top_idx, found))
                    return false;
            }
        }
        if (base == 0 && !shared_done) {
            int pm = s->prof_active ? ds4_gpu_ergo_prof_mark(s->prof) : -1;
            if (!ergo_shared(s, l, b, s->m->shared, true))
                return false;
            if (pm >= 0)
                (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_SHARED, pm);
        }
        bool did_multi = false;
#if !defined(__APPLE__)
        const char *no_multi_env = getenv("DS4_ERGO_NO_MULTI");
        bool allow_multi = !(no_multi_env && no_multi_env[0] != '\0' && strcmp(no_multi_env, "0") != 0);
        if (allow_multi && batch_route && !staged && b == 1 && s->mid_row_views[0] != NULL) {
            ds4_gpu_tensor *up_outs[DS4_ERGO_MULTI_MAX], *dn_outs[DS4_ERGO_MULTI_MAX];
            const ds4_gpu_tensor *up_ws[DS4_ERGO_MULTI_MAX], *up_ins[DS4_ERGO_MULTI_MAX];
            const ds4_gpu_tensor *dn_ws[DS4_ERGO_MULTI_MAX], *dn_ins[DS4_ERGO_MULTI_MAX];
            uint32_t n_hit = 0;
            bool all_fast = true;
            for (unsigned j = 0; j < count; j++) {
                if (!hit[j])
                    continue;
                unsigned e = experts[base + j];
                unsigned first = offsets[e];
                unsigned rows = offsets[e + 1] - first;
                unsigned route_slot = first < 64u ? (unsigned)s->map_host[2u * first + 1] : 64u;
                if (rows == 1u && first < 64u && s->map_host[2u * first] == 0 && route_slot < 64u &&
                    s->routes_row_views[route_slot] != NULL && n_hit < DS4_ERGO_MULTI_MAX) {
                    const ergo_slot *weights = s->io.slots + (unsigned)slots[j];
                    up_outs[n_hit] = s->mid_row_views[n_hit];
                    up_ws[n_hit] = weights->up;
                    up_ins[n_hit] = (DS4_HADAMARD_BLOCK_SIZE == 128u) ? s->norm_had : s->norm;
                    dn_outs[n_hit] = s->routes_row_views[route_slot];
                    dn_ws[n_hit] = weights->down;
                    dn_ins[n_hit] = s->mid_row_views[n_hit];
                    n_hit++;
                } else {
                    all_fast = false;
                    break;
                }
            }
            if (all_fast && n_hit >= 2) {
                int pm = s->prof_active ? ds4_gpu_ergo_prof_mark(s->prof) : -1;
                if (!ds4_gpu_ergo_project_multi_b1(up_outs, up_ws, up_ins, n_hit, l->up_type, d, DS4_N_FF_EXP, 1,
                                                   1))
                    return false;
                if (DS4_HADAMARD_BLOCK_SIZE == 128u &&
                    !ds4_gpu_ergo_fwht128_f32(s->mid, s->mid, n_hit * DS4_N_FF_EXP))
                    return false;
                if (pm >= 0)
                    pm = ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_HIT_UP, pm);
                if (!ds4_gpu_ergo_project_multi_b1(dn_outs, dn_ws, dn_ins, n_hit, l->down_type, DS4_N_FF_EXP, d,
                                                   0, 0))
                    return false;
                if (pm >= 0)
                    (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_HIT_DOWN, pm);
                did_multi = true;
            }
        }
#endif
        if (!did_multi) {
            if (s->prof_active)
                s->prof_expert_kind = 1;
            for (unsigned j = 0; j < count; j++)
                if (hit[j]) {
                    unsigned e = experts[base + j];
                    if (!ergo_expert(s, l, e, (unsigned)slots[j], offsets[e], offsets[e + 1] - offsets[e],
                                     batch_route)) {
                        s->prof_expert_kind = 0;
                        return false;
                    }
                }
            s->prof_expert_kind = 0;
        }
        if (dma_count > 0) {
            bool has_demand_split = false;
            if (b == 1 && s->opt_split_dma) {
                for (unsigned m = 0; m < dma_count; m++) {
                    if (dma_list[m].is_demand) {
                        has_demand_split = true;
                        break;
                    }
                }
            }
#if !defined(__APPLE__)
            bool did_dma_multi = false;
            if (s->opt_batch_misses && allow_multi && batch_route && dma_count >= 2 &&
                dma_count <= DS4_ERGO_MULTI_MAX && s->mid_row_views[0] != NULL) {
                ds4_gpu_tensor *up_outs[DS4_ERGO_MULTI_MAX], *dn_outs[DS4_ERGO_MULTI_MAX];
                const ds4_gpu_tensor *up_ws[DS4_ERGO_MULTI_MAX], *up_ins[DS4_ERGO_MULTI_MAX];
                const ds4_gpu_tensor *dn_ws[DS4_ERGO_MULTI_MAX], *dn_ins[DS4_ERGO_MULTI_MAX];
                bool all_fast = true;
                for (unsigned m = 0; m < dma_count; m++) {
                    unsigned e = dma_list[m].e;
                    unsigned first = offsets[e];
                    unsigned rows = offsets[e + 1] - first;
                    unsigned route_slot = first < 64u ? (unsigned)s->map_host[2u * first + 1] : 64u;
                    if (rows == 1u && first < 64u && s->map_host[2u * first] == 0 && route_slot < 64u &&
                        s->routes_row_views[route_slot] != NULL) {
                        const ergo_slot *weights = dma_list[m].wslot;
                        up_outs[m] = s->mid_row_views[m];
                        up_ws[m] = weights->up;
                        up_ins[m] = (DS4_HADAMARD_BLOCK_SIZE == 128u) ? s->norm_had : s->norm;
                        dn_outs[m] = s->routes_row_views[route_slot];
                        dn_ws[m] = weights->down;
                        dn_ins[m] = s->mid_row_views[m];
                    } else {
                        all_fast = false;
                        break;
                    }
                }
                if (all_fast) {
                    for (unsigned m = 0; m < dma_count; m++) {
                        if (has_demand_split && dma_list[m].is_demand)
                            continue;
                        int pm = s->prof_active ? ds4_gpu_ergo_prof_mark(s->prof) : -1;
                        if (!ds4_gpu_ergo_dma_wait_event(s->dma, dma_list[m].ev))
                            return false;
                        if (pm >= 0)
                            pm = ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_DMA_WAIT, pm);
                        if (dma_list[m].promote_l1_slot >= 0) {
                            const ergo_slot *dst_slot = &s->io.slots[dma_list[m].promote_l1_slot];
                            if (!ds4_gpu_ergo_dma_copy_d2d_pair(dst_slot->up, dma_list[m].wslot->up,
                                                                l->up_bytes, dst_slot->down,
                                                                dma_list[m].wslot->down, l->down_bytes))
                                return false;
                            if (s->prof_active)
                                s->prof_d2d_bytes += l->up_bytes + l->down_bytes;
                            if (pm >= 0)
                                (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_D2D_PROMOTE, pm);
                        }
                    }
                    if (has_demand_split) {
                        int pm_w = s->prof_active ? ds4_gpu_ergo_prof_mark(s->prof) : -1;
                        if (!ds4_gpu_ergo_dma_wait_event(s->dma, 0u))
                            return false;
                        if (pm_w >= 0)
                            (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_DMA_WAIT, pm_w);
                    }
                    int pm = s->prof_active ? ds4_gpu_ergo_prof_mark(s->prof) : -1;
                    if (!ds4_gpu_ergo_project_multi_b1(up_outs, up_ws, up_ins, dma_count, l->up_type, d,
                                                       DS4_N_FF_EXP, 1, 1))
                        return false;
                    if (DS4_HADAMARD_BLOCK_SIZE == 128u &&
                        !ds4_gpu_ergo_fwht128_f32(s->mid, s->mid, dma_count * DS4_N_FF_EXP))
                        return false;
                    if (pm >= 0)
                        pm = ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_MISS_UP, pm);
                    if (has_demand_split) {
                        int pm_w = s->prof_active ? ds4_gpu_ergo_prof_mark(s->prof) : -1;
                        if (!ds4_gpu_ergo_dma_wait_event(s->dma, 1u))
                            return false;
                        if (pm_w >= 0)
                            (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_DMA_WAIT, pm_w);
                    }
                    if (!ds4_gpu_ergo_project_multi_b1(dn_outs, dn_ws, dn_ins, dma_count, l->down_type,
                                                       DS4_N_FF_EXP, d, 0, 0))
                        return false;
                    if (pm >= 0)
                        (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_MISS_DOWN, pm);
                    did_dma_multi = true;
                }
            }
            if (!did_dma_multi)
#endif
            {
                if (has_demand_split && dma_count == 1 && batch_route &&
                    offsets[dma_list[0].e + 1] - offsets[dma_list[0].e] == 1u &&
                    offsets[dma_list[0].e] < 64u &&
                    s->map_host[2u * offsets[dma_list[0].e]] == 0 &&
                    (unsigned)s->map_host[2u * offsets[dma_list[0].e] + 1] < 64u &&
                    s->routes_row_views[(unsigned)s->map_host[2u * offsets[dma_list[0].e] + 1]] != NULL) {
                    unsigned e = dma_list[0].e;
                    unsigned route_slot = (unsigned)s->map_host[2u * offsets[e] + 1];
                    const ergo_slot *weights = dma_list[0].wslot;
                    int pm = s->prof_active ? ds4_gpu_ergo_prof_mark(s->prof) : -1;
                    if (!ds4_gpu_ergo_dma_wait_event(s->dma, 0u))
                        return false;
                    if (pm >= 0)
                        pm = ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_DMA_WAIT, pm);
                    if (!ds4_gpu_ergo_project_relu2(
                            s->mid, weights->up,
                            (DS4_HADAMARD_BLOCK_SIZE == 128u) ? s->norm_had : s->norm, l->up_type, d,
                            DS4_N_FF_EXP, 1))
                        return false;
                    if (DS4_HADAMARD_BLOCK_SIZE == 128u &&
                        !ds4_gpu_ergo_fwht128_f32(s->mid, s->mid, DS4_N_FF_EXP))
                        return false;
                    if (pm >= 0)
                        pm = ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_MISS_UP, pm);
                    if (!ds4_gpu_ergo_dma_wait_event(s->dma, 1u))
                        return false;
                    if (pm >= 0)
                        pm = ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_DMA_WAIT, pm);
                    if (!ds4_gpu_ergo_project(s->routes_row_views[route_slot], weights->down, s->mid,
                                              l->down_type, DS4_N_FF_EXP, d, 1))
                        return false;
                    if (pm >= 0)
                        (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_MISS_DOWN, pm);
                } else {
                    if (has_demand_split) {
                        int pm_w = s->prof_active ? ds4_gpu_ergo_prof_mark(s->prof) : -1;
                        if (!ds4_gpu_ergo_dma_wait_event(s->dma, 0u) ||
                            !ds4_gpu_ergo_dma_wait_event(s->dma, 1u))
                            return false;
                        if (pm_w >= 0)
                            (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_DMA_WAIT, pm_w);
                    }
                    for (unsigned m = 0; m < dma_count; m++) {
                        if (!(has_demand_split && dma_list[m].is_demand)) {
                            int pm = s->prof_active ? ds4_gpu_ergo_prof_mark(s->prof) : -1;
                            if (!ds4_gpu_ergo_dma_wait_event(s->dma, dma_list[m].ev))
                                return false;
                            if (pm >= 0)
                                pm = ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_DMA_WAIT, pm);
                            if (dma_list[m].promote_l1_slot >= 0) {
                                const ergo_slot *dst_slot = &s->io.slots[dma_list[m].promote_l1_slot];
                                if (!ds4_gpu_ergo_dma_copy_d2d_pair(dst_slot->up, dma_list[m].wslot->up,
                                                                    l->up_bytes, dst_slot->down,
                                                                    dma_list[m].wslot->down, l->down_bytes))
                                    return false;
                                if (s->prof_active)
                                    s->prof_d2d_bytes += l->up_bytes + l->down_bytes;
                                if (pm >= 0)
                                    (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_D2D_PROMOTE, pm);
                            }
                        }
                        unsigned e = dma_list[m].e;
                        if (s->prof_active)
                            s->prof_expert_kind = 2;
                        if (!ergo_expert_slot(s, l, e, dma_list[m].wslot, offsets[e],
                                              offsets[e + 1] - offsets[e], batch_route)) {
                            s->prof_expert_kind = 0;
                            return false;
                        }
                        s->prof_expert_kind = 0;
                    }
                }
            }
        }
        if (!ergo_submit())
            return false;
        ergo_io *io = &s->io;
#if !defined(__APPLE__)
        if (s->opt_batch_misses && allow_multi && batch_route && io->miss_count >= 2 &&
            io->miss_count <= DS4_ERGO_MULTI_MAX && s->mid_row_views[0] != NULL) {
            unsigned miss_j[DS4_ERGO_MULTI_MAX];
            ds4_gpu_tensor *up_outs[DS4_ERGO_MULTI_MAX], *dn_outs[DS4_ERGO_MULTI_MAX];
            const ds4_gpu_tensor *up_ws[DS4_ERGO_MULTI_MAX], *up_ins[DS4_ERGO_MULTI_MAX];
            const ds4_gpu_tensor *dn_ws[DS4_ERGO_MULTI_MAX], *dn_ins[DS4_ERGO_MULTI_MAX];
            bool all_fast = true;
            for (unsigned done = 0; done < io->miss_count; done++) {
                unsigned j;
                bool ok = ergo_wait_reads(io, done + 1, &j);
                if (s->host_slots != NULL && s->host_directory != NULL && j < 1024u &&
                    s->miss_host_slot[j] >= 0) {
                    int32_t hidx = s->miss_host_slot[j];
                    if (ok) {
                        uint32_t hkey = s->miss_host_key[j];
                        ergo_host_slot *hslot = &s->host_slots[hidx];
                        hslot->key = (int)hkey;
                        hslot->ref = 1;
                        s->host_directory[hkey] = hidx;
                    }
                    s->miss_host_slot[j] = -1;
                }
                if (!ok)
                    return false;
                miss_j[done] = j;
                if (all_fast) {
                    unsigned e = experts[base + j];
                    unsigned first = offsets[e];
                    unsigned rows = offsets[e + 1] - first;
                    unsigned route_slot = first < 64u ? (unsigned)s->map_host[2u * first + 1] : 64u;
                    if (rows == 1u && first < 64u && s->map_host[2u * first] == 0 && route_slot < 64u &&
                        s->routes_row_views[route_slot] != NULL) {
                        const ergo_slot *weights = s->io.slots + (unsigned)slots[j];
                        up_outs[done] = s->mid_row_views[done];
                        up_ws[done] = weights->up;
                        up_ins[done] = (DS4_HADAMARD_BLOCK_SIZE == 128u) ? s->norm_had : s->norm;
                        dn_outs[done] = s->routes_row_views[route_slot];
                        dn_ws[done] = weights->down;
                        dn_ins[done] = s->mid_row_views[done];
                    } else {
                        all_fast = false;
                    }
                }
            }
            if (all_fast) {
                int pm = s->prof_active ? ds4_gpu_ergo_prof_mark(s->prof) : -1;
                if (!ds4_gpu_ergo_project_multi_b1(up_outs, up_ws, up_ins, io->miss_count, l->up_type, d,
                                                   DS4_N_FF_EXP, 1, 1))
                    return false;
                if (DS4_HADAMARD_BLOCK_SIZE == 128u &&
                    !ds4_gpu_ergo_fwht128_f32(s->mid, s->mid, io->miss_count * DS4_N_FF_EXP))
                    return false;
                if (pm >= 0)
                    pm = ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_MISS_UP, pm);
                if (!ds4_gpu_ergo_project_multi_b1(dn_outs, dn_ws, dn_ins, io->miss_count, l->down_type,
                                                   DS4_N_FF_EXP, d, 0, 0))
                    return false;
                if (pm >= 0)
                    (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_MISS_DOWN, pm);
            } else {
                for (unsigned done = 0; done < io->miss_count; done++) {
                    unsigned j = miss_j[done];
                    unsigned e = experts[base + j];
                    if (s->prof_active)
                        s->prof_expert_kind = 2;
                    if (!ergo_expert(s, l, e, (unsigned)slots[j], offsets[e], offsets[e + 1] - offsets[e],
                                     batch_route)) {
                        s->prof_expert_kind = 0;
                        return false;
                    }
                    s->prof_expert_kind = 0;
                }
            }
        } else
#endif
        {
            for (unsigned done = 0; done < io->miss_count; done++) {
                unsigned j;
                bool ok = ergo_wait_reads(io, done + 1, &j);
                if (s->host_slots != NULL && s->host_directory != NULL && j < 1024u &&
                    s->miss_host_slot[j] >= 0) {
                    int32_t hidx = s->miss_host_slot[j];
                    if (ok) {
                        uint32_t hkey = s->miss_host_key[j];
                        ergo_host_slot *hslot = &s->host_slots[hidx];
                        hslot->key = (int)hkey;
                        hslot->ref = 1;
                        s->host_directory[hkey] = hidx;
                    }
                    s->miss_host_slot[j] = -1;
                }
                unsigned e = experts[base + j];
                if (s->prof_active)
                    s->prof_expert_kind = 2;
                if (!ok || !ergo_expert(s, l, e, (unsigned)slots[j], offsets[e], offsets[e + 1] - offsets[e],
                                        batch_route)) {
                    s->prof_expert_kind = 0;
                    return false;
                }
                s->prof_expert_kind = 0;
                if (done + 1 < io->miss_count && (done == 0 || (done & 3u) == 3u) && !ergo_submit())
                    return false;
            }
        }
        base += count;
        if (base < ne) {
            if (s->prof_active)
                s->prof_cpu_syncs++;
            if (!ergo_fence())
                return false;
        }
    }
    int pm_tail = s->prof_active ? ds4_gpu_ergo_prof_mark(s->prof) : -1;
#if !defined(__APPLE__)
    if (batch_route &&
        !ds4_gpu_ergo_route_batch_b1(s->routes, l->w[E_EXPN], s->prob, s->route_exps, d,
                                     DS4_N_EXPERT_USED, g_ds4_shape.rms_eps))
        return false;
#endif
    ds4_gpu_ergo_shared_join();
    bool fused = false;
#if !defined(__APPLE__)
    if (b == 1 && next_an != NULL &&
        ds4_gpu_ergo_sum_mix_norm_b1(s->state, s->norm, s->routes, s->shared, l->w[E_FP], l->w[E_FR], next_an,
                                     d, DS4_N_EXPERT_USED, g_ds4_shape.rms_eps)) {
        fused = true;
    }
#else
    (void)next_an;
#endif
    if (!fused && !ergo_rows(s, ERGO_SUM, b, d, s->branch, NULL, s->routes, NULL, s->shared, NULL, 0,
                             DS4_N_EXPERT_USED))
        return false;
    if (pm_tail >= 0)
        (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_ROUTE_SUM_MIX, pm_tail);
    if (fused_out)
        *fused_out = fused;
    if (s->dma && s->opt_zero_copy_spec && b == 1)
        (void)ds4_gpu_ergo_dma_record_compute_guard(s->dma, layer & 1u);
    if (prefetch)
        ergo_start_prefetch(s, layer + 1);
    return true;
}

#ifndef __APPLE__
static void ergo_hint_next(const ergo_session *s, unsigned layer, unsigned b) {
    if (layer >= DS4_N_LAYER || layer < g_ds4_shape.n_leading_dense)
        return;
    const ergo_layer *l = s->m->layers + layer;
    if (b * DS4_N_EXPERT_USED < 3 * l->n_experts)
        return;
    const ds4_tensor *tensors[] = {l->up, l->down};
    for (unsigned j = 0; j < 2; j++) {
        const ds4_tensor *t = tensors[j];
        (void)posix_fadvise(s->io.fd, (off_t)t->abs_offset, (off_t)t->bytes, POSIX_FADV_WILLNEED);
    }
}
#endif

static void ergo_dequant_emb_row(uint32_t emb_type, uint32_t d, const uint8_t *raw, float *out) {
    if (emb_type == DS4_TENSOR_Q8_0) {
        const uint32_t blocks = d / 32u;
        for (uint32_t b = 0; b < blocks; b++) {
            uint16_t scale_bits;
            memcpy(&scale_bits, raw + (size_t)b * 34u, sizeof(scale_bits));
            const float scale = f16_to_f32(scale_bits);
            const int8_t *qs = (const int8_t *)(raw + (size_t)b * 34u + 2u);
            for (uint32_t j = 0; j < 32u; j++)
                out[b * 32u + j] = scale * (float)qs[j];
        }
    } else if (emb_type == DS4_TENSOR_Q4_K) {
        const uint32_t blocks = d / 256u;
        for (uint32_t b = 0; b < blocks; b++) {
            const uint8_t *p = raw + (size_t)b * 144u;
            uint16_t dh, mh;
            memcpy(&dh, p, 2);
            memcpy(&mh, p + 2, 2);
            const float scale_d = f16_to_f32(dh), dmin = f16_to_f32(mh);
            const uint8_t *sc = p + 4;
            for (uint32_t g = 0; g < 8u; g++) {
                uint8_t s_val, m_val;
                q4_k_get_scale_min((int)g, sc, &s_val, &m_val);
                const float ds = scale_d * (float)s_val, dm = dmin * (float)m_val;
                const uint8_t *qs = p + 16 + (g >> 1) * 32u;
                const uint32_t shift = (g & 1u) * 4u;
                for (uint32_t j = 0; j < 32u; j++)
                    out[b * 256u + g * 32u + j] = ds * (float)((qs[j] >> shift) & 0xFu) - dm;
            }
        }
    }
}

static bool ergo_forward(ds4_session *session, const int *ids, unsigned b, unsigned pos, unsigned total_tokens,
                         bool logits, bool *interrupted) {
    ergo_session *s = session->ergo;
    if (!ds4_gpu_ergo_bind_device(session->engine->gpu_cfg.device_indices[0]))
        return false;
    if (s->io.direct_fd >= 0) {
        pthread_mutex_lock(&s->io.lock);
        s->io.use_direct = s->io.direct_decode || b * DS4_N_EXPERT_USED >= 3 * DS4_N_EXPERT;
        pthread_mutex_unlock(&s->io.lock);
    }
    unsigned d = DS4_N_EMBD, heads = DS4_N_HEAD, kv = DS4_N_HEAD_KV, hd = DS4_N_HEAD_DIM;
    const bool do_prof = (s->prof_enabled && b == 1 && s->prof_decode_seen >= 4);
    double prof_tok_t0 = 0.0;
    if (do_prof) {
        s->prof_active = true;
        ds4_gpu_ergo_prof_begin_token(s->prof);
        s->prof_l1_hits_start = s->hits;
        s->prof_l1_misses_start = s->misses;
        s->prof_l2_hits_start = s->host_hits;
        s->prof_spec_hits_start = s->spec_hits;
        s->prof_spec_issued_start = s->spec_issued;
        prof_tok_t0 = now_sec();
    }
    double prof_emb_t0 = do_prof ? now_sec() : 0.0;
    for (unsigned i = 0; i < b; i++) {
        if ((unsigned)ids[i] >= DS4_N_VOCAB)
            return false;
        uint64_t off = s->m->embedding->abs_offset + (uint64_t)(unsigned)ids[i] * s->m->emb_row_bytes;
        bool read_ok;
        if (s->opt_emb_mmap && s->emb_map != NULL && off + s->m->emb_row_bytes <= s->emb_map_size) {
            if (s->m->emb_type == DS4_TENSOR_F32) {
                memcpy(s->emb_host + (size_t)i * d, s->emb_map + off, s->m->emb_row_bytes);
            } else {
                ergo_dequant_emb_row(s->m->emb_type, d, s->emb_map + off, s->emb_host + (size_t)i * d);
            }
            read_ok = true;
        } else if (s->m->emb_type == DS4_TENSOR_F32) {
            read_ok = ergo_read(s->io.fd, off, s->m->emb_row_bytes, s->emb_host + (size_t)i * d);
        } else {
            read_ok = ergo_read(s->io.fd, off, s->m->emb_row_bytes, s->emb_raw);
            if (read_ok)
                ergo_dequant_emb_row(s->m->emb_type, d, s->emb_raw, s->emb_host + (size_t)i * d);
        }
        if (!read_ok) {
            pthread_mutex_lock(&s->io.lock);
            s->io.error = true;
            pthread_mutex_unlock(&s->io.lock);
            return false;
        }
    }
    if (s->opt_emb_mmap) {
        if (!ds4_gpu_ergo_tensor_write_async(s->state, 0, s->emb_host, (uint64_t)b * d * 4))
            return false;
        for (unsigned j = 0; j < hd; j += 2) {
            float inv = 1.f / powf(g_ds4_shape.rope_freq_base, (float)j / hd);
            for (unsigned t = 0; t < b; t++) {
                double phase = (double)(pos + t) * inv;
                s->rope_host[t * hd + j] = (float)cos(phase);
                s->rope_host[t * hd + j + 1] = (float)sin(phase);
            }
        }
        if (!ds4_gpu_ergo_tensor_write_async(s->rope, 0, s->rope_host, (uint64_t)b * hd * 4) ||
            !ds4_gpu_begin_commands())
            return false;
    } else {
        if (!ds4_gpu_tensor_write(s->state, 0, s->emb_host, (uint64_t)b * d * 4))
            return false;
        for (unsigned j = 0; j < hd; j += 2) {
            float inv = 1.f / powf(g_ds4_shape.rope_freq_base, (float)j / hd);
            for (unsigned t = 0; t < b; t++) {
                double phase = (double)(pos + t) * inv;
                s->emb_host[t * hd + j] = (float)cos(phase);
                s->emb_host[t * hd + j + 1] = (float)sin(phase);
            }
        }
        if (!ds4_gpu_tensor_write(s->rope, 0, s->emb_host, (uint64_t)b * hd * 4) ||
            !ds4_gpu_begin_commands())
            return false;
    }
    if (do_prof)
        s->prof_emb_rope_ms += (now_sec() - prof_emb_t0) * 1000.0;
    if (b == 1 && s->opt_cuda_graph && s->d_pos != NULL) {
        if (!ds4_gpu_ergo_write_u32_async(s->d_pos, (uint32_t)pos))
            return false;
    }
    uint32_t n = DS4_N_EXPERT;
    /* Apple SSDs benefit from sequentially reading entire expert matrices
     * at high route density. CUDA and ROCm keep reading the exact miss set. */
    bool staged = session->engine->backend == DS4_BACKEND_METAL && session->engine->ssd_streaming &&
                  b * DS4_N_EXPERT_USED >= 8 * n && s->nslots >= 2 * n + DS4_N_EXPERT_USED &&
                  s->nslots < s->m->total_experts && ergo_banks(s);
    bool prefetch = (b == 1) && !staged && !s->all_resident && session->engine->ssd_streaming &&
                    s->nslots - s->pinned_slots >= 4 * DS4_N_EXPERT_USED && !getenv("DS4_ERGO_NO_PREFETCH");
    if (staged)
        ergo_stage_layer(s, g_ds4_shape.n_leading_dense);
    uint32_t power = session->engine->power_percent;
    unsigned displayed = pos;
    bool ok = false;
    bool norm_ready = false;
    s->spec_layer[0] = s->spec_layer[1] = UINT32_MAX;
    s->spec_count[0] = s->spec_count[1] = 0;
    bool spec_enabled = (b == 1 && !staged && s->dma != NULL && s->host_nslots > 0 &&
                         s->spec_scratch[0][0].up != NULL && s->spec_norm != NULL &&
                         s->spec_scores != NULL && s->spec_scores_host != NULL &&
                         s->spec_k > 0 && s->spec_max_dma > 0);
    for (unsigned il = 0; il < DS4_N_LAYER; il++) {
        if (ds4_session_cancelled(session)) {
            *interrupted = true;
            goto done;
        }
        double started = power < 100 ? now_sec() : 0;
        ergo_layer *l = s->m->layers + il;
        unsigned total = heads + 2 * kv;
        ds4_ergo_args p = {.op = ERGO_PREP,
                           .dim = d,
                           .rows = b * total,
                           .heads = heads,
                           .kv_heads = kv,
                           .head_dim = hd,
                           .pos = pos,
                           .cap = ergo_kv_capacity(s, il),
                           .window = (il + 1) % g_ds4_shape.n_full_attn_interval ? g_ds4_shape.n_swa : 0,
                           .eps = g_ds4_shape.rms_eps,
                           .theta = g_ds4_shape.rope_freq_base,
                           .kv_dtype = s->kv_dtype};
#ifndef __APPLE__
        ergo_hint_next(s, il + 1, b);
#endif
        bool fused_tail = false;
        bool shared_done = false;
        bool use_shared_overlap = false;
        const float alpha = (!s->all_resident && !s->disable_reuse_gating && s->reuse_gating_alpha > 0.0f)
                                ? s->reuse_gating_alpha
                                : 0.0f;
        bool use_gpu_router = false;
        bool layer_pinned = false;
        bool need_spec_here = false;
        bool pinned_eligible = false;
        const ergo_layer *next_l = (il + 1 < DS4_N_LAYER) ? &s->m->layers[il + 1] : NULL;
        if (il >= g_ds4_shape.n_leading_dense) {
#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD)
            shared_done = (!staged && b == 1);
#endif
            use_shared_overlap = (s->opt_shared_overlap && !do_prof && shared_done);
            use_gpu_router = (shared_done && s->opt_gpu_router && s->router_ctx != NULL &&
                              alpha == 0.0f && l->w[E_BIAS] != NULL && l->n_experts <= 256u &&
                              DS4_N_EXPERT_USED <= 8u);
            layer_pinned = (use_gpu_router && il < DS4_MAX_LAYER && s->pinned_layer_base[il] >= 0 &&
                            s->mid_row_views[0] != NULL && s->routes_row_views[0] != NULL &&
                            (d & 3u) == 0u &&
                            (l->up_type == 8 || l->up_type == 10 || l->up_type == 11 ||
                             l->up_type == 12 || l->up_type == 16 || l->up_type == 17 ||
                             l->up_type == 19 || l->up_type == 29) &&
                            (l->down_type == 8 || l->down_type == 10 || l->down_type == 11 ||
                             l->down_type == 12 || l->down_type == 16 || l->down_type == 17 ||
                             l->down_type == 19 || l->down_type == 29));
            need_spec_here = (layer_pinned && spec_enabled && next_l != NULL &&
                              il + 1 < DS4_MAX_LAYER && s->pinned_layer_base[il + 1] < 0 &&
                              next_l->w[E_BIAS] != NULL && next_l->n_experts <= 256u);
            pinned_eligible = (layer_pinned && s->opt_cuda_graph && s->pinned_graphs != NULL &&
                               s->pinned_graph_fused_tail != NULL && s->pinned_graph_norm_ready != NULL &&
                               s->d_pos != NULL && s->attn_scratch != NULL &&
                               il < s->pinned_graph_count && il + 1 < DS4_N_LAYER &&
                               (hd & 3u) == 0u && hd <= 128u && kv > 0u &&
                               (heads % kv) == 0u && (heads / kv) <= 32u &&
                               !do_prof && !need_spec_here);
        }
        if (pinned_eligible && s->pinned_graphs[il] != NULL &&
            s->pinned_graph_norm_ready[il] == norm_ready) {
            if (!ds4_gpu_ergo_graph_launch(s->pinned_graphs[il]))
                goto done;
            fused_tail = s->pinned_graph_fused_tail[il];
            s->hits += DS4_N_EXPERT_USED;
            if (prefetch)
                ergo_start_prefetch(s, il + 1);
        } else {
        bool graph_capturing = (pinned_eligible && s->pinned_graphs[il] == NULL &&
                                ds4_gpu_ergo_graph_begin_capture(s->io.device_id));
        int pm_qkv = do_prof ? ds4_gpu_ergo_prof_mark(s->prof) : -1;
        if ((!norm_ready &&
             !ergo_rows(s, ERGO_NORM, b, d, s->norm, NULL, s->state, l->w[E_AN], NULL, NULL, 0, 0)) ||
            !ds4_gpu_ergo_project(s->qkv, l->w[E_QKV], s->norm, l->wtype[E_QKV], d, total * hd, b)) {
            if (graph_capturing)
                ds4_gpu_ergo_graph_free(ds4_gpu_ergo_graph_end_capture(s->io.device_id));
            goto done;
        }
        if (pm_qkv >= 0)
            pm_qkv = ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_ATTN_QKV, pm_qkv);
        if (graph_capturing) {
            uint32_t fixed_splits = (p.window > 0u) ? 8u : 16u;
            if (!ds4_gpu_ergo_prep_attn_b1_dpos(&p, s->q, s->kv[il], s->qkv, l->w[E_QN], l->w[E_KN],
                                                s->rope, s->d_pos, s->attn, s->attn_scratch,
                                                fixed_splits)) {
                ds4_gpu_ergo_graph_free(ds4_gpu_ergo_graph_end_capture(s->io.device_id));
                goto done;
            }
        } else {
            if (!ds4_gpu_ergo_rows(&p, s->q, s->kv[il], s->qkv, l->w[E_QN], l->w[E_KN], s->rope))
                goto done;
            p.op = ERGO_ATTN;
            p.rows = b * heads;
            if (!ds4_gpu_ergo_rows(&p, s->attn, s->kv[il], s->q, NULL, NULL, NULL))
                goto done;
        }
        if (pm_qkv >= 0)
            pm_qkv = ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_ATTN_PREP_FLASH, pm_qkv);
        if (!ds4_gpu_ergo_project(s->branch, l->w[E_O], s->attn, l->wtype[E_O], d, d, b) ||
            !ds4_gpu_ergo_mix_norm(s->state, s->norm, s->branch, l->w[E_AP], l->w[E_AR], l->w[E_FN], d, b,
                                   g_ds4_shape.rms_eps)) {
            if (graph_capturing)
                ds4_gpu_ergo_graph_free(ds4_gpu_ergo_graph_end_capture(s->io.device_id));
            goto done;
        }
        if (pm_qkv >= 0)
            (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_ATTN_O_MIX, pm_qkv);
        if (il < g_ds4_shape.n_leading_dense) {
            int pm_sh = do_prof ? ds4_gpu_ergo_prof_mark(s->prof) : -1;
            if (!ergo_shared(s, l, b, g_ds4_shape.n_ff_dense, false))
                goto done;
            if (pm_sh >= 0)
                (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_SHARED, pm_sh);
        } else {
            if (DS4_HADAMARD_BLOCK_SIZE == 128u &&
                !ds4_gpu_ergo_fwht128_f32(s->norm_had, s->norm, b * d)) {
                if (graph_capturing)
                    ds4_gpu_ergo_graph_free(ds4_gpu_ergo_graph_end_capture(s->io.device_id));
                goto done;
            }
            bool spec_ready = false;
            const ds4_gpu_tensor *next_an = NULL;
            if (il + 1 < DS4_N_LAYER)
                next_an = s->m->layers[il + 1].w[E_AN];
            else if (logits && b == 1)
                next_an = s->m->norm;
            int pm_rt = do_prof ? ds4_gpu_ergo_prof_mark(s->prof) : -1;
            if (!ds4_gpu_ergo_project(s->scores, l->w[E_ROUTER], s->norm, DS4_TENSOR_BF16, d, l->n_experts,
                                      b)) {
                if (graph_capturing)
                    ds4_gpu_ergo_graph_free(ds4_gpu_ergo_graph_end_capture(s->io.device_id));
                goto done;
            }
            if (layer_pinned) {
                if (need_spec_here) {
                    if (!ergo_rows(s, ERGO_NORM, 1, d, s->spec_norm, NULL, s->state, next_l->w[E_FN], NULL,
                                   NULL, 0, 0) ||
                        !ds4_gpu_ergo_project(s->spec_scores, next_l->w[E_ROUTER], s->spec_norm,
                                              DS4_TENSOR_BF16, d, next_l->n_experts, 1))
                        goto done;
                }
                if (!ds4_gpu_ergo_router_topk_b1(
                        s->router_ctx, s->scores, l->w[E_BIAS], s->prob, s->route_exps,
                        l->n_experts, DS4_N_EXPERT_USED, g_ds4_shape.expert_weight_scale,
                        need_spec_here ? s->spec_scores : NULL,
                        need_spec_here ? next_l->w[E_BIAS] : NULL,
                        need_spec_here ? next_l->n_experts : 0u,
                        need_spec_here ? (s->spec_k > 8u ? 8u : s->spec_k) : 0u,
                        need_spec_here ? 1 : 0, &s->router_seq)) {
                    if (graph_capturing)
                        ds4_gpu_ergo_graph_free(ds4_gpu_ergo_graph_end_capture(s->io.device_id));
                    goto done;
                }
                if (pm_rt >= 0)
                    pm_rt = ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_ROUTER_PROJ, pm_rt);
                if (!ergo_shared_run(s, l, 1, s->m->shared, true, use_shared_overlap)) {
                    if (graph_capturing)
                        ds4_gpu_ergo_graph_free(ds4_gpu_ergo_graph_end_capture(s->io.device_id));
                    goto done;
                }
                if (pm_rt >= 0)
                    pm_rt = ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_SHARED, pm_rt);
                if (!ds4_gpu_ergo_pinned_multi_b1(
                        s->router_ctx, (uint32_t)s->pinned_layer_base[il], s->route_exps,
                        l->up_type, l->down_type, d, DS4_N_FF_EXP, DS4_N_EXPERT_USED,
                        DS4_HADAMARD_BLOCK_SIZE)) {
                    if (graph_capturing)
                        ds4_gpu_ergo_graph_free(ds4_gpu_ergo_graph_end_capture(s->io.device_id));
                    goto done;
                }
                if (pm_rt >= 0)
                    pm_rt = ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_HIT_DOWN, pm_rt);
                if (!ds4_gpu_ergo_route_batch_b1(s->routes, l->w[E_EXPN], s->prob, s->route_exps, d,
                                                 DS4_N_EXPERT_USED, g_ds4_shape.rms_eps)) {
                    if (graph_capturing)
                        ds4_gpu_ergo_graph_free(ds4_gpu_ergo_graph_end_capture(s->io.device_id));
                    goto done;
                }
                if (use_shared_overlap)
                    ds4_gpu_ergo_shared_join();
                if (next_an != NULL &&
                    ds4_gpu_ergo_sum_mix_norm_b1(s->state, s->norm, s->routes, s->shared,
                                                 l->w[E_FP], l->w[E_FR], next_an,
                                                 d, DS4_N_EXPERT_USED, g_ds4_shape.rms_eps)) {
                    fused_tail = true;
                } else if (!ergo_rows(s, ERGO_SUM, 1, d, s->branch, NULL, s->routes, NULL, s->shared,
                                      NULL, 0, DS4_N_EXPERT_USED)) {
                    if (graph_capturing)
                        ds4_gpu_ergo_graph_free(ds4_gpu_ergo_graph_end_capture(s->io.device_id));
                    goto done;
                }
                if (pm_rt >= 0)
                    (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_ROUTE_SUM_MIX, pm_rt);
                if (graph_capturing) {
                    s->pinned_graphs[il] = ds4_gpu_ergo_graph_end_capture(s->io.device_id);
                    if (!s->pinned_graphs[il] || !ds4_gpu_ergo_graph_launch(s->pinned_graphs[il]))
                        goto done;
                    s->pinned_graph_fused_tail[il] = fused_tail;
                    s->pinned_graph_norm_ready[il] = norm_ready;
                }
                s->hits += DS4_N_EXPERT_USED;
                if (need_spec_here) {
                    if (do_prof) {
                        double t0 = now_sec();
                        bool w_ok = ds4_gpu_ergo_router_wait_mapped(
                            s->router_ctx, s->router_seq, NULL, s->router_spec_top8, s->spec_k);
                        s->prof_router_d2h_sync_ms += (now_sec() - t0) * 1000.0;
                        s->prof_cpu_syncs++;
                        if (!w_ok)
                            goto done;
                    } else if (!ds4_gpu_ergo_router_wait_mapped(
                                   s->router_ctx, s->router_seq, NULL, s->router_spec_top8, s->spec_k)) {
                        goto done;
                    }
                    if (!ergo_enqueue_spec_dma(s, il + 1, s->router_spec_top8,
                                               s->spec_k > 8u ? 8u : s->spec_k))
                        goto done;
                }
                if (prefetch)
                    ergo_start_prefetch(s, il + 1);
            } else {
                if (use_gpu_router) {
                    const ergo_layer *next_l = (spec_enabled && il + 1 < DS4_N_LAYER) ? &s->m->layers[il + 1] : NULL;
                    bool can_spec = (next_l != NULL && next_l->w[E_BIAS] != NULL && next_l->n_experts <= 256u);
                    if (can_spec) {
                        if (!ergo_rows(s, ERGO_NORM, 1, d, s->spec_norm, NULL, s->state, next_l->w[E_FN], NULL,
                                       NULL, 0, 0) ||
                            !ds4_gpu_ergo_project(s->spec_scores, next_l->w[E_ROUTER], s->spec_norm,
                                                  DS4_TENSOR_BF16, d, next_l->n_experts, 1))
                            goto done;
                        spec_ready = true;
                    }
                    if (!ds4_gpu_ergo_router_topk_b1(
                            s->router_ctx, s->scores, l->w[E_BIAS], s->prob, s->route_exps,
                            l->n_experts, DS4_N_EXPERT_USED, g_ds4_shape.expert_weight_scale,
                            spec_ready ? s->spec_scores : NULL,
                            spec_ready ? next_l->w[E_BIAS] : NULL,
                            spec_ready ? next_l->n_experts : 0u,
                            spec_ready ? (s->spec_k > 8u ? 8u : s->spec_k) : 0u,
                            1, &s->router_seq))
                        goto done;
                    if (pm_rt >= 0)
                        pm_rt = ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_ROUTER_PROJ, pm_rt);
                    if (!ergo_shared_run(s, l, 1, s->m->shared, true, use_shared_overlap))
                        goto done;
                    if (pm_rt >= 0)
                        (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_SHARED, pm_rt);
                } else if (shared_done) {
                    if (spec_enabled && il + 1 < DS4_N_LAYER) {
                        const ergo_layer *next_l = &s->m->layers[il + 1];
                        if (!ergo_rows(s, ERGO_NORM, 1, d, s->spec_norm, NULL, s->state, next_l->w[E_FN], NULL,
                                       NULL, 0, 0) ||
                            !ds4_gpu_ergo_project(s->spec_scores, next_l->w[E_ROUTER], s->spec_norm,
                                                  DS4_TENSOR_BF16, d, next_l->n_experts, 1) ||
                            !ds4_gpu_ergo_read_async2(s->scores, 0, s->scores_host, (uint64_t)l->n_experts * 4,
                                                      s->spec_scores, 0, s->spec_scores_host,
                                                      (uint64_t)next_l->n_experts * 4))
                            goto done;
                        if (pm_rt >= 0)
                            pm_rt = ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_ROUTER_PROJ, pm_rt);
                        if (!ergo_shared_run(s, l, 1, s->m->shared, true, use_shared_overlap))
                            goto done;
                        if (pm_rt >= 0)
                            (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_SHARED, pm_rt);
                        spec_ready = true;
                    } else {
                        if (!ds4_gpu_ergo_read_async(s->scores, 0, s->scores_host, (uint64_t)l->n_experts * 4))
                            goto done;
                        if (pm_rt >= 0)
                            pm_rt = ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_ROUTER_PROJ, pm_rt);
                        if (!ergo_shared_run(s, l, 1, s->m->shared, true, use_shared_overlap))
                            goto done;
                        if (pm_rt >= 0)
                            (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_SHARED, pm_rt);
                    }
                } else {
                    if (pm_rt >= 0)
                        (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_ROUTER_PROJ, pm_rt);
#if defined(__APPLE__) || defined(DS4_ROCM_BUILD)
                    if (!ergo_fence())
                        goto done;
#else
                    if (staged && !ergo_fence())
                        goto done;
#endif
                }
                if (!ergo_moe(s, il, b, staged, prefetch, shared_done, spec_ready, use_gpu_router,
                              next_an, &fused_tail))
                    goto done;
            }
        }
        }
        if (fused_tail) {
            norm_ready = true;
        } else if (il + 1 < DS4_N_LAYER) {
            int pm_tail = do_prof ? ds4_gpu_ergo_prof_mark(s->prof) : -1;
            if (!ds4_gpu_ergo_mix_norm(s->state, s->norm, s->branch, l->w[E_FP], l->w[E_FR],
                                       s->m->layers[il + 1].w[E_AN], d, b, g_ds4_shape.rms_eps))
                goto done;
            if (pm_tail >= 0)
                (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_ROUTE_SUM_MIX, pm_tail);
            norm_ready = true;
        } else if (logits && b == 1) {
            int pm_tail = do_prof ? ds4_gpu_ergo_prof_mark(s->prof) : -1;
            if (!ds4_gpu_ergo_mix_norm(s->state, s->norm, s->branch, l->w[E_FP], l->w[E_FR],
                                       s->m->norm, d, b, g_ds4_shape.rms_eps))
                goto done;
            if (pm_tail >= 0)
                (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_ROUTE_SUM_MIX, pm_tail);
            norm_ready = true;
        } else {
            int pm_tail = do_prof ? ds4_gpu_ergo_prof_mark(s->prof) : -1;
            if (!ergo_rows(s, ERGO_MIX, b, d, s->state, s->state, s->branch, l->w[E_FP], l->w[E_FR], NULL, 0, 0))
                goto done;
            if (pm_tail >= 0)
                (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_ROUTE_SUM_MIX, pm_tail);
            norm_ready = false;
        }
        if (power < 100) {
            if (!ergo_fence())
                goto done;
            graph_power_sleep(now_sec() - started, power);
            if (!ds4_gpu_begin_commands())
                goto done;
        }
        if (b > 1 && session->display_progress && il + 1 < DS4_N_LAYER) {
            unsigned current = pos + (uint64_t)b * (il + 1) / DS4_N_LAYER;
            if (current > displayed) {
                session->display_progress(session->display_progress_ud, "prefill_display", current, total_tokens);
                displayed = current;
            }
        }
    }
    if (logits) {
        int pm_head = do_prof ? ds4_gpu_ergo_prof_mark(s->prof) : -1;
        if (b == 1 && norm_ready) {
            if (!ds4_gpu_ergo_project(s->head, s->m->output, s->norm, s->m->output_type, d, DS4_N_VOCAB, 1))
                goto done;
        } else {
            ds4_gpu_tensor *last = ds4_gpu_tensor_view(s->state, (uint64_t)(b - 1) * d * 4, (uint64_t)d * 4);
            bool head_ok = last && ergo_rows(s, ERGO_NORM, 1, d, s->norm, NULL, last, s->m->norm, NULL, NULL, 0, 0) &&
                           ds4_gpu_ergo_project(s->head, s->m->output, s->norm, s->m->output_type, d, DS4_N_VOCAB,
                                                1);
            ds4_gpu_tensor_free(last);
            if (!head_ok)
                goto done;
        }
        if (pm_head >= 0)
            (void)ds4_gpu_ergo_prof_span(s->prof, DS4_ERGO_PROF_LM_HEAD, pm_head);
    }
    double prof_fence_t0 = do_prof ? now_sec() : 0.0;
    ok = ergo_fence();
    if (do_prof)
        s->prof_cpu_syncs++;
    if (ok && logits) {
        ok = ds4_gpu_ergo_compute_sync() &&
             ds4_gpu_tensor_read(s->head, 0, session->logits, (uint64_t)DS4_N_VOCAB * sizeof(float));
        if (do_prof)
            s->prof_cpu_syncs++;
    }
    if (do_prof && ok)
        s->prof_final_fence_ms += (now_sec() - prof_fence_t0) * 1000.0;
done:
    s->prof_active = false;
    s->prof_expert_kind = 0;
    if (!ok && s->dma)
        (void)ds4_gpu_ergo_dma_sync(s->dma);
    if (!ergo_finish_prefetch(s))
        ok = false;
    if (do_prof && ok) {
        ds4_gpu_ergo_prof_end_token(s->prof, s->prof_buckets_ms, DS4_ERGO_PROF_NUM_BUCKETS);
        s->prof_total_ms += (now_sec() - prof_tok_t0) * 1000.0;
        s->prof_l1_hits_acc += (s->hits - s->prof_l1_hits_start);
        s->prof_l1_misses_acc += (s->misses - s->prof_l1_misses_start);
        s->prof_l2_hits_acc += (s->host_hits - s->prof_l2_hits_start);
        s->prof_spec_hits_acc += (s->spec_hits - s->prof_spec_hits_start);
        s->prof_spec_issued_acc += (s->spec_issued - s->prof_spec_issued_start);
        s->prof_tokens_profiled++;
        if (s->prof_every > 0 && (s->prof_tokens_profiled % s->prof_every) == 0) {
            ergo_prof_report(s);
            s->prof_last_printed_tokens = s->prof_tokens_profiled;
        }
    }
    if (b == 1 && ok)
        s->prof_decode_seen++;
    return ok;
}

static int ergo_extend(ds4_session *s, const int *ids, unsigned count, char *err, size_t errlen) {
    ergo_session *g = s->ergo;
    if (!count || count > (uint32_t)(s->ctx_size - s->checkpoint.len) || g->failed) {
        snprintf(err, errlen, "Ergo session is unavailable or prompt exceeds context");
        return 1;
    }
    for (unsigned j = 0; j < count; j++)
        if ((unsigned)ids[j] >= DS4_N_VOCAB) {
            snprintf(err, errlen, "invalid Ergo token ID");
            return 1;
        }
    unsigned at = 0, target = (unsigned)s->checkpoint.len + count;
    if (count > 1 && s->display_progress)
        s->display_progress(s->display_progress_ud, "prefill_display", s->checkpoint.len, target);
    while (at < count) {
        if (ds4_session_cancelled(s)) {
            snprintf(err, errlen, "Ergo request cancelled");
            return DS4_SESSION_SYNC_INTERRUPTED;
        }
        unsigned b = count - at;
        if (b > g->batch)
            b = g->batch;
        /* A progress callback may save the checkpoint at a chunk boundary.
         * Produce its logits before publishing the durable token position. */
        bool logits = at + b == count || s->progress;
        bool interrupted = false;
        if (!ergo_forward(s, ids + at, b, (unsigned)s->checkpoint.len, target, logits, &interrupted)) {
            bool gpu_ok = ds4_gpu_synchronize();
            if (g->dma && !ds4_gpu_ergo_dma_sync(g->dma))
                gpu_ok = false;
            bool reads_ok = g->pf_active ? ergo_finish_prefetch(g)
                                         : ergo_wait_reads(&g->io, g->io.miss_count, NULL);
            for (unsigned j = 0; j < 1024u; j++)
                g->miss_host_slot[j] = -1;
            s->checkpoint_valid = false;
            if (interrupted && gpu_ok && reads_ok) {
                snprintf(err, errlen, "Ergo request cancelled");
                return DS4_SESSION_SYNC_INTERRUPTED;
            }
            if (gpu_ok && !reads_ok) {
                /* A failed read can leave a published cache key pointing to
                 * partial weights. All workers and GPU commands have drained.
                 * Drop cached keys and replay the retained tokens on retry. */
                for (uint32_t j = g->pinned_slots; j < g->nslots; j++) {
                    ergo_slot *slot = &g->io.slots[j];
                    if (slot->key >= 0)
                        g->directory[slot->key] = -1;
                    slot->key = -1;
                    slot->age = 0;
                }
                pthread_mutex_lock(&g->io.lock);
                g->io.error = false;
                pthread_mutex_unlock(&g->io.lock);
            } else {
                g->failed = true;
            }
            snprintf(err, errlen, reads_ok ? "Ergo GPU execution failed" : "Ergo SSD read failed");
            return 1;
        }
        for (unsigned j = 0; j < b; j++)
            token_vec_push(&s->checkpoint, ids[at + j]);
        s->checkpoint_valid = logits;
        at += b;
        if (count > 1)
            ds4_session_report_progress(s, "prefill_chunk", s->checkpoint.len, target);
    }
    return 0;
}

/* A caller can rewind farther than the local-attention ring still holds.
 * Replay the retained transcript before accepting the next decoded token. */
static int ergo_append(ds4_session *s, const int *ids, unsigned count, char *err, size_t errlen) {
    if (!s->checkpoint_valid && s->checkpoint.len && !s->ergo->failed) {
        ds4_tokens previous = s->checkpoint;
        s->checkpoint = (ds4_tokens){0};
        int rc = ergo_extend(s, previous.v, (unsigned)previous.len, err, errlen);
        if (rc) {
            ds4_tokens_free(&s->checkpoint);
            s->checkpoint = previous;
            s->checkpoint_valid = false;
            return rc;
        }
        ds4_tokens_free(&previous);
    }
    return ergo_extend(s, ids, count, err, errlen);
}

static int ergo_sync(ds4_session *s, const ds4_tokens *prompt, char *err, size_t errlen) {
    if (!prompt || prompt->len < 1 || prompt->len > s->ctx_size) {
        snprintf(err, errlen, "Ergo prompt exceeds context or is empty");
        return 1;
    }
    /* A sliding KV ring permits append. An edited or rewound prompt must
     * replay from zero because its old window may already be overwritten. */
    if (!s->checkpoint_valid || s->checkpoint.len > prompt->len ||
        (s->checkpoint.len && memcmp(s->checkpoint.v, prompt->v, s->checkpoint.len * sizeof(int)))) {
        s->checkpoint.len = 0;
        s->checkpoint_valid = false;
    }
    int start = s->checkpoint.len;
    if (start == prompt->len)
        return 0;
    return ergo_append(s, prompt->v + start, (unsigned)(prompt->len - start), err, errlen);
}

/* Serialize live KV rows in chronological order. This also permits restoring
 * into a different context size or prefill chunk, whose ring has a different
 * physical wrap point. Expert weights are pure file-backed cache entries. */
static uint32_t ergo_live_rows(uint32_t layer, uint32_t pos) {
    if ((layer + 1) % g_ds4_shape.n_full_attn_interval && pos > g_ds4_shape.n_swa)
        return g_ds4_shape.n_swa;
    return pos;
}

static uint64_t ergo_payload_size(uint32_t pos, size_t kv_word) {
    uint64_t rows = 0;
    for (uint32_t l = 0; l < DS4_N_LAYER; l++)
        rows += ergo_live_rows(l, pos);
    uint64_t words = DS4_SESSION_PAYLOAD_U32_FIELDS + (uint64_t)pos + DS4_N_VOCAB;
    return words * sizeof(uint32_t) + 64 + 2 * rows * DS4_N_HEAD_KV * DS4_N_HEAD_DIM * kv_word;
}

static uint64_t ergo_payload_bytes(ds4_session *s, uint32_t pos) {
    return s->ergo && pos ? ergo_payload_size(pos, sizeof(uint16_t)) : 0;
}

/* The GPU stores BF16 keys and values in F32 words. Only the upper half
 * carries information. Expand backwards on restore so one buffer suffices. */
static int ergo_packed_span(FILE *fp, ds4_gpu_tensor *kv, uint64_t offset, uint64_t bytes, uint8_t *buf,
                            uint64_t *remaining, char *err, size_t errlen) {
    while (bytes) {
        size_t n = bytes < DS4_SESSION_IO_CHUNK ? (size_t)bytes : DS4_SESSION_IO_CHUNK;
        if (remaining) {
            if (payload_read_bytes(fp, buf, n / 2, remaining, err, errlen))
                return 1;
            for (size_t j = n / sizeof(uint32_t); j > 0; j--) {
                uint16_t hi;
                memcpy(&hi, buf + (j - 1) * sizeof(hi), sizeof(hi));
                uint32_t word = (uint32_t)hi << 16;
                memcpy(buf + (j - 1) * sizeof(word), &word, sizeof(word));
            }
            if (!ds4_gpu_tensor_write(kv, offset, buf, n)) {
                payload_set_err(err, errlen, "cannot restore Ergo KV cache");
                return 1;
            }
        } else {
            if (!ds4_gpu_tensor_read(kv, offset, buf, n)) {
                payload_set_err(err, errlen, "cannot read Ergo KV cache");
                return 1;
            }
            for (size_t j = 0; j < n / sizeof(uint32_t); j++) {
                uint32_t word;
                memcpy(&word, buf + j * sizeof(word), sizeof(word));
                uint16_t hi = (uint16_t)(word >> 16);
                memcpy(buf + j * sizeof(hi), &hi, sizeof(hi));
            }
            if (payload_write_bytes(fp, buf, n / 2, err, errlen))
                return 1;
        }
        offset += n;
        bytes -= n;
    }
    return 0;
}

static inline uint16_t ergo_host_f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    return (uint16_t)(u >> 16);
}

static inline float ergo_host_bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline uint8_t ergo_host_f32_to_e4m3(float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    uint32_t sign = (bits >> 24) & 0x80u;
    uint32_t abs_bits = bits & 0x7fffffffu;
    if (abs_bits > 0x7f800000u)
        return (uint8_t)(sign | 0x7fu);
    if (abs_bits >= 0x43e00000u)
        return (uint8_t)(sign | 0x7eu);
    uint32_t exp_f32 = abs_bits >> 23;
    uint32_t mant_f32 = abs_bits & 0x7fffffu;
    if (exp_f32 >= 121u) {
        uint32_t exp_e4m3 = exp_f32 - 120u;
        uint32_t m3 = mant_f32 >> 20;
        uint32_t rem = mant_f32 & 0xfffffu;
        if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
            m3++;
            if (m3 == 8u) {
                m3 = 0u;
                exp_e4m3++;
            }
        }
        return (uint8_t)(sign | (exp_e4m3 << 3) | m3);
    }
    if (exp_f32 < 117u || (exp_f32 == 117u && mant_f32 == 0u))
        return (uint8_t)sign;
    uint32_t sig = 0x800000u | mant_f32;
    uint32_t shift = 141u - exp_f32;
    uint32_t m3 = sig >> shift;
    uint32_t rem = sig & ((1u << shift) - 1u);
    uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (m3 & 1u)))
        m3++;
    return (uint8_t)(sign | m3);
}

static inline float ergo_host_e4m3_to_f32(uint8_t u) {
    uint32_t sign = ((uint32_t)(u & 0x80u)) << 24;
    uint32_t exp = (u >> 3) & 0xfu;
    uint32_t mant = u & 0x7u;
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t e = 120u;
            while (!(mant & 4u)) {
                mant <<= 1;
                e--;
            }
            bits = sign | (e << 23) | ((mant & 3u) << 21);
        }
    } else if (exp == 15u && mant == 7u) {
        bits = sign | 0x7fc00000u;
    } else {
        bits = sign | ((exp + 120u) << 23) | (mant << 20);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static int ergo_bf16_span(FILE *fp, ds4_gpu_tensor *kv, uint64_t offset, uint64_t bytes, bool packed,
                          uint8_t *buf, uint64_t *remaining, char *err, size_t errlen) {
    if (!remaining) {
        while (bytes) {
            size_t n = bytes < DS4_SESSION_IO_CHUNK ? (size_t)bytes : DS4_SESSION_IO_CHUNK;
            if (!ds4_gpu_tensor_read(kv, offset, buf, n)) {
                payload_set_err(err, errlen, "cannot read Ergo KV cache");
                return 1;
            }
            if (payload_write_bytes(fp, buf, n, err, errlen))
                return 1;
            offset += n;
            bytes -= n;
        }
        return 0;
    }
    if (packed)
        return payload_read_tensor_span(fp, kv, offset, bytes, buf, DS4_SESSION_IO_CHUNK, remaining, err, errlen);
    uint64_t elems = bytes / sizeof(uint16_t);
    while (elems) {
        uint64_t max_elems = DS4_SESSION_IO_CHUNK / sizeof(float);
        size_t cnt = elems < max_elems ? (size_t)elems : (size_t)max_elems;
        if (payload_read_bytes(fp, buf, cnt * sizeof(float), remaining, err, errlen))
            return 1;
        for (size_t j = 0; j < cnt; j++) {
            float f;
            memcpy(&f, buf + j * sizeof(f), sizeof(f));
            uint16_t bf = ergo_host_f32_to_bf16(f);
            memcpy(buf + j * sizeof(bf), &bf, sizeof(bf));
        }
        if (!ds4_gpu_tensor_write(kv, offset, buf, cnt * sizeof(uint16_t))) {
            payload_set_err(err, errlen, "cannot restore Ergo KV cache");
            return 1;
        }
        offset += cnt * sizeof(uint16_t);
        elems -= cnt;
    }
    return 0;
}

static int ergo_fp8_span(FILE *fp, ds4_gpu_tensor *kv, uint32_t cap, unsigned plane, uint32_t row, uint32_t n,
                         bool packed, uint8_t *buf, float *sbuf, uint64_t max_vecs, uint64_t *remaining,
                         char *err, size_t errlen) {
    const uint64_t hd = DS4_N_HEAD_DIM;
    const uint64_t kh = DS4_N_HEAD_KV;
    const uint64_t scale_off = ergo_kv_scale_offset(cap, kh, hd);
    uint64_t total_vecs = (uint64_t)n * kh;
    for (uint64_t v_off = 0; v_off < total_vecs;) {
        uint64_t chunk_vecs = total_vecs - v_off;
        if (chunk_vecs > max_vecs)
            chunk_vecs = max_vecs;
        uint64_t data_off = ((uint64_t)plane * cap + row) * kh * hd + v_off * hd;
        uint64_t sc_off = scale_off + (((uint64_t)plane * cap + row) * kh + v_off) * sizeof(float);
        if (!remaining) {
            if (!ds4_gpu_tensor_read(kv, data_off, buf, chunk_vecs * hd) ||
                !ds4_gpu_tensor_read(kv, sc_off, sbuf, chunk_vecs * sizeof(float))) {
                payload_set_err(err, errlen, "cannot read Ergo KV cache");
                return 1;
            }
            for (uint64_t v = chunk_vecs; v > 0; v--) {
                float sc = sbuf[v - 1];
                for (uint64_t e = hd; e > 0; e--) {
                    uint64_t idx = (v - 1) * hd + (e - 1);
                    uint16_t bf = ergo_host_f32_to_bf16(ergo_host_e4m3_to_f32(buf[idx]) * sc);
                    memcpy(buf + idx * sizeof(bf), &bf, sizeof(bf));
                }
            }
            if (payload_write_bytes(fp, buf, chunk_vecs * hd * sizeof(uint16_t), err, errlen))
                return 1;
        } else {
            size_t elem_bytes = packed ? sizeof(uint16_t) : sizeof(float);
            if (payload_read_bytes(fp, buf, chunk_vecs * hd * elem_bytes, remaining, err, errlen))
                return 1;
            for (uint64_t v = 0; v < chunk_vecs; v++) {
                float amax = 0.f;
                for (uint64_t e = 0; e < hd; e++) {
                    uint64_t idx = v * hd + e;
                    float val;
                    if (packed) {
                        uint16_t bf;
                        memcpy(&bf, buf + idx * sizeof(bf), sizeof(bf));
                        val = ergo_host_bf16_to_f32(bf);
                    } else {
                        memcpy(&val, buf + idx * sizeof(val), sizeof(val));
                    }
                    float av = val < 0.f ? -val : val;
                    if (av > amax)
                        amax = av;
                }
                float q_scale = (amax > 0.f) ? (amax / 448.f) : 1.f;
                float inv_scale = (amax > 0.f) ? (448.f / amax) : 0.f;
                sbuf[v] = q_scale;
                for (uint64_t e = 0; e < hd; e++) {
                    uint64_t idx = v * hd + e;
                    float val;
                    if (packed) {
                        uint16_t bf;
                        memcpy(&bf, buf + idx * sizeof(bf), sizeof(bf));
                        val = ergo_host_bf16_to_f32(bf);
                    } else {
                        memcpy(&val, buf + idx * sizeof(val), sizeof(val));
                    }
                    buf[idx] = ergo_host_f32_to_e4m3(val * inv_scale);
                }
            }
            if (!ds4_gpu_tensor_write(kv, data_off, buf, chunk_vecs * hd) ||
                !ds4_gpu_tensor_write(kv, sc_off, sbuf, chunk_vecs * sizeof(float))) {
                payload_set_err(err, errlen, "cannot restore Ergo KV cache");
                return 1;
            }
        }
        v_off += chunk_vecs;
    }
    return 0;
}

static int ergo_transfer_kv(ds4_session *s, FILE *fp, uint32_t pos, bool packed, uint64_t *remaining,
                            char *err, size_t errlen) {
    if (!ds4_gpu_ergo_bind_device(s->engine->gpu_cfg.device_indices[0])) {
        snprintf(err, errlen, "cannot select Ergo GPU for KV transfer");
        return 1;
    }
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    const uint32_t kv_dtype = s->ergo->kv_dtype;
    uint64_t max_vecs = DS4_SESSION_IO_CHUNK / ((uint64_t)DS4_N_HEAD_DIM * sizeof(float));
    if (!max_vecs)
        max_vecs = 1;
    float *sbuf = kv_dtype == 2u ? xmalloc(max_vecs * sizeof(float)) : NULL;
    uint64_t elem_size = kv_dtype == 1u ? sizeof(uint16_t) : sizeof(float);
    uint64_t stride = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM * elem_size;
    int rc = 0;
    for (uint32_t l = 0; l < DS4_N_LAYER && !rc; l++) {
        uint32_t cap = ergo_kv_capacity(s->ergo, l);
        for (unsigned plane = 0; plane < 2 && !rc; plane++) {
            for (uint32_t first = pos - ergo_live_rows(l, pos); first < pos && !rc;) {
                uint32_t row = first % cap, n = cap - row;
                if (n > pos - first)
                    n = pos - first;
                uint64_t offset = ((uint64_t)plane * cap + row) * stride;
                ds4_gpu_tensor *kv = s->ergo->kv[l];
                if (kv_dtype == 2u)
                    rc = ergo_fp8_span(fp, kv, cap, plane, row, n, packed, buf, sbuf, max_vecs, remaining, err,
                                       errlen);
                else if (kv_dtype == 1u)
                    rc = ergo_bf16_span(fp, kv, offset, n * stride, packed, buf, remaining, err, errlen);
                else if (packed)
                    rc = ergo_packed_span(fp, kv, offset, n * stride, buf, remaining, err, errlen);
                else
                    rc = payload_read_tensor_span(fp, kv, offset, n * stride, buf, DS4_SESSION_IO_CHUNK,
                                                  remaining, err, errlen);
                first += n;
            }
        }
    }
    free(sbuf);
    free(buf);
    return rc;
}

#define ERGO_PAYLOAD_TAG 0x45524731u
static int ergo_save_payload(ds4_session *s, FILE *fp, char *err, size_t errlen) {
    const uint32_t pos = (uint32_t)s->checkpoint.len;
    const uint32_t h[DS4_SESSION_PAYLOAD_U32_FIELDS] = {DS4_SESSION_PAYLOAD_MAGIC,
                                                        DS4_SESSION_PAYLOAD_VERSION,
                                                        s->ergo->ctx,
                                                        DS4_N_LAYER,
                                                        DS4_N_HEAD_KV,
                                                        DS4_N_HEAD_DIM,
                                                        g_ds4_shape.n_swa,
                                                        pos,
                                                        DS4_N_EMBD,
                                                        g_ds4_shape.n_full_attn_interval,
                                                        1, /* BF16 KV on disk */
                                                        DS4_N_VOCAB,
                                                        ERGO_PAYLOAD_TAG};
    ds4_str id = {0};
    if (!pos || !model_get_string(&s->engine->model, "ergo.calibration.sha256", &id) || id.len != 64) {
        payload_set_err(err, errlen, "Ergo checkpoint has no valid model identity or token history");
        return 1;
    }
    for (unsigned j = 0; j < DS4_SESSION_PAYLOAD_U32_FIELDS; j++)
        if (payload_write_u32(fp, h[j], err, errlen))
            return 1;
    for (uint32_t j = 0; j < pos; j++)
        if (payload_write_u32(fp, s->checkpoint.v[j], err, errlen))
            return 1;
    if (payload_write_bytes(fp, id.ptr, 64, err, errlen) ||
        payload_write_bytes(fp, s->logits, (uint64_t)DS4_N_VOCAB * sizeof(float), err, errlen))
        return 1;
    return ergo_transfer_kv(s, fp, pos, true, NULL, err, errlen);
}

static int ergo_load_payload(ds4_session *s, FILE *fp, const uint32_t *h, uint64_t remaining, char *err,
                             size_t errlen) {
    const uint32_t pos = h[7];
    if (s->ergo->failed || h[12] != ERGO_PAYLOAD_TAG || !pos || pos > h[2] || pos > s->ergo->ctx ||
        h[3] != DS4_N_LAYER || h[4] != DS4_N_HEAD_KV || h[5] != DS4_N_HEAD_DIM || h[6] != g_ds4_shape.n_swa ||
        h[8] != DS4_N_EMBD || h[9] != g_ds4_shape.n_full_attn_interval || h[10] > 1 ||
        h[11] != DS4_N_VOCAB || remaining != ergo_payload_size(pos, h[10] ? sizeof(uint16_t) : sizeof(float)) -
                                                 sizeof(uint32_t) * DS4_SESSION_PAYLOAD_U32_FIELDS) {
        payload_set_err(err, errlen, "incompatible Ergo checkpoint");
        return 1;
    }
    ds4_tokens tokens = {0};
    int rc = 1;
    for (uint32_t j = 0; j < pos; j++) {
        uint32_t id;
        if (payload_read_u32(fp, &id, &remaining, err, errlen))
            goto done;
        if (id >= DS4_N_VOCAB) {
            payload_set_err(err, errlen, "invalid Ergo checkpoint token");
            goto done;
        }
        ds4_tokens_push(&tokens, (int)id);
    }
    ds4_str id = {0};
    char saved[64];
    if (payload_read_bytes(fp, saved, sizeof(saved), &remaining, err, errlen))
        goto done;
    if (!model_get_string(&s->engine->model, "ergo.calibration.sha256", &id) || id.len != 64 ||
        memcmp(id.ptr, saved, sizeof(saved))) {
        payload_set_err(err, errlen, "Ergo checkpoint model identity mismatch");
        goto done;
    }
    s->checkpoint_valid = false;
    if (payload_read_bytes(fp, s->logits, (uint64_t)DS4_N_VOCAB * sizeof(float), &remaining, err, errlen) ||
        ergo_transfer_kv(s, fp, pos, h[10] == 1, &remaining, err, errlen))
        goto done;
    ds4_tokens_free(&s->checkpoint);
    s->checkpoint = tokens;
    tokens = (ds4_tokens){0};
    s->checkpoint_valid = true;
    rc = 0;
done:
    ds4_tokens_free(&tokens);
    return rc;
}
