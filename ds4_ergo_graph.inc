/* Native Ergo graph shared by Metal, CUDA and ROCm. Only the resident tensors
 * are copied to the accelerator. The two routed matrices come from explicit
 * pread calls into host-accessible GPU buffers owned by the expert cache. */
#include "ds4_ergo_gpu.h"
typedef struct ergo_dspark_model ergo_dspark_model;
typedef struct ergo_dspark_session ergo_dspark_session;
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
    const ds4_tensor *up, *down;
    const float *bias;
} ergo_layer;
typedef struct ergo_model {
    pthread_mutex_t budget_lock;
    ergo_layer *layers;
    ds4_gpu_tensor *output, *norm;
    const ds4_tensor *embedding;
    ergo_dspark_model *dspark;
    uint32_t shared;
    bool dense_resident;
    uint64_t budget, resident, up_bytes, down_bytes;
} ergo_model;
typedef struct {
    ds4_gpu_tensor *up, *down;
    void *up_ptr, *down_ptr;
    uint64_t age;
    int key;
} ergo_slot;
/* A normal miss reads one pair. Layer prefill partitions contiguous pairs
 * between the same readers without another copy or another worker pool. */
typedef struct {
    uint64_t up_off, down_off;
    void *up_ptr, *down_ptr;
    uint32_t pairs, index;
} ergo_job;
typedef struct {
    pthread_mutex_t lock;
    pthread_cond_t work, finished;
    pthread_t workers[4];
    int started, fd, direct_fd;
    bool use_direct, direct_decode, direct_failed;
    uint64_t direct_bytes;
    bool stop, error;
    ergo_job *jobs;
    uint32_t *done, head, end, completed;
    uint64_t up_bytes, down_bytes;
    ergo_slot *slots;
} ergo_io;
typedef struct ergo_session {
    ergo_model *m;
    ds4_gpu_tensor **kv;
    ds4_gpu_tensor *rope, *state, *norm, *qkv, *q, *attn, *branch, *mid, *shared, *expert_x, *expert_y;
    ds4_gpu_tensor *routes, *map, *scores, *prob, *head;
    ergo_io io;
    ergo_slot banks[2]; /* Last 2*n cache entries are views when allocated. */
    uint32_t batch, nslots, ctx;
    bool failed;
    uint64_t reserved;
    int *directory, *map_host;
    float *scores_host, *prob_host, *emb_host;
    uint64_t epoch, read_bytes, hits, misses, staged_reads, staged_used;
    ergo_dspark_session *dspark;
} ergo_session;

typedef struct {
    ds4_gpu_tensor *attn_norm;
    ds4_gpu_tensor *ffn_norm;
    ds4_gpu_tensor *attn_q_norm;
    ds4_gpu_tensor *attn_k_norm;
    ds4_gpu_tensor *attn_qkv;
    ds4_gpu_tensor *attn_kv_view;
    ds4_gpu_tensor *attn_output;
    ds4_gpu_tensor *ffn_gate;
    ds4_gpu_tensor *ffn_up;
    ds4_gpu_tensor *ffn_down;
} ergo_dspark_layer;

struct ergo_dspark_model {
    uint32_t block_size;
    uint32_t markov_rank;
    uint32_t mask_token_id;
    uint32_t n_targets;
    uint32_t n_layers;
    uint32_t dim;
    uint32_t inter;
    uint32_t vocab_size;
    uint32_t nq;
    uint32_t nkv;
    uint32_t hd;
    uint32_t sliding_window;
    bool is_causal;
    bool enable_confidence_head;
    bool confidence_head_with_markov;
    float rope_theta;
    float rms_eps;
    uint32_t target_layer_ids[16];
    ds4_gpu_tensor *fc_part[16];
    ds4_gpu_tensor *hidden_norm;
    ds4_gpu_tensor *norm;
    ds4_gpu_tensor *markov_w2;
    ergo_dspark_layer *layers;
    uint16_t *markov_w1_host;
    float *conf_weight_host;
    float conf_bias;
};

struct ergo_dspark_session {
    ergo_dspark_model *m;
    uint32_t kv_cap;
    uint32_t ctx_slice;
    ds4_gpu_tensor **kv;
    ds4_gpu_tensor *ctx_acc;
    ds4_gpu_tensor *ctx_norm_slice;
    ds4_gpu_tensor *kv_buf;
    ds4_gpu_tensor *state;
    ds4_gpu_tensor *norm;
    ds4_gpu_tensor *qkv;
    ds4_gpu_tensor *q;
    ds4_gpu_tensor *attn;
    ds4_gpu_tensor *branch;
    ds4_gpu_tensor *gate;
    ds4_gpu_tensor *up;
    ds4_gpu_tensor *rope;
    ds4_gpu_tensor *base_logits;
    ds4_gpu_tensor *verify_logits_gpu;
    ds4_gpu_tensor *markov_emb;
    ds4_gpu_tensor *markov_bias;
    float *emb_host;
    float *rope_host;
    float *hidden_host;
    float *logits_host;
    float *verify_logits_host;
    float *draft_probs_host;
    float *markov_emb_host;
    float *pre_verify_logits_host;
    float *mask_emb_host;
    bool mask_emb_loaded;
    uint32_t kv_pos;
    uint32_t verify_start;
    uint32_t verify_count;
    uint32_t rewind_end;
};

static void ergo_dspark_model_free(ergo_dspark_model *dm);
static bool ergo_dspark_model_load(ds4_engine *e, bool inspect);
static uint64_t ergo_dspark_session_bytes(const ergo_dspark_model *dm, uint32_t ctx, uint32_t batch);
static void ergo_dspark_session_free(ergo_dspark_session *d);
static bool ergo_dspark_session_create(ergo_session *s, ds4_engine *e, uint32_t ctx);
static bool ergo_dspark_ingest_kv(ergo_session *s, uint32_t pos, uint32_t count);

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

static void *ergo_reader(void *arg) {
    ergo_io *io = arg;
    void *staging = NULL;
#ifdef __APPLE__
    staging = malloc(ERGO_FILE_BUFFER);
#endif
    for (;;) {
        pthread_mutex_lock(&io->lock);
        while (io->head == io->end && !io->stop)
            pthread_cond_wait(&io->work, &io->lock);
        if (io->stop) {
            pthread_mutex_unlock(&io->lock);
            free(staging);
            return NULL;
        }
        ergo_job job = io->jobs[io->head++];
        uint64_t from_direct = 0;
        int preferred = io->use_direct && !io->direct_failed ? io->direct_fd : -1;
        int direct = preferred;
        pthread_mutex_unlock(&io->lock);
        bool ok = ergo_read_expert(io->fd, &direct, job.up_off, job.pairs * io->up_bytes,
                                   job.up_ptr, &from_direct, staging) &&
                  ergo_read_expert(io->fd, &direct, job.down_off, job.pairs * io->down_bytes,
                                   job.down_ptr, &from_direct, staging);
        pthread_mutex_lock(&io->lock);
        io->direct_bytes += from_direct;
        if (preferred >= 0 && direct < 0)
            io->direct_failed = true;
        io->error |= !ok;
        io->done[io->completed++] = job.index;
        pthread_cond_broadcast(&io->finished);
        pthread_mutex_unlock(&io->lock);
    }
}

/* A new batch is published only after every previous read has completed.
 * A worker owns its destination until it reports the completion under lock. */
static void ergo_start_reads(ergo_io *io, unsigned count) {
    pthread_mutex_lock(&io->lock);
    io->head = io->completed = 0;
    io->end = count;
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

static ds4_gpu_tensor *ergo_load_tensor(const ds4_model *model, const ds4_tensor *t) {
    ds4_gpu_tensor *buf = ds4_gpu_tensor_alloc_managed(t->bytes);
    void *ptr = buf ? ds4_gpu_tensor_contents(buf) : NULL;
    if (ptr && ergo_read_weights(model->fd, t->abs_offset, t->bytes, ptr, NULL))
        return buf;
    ds4_gpu_tensor_free(buf);
    return NULL;
}

static const ds4_tensor *ergo_weight_desc(const ds4_model *m, const char *name, uint32_t qt, uint32_t x,
                                          uint32_t y, uint32_t z) {
    const ds4_tensor *t = model_find_tensor(m, name);
    if (!t || t->type != qt ||
        t->ndim != (z   ? 3u
                    : y ? 2u
                        : 1u) ||
        t->dim[0] != x || (y && t->dim[1] != y) || (z && t->dim[2] != z)) {
        fprintf(stderr, "ds4: wrong or missing Ergo tensor %s\n", name);
        return NULL;
    }
    return t;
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
    ergo_dspark_model_free(m->dspark);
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
    uint64_t used = e->simulated_memory.bytes + (UINT64_C(2) << 30);
    budget = budget > used ? budget - used : 0;
    if (e->gpu_cfg.n_gpus == 1) {
        uint64_t limit = e->gpu_cfg.vram_bytes[0] - e->gpu_cfg.safety_margin_bytes;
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
    uint32_t d = DS4_N_EMBD, hd = DS4_N_HEAD_DIM, n = DS4_N_EXPERT, inter = DS4_N_FF_EXP;
    uint32_t qkv = (DS4_N_HEAD + 2 * DS4_N_HEAD_KV) * hd;
    m->shared = g_ds4_shape.n_ff_shared;
    m->embedding = ergo_weight_desc(model, "token_embd.weight", 0, d, DS4_N_VOCAB, 0);
    const ds4_tensor *head = ergo_weight_desc(model, "output.weight", 30, d, DS4_N_VOCAB, 0);
    const ds4_tensor *norm = ergo_weight_desc(model, "output_norm.weight", 0, d, 0, 0);
    if (!m->embedding || !head || !norm)
        return false;
    if (!inspect) {
        uint64_t minimum = 0;
        for (uint64_t i = 0; i < model->n_tensors; i++) {
            const ds4_tensor *t = &model->tensors[i];
            if (t != m->embedding && (t->type == 0 || t->type == 30))
                minimum += t->bytes;
        }
        m->budget = ergo_memory_budget(e);
        if (minimum > m->budget) {
            fprintf(stderr, "ds4: Ergo needs %.2f GiB for resident weights before the expert cache\n",
                    ds4_bytes_to_gib(minimum));
            return false;
        }
    }
    m->resident = head->bytes + norm->bytes;
    if (!inspect &&
        (!(m->output = ergo_load_tensor(model, head)) || !(m->norm = ergo_load_tensor(model, norm))))
        return false;
    for (uint32_t l = 0; l < DS4_N_LAYER; l++) {
        ergo_layer *layer = m->layers + l;
        bool moe = l >= g_ds4_shape.n_leading_dense;
        uint32_t ff = moe ? m->shared : g_ds4_shape.n_ff_dense;
        struct {
            const char *name;
            uint32_t qt, x, y, z;
        } spec[E_WEIGHT_COUNT] = {
            [E_AN] = {"attn_norm", 0, d, 0, 0},
            [E_QKV] = {"attn_qkv", 30, d, qkv, 0},
            [E_QN] = {"attn_q_norm", 0, hd, 0, 0},
            [E_KN] = {"attn_k_norm", 0, hd, 0, 0},
            [E_O] = {"attn_output", 30, d, d, 0},
            [E_AP] = {"post_attn_norm", 0, d, 0, 0},
            [E_AR] = {"attn_residual", 0, d, 0, 0},
            [E_FN] = {"ffn_norm", 0, d, 0, 0},
            [E_FP] = {"post_ffn_norm", 0, d, 0, 0},
            [E_FR] = {"ffn_residual", 0, d, 0, 0},
            [E_UP] = {moe ? "ffn_up_shexp" : "ffn_up", 30, d, ff, 0},
            [E_DOWN] = {moe ? "ffn_down_shexp" : "ffn_down", 30, ff, d, 0},
            [E_ROUTER] = {"ffn_gate_inp", 30, d, n, 0},
            [E_BIAS] = {"exp_probs_b", 0, n, 0, 0},
            [E_EXPN] = {"ffn_exp_norm", 0, d, n, 0},
            [E_SHARED] = {"ffn_shexp_norm", 0, d, 0, 0},
            [E_UPX] = {"ffn_up_exps", 16, d, inter, n},
            [E_DOWNX] = {"ffn_down_exps", 10, inter, d, n},
        };
        for (int i = 0; i < (moe ? E_WEIGHT_COUNT : E_ROUTER); i++) {
            char name[96];
            snprintf(name, sizeof(name), "blk.%u.%s.weight", l, spec[i].name);
            const ds4_tensor *t = ergo_weight_desc(model, name, spec[i].qt, spec[i].x, spec[i].y, spec[i].z);
            if (!t)
                return false;
            if (i == E_UPX) {
                layer->up = t;
                m->up_bytes = t->bytes / n;
                continue;
            }
            if (i == E_DOWNX) {
                layer->down = t;
                m->down_bytes = t->bytes / n;
                continue;
            }
            m->resident += t->bytes;
            if (i == E_BIAS) {
                layer->bias = tensor_data(model, t);
                continue;
            }
            if (!inspect && !(layer->w[i] = ergo_load_tensor(model, t)))
                return false;
        }
    }
    if (e->dspark && !ergo_dspark_model_load(e, inspect))
        return false;
#ifdef __APPLE__
    if (!inspect && e->ssd_streaming && e->model.size > m->budget) {
        /* These weights are needed on every token. Keeping them resident also
         * bounds the GPU working set while the SSD readers turn over pages. */
        size_t cap = 2 + DS4_N_LAYER * E_WEIGHT_COUNT;
        if (m->dspark)
            cap += 3 + m->dspark->n_targets + m->dspark->n_layers * 9;
        ds4_gpu_tensor **resident = calloc(cap, sizeof(*resident));
        if (!resident)
            return false;
        uint32_t nresident = 0;
        resident[nresident++] = m->norm;
        resident[nresident++] = m->output;
        for (uint32_t l = 0; l < DS4_N_LAYER; l++)
            for (int w = 0; w < E_WEIGHT_COUNT; w++)
                if (m->layers[l].w[w])
                    resident[nresident++] = m->layers[l].w[w];
        if (m->dspark) {
            ergo_dspark_model *dm = m->dspark;
            resident[nresident++] = dm->hidden_norm;
            resident[nresident++] = dm->norm;
            resident[nresident++] = dm->markov_w2;
            for (uint32_t k = 0; k < dm->n_targets; k++)
                resident[nresident++] = dm->fc_part[k];
            for (uint32_t l = 0; l < dm->n_layers; l++) {
                ergo_dspark_layer *dl = &dm->layers[l];
                resident[nresident++] = dl->attn_norm;
                resident[nresident++] = dl->ffn_norm;
                resident[nresident++] = dl->attn_q_norm;
                resident[nresident++] = dl->attn_k_norm;
                resident[nresident++] = dl->attn_qkv;
                resident[nresident++] = dl->attn_output;
                resident[nresident++] = dl->ffn_gate;
                resident[nresident++] = dl->ffn_up;
                resident[nresident++] = dl->ffn_down;
            }
        }
        m->dense_resident = ds4_gpu_streaming_weight_residency(resident, nresident);
        free(resident);
        if (!m->dense_resident)
            return false;
    }
#endif
    return true;
}

static uint32_t ergo_kv_capacity(const ergo_session *s, uint32_t layer) {
    uint32_t min_batch = s->batch;
    if (s->m->dspark && s->m->dspark->block_size + 1u > min_batch)
        min_batch = s->m->dspark->block_size + 1u;
    uint64_t limit = (uint64_t)g_ds4_shape.n_swa + min_batch;
    return (layer + 1) % g_ds4_shape.n_full_attn_interval && limit < s->ctx ? (uint32_t)limit : s->ctx;
}

static void ergo_session_free(ergo_session *s) {
    if (!s)
        return;
    if (getenv("DS4_ERGO_SSD_STATS"))
        fprintf(stderr, "ds4: Ergo expert I/O %.2f GiB, %" PRIu64 " cache hits, %" PRIu64
                        " misses, %" PRIu64 "/%" PRIu64 " staged pairs used\n",
                ds4_bytes_to_gib(s->read_bytes), s->hits, s->misses, s->staged_used, s->staged_reads);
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
    for (uint32_t j = 0; io->slots && j < s->nslots; j++) {
        ds4_gpu_tensor_free(io->slots[j].up);
        ds4_gpu_tensor_free(io->slots[j].down);
    }
    for (uint32_t l = 0; s->kv && l < DS4_N_LAYER; l++)
        ds4_gpu_tensor_free(s->kv[l]);
    ds4_gpu_tensor *buffers[] = {s->rope,   s->state,  s->norm,   s->qkv,      s->q,        s->attn,
                                 s->branch, s->mid,    s->shared, s->expert_x, s->expert_y, s->routes,
                                 s->map,    s->scores, s->prob,   s->head};
    for (size_t j = 0; j < sizeof(buffers) / sizeof(*buffers); j++)
        ds4_gpu_tensor_free(buffers[j]);
    free(s->directory);
    for (unsigned j = 0; j < 2; j++) {
        ds4_gpu_tensor_free(s->banks[j].up);
        ds4_gpu_tensor_free(s->banks[j].down);
    }
    free(io->slots);
    free(io->done);
    free(io->jobs);
    free(s->kv);
    free(s->map_host);
    free(s->prob_host);
    free(s->scores_host);
    free(s->emb_host);
    ergo_dspark_session_free(s->dspark);
    free(s);
}

static ds4_gpu_tensor *ergo_alloc(uint64_t elements) {
    return ds4_gpu_tensor_alloc(elements * sizeof(float));
}

static bool ergo_preload(ergo_session *s, const ds4_engine *e);

static bool ergo_session_create(ds4_session *session, ds4_engine *e, uint32_t ctx) {
    if (!ds4_gpu_ergo_bind_device(e->gpu_cfg.device_indices[0]))
        return false;
    ergo_session *s = calloc(1, sizeof(*s));
    if (!s)
        return false;
    session->ergo = s;
    s->m = e->ergo;
    s->ctx = ctx;
    ergo_io *io = &s->io;
    pthread_mutex_init(&io->lock, NULL);
    pthread_cond_init(&io->work, NULL);
    pthread_cond_init(&io->finished, NULL);
    io->up_bytes = s->m->up_bytes;
    io->down_bytes = s->m->down_bytes;
    io->fd = e->model.fd;
    io->direct_fd = -1;
#if defined(__linux__) && defined(O_DIRECT)
    if (e->ssd_streaming && e->model.size > s->m->budget &&
        !((io->up_bytes | io->down_bytes) & 4095)) {
        char file[64];
        snprintf(file, sizeof(file), "/proc/self/fd/%d", io->fd);
        io->direct_fd = open(file, O_RDONLY | O_DIRECT | O_CLOEXEC);
#ifndef DS4_ROCM_BUILD
        io->direct_decode = ds4_gpu_device_is_spark() != 0;
        io->use_direct = io->direct_decode;
#endif
    }
#endif
    ds4_context_memory memory = ergo_context_memory(ctx, e->prefill_chunk);
    uint64_t d = DS4_N_EMBD, k = DS4_N_EXPERT_USED, n = DS4_N_EXPERT;
    uint64_t kvd = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM;
    uint64_t maxmid = g_ds4_shape.n_ff_dense;
    if (maxmid < s->m->shared)
        maxmid = s->m->shared;
    if (maxmid < DS4_N_FF_EXP)
        maxmid = DS4_N_FF_EXP;
    uint64_t logical_slots = (DS4_N_LAYER - g_ds4_shape.n_leading_dense) * n;
    uint64_t per = s->m->up_bytes + s->m->down_bytes;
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
    uint64_t minimum_cache = e->ssd_streaming ? per : logical_slots * per;
    uint64_t dspark_bytes = ergo_dspark_session_bytes(s->m->dspark, ctx, memory.prefill_cap);
    if (!e->prefill_chunk && current >= minimum_cache) {
        while (memory.prefill_cap > 1 &&
               memory.total_bytes + dspark_bytes > current - minimum_cache) {
            memory = ergo_context_memory(ctx, memory.prefill_cap / 2);
            dspark_bytes = ergo_dspark_session_bytes(s->m->dspark, ctx, memory.prefill_cap);
        }
    }
    uint64_t total_mem = memory.total_bytes + dspark_bytes;
    uint64_t available = current > total_mem ? (current - total_mem) / per : 0;
    uint64_t wanted = logical_slots;
    if (e->ssd_streaming) {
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
        } else if (e->backend == DS4_BACKEND_METAL && e->model.size > budget) {
            /* Buffered expert reads also populate the macOS file cache. Filling
             * the entire remaining working set with private Metal buffers can
             * force the weights used every token into the VM compressor. On a
             * 128 GiB M5 Max, about 14 GiB of expert pairs sustains decode. */
            wanted = (available + 4) / 5;
        }
        if (wanted > logical_slots)
            wanted = logical_slots;
        if (wanted > available)
            wanted = available;
    }
    if (!wanted || wanted > available) {
        pthread_mutex_unlock(&s->m->budget_lock);
        fprintf(stderr, "ds4: Ergo context and expert cache exceed the GPU budget; use --ssd-streaming or "
                        "reduce --ctx\n");
        return false;
    }
    s->reserved = wanted * per + total_mem;
    e->ergo_session_bytes += s->reserved;
    pthread_mutex_unlock(&s->m->budget_lock);
    s->batch = memory.prefill_cap;
    uint64_t b = s->batch;
    s->nslots = (uint32_t)wanted;
    io->jobs = calloc(n, sizeof(*io->jobs));
    io->done = calloc(n, sizeof(*io->done));
    io->slots = calloc(wanted, sizeof(*io->slots));
    s->directory = malloc(DS4_N_LAYER * n * sizeof(*s->directory));
    s->kv = calloc(DS4_N_LAYER, sizeof(*s->kv));
    if (!io->jobs || !io->done || !io->slots || !s->directory || !s->kv)
        return false;
    memset(s->directory, -1, DS4_N_LAYER * n * sizeof(*s->directory));
    for (uint32_t j = 0; j < wanted; j++)
        io->slots[j].key = -1;
    for (uint32_t l = 0; l < DS4_N_LAYER; l++) {
        if (!(s->kv[l] = ergo_alloc(2 * kvd * ergo_kv_capacity(s, l))))
            return false;
    }
    s->rope = ergo_alloc(b * DS4_N_HEAD_DIM);
    s->state = ergo_alloc(b * d);
    s->norm = ergo_alloc(b * d);
    s->qkv = ergo_alloc(b * (d + 2 * kvd));
    s->q = ergo_alloc(b * d);
    s->attn = ergo_alloc(b * d);
    s->branch = ergo_alloc(b * d);
    s->mid = ergo_alloc(b * maxmid);
    s->shared = ergo_alloc(b * d);
    s->expert_x = ergo_alloc(b * d);
    s->expert_y = ergo_alloc(b * d);
    s->routes = ergo_alloc(b * k * d);
    s->map = ergo_alloc(2 * b * k);
    s->prob = ergo_alloc(b * k);
    s->scores = ergo_alloc(b * n);
    s->head = ergo_alloc(DS4_N_VOCAB);
    s->map_host = calloc(2 * b * k, sizeof(int));
    s->scores_host = calloc(b * n, sizeof(float));
    s->prob_host = calloc(b * k, sizeof(float));
    s->emb_host = calloc(b * d, sizeof(float));
    if (!s->rope || !s->state || !s->norm || !s->qkv || !s->q || !s->attn || !s->branch || !s->mid ||
        !s->shared || !s->expert_x || !s->expert_y || !s->routes || !s->map || !s->prob || !s->scores ||
        !s->head || !s->map_host || !s->scores_host || !s->prob_host || !s->emb_host)
        return false;
    if (!ergo_dspark_session_create(s, e, ctx))
        return false;
    for (int t = 0; t < 4; t++) {
        if (pthread_create(io->workers + t, NULL, ergo_reader, io) != 0)
            return false;
        io->started++;
    }
    fprintf(stderr, "ds4: Ergo SSD capacity %u expert pairs (%.2f GiB), KV %.2f GiB, prefill chunk %u\n",
            s->nslots, (double)(wanted * per) / (1ull << 30), (double)memory.raw_bytes / (1ull << 30), s->batch);
    return ergo_preload(s, e);
}

static float ergo_bf_host(float x) {
    uint32_t bits;
    memcpy(&bits, &x, 4);
    bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
    memcpy(&x, &bits, 4);
    return x;
}

static bool ergo_router(ergo_session *s, const ergo_layer *l, uint32_t b, uint32_t *offsets) {
    const uint32_t n = DS4_N_EXPERT, k = DS4_N_EXPERT_USED;
    int *ids = xmalloc((size_t)b * k * sizeof(*ids));
    memset(offsets, 0, (n + 1) * sizeof(*offsets));
    for (unsigned row = 0; row < b; row++) {
        float *score = s->scores_host + (size_t)row * n;
        int *selected = ids + row * k;
        for (unsigned j = 0; j < k; j++)
            selected[j] = -1;
        for (unsigned i = 0; i < n; i++) {
            score[i] = 1.f / (1.f + expf(-score[i]));
            float v = score[i] + l->bias[i];
            unsigned j = 0;
            while (j < k && selected[j] >= 0 && v <= score[selected[j]] + l->bias[selected[j]])
                j++;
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
        if (!(sum > 0) || !isfinite(sum)) {
            free(ids);
            return false;
        }
        for (unsigned j = 0; j < k; j++)
            s->prob_host[row * k + j] =
                ergo_bf_host(score[selected[j]] / (sum + 1e-20f) * g_ds4_shape.expert_weight_scale);
    }
    for (unsigned i = 0; i < n; i++)
        offsets[i + 1] += offsets[i];
    uint32_t *cursor = xmalloc(n * sizeof(*cursor));
    memcpy(cursor, offsets, n * sizeof(*cursor));
    for (unsigned r = 0; r < b * k; r++) {
        unsigned idx = cursor[ids[r]]++;
        s->map_host[2 * idx] = (int)(r / k);
        s->map_host[2 * idx + 1] = (int)r;
    }
    free(ids);
    free(cursor);
    return ds4_gpu_tensor_write(s->map, 0, s->map_host, (uint64_t)b * k * 8) &&
           ds4_gpu_tensor_write(s->prob, 0, s->prob_host, (uint64_t)b * k * 4);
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
    if (!ds4_gpu_ergo_project(s->mid, l->w[E_UP], s->norm, 30, d, width, b) ||
        !ergo_rows(s, ERGO_RELU2, b, width, s->mid, NULL, s->mid, NULL, NULL, NULL, 0, 0) ||
        !ds4_gpu_ergo_project(s->branch, l->w[E_DOWN], s->mid, 30, width, d, b))
        return false;
    return !moe ||
           ergo_rows(s, ERGO_NORM, b, d, s->shared, NULL, s->branch, l->w[E_SHARED], NULL, NULL, 0, 1);
}

static bool ergo_reserve(ergo_session *s, ergo_layer *l, unsigned layer, const uint32_t *experts,
                         unsigned count, int *slots, bool *hit) {
    ergo_io *io = &s->io;
    unsigned n = DS4_N_EXPERT;
    ++s->epoch;
    /* Pin the complete hit set before choosing any victim. Otherwise an
     * early miss can evict a hit needed later in this very batch. */
    for (unsigned j = 0; j < count; j++) {
        slots[j] = s->directory[layer * n + experts[j]];
        hit[j] = slots[j] >= 0;
        if (hit[j]) {
            io->slots[slots[j]].age = s->epoch;
            s->hits++;
        }
    }
    unsigned missing = 0;
    for (unsigned j = 0; j < count; j++)
        if (!hit[j]) {
            unsigned best = 0;
            for (unsigned k = 1; k < s->nslots; k++)
                if (io->slots[k].age < io->slots[best].age)
                    best = k;
            ergo_slot *slot = io->slots + best;
            if (slot->age == s->epoch)
                return false;
            if (!slot->up) {
                slot->up = ds4_gpu_tensor_alloc_managed(io->up_bytes);
                slot->down = ds4_gpu_tensor_alloc_managed(io->down_bytes);
                slot->up_ptr = slot->up ? ds4_gpu_tensor_contents(slot->up) : NULL;
                slot->down_ptr = slot->down ? ds4_gpu_tensor_contents(slot->down) : NULL;
                if (!slot->up_ptr || !slot->down_ptr)
                    return false;
            }
            if (slot->key >= 0)
                s->directory[slot->key] = -1;
            slot->key = (int)(layer * n + experts[j]);
            slot->age = s->epoch;
            io->jobs[missing++] =
                (ergo_job){.up_off = l->up->abs_offset + (uint64_t)experts[j] * io->up_bytes,
                           .down_off = l->down->abs_offset + (uint64_t)experts[j] * io->down_bytes,
                           .up_ptr = slot->up_ptr,
                           .down_ptr = slot->down_ptr,
                           .pairs = 1,
                           .index = j};
            slots[j] = (int)best;
            s->directory[slot->key] = (int)best;
            s->misses++;
            s->read_bytes += io->up_bytes + io->down_bytes;
        }
    ergo_start_reads(io, missing);
    return true;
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
    if (limit > s->nslots)
        limit = s->nslots;
    const unsigned n = DS4_N_EXPERT, layers = DS4_N_LAYER;
    bool *selected = calloc((size_t)layers * n, sizeof(*selected));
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
        if (key / n >= layers || key / n < g_ds4_shape.n_leading_dense || selected[key]) {
            ok = false;
            break;
        }
        selected[key] = true;
        loaded++;
    }
    for (unsigned l = g_ds4_shape.n_leading_dense; ok && l < layers; l++) {
        uint32_t experts[1024], count = 0;
        int slots[1024];
        bool hit[1024];
        for (unsigned j = 0; j < n; j++)
            if (selected[l * n + j])
                experts[count++] = j;
        if (!count)
            continue;
        ok = ergo_reserve(s, s->m->layers + l, l, experts, count, slots, hit);
        if (ok)
            ok = ergo_wait_reads(&s->io, s->io.end, NULL);
    }
    free(selected);
    if (ok)
        fprintf(stderr, "ds4: preloaded %u calibrated Ergo expert pairs\n", loaded);
    return ok;
}

static bool ergo_expert(ergo_session *s, ergo_layer *l, unsigned expert, unsigned slot, unsigned first,
                        unsigned rows) {
    unsigned d = DS4_N_EMBD, inter = DS4_N_FF_EXP;
    ds4_gpu_tensor *map = ds4_gpu_tensor_view(s->map, (uint64_t)first * 8, (uint64_t)rows * 8);
    ergo_slot *weights = s->io.slots + slot;
    bool ok = map && ergo_rows(s, ERGO_GATHER, rows, d, s->expert_x, NULL, s->norm, NULL, NULL, map, 0, 0) &&
              ds4_gpu_ergo_project(s->mid, weights->up, s->expert_x, 16, d, inter, rows) &&
              ergo_rows(s, ERGO_RELU2, rows, inter, s->mid, NULL, s->mid, NULL, NULL, NULL, 0, 0) &&
              ds4_gpu_ergo_project(s->expert_y, weights->down, s->mid, 10, inter, d, rows) &&
              ergo_rows(s, ERGO_ROUTE, rows, d, s->routes, NULL, s->expert_y, l->w[E_EXPN], s->prob, map,
                        expert, 0);
    ds4_gpu_tensor_free(map);
    return ok;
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
        bank->up = ds4_gpu_tensor_alloc_managed(n * io->up_bytes);
        bank->down = ds4_gpu_tensor_alloc_managed(n * io->down_bytes);
        bank->up_ptr = bank->up ? ds4_gpu_tensor_contents(bank->up) : NULL;
        bank->down_ptr = bank->down ? ds4_gpu_tensor_contents(bank->down) : NULL;
        if (!bank->up_ptr || !bank->down_ptr)
            goto fail;
        for (unsigned i = 0; i < n; i++) {
            ergo_slot *slot = &io->slots[first + j * n + i];
            slot->up = ds4_gpu_tensor_view(bank->up, i * io->up_bytes, io->up_bytes);
            slot->down = ds4_gpu_tensor_view(bank->down, i * io->down_bytes, io->down_bytes);
            if (!slot->up || !slot->down)
                goto fail;
            slot->up_ptr = (char *)bank->up_ptr + i * io->up_bytes;
            slot->down_ptr = (char *)bank->down_ptr + i * io->down_bytes;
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
    unsigned n = DS4_N_EXPERT, first = s->nslots - 2 * n + (layer % 2) * n;
    ergo_layer *l = &s->m->layers[layer];
    /* Each reader owns a contiguous stripe. The active GPU bank never changes
     * until its final fence, and later decode can find the staged experts. */
    unsigned jobs = n < 4 ? n : 4;
    ++s->epoch;
    for (unsigned i = 0; i < n; i++) {
        ergo_slot *slot = &io->slots[first + i];
        if (slot->key >= 0)
            s->directory[slot->key] = -1;
        slot->key = -1;
    }
    for (unsigned i = 0; i < n; i++) {
        unsigned key = layer * n + i;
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
    for (unsigned j = 0; j < jobs; j++) {
        unsigned start = n * j / jobs, end = n * (j + 1) / jobs;
        ergo_slot *slot = &io->slots[first + start];
        io->jobs[j] = (ergo_job){.up_off = l->up->abs_offset + start * io->up_bytes,
                                 .down_off = l->down->abs_offset + start * io->down_bytes,
                                 .up_ptr = slot->up_ptr,
                                 .down_ptr = slot->down_ptr,
                                 .pairs = end - start,
                                 .index = j};
    }
    s->read_bytes += n * (io->up_bytes + io->down_bytes);
    s->staged_reads += n;
    ergo_start_reads(io, jobs);
}

/* Scatter each result to the original token and top-k slot. This preserves
 * reduction order when cached experts run ahead of outstanding disk reads. */
static bool ergo_moe(ergo_session *s, unsigned layer, unsigned b, bool staged) {
    unsigned n = DS4_N_EXPERT, d = DS4_N_EMBD;
    ergo_layer *l = s->m->layers + layer;
    uint32_t offsets[1025], experts[1024], ne = 0;
    int slots[1024];
    bool hit[1024];
    if (!ds4_gpu_tensor_read(s->scores, 0, s->scores_host, (uint64_t)b * n * 4) ||
        !ergo_router(s, l, b, offsets))
        return false;
    for (unsigned i = 0; i < n; i++)
        if (offsets[i + 1] != offsets[i])
            experts[ne++] = i;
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
            unsigned e = experts[j], slot = s->nslots - 2 * n + (layer % 2) * n + e;
            if (!ergo_expert(s, l, e, slot, offsets[e], offsets[e + 1] - offsets[e]))
                return false;
        }
    }
    for (unsigned base = 0; !staged && base < ne;) {
        unsigned count = ne - base;
        if (count > s->nslots)
            count = s->nslots;
        if (!ergo_reserve(s, l, layer, experts + base, count, slots, hit) || !ds4_gpu_begin_commands())
            return false;
        if (base == 0 && !ergo_shared(s, l, b, s->m->shared, true))
            return false;
        for (unsigned j = 0; j < count; j++)
            if (hit[j]) {
                unsigned e = experts[base + j];
                if (!ergo_expert(s, l, e, (unsigned)slots[j], offsets[e], offsets[e + 1] - offsets[e]))
                    return false;
            }
        if (!ergo_submit())
            return false;
        ergo_io *io = &s->io;
        for (unsigned done = 0; done < io->end; done++) {
            unsigned j;
            bool ok = ergo_wait_reads(io, done + 1, &j);
            unsigned e = experts[base + j];
            if (!ok || !ergo_expert(s, l, e, (unsigned)slots[j], offsets[e], offsets[e + 1] - offsets[e]))
                return false;
            if (done + 1 < io->end && (done == 0 || (done & 3u) == 3u) && !ergo_submit())
                return false;
        }
        base += count;
        if (base < ne && !ergo_fence())
            return false;
    }
    return ergo_rows(s, ERGO_SUM, b, d, s->branch, NULL, s->routes, NULL, s->shared, NULL, 0,
                     DS4_N_EXPERT_USED);
}

#ifndef __APPLE__
static void ergo_hint_next(const ergo_session *s, unsigned layer, unsigned b) {
    if (layer >= DS4_N_LAYER || layer < g_ds4_shape.n_leading_dense ||
        b * DS4_N_EXPERT_USED < 3 * DS4_N_EXPERT)
        return;
    const ergo_layer *l = s->m->layers + layer;
    const ds4_tensor *tensors[] = {l->up, l->down};
    for (unsigned j = 0; j < 2; j++) {
        const ds4_tensor *t = tensors[j];
        (void)posix_fadvise(s->io.fd, (off_t)t->abs_offset, (off_t)t->bytes, POSIX_FADV_WILLNEED);
    }
}
#endif

static bool ergo_forward_ex(ds4_session *session, const int *ids, unsigned b, unsigned pos,
                            unsigned total_tokens, bool logits, float *all_logits_out,
                            bool ingest_dspark_kv, bool *interrupted) {
    ergo_session *s = session->ergo;
    if (!ds4_gpu_ergo_bind_device(session->engine->gpu_cfg.device_indices[0]))
        return false;
    if (s->io.direct_fd >= 0) {
        pthread_mutex_lock(&s->io.lock);
        s->io.use_direct = s->io.direct_decode || b * DS4_N_EXPERT_USED >= 3 * DS4_N_EXPERT;
        pthread_mutex_unlock(&s->io.lock);
    }
    unsigned d = DS4_N_EMBD, heads = DS4_N_HEAD, kv = DS4_N_HEAD_KV, hd = DS4_N_HEAD_DIM;
    for (unsigned i = 0; i < b; i++) {
        if ((unsigned)ids[i] >= DS4_N_VOCAB)
            return false;
        if (!ergo_read(s->io.fd, s->m->embedding->abs_offset + (uint64_t)(unsigned)ids[i] * d * 4,
                       (uint64_t)d * 4, s->emb_host + (size_t)i * d)) {
            pthread_mutex_lock(&s->io.lock);
            s->io.error = true;
            pthread_mutex_unlock(&s->io.lock);
            return false;
        }
    }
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
    if (!ds4_gpu_tensor_write(s->rope, 0, s->emb_host, (uint64_t)b * hd * 4) || !ds4_gpu_begin_commands())
        return false;
    uint32_t n = DS4_N_EXPERT;
    /* Apple SSDs benefit from sequentially reading entire expert matrices
     * at high route density. CUDA and ROCm keep reading the exact miss set. */
    bool staged = session->engine->backend == DS4_BACKEND_METAL && session->engine->ssd_streaming &&
                  b * DS4_N_EXPERT_USED >= 8 * n && s->nslots >= 2 * n + DS4_N_EXPERT_USED &&
                  s->nslots < (DS4_N_LAYER - g_ds4_shape.n_leading_dense) * n && ergo_banks(s);
    if (staged)
        ergo_stage_layer(s, g_ds4_shape.n_leading_dense);
    uint32_t power = session->engine->power_percent;
    unsigned displayed = pos;
    const bool capture_dspark = s->dspark && pos == s->dspark->kv_pos;
    for (unsigned il = 0; il < DS4_N_LAYER; il++) {
        if (ds4_session_cancelled(session)) {
            *interrupted = true;
            return false;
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
                           .theta = g_ds4_shape.rope_freq_base};
#ifndef __APPLE__
        ergo_hint_next(s, il + 1, b);
#endif
        if (!ergo_rows(s, ERGO_NORM, b, d, s->norm, NULL, s->state, l->w[E_AN], NULL, NULL, 0, 0) ||
            !ds4_gpu_ergo_project(s->qkv, l->w[E_QKV], s->norm, 30, d, total * hd, b) ||
            !ds4_gpu_ergo_rows(&p, s->q, s->kv[il], s->qkv, l->w[E_QN], l->w[E_KN], s->rope))
            return false;
        p.op = ERGO_ATTN;
        p.rows = b * heads;
        if (!ds4_gpu_ergo_rows(&p, s->attn, s->kv[il], s->q, NULL, NULL, NULL) ||
            !ds4_gpu_ergo_project(s->branch, l->w[E_O], s->attn, 30, d, d, b) ||
            !ergo_rows(s, ERGO_MIX, b, d, s->state, s->state, s->branch, l->w[E_AP], l->w[E_AR], NULL, 0,
                       0) ||
            !ergo_rows(s, ERGO_NORM, b, d, s->norm, NULL, s->state, l->w[E_FN], NULL, NULL, 0, 0))
            return false;
        if (il < g_ds4_shape.n_leading_dense) {
            if (!ergo_shared(s, l, b, g_ds4_shape.n_ff_dense, false))
                return false;
        } else {
            if (!ds4_gpu_ergo_project(s->scores, l->w[E_ROUTER], s->norm, 30, d, DS4_N_EXPERT, b) ||
                !ergo_fence() || !ergo_moe(s, il, b, staged))
                return false;
        }
        if (!ergo_rows(s, ERGO_MIX, b, d, s->state, s->state, s->branch, l->w[E_FP], l->w[E_FR], NULL, 0, 0))
            return false;
        if (capture_dspark) {
            const ergo_dspark_model *dm = s->dspark->m;
            for (uint32_t slot = 0; slot < dm->n_targets; slot++) {
                if (il != dm->target_layer_ids[slot])
                    continue;
                if (!ergo_rows(s, ERGO_CAPTURE, b, d, s->norm, NULL, s->state, NULL, NULL, NULL, 0, 1))
                    return false;
                if (slot == 0) {
                    if (!ds4_gpu_ergo_project(s->dspark->ctx_acc, dm->fc_part[0], s->norm, 30, d, d, b))
                        return false;
                } else {
                    if (!ds4_gpu_ergo_project(s->branch, dm->fc_part[slot], s->norm, 30, d, d, b) ||
                        !ergo_rows(s, ERGO_ADD, b, d, s->dspark->ctx_acc, s->dspark->ctx_acc, s->branch,
                                   NULL, NULL, NULL, 0, 0))
                        return false;
                }
            }
        }
        if (power < 100) {
            if (!ergo_fence())
                return false;
            graph_power_sleep(now_sec() - started, power);
            if (!ds4_gpu_begin_commands())
                return false;
        }
        if (b > 1 && session->display_progress && il + 1 < DS4_N_LAYER) {
            unsigned current = pos + (uint64_t)b * (il + 1) / DS4_N_LAYER;
            if (current > displayed) {
                session->display_progress(session->display_progress_ud, "prefill_display", current, total_tokens);
                displayed = current;
            }
        }
    }
    if (all_logits_out) {
        if (!ergo_rows(s, ERGO_NORM, b, d, s->norm, NULL, s->state, s->m->norm, NULL, NULL, 0, 0) ||
            !ds4_gpu_ergo_project(s->dspark->verify_logits_gpu, s->m->output, s->norm, 30, d,
                                  DS4_N_VOCAB, b))
            return false;
    } else if (logits) {
        ds4_gpu_tensor *last = ds4_gpu_tensor_view(s->state, (uint64_t)(b - 1) * d * 4, (uint64_t)d * 4);
        bool ok = last && ergo_rows(s, ERGO_NORM, 1, d, s->norm, NULL, last, s->m->norm, NULL, NULL, 0, 0) &&
                  ds4_gpu_ergo_project(s->head, s->m->output, s->norm, 30, d, DS4_N_VOCAB, 1);
        ds4_gpu_tensor_free(last);
        if (!ok)
            return false;
    }
    if (!ergo_fence())
        return false;
    if (all_logits_out) {
        if (!ds4_gpu_tensor_read(s->dspark->verify_logits_gpu, 0, all_logits_out,
                                 (uint64_t)b * DS4_N_VOCAB * sizeof(float)))
            return false;
    } else if (logits) {
        if (!ds4_gpu_tensor_read(s->head, 0, session->logits, (uint64_t)DS4_N_VOCAB * 4))
            return false;
    }
    if (capture_dspark && ingest_dspark_kv && !ergo_dspark_ingest_kv(s, pos, b))
        return false;
    return true;
}

static bool ergo_forward(ds4_session *session, const int *ids, unsigned b, unsigned pos,
                         unsigned total_tokens, bool logits, bool *interrupted) {
    return ergo_forward_ex(session, ids, b, pos, total_tokens, logits, NULL,
                           session->ergo->dspark != NULL, interrupted);
}

#include "ds4_ergo_dspark.inc"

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
            bool reads_ok = ergo_wait_reads(&g->io, g->io.end, NULL);
            s->checkpoint_valid = false;
            if (interrupted && gpu_ok && reads_ok) {
                snprintf(err, errlen, "Ergo request cancelled");
                return DS4_SESSION_SYNC_INTERRUPTED;
            }
            if (gpu_ok && !reads_ok) {
                /* A failed read can leave a published cache key pointing to
                 * partial weights. All workers and GPU commands have drained.
                 * Drop cached keys and replay the retained tokens on retry. */
                for (uint32_t j = 0; j < g->nslots; j++) {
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
        if (s->ergo->dspark) {
            s->ergo->dspark->kv_pos = 0;
            s->ergo->dspark->rewind_end = 0;
        }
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

static int ergo_transfer_kv(ds4_session *s, FILE *fp, uint32_t pos, bool packed, uint64_t *remaining,
                            char *err, size_t errlen) {
    if (!ds4_gpu_ergo_bind_device(s->engine->gpu_cfg.device_indices[0])) {
        snprintf(err, errlen, "cannot select Ergo GPU for KV transfer");
        return 1;
    }
    uint8_t *buf = xmalloc(DS4_SESSION_IO_CHUNK);
    uint64_t stride = (uint64_t)DS4_N_HEAD_KV * DS4_N_HEAD_DIM * sizeof(float);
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
                if (packed)
                    rc = ergo_packed_span(fp, kv, offset, n * stride, buf, remaining, err, errlen);
                else
                    rc = payload_read_tensor_span(fp, kv, offset, n * stride, buf, DS4_SESSION_IO_CHUNK,
                                                  remaining, err, errlen);
                first += n;
            }
        }
    }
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
    if (s->ergo->dspark) {
        s->ergo->dspark->kv_pos = pos ? UINT32_MAX : 0u;
        s->ergo->dspark->rewind_end = 0;
    }
    rc = 0;
done:
    ds4_tokens_free(&tokens);
    return rc;
}
