/* Prompt-adaptive refitting for resident Vulkan Qwen4-35B experts.
 * The worker never touches live GPU statistics or writes resident weights.
 * The inference thread owns both and publishes only between complete forwards. */
#include "ds4_qwen_refit.h"
#include "ds4_vulkan.h"
#include "gguf-tools/quants.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { N = REFIT_LAYERS * REFIT_EXPERTS, MIN_HITS = 32, STAGES = 3 };

typedef struct {
    uint32_t last, checked, fitted;
    float heat, drift;
    bool pending, updated;
} expert_state;

typedef struct {
    enum { EMPTY, QUEUED, WORKING, READY, FAILED } state;
    uint32_t id, hits, changed_blocks;
    float energy[REFIT_CHANNELS];
    uint16_t scratch[REFIT_WEIGHTS];
    uint8_t packed[3][REFIT_Q_BYTES];
    double before, after;
} refit_job;

struct ds4_refit {
    int fd;
    ds4_refit_layer layer[REFIT_LAYERS];
    uint8_t *resident;
    ds4_gpu_tensor *stats;
    uint32_t *hits;
    float *live, *reference;
    expert_state expert[N];
    pthread_t thread[STAGES];
    int workers;
    pthread_mutex_t lock;
    pthread_cond_t cv;
    bool stop, trace;
    refit_job stage[STAGES];
    uint32_t published, stale, unchanged, distinct;
    double before, after, sum_reduction;
};

static uint8_t *resident_matrix(ds4_refit *r, uint32_t id, int part) {
    return r->resident + r->layer[id / REFIT_EXPERTS].q4[part] +
        (id % REFIT_EXPERTS) * REFIT_Q_BYTES;
}

static bool read_matrix(ds4_refit *r, refit_job *job, int part) {
    uint32_t id = job->id;
    uint64_t off = r->layer[id / REFIT_EXPERTS].bf16[part] + (id % REFIT_EXPERTS) * REFIT_B_BYTES;
    size_t done = 0;
    while (done < REFIT_B_BYTES) {
        ssize_t got = pread(r->fd, (uint8_t *)job->scratch + done, REFIT_B_BYTES - done, off + done);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        done += got;
    }
    return true;
}

static bool refit(ds4_refit *r, refit_job *job) {
    job->before = job->after = 0;
    job->changed_blocks = 0;
    for (int part = 0; part < 3; part++) {
        if (!read_matrix(r, job, part)) return false;
        const uint32_t width = part == 2 ? REFIT_FF : REFIT_EMBD;
        const float *energy = job->energy + (part == 2 ? REFIT_EMBD : 0);
        const uint8_t *old = resident_matrix(r, job->id, part);
        for (uint32_t k = 0; k < REFIT_WEIGHTS; k += 256) {
            float x[256];
            for (int i = 0; i < 256; i++) {
                uint32_t bits = (uint32_t)job->scratch[k + i] << 16;
                memcpy(x + i, &bits, sizeof(bits));
                if (!isfinite(x[i]) || fabsf(x[i]) > 65504.f) return false;
            }
            const float *w = energy + k % width;
            uint8_t *dst = job->packed[part] + k / 256 * 144;
            const uint8_t *src = old + k / 256 * 144;
            ds4q_refit_q4_k_block(x, dst, w);
            // Keep the current block unless the live diagonal error improves.
            float a = ds4q_q4_k_error(src, x, w), b = ds4q_q4_k_error(dst, x, w);
            if (!isfinite(a) || !isfinite(b)) return false;
            if (b >= a) memcpy(dst, src, 144);
            else job->changed_blocks++;
            job->before += a;
            job->after += fminf(a, b);
        }
    }
    return true;
}

static void *worker(void *arg) {
    ds4_refit *r = arg;
    (void)nice(10);
    pthread_mutex_lock(&r->lock);
    while (!r->stop) {
        refit_job *job = NULL;
        for (int i = 0; i < STAGES; i++)
            if (r->stage[i].state == QUEUED) { job = &r->stage[i]; break; }
        if (!job) {
            pthread_cond_wait(&r->cv, &r->lock);
            continue;
        }
        job->state = WORKING;
        pthread_mutex_unlock(&r->lock);
        bool ok = refit(r, job);
        pthread_mutex_lock(&r->lock);
        job->state = ok ? READY : FAILED;
        if (!ok) {
            fprintf(stderr, "ds4: Qwen refit failed on layer %u expert %u, disabling further refits\n",
                    job->id / REFIT_EXPERTS, job->id % REFIT_EXPERTS);
            r->stop = true;
        }
    }
    pthread_mutex_unlock(&r->lock);
    return NULL;
}

ds4_refit *ds4_refit_create(int fd, const ds4_refit_layer *layers) {
    ds4_refit *r = calloc(1, sizeof(*r));
    if (!r) return NULL;
    r->fd = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (r->fd < 0) { free(r); return NULL; }
    memcpy(r->layer, layers, sizeof(r->layer));
    const char *trace = getenv("DS4_QWEN_REFIT_TRACE");
    r->trace = trace && !strcmp(trace, "1");
    (void)posix_fadvise(r->fd, 0, 0, POSIX_FADV_RANDOM);
    return r;
}

bool ds4_refit_start(ds4_refit *r, const void *map, uint64_t size) {
    r->resident = ds4_vulkan_resident_weights(map, size);
    if (!r->resident) return false;
    const size_t bytes = (size_t)N * (REFIT_CHANNELS + 1) * sizeof(float);
    r->reference = calloc((size_t)N * REFIT_CHANNELS, sizeof(float));
    r->stats = ds4_gpu_tensor_alloc(bytes);
    if (!r->stats || !r->reference) return false;
    r->hits = ds4_gpu_tensor_contents(r->stats);
    if (!r->hits) return false;
    memset(r->hits, 0, bytes);
    r->live = (float *)(r->hits + N);
    if (pthread_mutex_init(&r->lock, NULL)) return false;
    if (pthread_cond_init(&r->cv, NULL)) { pthread_mutex_destroy(&r->lock); return false; }
    while (r->workers < STAGES && !pthread_create(&r->thread[r->workers], NULL, worker, r))
        r->workers++;
    if (!r->workers) {
        pthread_cond_destroy(&r->cv);
        pthread_mutex_destroy(&r->lock);
        return false;
    }
    fprintf(stderr, "ds4: Qwen adaptive Q4_K refit enabled (40 trunk layers, 32 hits, %d workers, BF16 archive)\n", r->workers);
    return true;
}

bool ds4_refit_observe(ds4_refit *r, uint32_t layer, uint32_t tokens,
                       const ds4_gpu_tensor *x, const ds4_gpu_tensor *mid,
                       const ds4_gpu_tensor *selected, const ds4_gpu_tensor *lists,
                       const ds4_gpu_tensor *counts, uint32_t capacity) {
    return ds4_vulkan_refit_energy(r->stats, layer, tokens, x, mid, selected, lists, counts, capacity);
}

// No offline imatrix is stored in the release GGUF. Use a uniform prior until
// the first fit. Compare the two projections separately to avoid scale bias.
static float distance(const float *a, const float *b, int n) {
    float aa = 0, ab = 0, bb = 0;
    for (int i = 0; i < n; i++) {
        float v = b ? b[i] : 1.f;
        aa += a[i] * a[i];
        ab += a[i] * v;
        bb += v * v;
    }
    if (!(aa > 0 && bb > 0)) return 0;
    return 1.f - ab / (sqrtf(aa) * sqrtf(bb));
}

static float drift(const float *a, const float *b) {
    return fmaxf(distance(a, b, REFIT_EMBD),
                 distance(a + REFIT_EMBD, b ? b + REFIT_EMBD : NULL, REFIT_FF));
}

static void publish(ds4_refit *r, refit_job *job) {
    uint32_t id = job->id;
    expert_state *e = &r->expert[id];
    const float *live = r->live + id * REFIT_CHANNELS;
    if (drift(live, job->energy) > 0.20f) {
        // A topic change overtook the worker. Score a fresh snapshot instead.
        r->stale++;
        e->checked = e->fitted;
    } else {
        // Even a fit with no better blocks establishes a drift reference.
        // Count only triplets that actually change the resident weights.
        if (job->changed_blocks) {
            for (int p = 0; p < 3; p++)
                memcpy(resident_matrix(r, id, p), job->packed[p], REFIT_Q_BYTES);
            if (!e->updated) r->distinct++;
            e->updated = true;
            r->published++;
            r->before += job->before;
            r->after += job->after;
            r->sum_reduction += (job->before - job->after) / job->before;
            if (r->trace)
                fprintf(stderr, "ds4: Qwen refit layer=%u expert=%u hits=%u blocks=%u before=%.17g after=%.17g\n",
                        id / REFIT_EXPERTS, id % REFIT_EXPERTS, job->hits,
                        job->changed_blocks, job->before, job->after);
        } else {
            r->unchanged++;
        }
        memcpy(r->reference + id * REFIT_CHANNELS, job->energy, sizeof(job->energy));
        e->fitted = e->checked = job->hits;
        e->drift = 0;
    }
    e->pending = false;
    job->state = EMPTY;
}

void ds4_refit_boundary(ds4_refit *r, uint32_t tokens) {
    const float decay = exp2f(-(float)tokens / 128.f);
    pthread_mutex_lock(&r->lock);
    if (r->stop) { pthread_mutex_unlock(&r->lock); return; }
    for (int i = 0; i < STAGES; i++)
        if (r->stage[i].state == READY) publish(r, &r->stage[i]);
    // Only the highest priorities need snapshots. Age inactive experts
    // even on steps where the worker is busy.
    float score[STAGES] = {0};
    uint32_t best[STAGES] = {0};
    for (uint32_t id = 0; id < N; id++) {
        expert_state *e = &r->expert[id];
        uint32_t hits = r->hits[id];
        e->heat = decay * e->heat + (1.f - decay) * (float)(hits - e->last) / tokens;
        e->last = hits;
        if (e->pending || hits - e->fitted < MIN_HITS || e->heat < 0.005f) continue;
        if (hits - e->checked >= 8) {
            e->checked = hits;
            e->drift = drift(r->live + id * REFIT_CHANNELS,
                             e->fitted ? r->reference + id * REFIT_CHANNELS : NULL);
        }
        if (!(e->drift > 0.08f)) continue;
        float priority = e->heat * e->drift * (id / REFIT_EXPERTS < 12 ? 1.5f : 1.f);
        for (int k = 0; k < STAGES; k++) {
            if (priority <= score[k]) continue;
            for (int j = STAGES - 1; j > k; j--) {
                score[j] = score[j - 1];
                best[j] = best[j - 1];
            }
            score[k] = priority;
            best[k] = id;
            break;
        }
    }
    int next = 0;
    for (int i = 0; i < STAGES; i++) {
        refit_job *job = &r->stage[i];
        if (job->state != EMPTY || !score[next]) continue;
        uint32_t id = best[next++];
        job->id = id;
        job->hits = r->hits[id];
        memcpy(job->energy, r->live + id * REFIT_CHANNELS, sizeof(job->energy));
        r->expert[id].pending = true;
        job->state = QUEUED;
    }
    if (next) pthread_cond_broadcast(&r->cv);
    pthread_mutex_unlock(&r->lock);
}

void ds4_refit_destroy(ds4_refit *r) {
    if (!r) return;
    if (r->workers) {
        pthread_mutex_lock(&r->lock);
        r->stop = true;
        pthread_cond_broadcast(&r->cv);
        pthread_mutex_unlock(&r->lock);
        for (int i = 0; i < r->workers; i++) pthread_join(r->thread[i], NULL);
        pthread_cond_destroy(&r->cv);
        pthread_mutex_destroy(&r->lock);
        fprintf(stderr, "ds4: Qwen refit published=%u stale=%u distinct=%u unchanged=%u "
                        "weighted block error %.9g -> %.9g mean_reduction=%.4f%% pooled_reduction=%.4f%%\n",
                r->published, r->stale, r->distinct, r->unchanged, r->before, r->after,
                r->published ? 100.0 * r->sum_reduction / r->published : 0.0,
                r->before ? 100.0 * (r->before - r->after) / r->before : 0.0);
    }
    ds4_gpu_tensor_free(r->stats);
    free(r->reference);
    close(r->fd);
    free(r);
}
