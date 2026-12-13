/* Prompt-adaptive refitting for resident Vulkan Qwen4-35B experts.
 * The worker never touches live GPU statistics or writes resident weights.
 * The inference thread owns both and publishes only between complete forwards. */
#include "ds4_qwen_refit.h"
#include "ds4_vulkan.h"
#include "gguf-tools/quants.h"
#include "vulkan/iq2_tables.h"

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

enum { REFERENCE, CURRENT, CANDIDATE, TRAIN = REFIT_SAMPLES - 2 };

typedef struct {
    uint8_t old[3][REFIT_Q2K_BYTES];
    float x[REFIT_SAMPLES][REFIT_EMBD];
    float mid[3][REFIT_SAMPLES][REFIT_FF], y[3][REFIT_SAMPLES][REFIT_EMBD];
    float factor[2 * REFIT_RANK][REFIT_EMBD];
    bool correct;
} joint_fit;

typedef struct {
    joint_fit *joint;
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
    const void *map;
    uint8_t *resident;
    bool iq2;
    ds4_gpu_tensor *stats;
    ds4_gpu_tensor *samples, *index, *q4, *factors;
    uint16_t *inputs;
    uint32_t *table;
    uint8_t *weights;
    float *uv;
    int slots;
    bool has_factor[REFIT_LAYERS][REFIT_MAX_HOT];
    uint32_t corrected, evicted;
    uint32_t *hits;
    float *live, *reference;
    expert_state expert[N];
    pthread_t thread[STAGES];
    int workers;
    pthread_mutex_t lock;
    pthread_cond_t cv;
    bool stop, trace;
    refit_job *stage;
    int depth;
    uint32_t published, stale, unchanged, distinct;
    double before, after, sum_reduction;
};

static uint8_t *resident_matrix(ds4_refit *r, uint32_t id, int part) {
    return r->resident + r->layer[id / REFIT_EXPERTS].quant[part] +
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

/* Use the actual Vulkan grid (8, 25, 43), including the eighth sign
 * derived from parity. The quantizer's search grid is only an approximation. */
static void unpack_iq2(const uint8_t *block, float *out) {
    uint16_t hd;
    memcpy(&hd, block, 2);
    const float d = ds4q_f16_to_f32(hd);
    for (int j = 0; j < 8; j++) {
        const uint8_t *q = block + 2 + j * 8;
        uint32_t bits;
        memcpy(&bits, q + 4, 4);
        const float scale = d * (0.125f + 0.25f * (bits >> 28));
        for (int k = 0; k < 4; k++) {
            const uint8_t signs = ds4_iq2_ksigns[(bits >> (7 * k)) & 127];
            const uint8_t *grid = (const uint8_t *)&ds4_iq2_grid[q[k]];
            for (int i = 0; i < 8; i++) {
                int col = 32 * j + 8 * k + i;
                float v = scale * grid[i];
                out[col] = ((signs >> i) & 1 ? -v : v);
            }
        }
    }
}

static float iq2_error(const uint8_t *block, const float *x, const float *w) {
    float q[256], error = 0;
    unpack_iq2(block, q);
    for (int i = 0; i < 256; i++) {
        float diff = q[i] - x[i];
        error += w[i] * diff * diff;
    }
    return error;
}

static void unpack_q2(const uint8_t *block, float *out) {
    uint16_t h[2];
    memcpy(h, block + 80, 4);
    const float d = ds4q_f16_to_f32(h[0]), m = ds4q_f16_to_f32(h[1]);
    for (int j = 0; j < 16; j++) {
        const float scale = d * (block[j] & 15), min = m * (block[j] >> 4);
        const uint8_t *q = block + 16 + (j / 8) * 32 + (j % 2) * 16;
        const int shift = 2 * ((j / 2) % 4);
        for (int i = 0; i < 16; i++) {
            int col = 16 * j + i;
            out[col] = scale * ((q[i] >> shift) & 3) - min;
        }
    }
}

static float q2_k_error(const uint8_t *block, const float *x, const float *w) {
    float q[256], error = 0;
    unpack_q2(block, q);
    for (int i = 0; i < 256; i++) {
        float diff = q[i] - x[i];
        error += w[i] * diff * diff;
    }
    return error;
}

static void transfer_q2(ds4_refit *r, refit_job *job, bool publish) {
    ds4_vulkan_refit_q2_transfer(r->map, r->resident, r->layer[job->id / REFIT_EXPERTS].quant,
        job->id % REFIT_EXPERTS, job->packed[0], job->packed[1], job->packed[2], publish);
}

static void unpack_q4(const uint8_t *block, float *out) {
    uint16_t h[2];
    memcpy(h, block, sizeof(h));
    float d = ds4q_f16_to_f32(h[0]), m = ds4q_f16_to_f32(h[1]);
    const uint8_t *s = block + 4;
    for (int j = 0; j < 8; j++) {
        int sc = j < 4 ? s[j] & 63 : (s[j+4] & 15) | ((s[j-4] >> 6) << 4);
        int mn = j < 4 ? s[j+4] & 63 : (s[j+4] >> 4) | ((s[j] >> 6) << 4);
        for (int i = 0; i < 32; i++) {
            int q = (block[16 + 32 * (j / 2) + i] >> (4 * (j % 2))) & 15;
            out[32*j + i] = d * sc * q - m * mn;
        }
    }
}

static float dot(const float *a, const float *b, int n) {
    float sum = 0;
    for (int i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
}

/* Given recent expert inputs X and accumulated output error e, take a
 * damped least-squares step X' e / trace(X' X) before quantizing the next
 * block. This uses the full empirical Hessian implicitly. Limit the step
 * to 10% of the weight norm to avoid chasing individual activations. */
static void compensate(float *target, const float *w, const float *in[REFIT_SAMPLES],
                       const float *e) {
    float trace = 0, step[256] = {0};
    for (int t = 0; t < TRAIN; t++) {
        trace += dot(in[t], in[t], 256);
        for (int i = 0; i < 256; i++) step[i] += in[t][i] * e[t];
    }
    float rate = fminf(1.f / (trace + 1e-12f),
                       0.1f * sqrtf(dot(w,w,256) / (dot(step,step,256) + 1e-20f)));
    for (int i = 0; i < 256; i++) target[i] = w[i] + rate * step[i];
}

/* Fit a two-dimensional input subspace from high-error examples. Regress
 * the complete BF16 minus quantized expert output onto those directions.
 * The last two samples select the correction and never enter the solve. */
static double output_loss(const joint_fit *f, int path, bool correct) {
    double loss = 0;
    for (int t = TRAIN; t < REFIT_SAMPLES; t++) {
        float c[REFIT_RANK] = {0};
        if (correct)
            for (int k = 0; k < REFIT_RANK; k++) c[k] = dot(f->x[t], f->factor[k], REFIT_EMBD);
        for (int i = 0; i < REFIT_EMBD; i++) {
            float e = f->y[REFERENCE][t][i] - f->y[path][t][i];
            if (correct)
                for (int k = 0; k < REFIT_RANK; k++) e -= c[k] * f->factor[REFIT_RANK + k][i];
            loss += (double)e * e;
        }
    }
    return loss;
}

static void fit_residual(joint_fit *f) {
    float error[TRAIN][REFIT_EMBD];
    memset(f->factor, 0, sizeof(f->factor));
    for (int t = 0; t < TRAIN; t++)
        for (int i = 0; i < REFIT_EMBD; i++)
            error[t][i] = f->y[REFERENCE][t][i] - f->y[CANDIDATE][t][i];
    for (int k = 0; k < REFIT_RANK; k++) {
        float *v = f->factor[k], *u = f->factor[k + REFIT_RANK];
        float best = 0;
        for (int t = 0; t < TRAIN; t++) {
            float score = dot(error[t], error[t], REFIT_EMBD);
            if (score > best) { best = score; memcpy(v, f->x[t], sizeof(f->x[t])); }
        }
        for (int j = 0; j < k; j++) {
            float a = dot(v, f->factor[j], REFIT_EMBD);
            for (int i = 0; i < REFIT_EMBD; i++) v[i] -= a * f->factor[j][i];
        }
        float norm = sqrtf(dot(v, v, REFIT_EMBD));
        if (!(norm > 1e-4f)) break;
        for (int i = 0; i < REFIT_EMBD; i++) v[i] /= norm;
        float c[TRAIN], denom = 1e-8f;
        for (int t = 0; t < TRAIN; t++) {
            c[t] = dot(v, f->x[t], REFIT_EMBD);
            denom += c[t] * c[t];
            for (int i = 0; i < REFIT_EMBD; i++) u[i] += c[t] * error[t][i];
        }
        for (int i = 0; i < REFIT_EMBD; i++) u[i] *= 0.5f / denom;
        for (int t = 0; t < TRAIN; t++)
            for (int i = 0; i < REFIT_EMBD; i++) error[t][i] -= c[t] * u[i];
    }
}

/* Replay all three paths on the same inputs. Down sees the actual SwiGLU
 * of each path, so its fit compensates errors from both gate and up. */
static bool joint_refit(ds4_refit *r, refit_job *job) {
    joint_fit *f = job->joint;
    bool mixed = r->q4 != NULL;
    for (int t = 0; t < REFIT_SAMPLES; t++)
        for (int i = 0; i < REFIT_EMBD; i++)
            if (!isfinite(f->x[t][i])) return false;
    ds4_vulkan_refit_q2_transfer(r->map, r->resident, r->layer[job->id / REFIT_EXPERTS].quant,
        job->id % REFIT_EXPERTS, f->old[0], f->old[1], f->old[2], false);
    f->correct = false;
    for (int p = 0; p < 3; p++) {
        if (!read_matrix(r, job, p)) return false;
        int width = p == 2 ? REFIT_FF : REFIT_EMBD;
        int rows = p == 2 ? REFIT_EMBD : REFIT_FF;
        int bytes = p == 2 ? 84 : 66;
        void (*unpack)(const uint8_t *, float *) = p == 2 ? unpack_q2 : unpack_iq2;
        for (int row = 0; row < rows; row++) {
            float sums[3][REFIT_SAMPLES] = {{0}};
            for (int col = 0; col < width; col += 256) {
                int offset = row * width + col, b = offset / 256;
                const uint8_t *src = f->old[p] + b * bytes;
                uint8_t *dst = job->packed[p] + b * (mixed ? 144 : bytes);
                float w[256], old[256], target[256], quant[256];
                for (int i = 0; i < 256; i++) {
                    w[i] = ds4q_bf16_to_f32(job->scratch[offset+i]);
                    if (!isfinite(w[i]) || fabsf(w[i]) > 65504.f) return false;
                }
                unpack(src, old);
                const float *in[REFIT_SAMPLES];
                float e[REFIT_SAMPLES];
                for (int t = 0; t < REFIT_SAMPLES; t++) {
                    const float *x = f->x[t] + col;
                    in[t] = p == 2 ? f->mid[CANDIDATE][t] + col : x;
                    sums[REFERENCE][t] += dot(p == 2 ? f->mid[REFERENCE][t] + col : x, w, 256);
                    sums[CURRENT][t] += dot(p == 2 ? f->mid[CURRENT][t] + col : x, old, 256);
                    e[t] = sums[REFERENCE][t] - sums[CANDIDATE][t] - dot(in[t], w, 256);
                }
                compensate(target, w, in, e);
                const float *importance = job->energy + (p == 2 ? REFIT_EMBD : 0) + col;
                if (mixed) {
                    ds4q_refit_q4_k_block(target, dst, importance);
                    unpack_q4(dst, quant);
                } else {
                    if (p == 2) ds4q_refit_q2_k_block(target, dst, importance);
                    else ds4q_refit_iq2_xxs_block(target, dst, importance);
                    unpack(dst, quant);
                    // Score the full quadratic error, including off-diagonal terms.
                    float delta = 0;
                    for (int t = 0; t < TRAIN; t++) {
                        float goal = sums[REFERENCE][t] - sums[CANDIDATE][t];
                        float a = goal - dot(in[t], old, 256), bnew = goal - dot(in[t], quant, 256);
                        delta += bnew * bnew - a * a;
                    }
                    if (!(delta < 0)) { memcpy(dst, src, bytes); memcpy(quant, old, sizeof(old)); }
                }
                if (mixed || memcmp(src, dst, bytes)) job->changed_blocks++;
                for (int t = 0; t < REFIT_SAMPLES; t++)
                    sums[CANDIDATE][t] += dot(in[t], quant, 256);
            }
            for (int path = 0; path < 3; path++) {
                for (int t = 0; t < REFIT_SAMPLES; t++) {
                    float v = sums[path][t];
                    if (!isfinite(v)) return false;
                    if (p == 0) f->mid[path][t][row] = v / (1.f + expf(-v));
                    if (p == 1) f->mid[path][t][row] *= v;
                    if (p == 2) f->y[path][t][row] = v;
                }
            }
        }
    }
    job->before = output_loss(f, CURRENT, false);
    job->after = output_loss(f, CANDIDATE, false);
    if (!isfinite(job->before) || !isfinite(job->after)) return false;
    // A standalone IQ2 update must remain useful after its factors are evicted.
    if (!(job->after < job->before)) { job->changed_blocks = 0; return true; }
    fit_residual(f);
    double corrected = output_loss(f, CANDIDATE, true);
    if (isfinite(corrected) && corrected < job->after) {
        f->correct = true;
        job->after = corrected;
    } else {
        memset(f->factor, 0, sizeof(f->factor));
    }
    return true;
}

static bool refit(ds4_refit *r, refit_job *job) {
    job->before = job->after = 0;
    job->changed_blocks = 0;
    // IQ2 uses square roots of the channel weights in its grid search.
    for (int i = 0; i < REFIT_CHANNELS; i++)
        if (!isfinite(job->energy[i]) || job->energy[i] < 0) return false;
    if (job->joint) return joint_refit(r, job);
    if (r->iq2) transfer_q2(r, job, false);
    for (int part = 0; part < 3; part++) {
        if (!read_matrix(r, job, part)) return false;
        const uint32_t width = part == 2 ? REFIT_FF : REFIT_EMBD;
        const float *energy = job->energy + (part == 2 ? REFIT_EMBD : 0);
        const int bytes = r->iq2 ? (part == 2 ? 84 : 66) : 144;
        const uint8_t *old = r->iq2 ? job->packed[part] : resident_matrix(r, job->id, part);
        float (*error)(const uint8_t *, const float *, const float *) =
            r->iq2 ? (part == 2 ? q2_k_error : iq2_error) : ds4q_q4_k_error;
        for (uint32_t k = 0; k < REFIT_WEIGHTS; k += 256) {
            float x[256];
            for (int i = 0; i < 256; i++) {
                uint32_t bits = (uint32_t)job->scratch[k + i] << 16;
                memcpy(x + i, &bits, sizeof(bits));
                if (!isfinite(x[i]) || fabsf(x[i]) > 65504.f) return false;
            }
            const float *w = energy + k % width;
            uint8_t *dst = job->packed[part] + k / 256 * bytes;
            const uint8_t *src = old + k / 256 * bytes;
            uint8_t candidate[144];
            if (!r->iq2) ds4q_refit_q4_k_block(x, candidate, w);
            else if (part == 2) ds4q_refit_q2_k_block(x, candidate, w);
            else ds4q_refit_iq2_xxs_block(x, candidate, w);
            // Keep the current block unless the live diagonal error improves.
            float a = error(src, x, w), b = error(candidate, x, w);
            if (!isfinite(a) || !isfinite(b)) return false;
            if (b < a) {
                memcpy(dst, candidate, bytes);
                job->changed_blocks++;
            } else if (dst != src) {
                memcpy(dst, src, bytes);
            }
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
        for (int i = 0; i < r->depth; i++)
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

ds4_refit *ds4_refit_create(int fd, const ds4_refit_layer *layers, bool iq2) {
    ds4_refit *r = calloc(1, sizeof(*r));
    if (!r) return NULL;
    r->fd = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (r->fd < 0) { free(r); return NULL; }
    r->iq2 = iq2;
    memcpy(r->layer, layers, sizeof(r->layer));
    const char *trace = getenv("DS4_QWEN_REFIT_TRACE");
    r->trace = trace && !strcmp(trace, "1");
    (void)posix_fadvise(r->fd, 0, 0, POSIX_FADV_RANDOM);
    return r;
}

static bool init_joint(ds4_refit *r, bool mixed) {
    const char *limit = getenv("DS4_QWEN_REFIT_SLOTS");
    r->slots = 8;
    if (limit && limit[0]) {
        char *end;
        long count = strtol(limit, &end, 10);
        if (*end || count < 1 || count > REFIT_MAX_HOT) {
            fprintf(stderr, "ds4: DS4_QWEN_REFIT_SLOTS must be 1..%d per layer\n", REFIT_MAX_HOT);
            return false;
        }
        r->slots = (int)count;
    }
    // A long prefill chunk leaves time for several fits per CPU thread.
    // Keep decode at one job per worker to limit stale input snapshots.
    int depth = mixed && r->slots > 8 ? r->slots : STAGES;
    r->stage = calloc(depth, sizeof(refit_job));
    if (!r->stage) return false;
    r->depth = depth;
    const size_t slots = REFIT_LAYERS * r->slots;
    const size_t data_bytes = (size_t)N * REFIT_SAMPLES * REFIT_EMBD * sizeof(uint16_t);
    const size_t factor_bytes = slots * REFIT_FACTORS * sizeof(float);
    const size_t q4_bytes = mixed ? slots * 3 * REFIT_Q_BYTES : 0;
    r->samples = ds4_gpu_tensor_alloc(data_bytes);
    r->index = ds4_gpu_tensor_alloc(REFIT_LAYERS * REFIT_INDEX * sizeof(uint32_t));
    r->factors = ds4_gpu_tensor_alloc(factor_bytes);
    if (mixed) r->q4 = ds4_gpu_tensor_alloc(q4_bytes);
    if (!r->samples || !r->index || !r->factors || (mixed && !r->q4)) return false;
    r->inputs = ds4_gpu_tensor_contents(r->samples);
    r->table = ds4_gpu_tensor_contents(r->index);
    r->uv = ds4_gpu_tensor_contents(r->factors);
    if (mixed) r->weights = ds4_gpu_tensor_contents(r->q4);
    if (!r->inputs || !r->table || !r->uv || (mixed && !r->weights)) return false;
    memset(r->table, 0, REFIT_LAYERS * REFIT_INDEX * sizeof(uint32_t));
    for (int i = 0; i < r->depth; i++) {
        r->stage[i].joint = calloc(1, sizeof(joint_fit));
        if (!r->stage[i].joint) return false;
    }
    fprintf(stderr, "ds4: Qwen %s refit, %d slots/layer, %.1f MiB extra buffers\n",
            mixed ? "mixed" : "joint", r->slots,
            (double)(data_bytes + factor_bytes + q4_bytes + depth * sizeof(joint_fit) +
                     (depth - STAGES) * sizeof(refit_job)) / (1<<20));
    return true;
}

/* Index values are one-based in both directions. Never evict on a small
 * heat fluctuation. The scheduler rechecks the victim after the worker finishes. */
static int hot_slot(const ds4_refit *r, uint32_t id) {
    uint32_t layer = id / REFIT_EXPERTS;
    const uint32_t *idx = r->table + layer * REFIT_INDEX;
    if (idx[id % REFIT_EXPERTS]) return -1;
    int slot = -1;
    float threshold = r->expert[id].heat * 0.8f;
    for (int i = 0; i < r->slots; i++) {
        uint32_t prev = idx[REFIT_EXPERTS + i];
        if (!prev) return i;
        float heat = r->expert[layer * REFIT_EXPERTS + prev - 1].heat;
        if (heat < threshold) { threshold = heat; slot = i; }
    }
    return slot;
}

static void install(ds4_refit *r, refit_job *job, int slot) {
    uint32_t layer = job->id / REFIT_EXPERTS, expert = job->id % REFIT_EXPERTS;
    uint32_t *idx = r->table + layer * REFIT_INDEX;
    uint32_t prev = idx[REFIT_EXPERTS + slot];
    if (prev) {
        idx[prev - 1] = 0;
        r->evicted++;
    }
    if (r->q4) {
        for (int p = 0; p < 3; p++) {
            size_t pos = (layer * 3 + p) * r->slots + slot;
            memcpy(r->weights + pos * REFIT_Q_BYTES, job->packed[p], REFIT_Q_BYTES);
        }
    } else {
        transfer_q2(r, job, true);
    }
    memcpy(r->uv + (layer * r->slots + slot) * REFIT_FACTORS, job->joint->factor,
           sizeof(job->joint->factor));
    if (job->joint->correct) r->corrected++;
    r->has_factor[layer][slot] = job->joint->correct;
    idx[REFIT_EXPERTS + slot] = expert + 1;
    idx[expert] = slot + 1;
}

bool ds4_refit_apply(ds4_refit *r, uint32_t layer, uint32_t tokens,
                     const ds4_gpu_tensor *x, ds4_gpu_tensor *mid, ds4_gpu_tensor *part,
                     const ds4_gpu_tensor *selected, const ds4_gpu_tensor *lists,
                     const ds4_gpu_tensor *counts, uint32_t capacity) {
    if (!r->index || layer >= REFIT_LAYERS || !r->table[layer * REFIT_INDEX + REFIT_EXPERTS])
        return true;
    bool correct = false;
    for (int i = 0; i < r->slots; i++) correct |= r->has_factor[layer][i];
    if (!correct && !r->q4) return true;
    return ds4_vulkan_refit_apply(r->index, r->q4, correct ? r->factors : NULL,
                                  r->slots, layer, tokens, x, mid, part, selected, lists, counts, capacity);
}

bool ds4_refit_start(ds4_refit *r, const void *map, uint64_t size) {
    r->map = map;
    r->resident = ds4_vulkan_resident_weights(map, size);
    if (!r->resident) return false;
    const char *mode = getenv("DS4_QWEN_REFIT_MODE");
    if (mode && mode[0] && strcmp(mode, "block")) {
        bool mixed = !strcmp(mode, "mixed");
        if (!r->iq2 || (!mixed && strcmp(mode, "joint"))) {
            fprintf(stderr, "ds4: joint and mixed refits require IQ2_XXS/Q2_K experts\n");
            return false;
        }
        if (!init_joint(r, mixed)) return false;
    } else {
        r->stage = calloc(STAGES, sizeof(refit_job));
        if (!r->stage) return false;
        r->depth = STAGES;
    }
    if (r->iq2 && !r->q4) ds4q_quantize_init(DS4Q_TYPE_IQ2_XXS);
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
    fprintf(stderr, "ds4: Qwen adaptive %s refit enabled (40 trunk layers, 32 hits, %d workers, BF16 archive)\n",
            r->iq2 ? "IQ2_XXS/Q2_K" : "Q4_K", r->workers);
    return true;
}

bool ds4_refit_observe(ds4_refit *r, uint32_t layer, uint32_t tokens,
                       const ds4_gpu_tensor *x, const ds4_gpu_tensor *mid,
                       const ds4_gpu_tensor *selected, const ds4_gpu_tensor *lists,
                       const ds4_gpu_tensor *counts, uint32_t capacity) {
    return ds4_vulkan_refit_energy(r->stats, r->samples, layer, tokens, x, mid, selected, lists, counts, capacity);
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
    int slot = r->index ? hot_slot(r, id) : 0;
    if (slot < 0 || drift(live, job->energy) > 0.20f) {
        // A topic change overtook the worker. Score a fresh snapshot instead.
        r->stale++;
        e->checked = e->fitted;
    } else {
        // Even a fit with no better blocks establishes a drift reference.
        // Count only triplets that actually change the resident weights.
        if (job->changed_blocks) {
            if (r->index) {
                install(r, job, slot);
            } else if (r->iq2) {
                transfer_q2(r, job, true);
            } else {
                for (int p = 0; p < 3; p++)
                    memcpy(resident_matrix(r, id, p), job->packed[p], REFIT_Q_BYTES);
            }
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
    for (int i = 0; i < r->depth; i++)
        if (r->stage[i].state == READY) publish(r, &r->stage[i]);
    // Only the highest priorities need snapshots. Age inactive experts
    // even on steps where the worker is busy.
    int limit = tokens >= 256 ? r->depth : STAGES;
    float score[REFIT_MAX_HOT] = {0};
    uint32_t best[REFIT_MAX_HOT] = {0};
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
        if (r->index && hot_slot(r, id) < 0) continue;
        float priority = e->heat * e->drift * (id / REFIT_EXPERTS < 12 ? 1.5f : 1.f);
        for (int k = 0; k < limit; k++) {
            if (priority <= score[k]) continue;
            for (int j = limit - 1; j > k; j--) {
                score[j] = score[j - 1];
                best[j] = best[j - 1];
            }
            score[k] = priority;
            best[k] = id;
            break;
        }
    }
    int next = 0;
    for (int i = 0; i < limit; i++) {
        refit_job *job = &r->stage[i];
        if (job->state != EMPTY || !score[next]) continue;
        uint32_t id = best[next++];
        job->id = id;
        job->hits = r->hits[id];
        memcpy(job->energy, r->live + id * REFIT_CHANNELS, sizeof(job->energy));
        if (job->joint) {
            for (int t = 0; t < REFIT_SAMPLES; t++) {
                uint32_t pos = (job->hits + t) % REFIT_SAMPLES;
                const uint16_t *src = r->inputs + (id * REFIT_SAMPLES + pos) * REFIT_EMBD;
                for (int j = 0; j < REFIT_EMBD; j++) job->joint->x[t][j] = ds4q_f16_to_f32(src[j]);
            }
        }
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
        if (r->index)
            fprintf(stderr, "ds4: Qwen refit promoted=%u residuals=%u evictions=%u\n",
                    r->q4 ? r->published : 0, r->corrected, r->evicted);
        fprintf(stderr, "ds4: Qwen refit published=%u stale=%u distinct=%u unchanged=%u "
                        "%s error %.9g -> %.9g mean_reduction=%.4f%% pooled_reduction=%.4f%%\n",
                r->published, r->stale, r->distinct, r->unchanged,
                r->index ? "sampled output" : "weighted block", r->before, r->after,
                r->published ? 100.0 * r->sum_reduction / r->published : 0.0,
                r->before ? 100.0 * (r->before - r->after) / r->before : 0.0);
    }
    for (int i = 0; i < r->depth; i++) free(r->stage[i].joint);
    free(r->stage);
    ds4_gpu_tensor_free(r->samples);
    ds4_gpu_tensor_free(r->index);
    ds4_gpu_tensor_free(r->q4);
    ds4_gpu_tensor_free(r->factors);
    ds4_gpu_tensor_free(r->stats);
    free(r->reference);
    close(r->fd);
    free(r);
}
