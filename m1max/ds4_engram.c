#define _DARWIN_C_SOURCE
#define _POSIX_C_SOURCE 200809L

#include "ds4_engram.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

bool ds4_engram_layout_valid(const ds4_engram_layout *l) {
    if (!l || !l->token_map || !l->vocab_size ||
        !l->compressed_vocab_size || l->compressed_vocab_size > INT32_MAX ||
        l->pad_id >= l->compressed_vocab_size) return false;
    for (uint32_t i = 0; i < l->vocab_size; i++)
        if (l->token_map[i] >= l->compressed_vocab_size) return false;
    for (int layer = 0; layer < DS4_ENGRAM_LAYERS; layer++) {
        for (int i = 0; i < DS4_ENGRAM_NGRAM; i++) {
            uint64_t m = l->multipliers[layer][i];
            if (!(m & 1) || m > (uint64_t)INT64_MAX / l->compressed_vocab_size)
                return false;
        }
        uint64_t total = 0;
        for (int i = 0; i < DS4_ENGRAM_COLS; i++) {
            if (l->primes[layer][i] < 2) return false;
            total += l->primes[layer][i];
        }
        if (total != l->rows[layer]) return false;
    }
    return true;
}

void ds4_engram_history_reset(ds4_engram_history *h) {
    for (int i = 0; i < DS4_ENGRAM_NGRAM - 1; i++) h->tail[i] = DS4_ENGRAM_DEAD;
}

bool ds4_engram_hash(const ds4_engram_layout *l, ds4_engram_history *h,
                     const int *tokens, const uint8_t *mask, size_t count,
                     uint32_t *rows) {
    if (!l || !h || !l->token_map || (count && (!tokens || !rows)) ||
        count > SIZE_MAX / (DS4_ENGRAM_LAYERS * DS4_ENGRAM_COLS * sizeof(*rows)))
        return false;
    for (int i = 0; i < DS4_ENGRAM_NGRAM - 1; i++) {
        if (h->tail[i] < DS4_ENGRAM_DEAD ||
            (h->tail[i] >= 0 && (uint32_t)h->tail[i] >= l->compressed_vocab_size))
            return false;
    }
    for (size_t i = 0; i < count; i++) {
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= l->vocab_size) return false;
    }
    for (size_t i = 0; i < count; i++) {
        int32_t current = mask && !mask[i] ? DS4_ENGRAM_DEAD :
                          (int32_t)l->token_map[tokens[i]];
        uint32_t ids[DS4_ENGRAM_NGRAM];
        bool blocked = false;
        for (int j = 0; j < DS4_ENGRAM_NGRAM; j++) {
            int32_t id = j ? h->tail[j - 1] : current;
            blocked |= id == DS4_ENGRAM_DEAD;
            ids[j] = blocked ? l->pad_id : (uint32_t)id;
        }
        for (int layer = 0; layer < DS4_ENGRAM_LAYERS; layer++) {
            uint64_t hash = (uint64_t)ids[0] * l->multipliers[layer][0];
            uint32_t offset = 0;
            for (int j = 1; j < DS4_ENGRAM_NGRAM; j++) {
                hash ^= (uint64_t)ids[j] * l->multipliers[layer][j];
                for (int head = 0; head < DS4_ENGRAM_HEADS; head++) {
                    int col = (j - 1) * DS4_ENGRAM_HEADS + head;
                    uint32_t prime = l->primes[layer][col];
                    *rows++ = (uint32_t)(hash % prime) + offset;
                    offset += prime;
                }
            }
        }
        for (int j = DS4_ENGRAM_NGRAM - 2; j > 0; j--) h->tail[j] = h->tail[j - 1];
        h->tail[0] = current;
    }
    return true;
}

bool ds4_engram_table_open(ds4_engram_table *t, const char *path,
                           uint64_t offset, uint32_t rows) {
    if (!t) return false;
    *t = (ds4_engram_table){.fd = -1};
    uint64_t bytes = (uint64_t)rows * DS4_ENGRAM_ROW_BYTES;
    if (!path || !rows || offset > INT64_MAX || bytes > INT64_MAX - offset) {
        errno = EINVAL;
        return false;
    }
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st;
    if (fstat(fd, &st) != 0) goto fail;
    if (!S_ISREG(st.st_mode) || st.st_size < 0 || offset + bytes > (uint64_t)st.st_size) {
        errno = EINVAL;
        goto fail;
    }
#ifdef __APPLE__
    if (fcntl(fd, F_NOCACHE, 1) != 0 || fcntl(fd, F_RDAHEAD, 0) != 0) goto fail;
#elif defined(POSIX_FADV_RANDOM)
    /* Hashed rows are scattered across the table. Read-ahead fetches unused
     * pages and competes with the model's limited memory headroom. */
    (void)posix_fadvise(fd, (off_t)offset, (off_t)bytes, POSIX_FADV_RANDOM);
#endif
    *t = (ds4_engram_table){.fd = fd, .offset = offset, .rows = rows};
    return true;
fail: {
        int saved = errno;
        close(fd);
        errno = saved;
        return false;
    }
}

void ds4_engram_table_close(ds4_engram_table *t) {
    if (!t) return;
    if (t->fd >= 0) close(t->fd);
    *t = (ds4_engram_table){.fd = -1};
}

static bool read_row(int fd, uint64_t offset, uint8_t *row, size_t bytes) {
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = pread(fd, row + done, bytes - done,
                          (off_t)(offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            if (n == 0) errno = EIO;
            return false;
        }
        done += (size_t)n;
    }
    return true;
}

static float e4m3(uint8_t byte) {
    int exponent = (byte >> 3) & 15, mantissa = byte & 7;
    float value = exponent ? ldexpf((float)(8 + mantissa), exponent - 10) :
                             ldexpf((float)mantissa, -9);
    return byte & 128 ? -value : value;
}

/* All code/scale pairs fit in 128 KiB; this is a format lookup, not a cache
 * of model rows. Preserve the reference's F32 scaling and BF16 rounding. */
static uint16_t engram_bf16[256][256];
static pthread_once_t engram_bf16_once = PTHREAD_ONCE_INIT;

static void init_engram_bf16(void) {
    for (unsigned scale = 0; scale < 256; scale++) {
        for (unsigned code = 0; code < 256; code++) {
            uint16_t result = UINT16_MAX;
            if ((code & 127u) != 127u && scale != 255u) {
                float value = ldexpf(e4m3((uint8_t)code), (int)scale - 127);
                uint32_t bits;
                memcpy(&bits, &value, sizeof(bits));
                bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
                if ((bits & 0x7f800000u) != 0x7f800000u) result = (uint16_t)(bits >> 16);
            }
            engram_bf16[scale][code] = result;
        }
    }
}

enum { ENGRAM_IQ4_ROW = 144 };
static const int8_t engram_iq4_values[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static void engram_decode_iq4(const uint8_t *raw, float *out) {
    for (int b = 0; b < 8; b++) {
        uint16_t dh; memcpy(&dh, raw + 18 * b, 2); const float d = ({
            uint16_t h = dh;
            uint32_t sign = (uint32_t)(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 0x3ffu, bits;
            if (e == 0) {
                if (m == 0) bits = sign;
                else { e = 113u; while (!(m & 0x400u)) { m <<= 1; e--; } bits = sign | (e << 23) | ((m & 0x3ffu) << 13); }
            } else if (e == 31u) bits = sign | 0x7f800000u | (m << 13);
            else bits = sign | ((e + 112u) << 23) | (m << 13);
            float f; memcpy(&f, &bits, sizeof f);
            (float)(f);
        }); const uint8_t *qs = raw + 18 * b + 2;
        for (int j = 0; j < 16; j++) {
            const uint8_t q = qs[j];
            const float v[2] = { d * (float)engram_iq4_values[q & 15u], d * (float)engram_iq4_values[q >> 4] };
            for (int k = 0; k < 2; k++) {
                uint32_t bits; memcpy(&bits, &v[k], sizeof bits); bits = (bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u;
                memcpy(out + 32 * b + j + 16 * k, &bits, sizeof bits);
            }
        }
    }
}
bool ds4_engram_table_open_iq4(ds4_engram_table *t, const char *path, uint64_t gguf_offset, uint32_t rows) {
    if (!t || !path) return false;
    *t = (ds4_engram_table){.fd = -1};
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    uint8_t h[80]; struct stat st;
    if (pread(fd, h, sizeof h, 0) != (ssize_t)sizeof h || fstat(fd, &st) != 0 || memcmp(h, "EIQ4", 4) != 0) goto fail;
    uint32_t ver, nt, rb; memcpy(&ver, h + 4, 4); memcpy(&nt, h + 8, 4); memcpy(&rb, h + 12, 4);
    if (ver != 1u || nt != 2u || rb != (uint32_t)ENGRAM_IQ4_ROW) goto fail;
    for (unsigned k = 0; k < 2u; k++) {
        uint64_t off, n, data; memcpy(&off, h + 16 + 32 * k, 8); memcpy(&n, h + 24 + 32 * k, 8); memcpy(&data, h + 32 + 32 * k, 8);
        if (off != gguf_offset) continue;
        if (n != rows || data > (uint64_t)st.st_size || n > ((uint64_t)st.st_size - data) / rb) goto fail;
#ifdef __APPLE__
        if (fcntl(fd, F_NOCACHE, 1) != 0 || fcntl(fd, F_RDAHEAD, 0) != 0) goto fail;
#endif
        *t = (ds4_engram_table){.fd = fd, .offset = data, .rows = rows, .row_bytes = rb};
        return true;
    }
fail:
    close(fd); errno = EINVAL; return false;
}

enum { EC_BANKS = 256, EC_SIZE = 1024, EC_CHAINS = EC_SIZE * 2 };
typedef struct {
    dev_t device; ino_t inode; off_t size;
    struct timespec mtime, ctime;
} ec_file;
typedef struct {
    uint64_t off;
    uint32_t next;
    uint8_t data[ENGRAM_IQ4_ROW];
} ec_entry;
typedef struct {
    pthread_mutex_t lock;
    ec_file file;
    uint32_t cursor, used, chain[EC_CHAINS];
    ec_entry slot[EC_SIZE];
} ec_bank;
static ec_bank *ec_banks;
static pthread_once_t ec_once = PTHREAD_ONCE_INIT;
static int ec_active;
static void ec_setup(void) {
    const char *s = getenv("LLMS_DS4_ENGRAM_ROW_CACHE");
    if (!s || strcmp(s, "1")) return;
    ec_active = 1;
    ec_bank *p = calloc(EC_BANKS, sizeof(*p));
    if (!p) return;
    for (unsigned i = 0; i < EC_BANKS; ++i) {
        if (pthread_mutex_init(&p[i].lock, NULL)) {
            while (i) pthread_mutex_destroy(&p[--i].lock);
            free(p);
            return;
        }
    }
    ec_banks = p;
}
bool ds4_engram_bounded(const ds4_engram_table *t) {
    if (!t || t->row_bytes != ENGRAM_IQ4_ROW) return false;
    pthread_once(&ec_once, ec_setup);
    return ec_active != 0;
}
static inline bool ec_match(const ec_file *a, const ec_file *b) {
    return a->device == b->device && a->inode == b->inode && a->size == b->size &&
           a->mtime.tv_sec == b->mtime.tv_sec && a->mtime.tv_nsec == b->mtime.tv_nsec &&
           a->ctime.tv_sec == b->ctime.tv_sec && a->ctime.tv_nsec == b->ctime.tv_nsec;
}
static inline uint64_t ec_hash(uint64_t off) {
    return (off >> 4) * UINT64_C(11400714819323198485);
}
static inline uint32_t ec_chain(uint64_t off) {
    return (uint32_t)(ec_hash(off) >> 32) & (EC_CHAINS - 1u);
}

static bool ec_fetch(int fd, uint64_t off, uint8_t *raw) {
#ifdef __APPLE__
    enum { unit = 4096 };
    _Alignas(unit) uint8_t buf[2 * unit];
    const size_t shift = (size_t)(off & (unit - 1u));
    const size_t end = shift + ENGRAM_IQ4_ROW;
    const size_t size = end > unit ? 2 * unit : unit;
    ssize_t n;
    do {
        n = pread(fd, buf, size, (off_t)(off - shift));
    } while (n < 0 && errno == EINTR);
    if (n >= (ssize_t)end) {
        memcpy(raw, buf + shift, ENGRAM_IQ4_ROW);
        return true;
    }

#endif
    return read_row(fd, off, raw, ENGRAM_IQ4_ROW);
}

static bool ec_read(const ds4_engram_table *t, const ec_file *source, uint64_t off, uint8_t *raw, bool only) {
    if (source->size < ENGRAM_IQ4_ROW || off > (uint64_t)source->size - ENGRAM_IQ4_ROW) {
        errno = EIO;
        return false;
    }
    ec_bank *b = ec_banks + (ec_hash(off) >> 56);
    const uint32_t h = ec_chain(off);
    pthread_mutex_lock(&b->lock);
    if (!ec_match(&b->file, source)) {
        if (only) {
            pthread_mutex_unlock(&b->lock);
            return false;
        }
        memset(b->chain, 0, sizeof b->chain);
        b->cursor = b->used = 0;
        b->file = *source;
    }
    for (uint32_t j = b->chain[h]; j; j = b->slot[j - 1u].next) {
        const ec_entry *slot = &b->slot[j - 1u];
        if (slot->off == off) {
            memcpy(raw, slot->data, ENGRAM_IQ4_ROW);
            pthread_mutex_unlock(&b->lock);
            return true;
        }
    }
    pthread_mutex_unlock(&b->lock);
    if (only) return false;
    if (!ec_fetch(t->fd, off, raw)) return false;
    pthread_mutex_lock(&b->lock);

    if (!ec_match(&b->file, source)) goto done;
    for (uint32_t j = b->chain[h]; j; j = b->slot[j - 1u].next)
        if (b->slot[j - 1u].off == off) goto done;
    const uint32_t index = b->cursor;
    b->cursor = (index + 1u) % EC_SIZE;
    ec_entry *slot = &b->slot[index];
    if (b->used == EC_SIZE) {
        uint32_t *link = &b->chain[ec_chain(slot->off)];
        while (*link && *link != index + 1u) link = &b->slot[*link - 1u].next;
        if (*link) *link = slot->next;
    } else {
        b->used++;
    }
    slot->off = off;
    memcpy(slot->data, raw, ENGRAM_IQ4_ROW);
    slot->next = b->chain[h];
    b->chain[h] = index + 1u;
done:
    pthread_mutex_unlock(&b->lock);
    return true;
}

static bool ec_snapshot(const ds4_engram_table *t, ec_file *source) {
    struct stat st;
    if (fstat(t->fd, &st)) return false;
#ifdef __APPLE__
    *source = (ec_file){st.st_dev, st.st_ino, st.st_size, st.st_mtimespec, st.st_ctimespec};
#else
    *source = (ec_file){st.st_dev, st.st_ino, st.st_size, st.st_mtim, st.st_ctim};
#endif
    return true;
}

uint32_t ds4_engram_cached(const ds4_engram_table *t, const uint32_t *rows,
                           size_t count, float *out) {
    ec_file source;
    if (!t || t->fd < 0 || !rows || !out || !count || count > 32 ||
        !ds4_engram_bounded(t) || !ec_banks || !ec_snapshot(t, &source)) return 0;
    uint32_t hits = 0;
    uint8_t raw[ENGRAM_IQ4_ROW];
    for (size_t i = 0; i < count; ++i) {
        if (rows[i] >= t->rows) continue;
        uint64_t off = t->offset + (uint64_t)rows[i] * ENGRAM_IQ4_ROW;
        if (ec_read(t, &source, off, raw, true)) {
            engram_decode_iq4(raw, out + i * DS4_ENGRAM_DIM);
            hits |= UINT32_C(1) << i;
        }
    }
    return hits;
}

bool ds4_engram_read(const ds4_engram_table *t, const uint32_t *rows,
                     size_t count, float *out) {
    if (!t || t->fd < 0 || (count && (!rows || !out)) ||
        count > SIZE_MAX / (DS4_ENGRAM_DIM * sizeof(*out))) {
        errno = EINVAL;
        return false;
    }
    for (size_t i = 0; i < count; i++) {
        if (rows[i] >= t->rows) {
            errno = EINVAL;
            return false;
        }
    }
    pthread_once(&engram_bf16_once, init_engram_bf16);
    uint8_t raw[DS4_ENGRAM_ROW_BYTES];
    const uint32_t rb = ds4_engram_row_bytes(t);
    ec_file source;
    const bool cached = count && ds4_engram_bounded(t) && ec_banks;
    if (cached) {
        if (!ec_snapshot(t, &source)) return false;
    }
    for (size_t i = 0; i < count; i++) {
        const uint64_t off = t->offset + (uint64_t)rows[i] * rb;
        if (cached ? !ec_read(t, &source, off, raw, false) : !read_row(t->fd, off, raw, rb)) return false;
        if (rb == (uint32_t)ENGRAM_IQ4_ROW) { engram_decode_iq4(raw, out + i * DS4_ENGRAM_DIM); continue; }
        for (int j = 0; j < DS4_ENGRAM_DIM; j++) {
            const uint16_t value = engram_bf16[raw[DS4_ENGRAM_DIM + j / 32]][raw[j]];
            if (value == UINT16_MAX) {
                errno = EDOM;
                return false;
            }
            const uint32_t bits = (uint32_t)value << 16;
            memcpy(out + i * DS4_ENGRAM_DIM + j, &bits, sizeof(bits));
        }
    }
    return true;
}

bool ds4_engram_read_mapped(const ds4_engram_table *t, const uint8_t *map, uint64_t map_file_off,
                            const uint32_t *rows, size_t count, float *out) {
    if (!t || !map || t->offset < map_file_off || (count && (!rows || !out)) ||
        count > SIZE_MAX / (DS4_ENGRAM_DIM * sizeof(*out))) {
        errno = EINVAL;
        return false;
    }
    for (size_t i = 0; i < count; i++) {
        if (rows[i] >= t->rows) {
            errno = EINVAL;
            return false;
        }
    }
    pthread_once(&engram_bf16_once, init_engram_bf16);
    for (size_t i = 0; i < count; i++) {
        const uint8_t *raw = map + (t->offset - map_file_off) + (uint64_t)rows[i] * ds4_engram_row_bytes(t);
        if (t->row_bytes == (uint32_t)ENGRAM_IQ4_ROW) { engram_decode_iq4(raw, out + i * DS4_ENGRAM_DIM); continue; }
        for (int j = 0; j < DS4_ENGRAM_DIM; j++) {
            const uint16_t value = engram_bf16[raw[DS4_ENGRAM_DIM + j / 32]][raw[j]];
            if (value == UINT16_MAX) { errno = EDOM; return false; }
            const uint32_t bits = (uint32_t)value << 16;
            memcpy(out + i * DS4_ENGRAM_DIM + j, &bits, sizeof(bits));
        }
    }
    return true;
}

typedef struct {
    uint32_t row, output;
} engram_request;

static int request_order(const void *a, const void *b) {
    const engram_request *x = a, *y = b;
    return (x->row > y->row) - (x->row < y->row);
}

enum { ENGRAM_READERS = 16 };
#ifdef __APPLE__
enum { ENGRAM_PARALLEL_MIN_ROWS = 8 };
#else
/* Unlike dispatch's shared pool, this path creates threads for each batch. */
enum { ENGRAM_PARALLEL_MIN_ROWS = 256 };
#endif

typedef struct {
    const ds4_engram_table *table;
    const engram_request *request;
    float *out;
    size_t count, readers;
    int error[ENGRAM_READERS];
} engram_batch;

static void read_batch_part(void *context, size_t part) {
    engram_batch *batch = context;
    const engram_request *request = batch->request;
    const size_t begin = batch->count * part / batch->readers;
    const size_t end = batch->count * (part + 1) / batch->readers;
    const float *previous = NULL;
    for (size_t i = begin; i < end; i++) {
        float *dst = batch->out + (size_t)request[i].output * DS4_ENGRAM_DIM;
        if (i > begin && request[i].row == request[i - 1].row) {
            memcpy(dst, previous, DS4_ENGRAM_DIM * sizeof(*dst));
        } else {
            if (!ds4_engram_read(batch->table, &request[i].row, 1, dst)) {
                batch->error[part] = errno ? errno : EIO;
                return;
            }
            previous = dst;
        }
    }
}

#ifndef __APPLE__
typedef struct {
    engram_batch *batch;
    size_t part;
} engram_reader;

static void *read_batch_thread(void *context) {
    engram_reader *reader = context;
    read_batch_part(reader->batch, reader->part);
    return NULL;
}
#endif

static bool ds4_engram_read_batch_impl(const ds4_engram_table *t, const uint32_t *rows,
                           size_t tokens, size_t stride, float *out) {
    if (!t || t->fd < 0 || (tokens && (!rows || !out || stride < DS4_ENGRAM_COLS)) ||
        tokens > SIZE_MAX / (DS4_ENGRAM_COLS * DS4_ENGRAM_DIM * sizeof(*out)) ||
        (tokens && tokens - 1 > (SIZE_MAX / sizeof(*rows) - DS4_ENGRAM_COLS) / stride)) {
        errno = EINVAL;
        return false;
    }
    for (size_t i = 0; i < tokens; i++) {
        for (size_t j = 0; j < DS4_ENGRAM_COLS; j++) {
            if (rows[i * stride + j] >= t->rows) {
                errno = EINVAL;
                return false;
            }
        }
    }
    if (!tokens) return true;
    enum { BATCH_TOKENS = 2048 };
    const size_t cap = tokens < BATCH_TOKENS ? tokens : BATCH_TOKENS;
    engram_request *request = malloc(cap * DS4_ENGRAM_COLS * sizeof(*request));
    if (!request) return false;
    bool ok = true;
    for (size_t start = 0; ok && start < tokens; start += cap) {
        const size_t n = tokens - start < cap ? tokens - start : cap;
        const size_t count = n * DS4_ENGRAM_COLS;
        for (size_t i = 0; i < count; i++) {
            request[i] = (engram_request){
                rows[(start + i / DS4_ENGRAM_COLS) * stride + i % DS4_ENGRAM_COLS],
                (uint32_t)i
            };
        }
        qsort(request, count, sizeof(*request), request_order);
        engram_batch batch = {.table = t, .request = request, .count = count,
            .out = out + start * DS4_ENGRAM_COLS * DS4_ENGRAM_DIM, .readers = 1};
        /* Fixed concurrency hides random-read latency without caching the table.
         * Each worker owns disjoint output rows; all finish before GPU use. */
        if (count >= ENGRAM_PARALLEL_MIN_ROWS) {
            batch.readers = count < ENGRAM_READERS ? count : ENGRAM_READERS;
#ifdef __APPLE__
            dispatch_apply_f(batch.readers,
                dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &batch, read_batch_part);
#else
            pthread_t threads[ENGRAM_READERS - 1];
            engram_reader readers[ENGRAM_READERS - 1];
            size_t started = 0;
            for (size_t part = 1; part < batch.readers; part++) {
                readers[started] = (engram_reader){&batch, part};
                if (pthread_create(&threads[started], NULL, read_batch_thread,
                                   &readers[started])) break;
                started++;
            }
            read_batch_part(&batch, 0);
            /* Thread exhaustion only reduces concurrency, not correctness. */
            for (size_t part = started + 1; part < batch.readers; part++)
                read_batch_part(&batch, part);
            for (size_t part = 0; part < started; part++)
                if (pthread_join(threads[part], NULL)) abort();
#endif
        } else
        read_batch_part(&batch, 0);
        for (size_t i = 0; i < batch.readers; i++) {
            if (batch.error[i]) {
                errno = batch.error[i];
                ok = false;
                break;
            }
        }
    }
    int saved = errno;
    free(request);
    errno = saved;
    return ok;
}

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static unsigned long long engram_time_calls[2], engram_time_tokens[2], engram_time_ns[2];
static void engram_time_report(void) {
    for (int k = 1; k >= 0; k--)
        ((void)0);
}
bool ds4_engram_read_batch(const ds4_engram_table *t, const uint32_t *rows, size_t tokens, size_t stride, float *out) {
    static int on = -1;
    if (on < 0) { const char *e = getenv("LLMS_DS4_ENGRAM_TIME"); on = e && *e && *e != '0'; if (on) {  atexit(engram_time_report); } }
    if (!on) return ds4_engram_read_batch_impl(t, rows, tokens, stride, out);
    struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a);
    const bool ok = ds4_engram_read_batch_impl(t, rows, tokens, stride, out);
    clock_gettime(CLOCK_MONOTONIC, &b);
    const int mainthread = pthread_main_np() ? 1 : 0; const unsigned long long ns = (unsigned long long)((b.tv_sec - a.tv_sec) * 1000000000LL + (b.tv_nsec - a.tv_nsec));
    __atomic_fetch_add(&engram_time_calls[mainthread], 1, __ATOMIC_RELAXED); __atomic_fetch_add(&engram_time_tokens[mainthread], tokens, __ATOMIC_RELAXED); __atomic_fetch_add(&engram_time_ns[mainthread], ns, __ATOMIC_RELAXED);
    if (tokens >= 32) ((void)0);
    return ok;
}

struct ds4_engram_prefetch {
    const ds4_engram_table *table;
    const uint32_t *rows;
    size_t tokens, stride;
    float *out;
    bool ok;
    int error;
#ifdef __APPLE__
    dispatch_group_t group;
#else
    pthread_t thread;
    bool threaded;
#endif
};

#ifndef __APPLE__
#endif

/* Page-cache warmer.  Sequential reads fill the kernel's cache with the table
 * once; the uncached row readers then hit it instead of the device.  Spread
 * prefill rows are the worst access pattern for external SSDs: a USB drive
 * served ~6K random rows/s over the 189 GiB span, ~12 s per 2K prefill, but
 * streams the whole span at ~1 GB/s.  Clean cached pages stay reclaimable, so
 * the warmer is a hint, never a reservation: it stops at memory pressure. */
enum { WARM_THREADS = 4 };
#define WARM_CHUNK ((uint64_t)8 << 20)

struct ds4_engram_warm {
    int fd;
    uint64_t begin, end, next;
    _Atomic bool stop;
    bool done, ok;
    double started, seconds;
    pthread_mutex_t lock;
    pthread_cond_t cond;
    unsigned running;
    pthread_t thread[WARM_THREADS];
    unsigned threads;
};

enum { TOKEN_READERS = 4 };

typedef struct {
    pthread_t thread;
    ds4_engram_reader *reader;
    unsigned index;
} engram_read_worker;

struct ds4_engram_reader {
    engram_read_worker workers[TOKEN_READERS];
    unsigned threads;
    pthread_mutex_t mutex;
    pthread_cond_t work, done;
    bool active, shutdown;
    uint64_t generation;
    unsigned completed[2];
    int errors[2];
    ds4_engram_table tables[2];
    uint32_t ids[2][DS4_ENGRAM_COLS];
    float *out;
};

bool ds4_engram_reader_start(ds4_engram_reader *r,
    const ds4_engram_table tables[2], const uint32_t ids[2][DS4_ENGRAM_COLS], float *out) {
    if (!r || !tables || !ids || !out) { errno = EINVAL; return false; }
    for (unsigned t = 0; t < 2; t++) {
        if (tables[t].fd < 0) { errno = EINVAL; return false; }
        for (unsigned col = 0; col < DS4_ENGRAM_COLS; col++)
            if (ids[t][col] >= tables[t].rows) { errno = EINVAL; return false; }
    }
    pthread_mutex_lock(&r->mutex);
    if (r->active || r->shutdown) {
        pthread_mutex_unlock(&r->mutex);
        errno = EBUSY;
        return false;
    }
    memcpy(r->tables, tables, sizeof(r->tables));
    memcpy(r->ids, ids, sizeof(r->ids));
    memset(r->errors, 0, sizeof(r->errors));
    r->out = out;
    memset(r->completed, 0, sizeof(r->completed));
    r->generation++;
    r->active = true;
    pthread_cond_broadcast(&r->work);
    pthread_mutex_unlock(&r->mutex);
    return true;
}

bool ds4_engram_reader_wait(ds4_engram_reader *r, unsigned table) {
    if (!r || table >= 2) { errno = EINVAL; return false; }
    pthread_mutex_lock(&r->mutex);
    if (!r->active && !r->completed[1]) {
        pthread_mutex_unlock(&r->mutex);
        errno = EINVAL;
        return false;
    }
    while (r->completed[table] < TOKEN_READERS) pthread_cond_wait(&r->done, &r->mutex);
    const int error = r->errors[table];
    pthread_mutex_unlock(&r->mutex);
    if (error) errno = error;
    return !error;
}

void ds4_engram_reader_free(ds4_engram_reader *r) {
    if (!r) return;
    pthread_mutex_lock(&r->mutex);
    r->shutdown = true;
    pthread_cond_broadcast(&r->work);
    pthread_mutex_unlock(&r->mutex);
    for (unsigned i = 0; i < r->threads; i++)
        if (pthread_join(r->workers[i].thread, NULL)) abort();
    pthread_cond_destroy(&r->done);
    pthread_cond_destroy(&r->work);
    pthread_mutex_destroy(&r->mutex);
    free(r);
}
