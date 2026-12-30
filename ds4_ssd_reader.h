#ifndef DS4_SSD_READER_H
#define DS4_SSD_READER_H

#include "ds4_uring.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

/* The synchronous path and a short io_uring completion must retry the
 * same payload. EOF is an error, never a partially valid expert. */
static inline bool ds4_ssd_pread_exact(int fd, void *buf, uint64_t bytes, uint64_t offset) {
    uint64_t done = 0;
    while (done < bytes) {
        const size_t count = bytes - done > SSIZE_MAX ? SSIZE_MAX : (size_t)(bytes - done);
        const ssize_t n = pread(fd, (char *)buf + done, count, (off_t)(offset + done));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) {
            if (!n) errno = EIO;
            return false;
        }
        done += (uint64_t)n;
    }
    return true;
}

/* One owner submits a bounded group into caller-owned buffers. Only the
 * payload is passed to the consumer, including on a buffered retry. */
typedef struct {
    ds4_uring queue;
    ds4_uring_read reads[DS4_URING_MAX];
    unsigned skip[DS4_URING_MAX], payload[DS4_URING_MAX];
    unsigned count, peak;
    uint64_t groups, completed, bytes, retries;
} ds4_ssd_reader;

typedef bool (*ds4_ssd_consume)(void *, unsigned, char *, unsigned, bool);

static inline void ds4_ssd_reader_open(ds4_ssd_reader *r, const char *backend,
                                       const char *env, bool eligible) {
    if (!env || !*env || !strcmp(env, "0")) return;
    char *end;
    unsigned long depth = strtoul(env, &end, 10);
    if (*end || !depth || depth > DS4_URING_MAX || !eligible ||
        !ds4_uring_open(&r->queue, (unsigned)depth)) {
        fprintf(stderr, "ds4: %s io_uring unavailable or ineligible, using pread\n", backend);
        return;
    }
    fprintf(stderr, "ds4: %s SSD io_uring depth %lu\n", backend, depth);
}

static inline void ds4_ssd_reader_close(ds4_ssd_reader *r, const char *backend) {
    if (r->groups && (getenv("DS4_SSD_PROFILE") || getenv("DS4_SSD_RAM_PROFILE"))) {
        fprintf(stderr, "ds4: %s io_uring groups=%llu reads=%llu bytes=%llu peak=%u retries=%llu\n",
                backend, (unsigned long long)r->groups, (unsigned long long)r->completed,
                (unsigned long long)r->bytes, r->peak, (unsigned long long)r->retries);
    }
    ds4_uring_close(&r->queue);
    memset(r, 0, sizeof(*r));
}

static inline bool ds4_ssd_reader_add(ds4_ssd_reader *r, void *buf, uint64_t capacity,
                                      uint64_t offset, uint64_t bytes, uint64_t align,
                                      uint64_t file_size) {
    if (!buf || !bytes || bytes > INT_MAX || align <= 1 || align > INT_MAX ||
        r->count >= r->queue.depth || offset > file_size) return false;
    const uint64_t pad = offset % align;
    const uint64_t size = (pad + bytes + align - 1) / align * align;
    if (size > INT_MAX || size > capacity || size > file_size - (offset - pad)) return false;
    const unsigned i = r->count++;
    r->reads[i].buf = buf;
    r->reads[i].offset = offset - pad;
    r->reads[i].bytes = (unsigned)size;
    r->skip[i] = (unsigned)pad;
    r->payload[i] = (unsigned)bytes;
    return true;
}

static inline bool ds4_ssd_reader_flush(ds4_ssd_reader *r, int fd, int direct_fd,
                                        ds4_ssd_consume consume, void *ctx) {
    if (!r->count) return true;
    const unsigned sent = ds4_uring_submit(&r->queue, direct_fd, r->reads, r->count);
    bool fallback = sent != r->count, ok = true;
    r->groups++;
    if (sent > r->peak) r->peak = sent;
    for (unsigned i = 0; i < r->count; i++) {
        int result = -1;
        const unsigned id = i < sent ? ds4_uring_wait(&r->queue, &result) : i;
        /* Even after a consumer failure every accepted read must drain. */
        if (!ok) continue;
        const ds4_uring_read *read = &r->reads[id];
        char *src = (char *)read->buf + r->skip[id];
        const bool direct = result == (int)read->bytes;
        if (direct) {
            r->completed++;
            r->bytes += read->bytes;
        } else {
            fallback = true;
            r->retries++;
            if (!ds4_ssd_pread_exact(fd, src, r->payload[id], read->offset + r->skip[id])) {
                fprintf(stderr, "ds4: SSD read retry failed: %s\n", strerror(errno));
                ok = false;
            }
        }
        if (ok) ok = consume(ctx, id, src, r->payload[id], direct);
    }
    r->count = 0;
    if (fallback) {
        ds4_uring_close(&r->queue);
        fprintf(stderr, "ds4: io_uring read incomplete, reverting to pread\n");
    }
    return ok;
}
#endif
