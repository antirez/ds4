#ifndef DS4_URING_H
#define DS4_URING_H

/* Single owner, one bounded group at a time. Never use SQPOLL: the return
 * value of enter tells us exactly how many buffers the kernel owns. */
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#if defined(__linux__) && defined(__has_include)
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <poll.h>
#if defined(SYS_io_uring_setup) && defined(SYS_io_uring_enter) && defined(IORING_FEAT_FAST_POLL)
#define DS4_HAVE_URING 1
#endif
#endif
#endif

enum { DS4_URING_MAX = 16 };

typedef struct {
    void *buf;
    uint64_t offset;
    unsigned bytes;
} ds4_uring_read;

typedef struct {
    unsigned depth;
#ifdef DS4_HAVE_URING
    int fd;
    struct io_uring_params p;
    char *ring;
    struct io_uring_sqe *sqes;
    size_t ring_bytes, sqe_bytes;
#endif
} ds4_uring;

static inline void ds4_uring_close(ds4_uring *q) {
#ifdef DS4_HAVE_URING
    if (q->depth) {
        if (q->sqes != MAP_FAILED) munmap(q->sqes, q->sqe_bytes);
        if (q->ring != MAP_FAILED) munmap(q->ring, q->ring_bytes);
        close(q->fd);
    }
#endif
    memset(q, 0, sizeof(*q));
}

static inline bool ds4_uring_open(ds4_uring *q, unsigned depth) {
    if (!depth || depth > DS4_URING_MAX || q->depth) return false;
#ifdef DS4_HAVE_URING
    struct io_uring_params *p = &q->p;
    memset(p, 0, sizeof(*p));
    int fd = syscall(SYS_io_uring_setup, depth, p);
    if (fd < 0) return false;
    if (!(p->features & IORING_FEAT_SINGLE_MMAP)) {
        close(fd);
        return false;
    }
    q->fd = fd;
    q->depth = depth;
    size_t sq = p->sq_off.array + p->sq_entries * sizeof(unsigned);
    size_t cq = p->cq_off.cqes + p->cq_entries * sizeof(struct io_uring_cqe);
    q->ring_bytes = sq > cq ? sq : cq;
    q->sqe_bytes = p->sq_entries * sizeof(*q->sqes);
    q->ring = (char *)mmap(NULL, q->ring_bytes, PROT_READ | PROT_WRITE,
                           MAP_SHARED, fd, IORING_OFF_SQ_RING);
    q->sqes = (struct io_uring_sqe *)mmap(NULL, q->sqe_bytes, PROT_READ | PROT_WRITE,
                                         MAP_SHARED, fd, IORING_OFF_SQES);
    if (q->ring == MAP_FAILED || q->sqes == MAP_FAILED) {
        ds4_uring_close(q);
        return false;
    }
    return true;
#else
    return false;
#endif
}

/* The previous group is drained, so the entire submission ring is free.
 * On a short submission, drain the accepted prefix before closing the
 * ring and retrying remaining reads synchronously. */
static inline unsigned ds4_uring_submit(ds4_uring *q, int fd,
                                         const ds4_uring_read *reads, unsigned count) {
    if (!count || count > q->depth) return 0;
#ifdef DS4_HAVE_URING
    const struct io_sqring_offsets *s = &q->p.sq_off;
    unsigned *tail = (unsigned *)(q->ring + s->tail);
    unsigned *index = (unsigned *)(q->ring + s->array);
    unsigned pos = __atomic_load_n(tail, __ATOMIC_RELAXED);
    for (unsigned i = 0; i < count; i++) {
        unsigned slot = (pos + i) & (q->p.sq_entries - 1);
        struct io_uring_sqe *entry = &q->sqes[slot];
        memset(entry, 0, sizeof(*entry));
        entry->opcode = IORING_OP_READ;
        entry->fd = fd;
        entry->off = reads[i].offset;
        entry->addr = (uintptr_t)reads[i].buf;
        entry->len = reads[i].bytes;
        entry->user_data = i;
        index[slot] = slot;
    }
    __atomic_store_n(tail, pos + count, __ATOMIC_RELEASE);
    long n;
    do n = syscall(SYS_io_uring_enter, q->fd, count, 0, 0, NULL, 0);
    while (n < 0 && errno == EINTR);
    return n > 0 ? (unsigned)n : 0;
#else
    (void)fd; (void)reads;
    return 0;
#endif
}

/* Call exactly once per accepted read. The kernel may complete them in
 * any order. Never return a buffer to its caller before its CQE arrives. */
static inline unsigned ds4_uring_wait(ds4_uring *q, int *result) {
#ifdef DS4_HAVE_URING
    const struct io_cqring_offsets *c = &q->p.cq_off;
    unsigned *head = (unsigned *)(q->ring + c->head);
    unsigned *tail = (unsigned *)(q->ring + c->tail);
    unsigned pos = __atomic_load_n(head, __ATOMIC_RELAXED);
    while (pos == __atomic_load_n(tail, __ATOMIC_ACQUIRE)) {
        if (syscall(SYS_io_uring_enter, q->fd, 0, 1, IORING_ENTER_GETEVENTS, NULL, 0) < 0 &&
            errno != EINTR) {
            /* The read was accepted. Poll the ring rather than abandoning
             * live buffers if the wait syscall is unavailable. */
            struct pollfd pfd = {q->fd, POLLIN, 0};
            (void)poll(&pfd, 1, 10);
        }
    }
    struct io_uring_cqe *entries = (struct io_uring_cqe *)(q->ring + c->cqes);
    const struct io_uring_cqe *entry = &entries[pos & (q->p.cq_entries - 1)];
    unsigned id = (unsigned)entry->user_data;
    *result = entry->res;
    __atomic_store_n(head, pos + 1, __ATOMIC_RELEASE);
    return id;
#else
    (void)q;
    *result = -1;
    return 0;
#endif
}
#endif
