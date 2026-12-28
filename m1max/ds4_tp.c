/* Tensor-parallel transport and lockstep protocol. See ds4_tp.h.
 *
 * Wire notes: supported ranks are little-endian; the hello magic
 * doubles as a byte-order check.  The control socket is a plain blocking
 * TCP stream carrying framed commands. Gate traffic uses two-sided RDMA
 * send/recv (Thunderbolt UC on Metal, RoCE RC on Linux) or a separate
 * full-duplex TCP socket. */

#include "cut.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <netdb.h>
#include <stdarg.h>
#include <sys/uio.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <poll.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "ds4_tp.h"
#include "ds4_gpu.h"

#if (defined(__APPLE__) || defined(__linux__)) && defined(__has_include)
#if __has_include(<infiniband/verbs.h>)
#include <infiniband/verbs.h>
#include <dlfcn.h>
#define DS4_TP_HAVE_VERBS 1
#endif
#endif

#define DS4_TP_MAGIC UINT32_C(0x44533454) /* "DS4T" */
#define DS4_TP_BATCH_MAGIC UINT32_C(0x44533442) /* "DS4B" */

/* Leader -> worker command mailbox.  Command frames are written with RDMA
 * WRITE into a ring in the worker's slab and polled from host memory, so
 * the latency-critical ones (VERIFY, EVAL) skip the kernel TCP receive path.
 * A record holds a whole frame, or a marker saying the frame follows on the
 * TCP control channel (large payloads), so command order is the ring order.
 * Each record ends with its sequence number, written by a second RDMA WRITE
 * after the body; the RC queue pair places the two in order. */
#define DS4_TP_MBOX_SLOTS 64u
#define DS4_TP_MBOX_SLOT_BYTES 4096u
#define DS4_TP_MBOX_SEQ_OFF (DS4_TP_MBOX_SLOT_BYTES - 8u)
#define DS4_TP_MBOX_FRAME_TCP UINT32_C(0x4d424f58) /* "MBOX": frame is on TCP */
/* Spin this long waiting for a command before falling back to 1 ms polls. */
#define DS4_TP_MBOX_SPIN_MS 50u

typedef struct {
    uint32_t magic;
    uint32_t type;
    uint32_t bytes;
} ds4_tp_frame_header;

typedef struct {
    uint64_t slab_base;
    uint32_t rkey;
    uint32_t qpn;
    uint32_t psn;
    uint32_t mtu;
    uint16_t lid;
    uint8_t gid[16];
    uint8_t link_layer;
    uint8_t reliable;
    uint8_t mailbox;            /* offers the slab-tail command mailbox */
} ds4_tp_rdma_info;

/* TCP gate frames carry a small header so a desynchronized pair fails loudly
 * instead of silently mixing partials. */
typedef struct {
    uint32_t magic;
    uint16_t layer;
    uint16_t gate;
    uint64_t seq;
} ds4_tp_gate_header;

#ifdef DS4_TP_HAVE_VERBS
/* librdma is loaded at runtime so builds and machines without the RDMA
 * stack (or with it disabled) fall back to TCP with no link-time cost.
 * ibv_post_send()/ibv_poll_cq() are header inlines over context->ops, so
 * only the setup entry points need dlsym. */
typedef struct {
    void *handle;
    struct ibv_device **(*get_device_list)(int *);
    void (*free_device_list)(struct ibv_device **);
    const char *(*get_device_name)(struct ibv_device *);
    struct ibv_context *(*open_device)(struct ibv_device *);
    int (*close_device)(struct ibv_context *);
    int (*query_device)(struct ibv_context *, struct ibv_device_attr *);
    int (*query_port)(struct ibv_context *, uint8_t, struct ibv_port_attr *);
    int (*query_gid)(struct ibv_context *, uint8_t, int, union ibv_gid *);
    struct ibv_pd *(*alloc_pd)(struct ibv_context *);
    int (*dealloc_pd)(struct ibv_pd *);
    struct ibv_mr *(*reg_mr)(struct ibv_pd *, void *, size_t, int);
    int (*dereg_mr)(struct ibv_mr *);
    struct ibv_cq *(*create_cq)(struct ibv_context *, int, void *, struct ibv_comp_channel *, int);
    int (*destroy_cq)(struct ibv_cq *);
    struct ibv_qp *(*create_qp)(struct ibv_pd *, struct ibv_qp_init_attr *);
    int (*destroy_qp)(struct ibv_qp *);
    int (*modify_qp)(struct ibv_qp *, struct ibv_qp_attr *, int);
    int (*query_qp)(struct ibv_qp *, struct ibv_qp_attr *, int, struct ibv_qp_init_attr *);
} ds4_tp_verbs_api;

/* AppleThunderboltRDMA quirks (validated with scratchpad probes,
 * 2026-07-06): only UC queue pairs exist (RC/UD: ENOTSUP); RDMA WRITE work
 * requests are accepted but never execute, so the data plane is two-sided
 * SEND/RECV like Apple's own JACCL; messages above 16KB are not delivered;
 * RTR requires GRH addressing with the IPv4-mapped GID that appears only
 * once the Thunderbolt member interface has an IPv4 address of its own.
 * UC delivery is in-order and the gate sequence is globally deterministic
 * (a model-fixed number of gates per token). After any initial bulk prefill,
 * decode keeps a receive window posted by sequence number: recv for seq s
 * lands in the slab in-slot (s-1) % slots and its completion is the arrival
 * signal. The provider also reports CQEs for unsignaled sends: request and
 * account for every send, rather than treating one CQE as a completed chain. */
#define DS4_TP_RDMA_MAX_MSG 16384
#define DS4_TP_RDMA_RECV_WINDOW 16
#define DS4_TP_RDMA_BULK_SLOTS 64
#define DS4_TP_RDMA_BULK_WR_TAG (UINT64_C(1) << 63)
#define DS4_TP_RDMA_BLOCK_WR_TAG (UINT64_C(1) << 61)
#define DS4_TP_RDMA_MBOX_WR_TAG (UINT64_C(1) << 60)

typedef struct {
    ds4_tp_verbs_api api;
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_cq *cq;
    struct ibv_qp *qp;
    struct ibv_mr *mr;
    struct ibv_port_attr port;
    union ibv_gid gid;
    int gid_index;
    uint32_t max_inline;
    uint32_t max_msg;
    ds4_tp_rdma_info peer;
    uint32_t send_outstanding;  /* individual sends not yet reaped */
    uint64_t recv_done;         /* highest gate seq whose recv completed */
    uint64_t last_gate_seq;     /* last real decode receive consumed */
    bool recv_window_active;    /* decode recvs are queued ahead */
    int warm_failed;            /* last warm-up round failed (dead direction) */
    uint32_t setup_attempt;     /* queue pair recreations so far */
    pthread_mutex_t post_lock;
    bool post_lock_ready;
    uint32_t recv_depth;        /* queue pair receive depth actually granted */
    uint32_t send_depth;        /* queue pair send depth actually granted */
    struct ibv_sge *win_sge;    /* window work request arrays (recv_depth) */
    struct ibv_recv_wr *win_rwr;
    struct ibv_send_wr *win_swr;
    /* Verify-block window (speculative decoding): one batch gate per layer,
     * receives posted a layer ahead of every send, no per-gate control
     * traffic (see ds4_tp_batch_block_begin). */
    bool block_active;
    uint32_t block_rows;
    uint32_t block_layers;
    uint32_t block_posted;      /* layers whose receives are posted */
    uint64_t block_recv_done;   /* row messages received in this block */
    /* Command mailbox and begin records (both peers offered them). */
    bool mbox_active;
    uint64_t mbox_sent;         /* leader: records written */
    uint64_t mbox_consumed;     /* worker: records taken */
    uint64_t mbox_acked;        /* worker: last credit written back */
    uint64_t begin_count;       /* verify blocks begun (both ranks) */
    uint64_t xchg_count;        /* small exchanges (both ranks) */
} ds4_tp_rdma;
#endif

struct ds4_tp {
    ds4_tp_options opt;
    int rank;                   /* 0 leader, 1 worker */
    int control_fd;
    int data_fd;                /* TCP fallback, headers, and verify gates */
    bool rdma_active;
    uint32_t peer_ctx;
    uint32_t n_layer;
    uint32_t n_embd;
    uint64_t vec_bytes;
    uint32_t n_slots;
    /* Decode gate schedule (see ds4_tp_identity). */
    uint32_t gate_slot_start;
    uint32_t gate_slot_step;
    uint32_t gates_per_token;
    uint64_t gate_slot_mask[DS4_TP_GATE_MASK_WORDS];
    uint8_t *slab;
    uint64_t slab_bytes;
    /* Slab regions, see ds4_tp.h layout comment. */
    uint64_t out_off;
    uint64_t in_off;
    uint64_t in_flags_off;
    uint64_t token_off;
    uint64_t out_flags_off;     /* local staging for RDMA flag writes */
    uint64_t gpu_flags_off;     /* GPU-written gate-ready flags (u32/slot) */
    uint64_t batch_out_off;     /* [layer][row] verify-block local partials */
    uint64_t batch_in_off;      /* [layer][row] verify-block peer partials */
    uint64_t mbox_in_off;       /* command ring written by the leader */
    uint64_t mbox_out_off;      /* local staging for outgoing records */
    uint64_t begin_in_off;      /* peer begin records (2 parity slots) */
    uint64_t begin_out_off;     /* local staging for begin records */
    uint64_t credit_in_off;     /* worker's consumed count (on the leader) */
    uint64_t credit_out_off;    /* local staging for the credit word */
    uint64_t xchg_in_off;       /* peer small-exchange records (2 parity) */
    uint64_t xchg_out_off;      /* local staging for them */
    uint64_t head_row_in_off;   /* leader: the worker's head row */
    uint64_t head_row_out_off;  /* worker: staging of its head row */
    uint64_t timeout_sec;
    uint64_t gate_timeout_ms;
    atomic_bool failed;
    uint64_t sync_checkpoint_seq;
#ifdef DS4_TP_HAVE_VERBS
    ds4_tp_rdma rdma;
#endif
};

#ifdef DS4_TP_HAVE_VERBS
static uint32_t tp_rdma_max_msg(const ds4_tp *tp) {
    return tp->rdma.max_msg ? tp->rdma.max_msg : DS4_TP_RDMA_MAX_MSG;
}
#endif

/* ------------------------------------------------------------------------
 * Small socket helpers (same conventions as ds4_distributed.c).
 * --------------------------------------------------------------------- */

static double tp_now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static void tp_set_err(char *err, size_t errlen, const char *fmt, ...) {
    if (!err || !errlen) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

static int tp_write_full(int fd, const void *buf, size_t len) {
    const char *p = buf;
    while (len) {
#ifdef MSG_NOSIGNAL
        ssize_t w = send(fd, p, len, MSG_NOSIGNAL);
#else
        ssize_t w = send(fd, p, len, 0);
#endif
        if (w < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (w == 0) return 0;
        p += w;
        len -= (size_t)w;
    }
    return 1;
}

static int tp_read_full(int fd, void *buf, size_t len) {
    char *p = buf;
    while (len) {
        ssize_t r = read(fd, p, len);
        if (r < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (r == 0) return 0;
        p += r;
        len -= (size_t)r;
    }
    return 1;
}

static void tp_iov_advance(struct msghdr *msg, size_t bytes) { CUT(365); }

/* Keep both directions moving even if the kernel clamps the socket buffers. */
static int tp_tcp_exchange_io(ds4_tp *tp, ds4_tp_gate_header *header,
                              ds4_tp_gate_header *peer_header,
                              const void *out, void *in, size_t bytes) {
    struct iovec tx[] = {{header, sizeof(*header)}, {(void *)out, bytes}};
    struct iovec rx[] = {{peer_header, sizeof(*peer_header)}, {in, bytes}};
    struct msghdr send_msg = {.msg_iov = tx + !header, .msg_iovlen = header ? 2 : 1};
    struct msghdr recv_msg = {.msg_iov = rx + !header, .msg_iovlen = header ? 2 : 1};
    const double timeout = tp->gate_timeout_ms / 1000.0;
    double deadline = tp_now_sec() + timeout;
    while (send_msg.msg_iovlen || recv_msg.msg_iovlen) {
        int progress = 0;
        if (send_msg.msg_iovlen) {
            int flags = MSG_DONTWAIT;
#ifdef MSG_NOSIGNAL
            flags |= MSG_NOSIGNAL;
#endif
            ssize_t n = sendmsg(tp->data_fd, &send_msg, flags);
            if (n > 0) { tp_iov_advance(&send_msg, (size_t)n); progress = 1; }
            else if (n == 0) { errno = EPIPE; return 0; }
            else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return 0;
        }
        if (recv_msg.msg_iovlen) {
            ssize_t n = recvmsg(tp->data_fd, &recv_msg, MSG_DONTWAIT);
            if (n > 0) { tp_iov_advance(&recv_msg, (size_t)n); progress = 1; }
            else if (n == 0) { errno = ECONNRESET; return 0; }
            else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return 0;
        }
        if (progress) { deadline = tp_now_sec() + timeout; continue; }
        const double remaining_ms = (deadline - tp_now_sec()) * 1000.0;
        if (remaining_ms <= 0.0) { errno = ETIMEDOUT; return 0; }
        struct pollfd pfd = {.fd = tp->data_fd,
            .events = (send_msg.msg_iovlen ? POLLOUT : 0) |
                      (recv_msg.msg_iovlen ? POLLIN : 0)};
        int wait_ms = remaining_ms >= INT_MAX ? INT_MAX : (int)remaining_ms + 1;
        if (poll(&pfd, 1, wait_ms) < 0 && errno != EINTR) return 0;
        if (pfd.revents & POLLNVAL) { errno = EBADF; return 0; }
    }
    return 1;
}

static int tp_tcp_exchange(ds4_tp *tp, ds4_tp_gate_header *header,
                           ds4_tp_gate_header *peer_header,
                           const void *out, void *in, size_t bytes) {
    /* Darwin sendmsg can block despite MSG_DONTWAIT. The data socket has
     * one exchange owner; restore its mode before blocking header I/O. */
    const int flags = fcntl(tp->data_fd, F_GETFL);
    if (flags < 0) return 0;
    const bool changed = !(flags & O_NONBLOCK);
    if (changed && fcntl(tp->data_fd, F_SETFL, flags | O_NONBLOCK) < 0) return 0;
    const int ok = tp_tcp_exchange_io(tp, header, peer_header, out, in, bytes);
    const int saved_errno = errno;
    if (changed && fcntl(tp->data_fd, F_SETFL, flags) < 0) return 0;
    errno = saved_errno;
    return ok;
}

#ifdef DS4_TP_HAVE_VERBS
/* UC queue pairs do not report a dead remote reliably.  The control socket
 * does, so sample it while polling an RDMA completion and abort before the
 * Metal command-buffer watchdog fires. */
static int tp_peer_closed(const ds4_tp *tp) {
    char byte;
    const ssize_t n = recv(tp->control_fd, &byte, 1,
                           MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return 1;
    if (n > 0) return 0;
    return errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR;
}
#endif

static int tp_send_frame(int fd, uint32_t type, const void *payload, uint32_t bytes) {
    ds4_tp_frame_header h = { DS4_TP_MAGIC, type, bytes };
    if (!tp_write_full(fd, &h, sizeof(h))) return 0;
    if (bytes && !tp_write_full(fd, payload, bytes)) return 0;
    return 1;
}

#ifdef DS4_TP_HAVE_VERBS
static int tp_mbox_active(const ds4_tp *tp);
static int tp_mbox_put(ds4_tp *tp, uint32_t type, const void *payload, uint32_t bytes);
#endif

/* Leader -> worker frames consumed by the worker's command loop.  With the
 * RDMA mailbox a frame that fits travels in the ring; a larger one sends a
 * ring marker and then the frame on the TCP control channel, so the worker
 * still takes commands strictly in order. */
static int tp_send_command(ds4_tp *tp, uint32_t type, const void *payload, uint32_t bytes) {
    if (!tp || ds4_tp_failed(tp)) return 0;
    int ok;
#ifdef DS4_TP_HAVE_VERBS
    if (tp_mbox_active(tp)) {
        if (bytes <= DS4_TP_MBOX_SEQ_OFF - sizeof(ds4_tp_frame_header))
            ok = tp_mbox_put(tp, type, payload, bytes);
        else
            ok = tp_mbox_put(tp, DS4_TP_MBOX_FRAME_TCP, NULL, 0) &&
                 tp_send_frame(tp->control_fd, type, payload, bytes);
    } else
#endif
        ok = tp_send_frame(tp->control_fd, type, payload, bytes);
    if (!ok) ds4_tp_mark_failed(tp);
    return ok;
}

static int tp_read_frame_header(int fd, uint32_t *type, uint32_t *bytes) {
    ds4_tp_frame_header h;
    if (!tp_read_full(fd, &h, sizeof(h))) return 0;
    if (h.magic != DS4_TP_MAGIC) return 0;
    *type = h.type;
    *bytes = h.bytes;
    return 1;
}

/* ------------------------------------------------------------------------
 * RDMA path.
 * --------------------------------------------------------------------- */

#ifdef DS4_TP_HAVE_VERBS

static enum ibv_qp_type tp_rdma_qp_type(void) { CUT(865); }
static const char *tp_wc_status_str(int status);

/* ibv_wc_status_str lives in librdma; resolve lazily to keep the dlopen-only
 * linkage discipline. */
static const char *tp_wc_status_str(int status) {
    static char buf[32];
    snprintf(buf, sizeof(buf), "wc status %d", status);
    return buf;
}

/* Reap completions: send CQEs free send-queue slots, recv CQEs advance the
 * arrival watermark (UC is in-order, so gate seq recv completions arrive
 * monotonically).  Returns 0 on any completion error. */
static int tp_rdma_drain_cq(ds4_tp *tp) {
    ds4_tp_rdma *r = &tp->rdma;
    struct ibv_wc wc[16];
    int n = ibv_poll_cq(r->cq, 16, wc);
    if (n < 0) return 0;
    for (int i = 0; i < n; i++) {
        if (wc[i].status != IBV_WC_SUCCESS) {
            fprintf(stderr, "ds4-tp: rdma completion error: %s (wr_id %llu)\n",
                    tp_wc_status_str(wc[i].status),
                    (unsigned long long)wc[i].wr_id);
            return 0;
        }
        if (wc[i].opcode & IBV_WC_RECV) {
            if (wc[i].wr_id & DS4_TP_RDMA_BLOCK_WR_TAG) {
                if (wc[i].byte_len == 0) {
                    fprintf(stderr, "ds4-tp: rdma verify-block receive of 0 bytes\n");
                    return 0;
                }
                r->block_recv_done++;
            } else if (wc[i].wr_id > r->recv_done) {
                r->recv_done = wc[i].wr_id;
            }
        } else if (r->send_outstanding > 0) {
            r->send_outstanding--;
        }
    }
    return 1;
}

static int tp_mbox_active(const ds4_tp *tp) {
    return tp->rdma_active && tp->rdma.mbox_active;
}

static uint64_t tp_slab_load_u64(const ds4_tp *tp, uint64_t off) {
    return __atomic_load_n((const uint64_t *)(const void *)(tp->slab + off), __ATOMIC_ACQUIRE);
}

/* Send-queue room for mailbox writes: at most this many signaled requests
 * outstanding (every request the mailbox posts is signaled and counted). */
static uint32_t tp_mbox_send_limit(const ds4_tp_rdma *r) {
    const uint32_t depth = r->send_depth ? r->send_depth : 256u;
    return depth / 2u < 64u ? depth / 2u : 64u;
}

/* RDMA WRITE of [local_off, +body) to the same-sized region at remote_off in
 * the peer slab, then of the 8-byte sequence word.  RC executes them in
 * order, so a poller that sees the sequence also sees the body.  Both
 * requests are signaled so send_outstanding counts send-queue occupancy
 * exactly; before posting, completions are drained (bounded by the gate
 * timeout) until the requests fit under tp_mbox_send_limit(). */
static int tp_rdma_write_record(ds4_tp *tp, uint64_t local_off, uint64_t remote_off,
                                uint32_t body, uint64_t seq_local_off,
                                uint64_t seq_remote_off) {
    ds4_tp_rdma *r = &tp->rdma;
    struct ibv_sge sge[2];
    struct ibv_send_wr wr[2];
    memset(wr, 0, sizeof(wr));
    uint32_t n = 0;
    if (body) {
        sge[n] = (struct ibv_sge) {
            .addr = (uintptr_t)(tp->slab + local_off), .length = body, .lkey = r->mr->lkey,
        };
        wr[n].wr_id = DS4_TP_RDMA_MBOX_WR_TAG;
        wr[n].sg_list = &sge[n];
        wr[n].num_sge = 1;
        wr[n].opcode = IBV_WR_RDMA_WRITE;
        wr[n].send_flags = IBV_SEND_SIGNALED;
        wr[n].wr.rdma.remote_addr = r->peer.slab_base + remote_off;
        wr[n].wr.rdma.rkey = r->peer.rkey;
        n++;
    }
    sge[n] = (struct ibv_sge) {
        .addr = (uintptr_t)(tp->slab + seq_local_off), .length = 8, .lkey = r->mr->lkey,
    };
    wr[n].wr_id = DS4_TP_RDMA_MBOX_WR_TAG;
    wr[n].sg_list = &sge[n];
    wr[n].num_sge = 1;
    wr[n].opcode = IBV_WR_RDMA_WRITE;
    wr[n].send_flags = IBV_SEND_SIGNALED;
    wr[n].wr.rdma.remote_addr = r->peer.slab_base + seq_remote_off;
    wr[n].wr.rdma.rkey = r->peer.rkey;
    if (n) wr[0].next = &wr[1];
    n++;
    /* The staged record and sequence were written by this CPU; make them
     * visible before the device reads them. */
    __atomic_thread_fence(__ATOMIC_RELEASE);
    const uint32_t limit = tp_mbox_send_limit(r);
    const double deadline = tp_now_sec() + (double)tp->gate_timeout_ms / 1000.0;
    pthread_mutex_lock(&r->post_lock);
    int ok = 1;
    while (ok && r->send_outstanding + n > limit) {
        ok = tp_rdma_drain_cq(tp);
        if (ok && r->send_outstanding + n > limit && tp_now_sec() > deadline) {
            fprintf(stderr, "ds4-tp: rdma mailbox: %u sends still pending\n",
                    r->send_outstanding);
            ok = 0;
        }
    }
    struct ibv_send_wr *bad = NULL;
    const int rc = ok ? ibv_post_send(r->qp, wr, &bad) : -1;
    if (rc == 0) r->send_outstanding += n;
    pthread_mutex_unlock(&r->post_lock);
    if (rc != 0) {
        fprintf(stderr, "ds4-tp: rdma mailbox write failed: %s\n",
                rc > 0 ? strerror(rc) : "send queue did not drain");
        return 0;
    }
    return 1;
}

/* Waits until the slab word at off reaches want.  It spins first; with
 * timeout_ms == 0 (the worker's idle command wait) it waits forever, napping
 * in 1 ms polls of the control socket once DS4_TP_MBOX_SPIN_MS has passed.
 * Every wait checks for a failed context and a closed peer. */
static int tp_slab_wait_u64(ds4_tp *tp, uint64_t off, uint64_t want,
                            uint64_t timeout_ms, const char *what) {
    const double t0 = tp_now_sec();
    bool nap = false;
    for (uint32_t spins = 1; tp_slab_load_u64(tp, off) < want; spins++) {
        if (!nap && (spins & 0x3fffu) != 0) {
            __asm__ __volatile__("yield");
            continue;
        }
        if (ds4_tp_failed(tp)) {
            fprintf(stderr, "ds4-tp: failed while waiting for %s\n", what);
            return 0;
        }
        if (tp_peer_closed(tp)) {
            /* The peer's last record can land together with its FIN. */
            if (tp_slab_load_u64(tp, off) >= want) return 1;
            fprintf(stderr, "ds4-tp: peer closed while waiting for %s\n", what);
            return 0;
        }
        const double waited_ms = (tp_now_sec() - t0) * 1000.0;
        if (timeout_ms != 0 && waited_ms > (double)timeout_ms) {
            fprintf(stderr, "ds4-tp: timeout waiting for %s\n", what);
            return 0;
        }
        if (timeout_ms == 0 && waited_ms > (double)DS4_TP_MBOX_SPIN_MS) nap = true;
        if (nap) {
            struct pollfd pfd = { .fd = tp->control_fd, .events = POLLIN };
            (void)poll(&pfd, 1, 1);
        }
    }
    return 1;
}

/* Leader: append one record to the worker's command ring. */
static int tp_mbox_put(ds4_tp *tp, uint32_t type, const void *payload, uint32_t bytes) {
    ds4_tp_rdma *r = &tp->rdma;
    if (bytes > DS4_TP_MBOX_SEQ_OFF - sizeof(ds4_tp_frame_header)) return 0;
    const uint64_t seq = r->mbox_sent + 1u;
    /* The worker returns credits every DS4_TP_MBOX_ACK_EVERY records. */
    if (seq > DS4_TP_MBOX_SLOTS &&
        !tp_slab_wait_u64(tp, tp->credit_in_off, seq - DS4_TP_MBOX_SLOTS,
                          tp->timeout_sec * 1000u, "command mailbox credit")) return 0;
    const uint64_t off = ((seq - 1u) % DS4_TP_MBOX_SLOTS) * DS4_TP_MBOX_SLOT_BYTES;
    uint8_t *rec = tp->slab + tp->mbox_out_off + off;
    const ds4_tp_frame_header h = { DS4_TP_MAGIC, type, bytes };
    memcpy(rec, &h, sizeof(h));
    if (bytes) memcpy(rec + sizeof(h), payload, bytes);
    memcpy(rec + DS4_TP_MBOX_SEQ_OFF, &seq, sizeof(seq));
    if (!tp_rdma_write_record(tp, tp->mbox_out_off + off, tp->mbox_in_off + off,
                              (uint32_t)(sizeof(h) + bytes),
                              tp->mbox_out_off + off + DS4_TP_MBOX_SEQ_OFF,
                              tp->mbox_in_off + off + DS4_TP_MBOX_SEQ_OFF)) return 0;
    r->mbox_sent = seq;
    return 1;
}

/* Verify-block begin: each rank writes its shape record into the peer's
 * parity slot (after posting its layer-0 receives) and spins on its own. */
static int tp_begin_exchange(ds4_tp *tp, const uint32_t mine[4], uint32_t peer[4]) { CUT(1576); }

static int tp_rdma_big_gate_capable(const ds4_tp *tp) {
    const uint64_t stage_bytes =
        (uint64_t)DS4_TP_RDMA_BULK_SLOTS * DS4_TP_RDMA_MAX_MSG;
    const uint64_t batch_region_bytes =
        (uint64_t)tp->n_layer * DS4_TP_BATCH_MAX_ROWS * tp->vec_bytes;
    return tp->rdma.qp && tp->rdma.mr && batch_region_bytes >= stage_bytes;
}

/* Decode keeps a lookahead window of receives on the latency QP. Before a
 * later prompt can reuse that QP for bulk rows, consume those receives with
 * dummy sends on both ranks. The TCP big-gate header exchange is the barrier
 * that guarantees both sides have reached this transition. */
static int tp_rdma_drain_decode_window(ds4_tp *tp) {
    ds4_tp_rdma *r = &tp->rdma;
    if (!r->recv_window_active) return 1;

    const uint32_t chunks_per_gate =
        (uint32_t)((tp->vec_bytes + tp_rdma_max_msg(tp) - 1u) /
                   tp_rdma_max_msg(tp));
    const uint32_t nwr = DS4_TP_RDMA_RECV_WINDOW * chunks_per_gate;
    struct ibv_sge sge[DS4_TP_RDMA_RECV_WINDOW * 2u];
    struct ibv_send_wr wr[DS4_TP_RDMA_RECV_WINDOW * 2u];
    memset(wr, 0, sizeof(wr));
    uint8_t *scratch = tp->slab + tp->batch_out_off;
    uint32_t wi = 0;
    for (uint32_t gate = 0; gate < DS4_TP_RDMA_RECV_WINDOW; gate++) {
        for (uint64_t off = 0; off < tp->vec_bytes; ) {
            const uint64_t len = tp->vec_bytes - off > tp_rdma_max_msg(tp) ?
                tp_rdma_max_msg(tp) : tp->vec_bytes - off;
            sge[wi] = (struct ibv_sge) {
                .addr = (uintptr_t)(scratch + off),
                .length = (uint32_t)len,
                .lkey = r->mr->lkey,
            };
            wr[wi].wr_id = DS4_TP_RDMA_BULK_WR_TAG | ((uint64_t)wi + 1u);
            wr[wi].sg_list = &sge[wi];
            wr[wi].num_sge = 1;
            wr[wi].opcode = IBV_WR_SEND;
            wr[wi].send_flags = IBV_SEND_SIGNALED;
            if (wi > 0) wr[wi - 1u].next = &wr[wi];
            wi++;
            off += len;
        }
    }

    pthread_mutex_lock(&r->post_lock);
    struct ibv_send_wr *bad = NULL;
    if (ibv_post_send(r->qp, wr, &bad) != 0) {
        fprintf(stderr, "ds4-tp: rdma receive-window drain post failed: %s\n",
                strerror(errno));
        pthread_mutex_unlock(&r->post_lock);
        return 0;
    }

    uint32_t recv_done = 0;
    uint32_t send_done = 0;
    const double deadline =
        tp_now_sec() + (double)tp->gate_timeout_ms / 1000.0;
    uint32_t peer_poll = 0;
    while (recv_done < nwr || send_done < nwr || r->send_outstanding) {
        struct ibv_wc wc[DS4_TP_RDMA_RECV_WINDOW * 2u + 1u];
        int n = ibv_poll_cq(r->cq,
                           (int)(DS4_TP_RDMA_RECV_WINDOW * 2u + 1u), wc);
        if (n < 0) {
            pthread_mutex_unlock(&r->post_lock);
            return 0;
        }
        for (int i = 0; i < n; i++) {
            if (wc[i].status != IBV_WC_SUCCESS) {
                fprintf(stderr, "ds4-tp: rdma receive-window drain: %s\n",
                        tp_wc_status_str(wc[i].status));
                pthread_mutex_unlock(&r->post_lock);
                return 0;
            }
            if (wc[i].opcode & IBV_WC_RECV) {
                recv_done++;
            } else if (wc[i].wr_id & DS4_TP_RDMA_BULK_WR_TAG) {
                send_done++;
            } else if (r->send_outstanding > 0) {
                r->send_outstanding--;
            }
        }
        if ((peer_poll++ & 0x3fffu) == 0 && tp_peer_closed(tp)) {
            fprintf(stderr,
                    "ds4-tp: peer disconnected while draining RDMA receives\n");
            pthread_mutex_unlock(&r->post_lock);
            return 0;
        }
        if (tp_now_sec() > deadline) {
            fprintf(stderr,
                    "ds4-tp: timeout draining RDMA receive window (%u/%u)\n",
                    recv_done, nwr);
            pthread_mutex_unlock(&r->post_lock);
            return 0;
        }
    }
    r->recv_done = r->last_gate_seq;
    r->recv_window_active = false;
    pthread_mutex_unlock(&r->post_lock);
    return 1;
}

static void tp_rdma_close(ds4_tp *tp) {
    ds4_tp_rdma *r = &tp->rdma;
    free(r->win_sge); free(r->win_rwr); free(r->win_swr);
    r->win_sge = NULL; r->win_rwr = NULL; r->win_swr = NULL;
    if (r->qp) r->api.destroy_qp(r->qp);
    if (r->mr) r->api.dereg_mr(r->mr);
    if (r->cq) r->api.destroy_cq(r->cq);
    if (r->pd) r->api.dealloc_pd(r->pd);
    if (r->ctx) r->api.close_device(r->ctx);
    if (r->post_lock_ready) pthread_mutex_destroy(&r->post_lock);
    if (r->api.handle) dlclose(r->api.handle);
    r->api.handle = NULL;
    r->post_lock_ready = false;
    r->qp = NULL; r->mr = NULL; r->cq = NULL; r->pd = NULL; r->ctx = NULL;
}

#endif /* DS4_TP_HAVE_VERBS */

void ds4_tp_detach_slab(ds4_tp *tp) {
    if (!tp) return;
#ifdef DS4_TP_HAVE_VERBS
    tp_rdma_close(tp);
#endif
    tp->slab = NULL;
    tp->rdma_active = false;
    ds4_tp_mark_failed(tp);
}
#ifndef DS4_TP_HAVE_VERBS

#endif
bool ds4_tp_failed(const ds4_tp *tp) {
    return tp && atomic_load_explicit(&tp->failed, memory_order_acquire);
}
void ds4_tp_mark_failed(ds4_tp *tp) {
    if (tp) atomic_store_explicit(&tp->failed, true, memory_order_release);
}

int ds4_tp_batch_block_begin_gates(ds4_tp *tp, uint32_t rows, uint32_t n_layers,
                                  uint32_t *gates_per_layer) {
    if (!tp || ds4_tp_failed(tp) || !gates_per_layer || *gates_per_layer < 1 ||
        *gates_per_layer > DS4_TP_BATCH_GATES_PER_LAYER ||
        rows == 0 || rows > DS4_TP_BATCH_MAX_ROWS || n_layers == 0 ||
        n_layers > tp->n_layer || n_layers > UINT16_MAX / DS4_TP_BATCH_GATES_PER_LAYER)
        return 0;
#ifdef DS4_TP_HAVE_VERBS
    ds4_tp_rdma *r = &tp->rdma;
    if (r->block_active ||
        (tp->rdma_active && !tp_rdma_drain_decode_window(tp))) {
        ds4_tp_mark_failed(tp);
        return 0;
    }
    const bool window = tp->rdma_active && tp_rdma_big_gate_capable(tp) &&
                        !getenv("DS4_TP_DISABLE_VERIFY_WINDOW");
    if (window) { CUT(2518); }
#endif
    /* Posting slot zero does not depend on the selected gate count. This
     * exchange both agrees the graph and proves the peer's receive is ready. */
    const uint32_t mine[4] = {DS4_TP_BATCH_MAGIC, rows, n_layers, *gates_per_layer};
    uint32_t peer[4];
#ifdef DS4_TP_HAVE_VERBS
    const int exchanged = tp_mbox_active(tp) ?
        tp_begin_exchange(tp, mine, peer) :
        tp_tcp_exchange(tp, NULL, NULL, mine, peer, sizeof(mine));
#else
    const int exchanged = tp_tcp_exchange(tp, NULL, NULL, mine, peer, sizeof(mine));
#endif
    if (!exchanged ||
        peer[0] != mine[0] || peer[1] != rows || peer[2] != n_layers ||
        peer[3] < 1 || peer[3] > DS4_TP_BATCH_GATES_PER_LAYER) {
#ifdef DS4_TP_HAVE_VERBS
        r->block_active = false;
#endif
        ds4_tp_mark_failed(tp);
        fprintf(stderr, "ds4-tp: verify-block shape negotiation failed\n");
        return 0;
    }
    if (peer[3] < *gates_per_layer) CUT(2555);
    if (getenv("DS4_TP_BIG_GATE_DEBUG"))
        CUT(2557);
#ifdef DS4_TP_HAVE_VERBS
    if (window) CUT(2560);
#endif
    return 1;
}

/* End of the verify block: every gate must have been exchanged (all
 * posted receives consumed) and our signaled sends reaped. */
int ds4_tp_batch_block_end(ds4_tp *tp) {
    if (!tp || ds4_tp_failed(tp)) return 0;
#ifdef DS4_TP_HAVE_VERBS
    ds4_tp_rdma *r = &tp->rdma;
    if (!r->block_active) return 1;
    int ok = 1;
    const uint64_t want = (uint64_t)r->block_layers * r->block_rows;
    double deadline = tp_now_sec() + (double)tp->gate_timeout_ms / 1000.0;
    while (ok && (r->block_recv_done < want || r->send_outstanding > 0)) {
        ok = tp_rdma_drain_cq(tp);
        if (ok && tp_now_sec() > deadline) {
            fprintf(stderr, "ds4-tp: verify-block end: %llu/%llu rows received, %u sends pending\n",
                    (unsigned long long)r->block_recv_done, (unsigned long long)want,
                    r->send_outstanding);
            ok = 0;
        }
    }
    if (getenv("DS4_TP_BIG_GATE_DEBUG"))
        fprintf(stderr, "ds4-tp: verify window closed: %llu/%llu rows, ok=%d\n",
                (unsigned long long)r->block_recv_done, (unsigned long long)want, ok);
    r->block_active = false;
    if (!ok) ds4_tp_mark_failed(tp);
    return ok;
#else
    (void)tp;
    return 1;
#endif
}

/* ------------------------------------------------------------------------
 * Lockstep control plane.
 * --------------------------------------------------------------------- */

typedef struct {
    uint64_t session_id;
    uint32_t count;
    uint32_t reserved;
} ds4_tp_token_command_header;

typedef struct {
    uint64_t session_id;
    uint32_t token_count;
    uint32_t image_count;
} ds4_tp_multimodal_command_header;

typedef struct {
    uint32_t token_start;
    uint32_t token_count;
    uint32_t data_width;
    uint32_t width;
    uint32_t height;
    uint32_t content_width;
    uint32_t content_height;
    uint8_t fingerprint[32];
} ds4_tp_vision_wire;

typedef struct {
    uint64_t session_id;
    int32_t value;
    uint32_t reserved;
} ds4_tp_value_command;

typedef struct {
    uint64_t session_id;
    uint64_t seq;
    int32_t token;
    uint32_t reserved;
} ds4_tp_eval_command;

/* A seed block is only meaningful for a lockstep-drafted proposal. */
static bool tp_verify_flags_valid(uint32_t flags) {
    return (flags & ~DS4_TP_VERIFY_FLAGS) == 0u &&
           (!(flags & DS4_TP_VERIFY_DSPARK_SEED) || (flags & DS4_TP_VERIFY_DSPARK_TP));
}

typedef struct {
    uint64_t session_id;
    int32_t status;
    uint32_t reserved;
} ds4_tp_command_ack;

static int tp_send_token_command_flags(ds4_tp *tp, uint32_t type,
                                       uint64_t session_id, const int *tokens,
                                       uint32_t count, uint32_t flags) {
    const uint64_t bytes64 = sizeof(ds4_tp_token_command_header) +
                             (uint64_t)count * sizeof(int32_t);
    if (!tp || (!tokens && count != 0) || bytes64 > UINT32_MAX) return 0;
    const uint32_t bytes = (uint32_t)bytes64;
    uint8_t *payload = malloc(bytes ? bytes : 1u);
    if (!payload) return 0;
    ds4_tp_token_command_header h = { session_id, count, flags };
    memcpy(payload, &h, sizeof(h));
    int32_t *wire_tokens = (int32_t *)(payload + sizeof(h));
    for (uint32_t i = 0; i < count; i++) wire_tokens[i] = (int32_t)tokens[i];
    const int ok = tp_send_command(tp, type, payload, bytes);
    free(payload);
    return ok;
}

static int tp_send_token_command(ds4_tp *tp, uint32_t type,
                                 uint64_t session_id, const int *tokens,
                                 uint32_t count) {
    return tp_send_token_command_flags(tp, type, session_id, tokens, count, 0);
}

int ds4_tp_send_session_create(ds4_tp *tp, uint64_t session_id, int ctx_size) {
    ds4_tp_value_command msg = { session_id, (int32_t)ctx_size, 0 };
    return tp_send_command(tp, DS4_TP_FRAME_SESSION_CREATE,
                         &msg, sizeof(msg));
}

int ds4_tp_send_session_destroy(ds4_tp *tp, uint64_t session_id) {
    return tp_send_command(tp, DS4_TP_FRAME_SESSION_DESTROY,
                         &session_id, sizeof(session_id));
}

int ds4_tp_send_sync(ds4_tp *tp, uint64_t session_id,
                     const int *tokens, uint32_t n_tokens) {
    return tp_send_token_command(tp, DS4_TP_FRAME_SYNC, session_id,
                                 tokens, n_tokens);
}

int ds4_tp_send_sync_multimodal(ds4_tp *tp, uint64_t session_id,
                                const int *tokens, uint32_t n_tokens,
                                const ds4_vision_span *images,
                                uint32_t image_count) {
    uint64_t bytes64 = sizeof(ds4_tp_multimodal_command_header) +
                       (uint64_t)n_tokens * sizeof(int32_t);
    if (!tp || (!tokens && n_tokens) || (!images && image_count) ||
        tp->n_embd == 0 || bytes64 > UINT32_MAX)
        return 0;
    for (uint32_t i = 0; i < image_count; i++) {
        const uint64_t values = (uint64_t)images[i].embedding.token_count *
                                tp->n_embd;
        if (values > UINT64_MAX / sizeof(float)) return 0;
        const uint64_t data_bytes = values * sizeof(float);
        const uint64_t add_bytes = sizeof(ds4_tp_vision_wire) + data_bytes;
        if (!images[i].embedding.data || add_bytes > UINT32_MAX ||
            bytes64 > UINT32_MAX - add_bytes)
            return 0;
        bytes64 += add_bytes;
    }
    uint8_t *payload = malloc((size_t)bytes64);
    if (!payload) return 0;
    ds4_tp_multimodal_command_header h = {
        session_id, n_tokens, image_count
    };
    memcpy(payload, &h, sizeof(h));
    uint8_t *p = payload + sizeof(h);
    int32_t *wire_tokens = (int32_t *)p;
    for (uint32_t i = 0; i < n_tokens; i++) wire_tokens[i] = tokens[i];
    p += (uint64_t)n_tokens * sizeof(int32_t);
    for (uint32_t i = 0; i < image_count; i++) {
        const ds4_vision_embedding *embedding = &images[i].embedding;
        ds4_tp_vision_wire wire = {
            images[i].token_start,
            embedding->token_count,
            tp->n_embd,
            embedding->width,
            embedding->height,
            embedding->content_width,
            embedding->content_height,
            {0},
        };
        memcpy(wire.fingerprint, embedding->fingerprint,
               sizeof(wire.fingerprint));
        memcpy(p, &wire, sizeof(wire));
        p += sizeof(wire);
        uint64_t data_bytes = (uint64_t)embedding->token_count *
                              tp->n_embd * sizeof(float);
        memcpy(p, embedding->data, (size_t)data_bytes);
        p += data_bytes;
    }
    int ok = tp_send_command(tp, DS4_TP_FRAME_SYNC_MULTIMODAL,
                           payload, (uint32_t)bytes64);
    free(payload);
    return ok;
}

int ds4_tp_send_eval(ds4_tp *tp, uint64_t session_id,
                     uint64_t seq, int token) {
    ds4_tp_eval_command msg = { session_id, seq, (int32_t)token, 0 };
    return tp_send_command(tp, DS4_TP_FRAME_EVAL, &msg, sizeof(msg));
}

int ds4_tp_send_rewind(ds4_tp *tp, uint64_t session_id, int pos) {
    ds4_tp_value_command msg = { session_id, (int32_t)pos, 0 };
    return tp_send_command(tp, DS4_TP_FRAME_REWIND,
                         &msg, sizeof(msg));
}

int ds4_tp_send_spec_restore(ds4_tp *tp, uint64_t session_id, int pos) {
    if (pos < 0) return 0;
    ds4_tp_value_command msg = { session_id, (int32_t)pos, 0 };
    return tp_send_command(tp, DS4_TP_FRAME_SPEC_RESTORE,
                         &msg, sizeof(msg));
}

int ds4_tp_send_invalidate(ds4_tp *tp, uint64_t session_id) {
    return tp_send_command(tp, DS4_TP_FRAME_INVALIDATE,
                         &session_id, sizeof(session_id));
}

int ds4_tp_wait_command_status(ds4_tp *tp, uint64_t session_id, int *status,
                               const char *operation, char *err, size_t errlen) {
    uint32_t type = 0, bytes = 0;
    ds4_tp_command_ack ack;
    if (!tp_read_frame_header(tp->control_fd, &type, &bytes) ||
        type != DS4_TP_FRAME_COMMAND_ACK || bytes != sizeof(ack) ||
        !tp_read_full(tp->control_fd, &ack, sizeof(ack))) {
        ds4_tp_mark_failed(tp);
        tp_set_err(err, errlen, "tp: worker failed during %s",
                   operation ? operation : "command");
        return 0;
    }
    if (ack.session_id != session_id || ack.reserved != 0) {
        ds4_tp_mark_failed(tp);
        tp_set_err(err, errlen,
                   "tp: worker %s failed (session %llu, status %d)",
                   operation ? operation : "command",
                   (unsigned long long)ack.session_id, (int)ack.status);
        return 0;
    }
    *status = ack.status;
    return 1;
}

int ds4_tp_wait_command_ack(ds4_tp *tp, uint64_t session_id,
                            const char *operation, char *err, size_t errlen) {
    int status;
    if (!ds4_tp_wait_command_status(tp, session_id, &status, operation, err, errlen))
        return 0;
    if (status != 0) {
        tp_set_err(err, errlen, "tp: worker %s failed (session %llu, status %d)",
                   operation ? operation : "command", (unsigned long long)session_id, status);
        return 0;
    }
    return 1;
}

int ds4_tp_sync_checkpoint(ds4_tp *tp, uint32_t point, int current, int total,
                            bool requested, bool *cancelled) {
    if (!tp || !cancelled) return 0;
    struct {
        uint64_t seq;
        uint32_t point;
        int32_t current, total;
        uint32_t cancelled;
    } local = {++tp->sync_checkpoint_seq, point, current, total, requested}, peer;
    uint32_t type, bytes;
    if (ds4_tp_failed(tp) ||
        !tp_send_frame(tp->control_fd, DS4_TP_FRAME_SYNC_CHECKPOINT, &local, sizeof(local)) ||
        !tp_read_frame_header(tp->control_fd, &type, &bytes) ||
        type != DS4_TP_FRAME_SYNC_CHECKPOINT || bytes != sizeof(peer) ||
        !tp_read_full(tp->control_fd, &peer, sizeof(peer)) ||
        peer.seq != local.seq || peer.point != point ||
        peer.current != current || peer.total != total || peer.cancelled > 1u) {
        ds4_tp_mark_failed(tp);
        return 0;
    }
    *cancelled = requested || peer.cancelled;
    return 1;
}

int ds4_tp_send_verify(ds4_tp *tp, uint64_t session_id,
                       const int *drafts, uint32_t n) {
    return ds4_tp_send_verify_flags(tp, session_id, drafts, n, 0);
}

int ds4_tp_send_verify_flags(ds4_tp *tp, uint64_t session_id,
                             const int *drafts, uint32_t n, uint32_t flags) {
    if (!tp_verify_flags_valid(flags)) return 0;
    return tp_send_token_command_flags(tp, DS4_TP_FRAME_VERIFY, session_id,
                                       drafts, n, flags);
}

int ds4_tp_send_verify_commit(ds4_tp *tp, int32_t mode, int32_t token_count) {
    struct { int32_t mode; int32_t count; } msg = { mode, token_count };
    return tp_send_command(tp, DS4_TP_FRAME_VERIFY_COMMIT, &msg, sizeof(msg));
}
