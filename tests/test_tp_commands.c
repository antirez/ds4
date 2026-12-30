#include "../ds4_tp.c"
#include <assert.h>
#include <pthread.h>

typedef struct {
    ds4_tp tp;
    uint8_t *out, *in;
    uint64_t bytes;
    useconds_t delay;
    int ok;
} bulk_peer;

static void *exchange_bulk(void *arg) {
    bulk_peer *p = arg;
    if (p->delay) usleep(p->delay);
    p->ok = ds4_tp_big_gate_exchange(&p->tp, 39, 17, p->out, p->in, p->bytes);
    return NULL;
}

static void check_bulk_exchange(void) {
    const uint64_t sizes[] = {20480, 2 * 1024 * 1024 - 4,
        2 * 1024 * 1024, 2 * 1024 * 1024 + 4, 7 * 1024 * 1024 + 4};
    for (unsigned n = 0; n < sizeof(sizes) / sizeof(*sizes); n++) {
        int fd[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
        bulk_peer peer[2] = {0};
        for (unsigned rank = 0; rank < 2; rank++) {
            tp_socket_tune(fd[rank]);
            assert(tp_socket_set_gate_timeout(fd[rank], 3000));
            peer[rank].tp.data_fd = fd[rank];
            peer[rank].tp.gate_timeout_ms = 3000;
            peer[rank].bytes = sizes[n];
            peer[rank].out = malloc(sizes[n]);
            peer[rank].in = malloc(sizes[n]);
            assert(peer[rank].out && peer[rank].in);
            for (uint64_t i = 0; i < sizes[n]; i++)
                peer[rank].out[i] = (uint8_t)(i * 31u + rank * 17u);
        }
        if (n == 0) {
            peer[0].tp.gate_timeout_ms = peer[1].tp.gate_timeout_ms = 50;
            peer[1].delay = 150000;
        }
        pthread_t thread;
        assert(pthread_create(&thread, NULL, exchange_bulk, &peer[1]) == 0);
        exchange_bulk(&peer[0]);
        assert(pthread_join(thread, NULL) == 0);
        assert(peer[0].ok && peer[1].ok);
        assert(!memcmp(peer[0].in, peer[1].out, sizes[n]));
        assert(!memcmp(peer[1].in, peer[0].out, sizes[n]));
        for (unsigned rank = 0; rank < 2; rank++) {
            struct timeval timeout;
            socklen_t len = sizeof(timeout);
            assert(getsockopt(fd[rank], SOL_SOCKET, SO_RCVTIMEO, &timeout, &len) == 0);
            assert((uint64_t)timeout.tv_sec * 1000u + timeout.tv_usec / 1000u ==
                   peer[rank].tp.gate_timeout_ms);
            free(peer[rank].in); free(peer[rank].out); close(fd[rank]);
        }
    }
    for (unsigned failure = 0; failure < 3; failure++) {
        int fd[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
        assert(tp_socket_set_gate_timeout(fd[0], 50));
        uint32_t out = 42, in = 123;
        ds4_tp tp = {.data_fd = fd[0], .gate_timeout_ms = 50};
        if (failure == 0) {
            /* EOF after a complete header, before its promised payload. */
            ds4_tp_gate_header h = {DS4_TP_BATCH_MAGIC, 39, 0xB16u, 17};
            assert(tp_write_full(fd[1], &h, sizeof(h)));
            assert(shutdown(fd[1], SHUT_WR) == 0);
        } else if (failure == 1) {
            ds4_tp_gate_header h = {DS4_TP_BATCH_MAGIC, 38, 0xB16u, 17};
            assert(tp_write_full(fd[1], &h, sizeof(h)));
        }
        assert(!ds4_tp_big_gate_exchange(&tp, 39, 17, &out, &in, sizeof(in)));
        assert(in == 123);
        close(fd[0]); close(fd[1]);
    }
    puts("TP bulk TCP: exact payloads, chunk boundaries, delayed peer, EOF/desync/timeout: ok");
}

typedef struct {
    ds4_tp tp;
    uint32_t point;
    bool request, cancelled;
    int ok;
} cancel_peer;

static void *exchange_cancel(void *ud) {
    cancel_peer *p = ud;
    p->ok = ds4_tp_sync_checkpoint(&p->tp, p->point, 4096, 65536,
                                   p->request, &p->cancelled);
    return NULL;
}

static void check_sync_cancellation(void) {
    int fd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    cancel_peer peer[2] = {{{.control_fd = fd[0]}, 2, false, false, 0},
                           {{.control_fd = fd[1]}, 2, false, false, 0}};
    for (unsigned i = 0; i < 6; i++) {
        peer[0].request = i == 1;
        peer[1].request = i == 3;
        pthread_t thread;
        assert(pthread_create(&thread, NULL, exchange_cancel, &peer[1]) == 0);
        exchange_cancel(&peer[0]);
        assert(pthread_join(thread, NULL) == 0);
        assert(peer[0].ok && peer[1].ok);
        assert(peer[0].cancelled == (i == 1 || i == 3));
        assert(peer[0].cancelled == peer[1].cancelled);
        assert(!ds4_tp_failed(&peer[0].tp) && !ds4_tp_failed(&peer[1].tp));
    }
    char err[256];
    int status = -1;
    assert(ds4_tp_send_command_ack(&peer[1].tp, 42, DS4_SESSION_SYNC_INTERRUPTED));
    assert(ds4_tp_wait_command_status(&peer[0].tp, 42, &status, "cancel", err, sizeof(err)));
    assert(status == DS4_SESSION_SYNC_INTERRUPTED && !ds4_tp_failed(&peer[0].tp));
    peer[1].point = 3;
    pthread_t thread;
    assert(pthread_create(&thread, NULL, exchange_cancel, &peer[1]) == 0);
    exchange_cancel(&peer[0]);
    assert(pthread_join(thread, NULL) == 0);
    assert(!peer[0].ok && !peer[1].ok);
    assert(ds4_tp_failed(&peer[0].tp) && ds4_tp_failed(&peer[1].tp));
    close(fd[0]); close(fd[1]);
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    ds4_tp tp = {.control_fd = fd[0]};
    assert(tp_socket_set_gate_timeout(fd[0], 50));
    bool cancelled = false;
    assert(!ds4_tp_sync_checkpoint(&tp, 0, 0, 1, false, &cancelled));
    assert(ds4_tp_failed(&tp));
    close(fd[0]); close(fd[1]);
    puts("TP cancellation agreement, reuse, interrupted acknowledgment, mismatch and timeout: ok");
}

static void check_backend_options(void) {
    char err[256];
    ds4_engine_options opt = {.backend = DS4_BACKEND_METAL,
        .tp = {.role = DS4_TP_LEADER, .requested = true}};
    assert(ds4_tp_validate_engine_options(&opt, err, sizeof(err)));
    opt.backend = DS4_BACKEND_CPU;
    assert(!ds4_tp_validate_engine_options(&opt, err, sizeof(err)));
    opt.backend = DS4_BACKEND_CUDA;
#if !defined(__APPLE__) && !defined(DS4_ROCM_BUILD) && !defined(DS4_NO_GPU)
    assert(ds4_tp_validate_engine_options(&opt, err, sizeof(err)));
    opt.ssd_streaming = true;
    /* Model-specific SSD support is checked after reading the GGUF. */
    assert(ds4_tp_validate_engine_options(&opt, err, sizeof(err)));
    opt.ssd_streaming = false;
    opt.cuda_tensor_parallel = true;
    assert(!ds4_tp_validate_engine_options(&opt, err, sizeof(err)));
#else
    assert(!ds4_tp_validate_engine_options(&opt, err, sizeof(err)));
#endif
    puts("TP backend and mutually exclusive placement options: ok");
}

static void check_logits_halves(void) {
    const float expected[] = {1.25f, -2.5f, 0, -0.0f, 9, -17, 0.125f, 65536};
    float received[10];
    const uint32_t canary = UINT32_C(0xa5a5a5a5);
    for (unsigned mode = 0; mode < 7; mode++) {
        int fd[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
        assert(tp_socket_set_gate_timeout(fd[0], 50));
        ds4_tp leader = {.control_fd = fd[0]}, worker = {.control_fd = fd[1]};
        memset(received, 0xa5, sizeof(received));
        if (mode == 0) {
            for (unsigned repeat = 0; repeat < 3; repeat++) {
                assert(ds4_tp_send_logits_half(&worker, expected, 8));
                assert(ds4_tp_recv_logits_half(&leader, received + 1, 8));
                assert(!memcmp(received + 1, expected, sizeof(expected)));
            }
        } else {
            if (mode != 1 && mode != 5) {
                ds4_tp_frame_header h = {DS4_TP_MAGIC,
                    mode == 3 ? DS4_TP_FRAME_STOP : DS4_TP_FRAME_LOGITS,
                    mode == 4 ? sizeof(expected) - sizeof(float) : sizeof(expected)};
                assert(tp_write_full(fd[1], &h, sizeof(h)));
                if (mode == 2 || mode == 6)
                    assert(tp_write_full(fd[1], expected, 2 * sizeof(float)));
            }
            /* Missing header, partial payload, wrong frame, wrong size,
             * then stalled header and stalled payload. */
            if (mode <= 4) assert(shutdown(fd[1], SHUT_WR) == 0);
            assert(!ds4_tp_recv_logits_half(&leader, received + 1, 8));
        }
        assert(!memcmp(received, &canary, sizeof(canary)));
        assert(!memcmp(received + 9, &canary, sizeof(canary)));
        close(fd[0]); close(fd[1]);
    }
    puts("TP logits halves: exact frames, reuse, canaries, EOF, invalid frames and timeout: ok");
}

typedef struct {
    ds4_tp tp;
    bool on, agreed, peer_on;
    uint8_t meta[DS4_TP_DSPARK_META_BYTES];
    int ok;
} dspark_peer;

static void *agree_dspark(void *arg) {
    dspark_peer *p = arg;
    char err[256];
    p->ok = ds4_tp_agree_dspark_split(&p->tp, p->on, p->meta, &p->agreed,
                                      &p->peer_on, err, sizeof(err));
    return NULL;
}

/* Lockstep TP drafter agreement: off/off, leader only, worker only, both on
 * with the same metadata, both on with different metadata. */
static void check_dspark_agreement(void) {
    for (unsigned c = 0; c < 5; c++) {
        int fd[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
        dspark_peer p[2];
        memset(p, 0, sizeof(p));
        for (unsigned r = 0; r < 2; r++) {
            tp_socket_tune(fd[r]);
            assert(tp_socket_set_gate_timeout(fd[r], 3000));
            p[r].tp.data_fd = fd[r];
            p[r].tp.gate_timeout_ms = 3000;
            p[r].on = c >= 3 || (c == 1 && r == 0) || (c == 2 && r == 1);
            memset(p[r].meta, 0x5a, sizeof(p[r].meta));
        }
        if (c == 4) p[1].meta[17] ^= 1u;
        pthread_t th;
        assert(pthread_create(&th, NULL, agree_dspark, &p[1]) == 0);
        agree_dspark(&p[0]);
        assert(pthread_join(th, NULL) == 0);
        for (unsigned r = 0; r < 2; r++) {
            assert(p[r].ok == (c != 4));
            assert(p[r].agreed == (c == 3));
            assert(c == 4 || p[r].peer_on == p[1 - r].on);
            assert(ds4_tp_failed(&p[r].tp) == (c == 4));
        }
        close(fd[0]);
        close(fd[1]);
    }
}

static void check_verify_commits(void) {
    const int32_t modes[] = {DS4_TP_VERIFY_COMMIT_FULL,
        DS4_TP_VERIFY_COMMIT_PREFIX, DS4_TP_VERIFY_ROLLBACK_REPLAY};
    for (unsigned scenario = 0; scenario < 7; scenario++) {
        int fd[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
        assert(tp_socket_set_gate_timeout(fd[1], 50));
        ds4_tp leader = {.control_fd = fd[0]}, worker = {.control_fd = fd[1]};
        int32_t mode = -1, count = -1;
        if (scenario == 0) {
            for (unsigned i = 0; i < 300; i++) {
                const int32_t n = i % 3u ? 2 : 0;
                assert(ds4_tp_send_verify_commit(&leader, modes[i % 3u], n));
                assert(ds4_tp_send_eval(&leader, 42, i, 123));
                assert(ds4_tp_recv_verify_commit(&worker, &mode, &count));
                assert(mode == modes[i % 3u] && count == n);
                ds4_tp_command command;
                char err[256];
                assert(ds4_tp_recv_command(&worker, &command, err, sizeof(err)));
                assert(command.type == DS4_TP_FRAME_EVAL && command.seq == i);
                ds4_tp_command_free(&command);
            }
        } else {
            /* Wrong type/size, truncated header/payload, EOF and timeout. */
            ds4_tp_frame_header h = {DS4_TP_MAGIC,
                scenario == 1 ? DS4_TP_FRAME_EVAL : DS4_TP_FRAME_VERIFY_COMMIT,
                scenario == 2 ? 4 : 8};
            if (scenario <= 4)
                assert(tp_write_full(fd[0], &h, scenario == 3 ? 4 : sizeof(h)));
            if (scenario == 4) assert(tp_write_full(fd[0], &count, sizeof(count)));
            if (scenario < 6) assert(shutdown(fd[0], SHUT_WR) == 0);
            assert(!ds4_tp_recv_verify_commit(&worker, &mode, &count));
            assert(mode == -1 && count == -1);
        }
        close(fd[0]); close(fd[1]);
    }
    puts("TP verify commits: all modes, ordering, malformed frames, EOF and timeout: ok");
}

/* Transport-only: supply the engine's three possible return statuses. */
static void check_spec_restore(void) {
    int fd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    assert(tp_socket_set_gate_timeout(fd[0], 50));
    assert(tp_socket_set_gate_timeout(fd[1], 50));
    ds4_tp leader = {.control_fd = fd[0]}, worker = {.control_fd = fd[1]};
    ds4_tp_command cmd;
    char err[256];
    const int positions[] = {0, 123, INT_MAX};
    const int statuses[] = {0, 1, -1};
    for (unsigned i = 0; i < sizeof(positions) / sizeof(positions[0]); i++) {
        assert(ds4_tp_send_spec_restore(&leader, 42, positions[i]));
        assert(ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_SPEC_RESTORE && cmd.session_id == 42 &&
               cmd.value == positions[i]);
        assert(cmd.seq == 0 && cmd.limit == 0 && cmd.n_tokens == 0 &&
               cmd.n_items == 0 && cmd.n_images == 0);
        ds4_tp_command_free(&cmd);
        int status = 99;
        assert(ds4_tp_send_command_ack(&worker, 42, statuses[i]));
        assert(ds4_tp_wait_command_status(&leader, 42, &status,
                                          "spec restore", err, sizeof(err)));
        assert(status == statuses[i] && !ds4_tp_failed(&leader));
        if (status == 0) {
            assert(ds4_tp_send_eval(&leader, 42, i, 7));
            assert(ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
            assert(cmd.type == DS4_TP_FRAME_EVAL && cmd.session_id == 42 &&
                   cmd.seq == i && cmd.value == 7);
            ds4_tp_command_free(&cmd);
        } else if (status == 1) {
            assert(ds4_tp_send_invalidate(&leader, 42));
            assert(ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
            assert(cmd.type == DS4_TP_FRAME_INVALIDATE && cmd.session_id == 42);
            ds4_tp_command_free(&cmd);
        }
    }
    assert(!ds4_tp_send_spec_restore(&leader, 42, -1));
    assert(!ds4_tp_send_spec_restore(&leader, 42, INT_MIN));
    char byte;
    assert(recv(fd[1], &byte, 1, MSG_DONTWAIT) == -1 &&
           (errno == EAGAIN || errno == EWOULDBLOCK));
    const ds4_tp_value_command bad[] = {{42, -1, 0}, {42, 0, 1}};
    for (unsigned i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        assert(tp_send_frame(fd[0], DS4_TP_FRAME_SPEC_RESTORE, &bad[i], sizeof(bad[i])));
        assert(!ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
        ds4_tp_command_free(&cmd);
    }
    const ds4_tp_value_command msg = {42, 123, 0};
    assert(tp_send_frame(fd[0], DS4_TP_FRAME_SPEC_RESTORE, &msg, sizeof(msg) - 4u));
    assert(!ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
    ds4_tp_command_free(&cmd);
    close(fd[0]); close(fd[1]);
    puts("TP spec restore: positions, status ACKs, command reuse and malformed frames: ok");
}

static void check_failed_link(void) {
    int fd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    ds4_tp tp = {.control_fd = fd[0], .data_fd = fd[0], .n_layer = 1};
    ds4_tp_mark_failed(&tp);
    for (unsigned mode = 0; mode < 2; mode++) {
#ifdef DS4_TP_HAVE_VERBS
        tp.rdma_active = tp.rdma.mbox_active = mode != 0;
#endif
        /* No slab or QP: a failed link must not touch either transport. */
        const int token = 7;
        uint32_t gates = 2, out = 42, in = 123;
        assert(!ds4_tp_send_eval(&tp, 1, 1, token));
        assert(!ds4_tp_send_verify(&tp, 1, &token, 1));
        assert(!ds4_tp_send_verify_commit(&tp, DS4_TP_VERIFY_ROLLBACK_REPLAY, 1));
        assert(!ds4_tp_send_dspark_draft(&tp, 1, token, 1, DS4_TP_DSPARK_DRAFT));
        assert(!ds4_tp_send_spec_restore(&tp, 1, 0));
        assert(!ds4_tp_gate_exchange(&tp, 0, 0, 1));
        assert(!ds4_tp_batch_gate_exchange(&tp, 0, 2, 1));
        assert(!ds4_tp_big_gate_exchange(&tp, 0, 1, &out, &in, sizeof(out)));
        assert(!ds4_tp_batch_block_begin_gates(&tp, 2, 1, &gates));
        assert(!ds4_tp_batch_block_end(&tp));
        assert(gates == 2 && in == 123 && ds4_tp_failed(&tp));
        char byte;
        assert(recv(fd[1], &byte, 1, MSG_DONTWAIT) == -1 &&
               (errno == EAGAIN || errno == EWOULDBLOCK));
    }
    close(fd[0]); close(fd[1]);
    puts("TP failed links refuse commands and gates without I/O: ok");
}

#ifdef DS4_TP_HAVE_VERBS
static void check_mailbox_verify_commits(void) {
    for (unsigned scenario = 0; scenario < 6; scenario++) {
        ds4_tp tp = {.n_layer = 1, .n_slots = 2, .vec_bytes = 16,
            .rdma_active = true, .rdma = {.mbox_active = true}};
        tp_slab_layout(&tp);
        tp.slab = calloc(1, tp.slab_bytes);
        assert(tp.slab);
        uint8_t *record = tp.slab + tp.mbox_in_off;
        const ds4_tp_frame_header h = {
            scenario == 3 ? 0 : DS4_TP_MAGIC,
            scenario == 1 ? DS4_TP_FRAME_EVAL :
                scenario == 5 ? DS4_TP_MBOX_FRAME_TCP : DS4_TP_FRAME_VERIFY_COMMIT,
            scenario == 2 ? 4 : scenario == 5 ? 0 : 8};
        const int32_t payload[2] = {DS4_TP_VERIFY_COMMIT_PREFIX, 2};
        const uint64_t seq = scenario == 4 ? 2 : 1;
        memcpy(record, &h, sizeof(h));
        memcpy(record + sizeof(h), payload, sizeof(payload));
        memcpy(record + DS4_TP_MBOX_SEQ_OFF, &seq, sizeof(seq));
        int32_t mode = -1, count = -1;
        assert(ds4_tp_recv_verify_commit(&tp, &mode, &count) == (scenario == 0));
        assert(mode == (scenario == 0 ? DS4_TP_VERIFY_COMMIT_PREFIX : -1));
        assert(count == (scenario == 0 ? 2 : -1));
        free(tp.slab);
    }
    puts("TP mailbox verify commits: exact payload, malformed frames and sequence: ok");
}
#endif

/* A Flash decode can require more than two exchanges per model layer.
 * The batch buffers and the row buffers must grow together. */
static void check_extended_gate_schedule(void) {
    for (int bad = 0; bad < 3; ++bad) {
        int fd[2];
        assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
        ds4_tp tp = {.control_fd = fd[0], .opt.role = DS4_TP_LEADER};
        ds4_tp_identity id = {.n_layer = 56, .n_embd = 5632, .gate_slot_step = 1,
                              .gates_per_token = 188};
        for (unsigned i = 0; i < id.gates_per_token; ++i)
            id.gate_slot_mask[i / 64] |= UINT64_C(1) << (i % 64);
        if (bad == 1) id.gate_slot_mask[0] &= ~UINT64_C(1);
        if (bad == 2) id.gate_slot_mask[2] ^= UINT64_C(3) << 59;
        ds4_tp_hello_fixed peer = {.magic = DS4_TP_MAGIC, .version = DS4_TP_PROTOCOL_VERSION,
            .role = DS4_TP_WORKER, .n_layer = id.n_layer, .n_embd = id.n_embd,
            .gate_slot_step = 1, .gates_per_token = id.gates_per_token};
        memcpy(peer.gate_slot_mask, id.gate_slot_mask, sizeof(id.gate_slot_mask));
        assert(tp_write_full(fd[1], &peer, sizeof(peer)));
        char err[160];
        assert(tp_hello_exchange(&tp, &id, 0, err, sizeof(err)) == !bad);
        if (!bad) {
            assert(tp.n_slots == 188 && tp.n_layer == 94);
            assert(tp.slab_bytes == ds4_tp_slab_bytes(94, id.n_embd));
            assert(ds4_tp_batch_rows(&tp) == DS4_TP_BATCH_MAX_ROWS);
            tp.data_fd = fd[0];
            const uint32_t mode[2] = {DS4_TP_MAGIC, DS4_TP_MODE_M5_SPARK};
            assert(tp_write_full(fd[1], mode, sizeof(mode)));
            assert(ds4_tp_agree_execution_mode(&tp, mode[1], NULL, err, sizeof(err)));
            assert(ds4_tp_batch_rows(&tp) == DS4_TP_M5_COPY_ROWS);
            const uint64_t stride = DS4_TP_M5_COPY_ROWS * tp.vec_bytes;
            assert(ds4_tp_slab_batch_out_offset(&tp, 187) + stride <= tp.batch_in_off);
            assert(ds4_tp_slab_batch_in_offset(&tp, 187) + stride <= tp.mbox_in_off);
            const uint64_t window = DS4_TP_M5_WINDOW_ROWS * (tp.vec_bytes + DS4_TP_M5_LATENT * sizeof(float));
            assert(tp.batch_in_off - tp.batch_out_off == window);
            assert(tp.mbox_in_off - tp.batch_in_off == window);
            assert(ds4_tp_slab_size(&tp) == ds4_tp_slab_bytes(94, id.n_embd) +
                   2u * (window - 188u * DS4_TP_BATCH_MAX_ROWS * tp.vec_bytes));
            assert(!ds4_tp_prompt_split_active(&tp));
            assert(!ds4_tp_exchange_prompt(&tp, 0, 512 * tp.vec_bytes, 512 * tp.vec_bytes, 0, 0));
        }
        close(fd[0]);
        close(fd[1]);
    }
}

static void check_rdma_devices(void) {
    char *inputs[] = {"", "a,", ",b", "a,b,c", "abc,abc", "rocep1s0f0", "rocep1s0f0,roceP2p1s0f0"};
    assert(tp_device_count(NULL) == 1);
    for (unsigned j = 0; j < sizeof(inputs)/sizeof(inputs[0]); ++j) {
        int i = 0;
        char *args[] = {"--rdma-device", inputs[j]};
        ds4_tp_options opt = {0};
        char err[128] = {0};
        int rc = ds4_tp_parse_cli_arg(args[0], &i, 2, args, &opt, err, sizeof(err));
        int expected = j == 5;
#ifdef __linux__
        if (j == 6) expected = 2;
#endif
        if (!expected) assert(rc == DS4_TP_CLI_ERROR && err[0]);
        else assert(rc == DS4_TP_CLI_MATCHED && i == 1 && tp_device_count(opt.rdma_device) == expected);
    }
    puts("TP RDMA device selection: ok");
}

int main(void) {
    check_rdma_devices();
    check_extended_gate_schedule();
    check_backend_options();
    check_dspark_agreement();
    check_bulk_exchange();
    check_sync_cancellation();
    check_logits_halves();
    check_verify_commits();
    check_spec_restore();
    check_failed_link();
#ifdef DS4_TP_HAVE_VERBS
    check_mailbox_verify_commits();
#endif
    int fd[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, fd) == 0);
    ds4_tp leader = { .control_fd = fd[0] };
    ds4_tp worker = { .control_fd = fd[1] };
    char err[256] = "";
    ds4_tp_command cmd;
    assert(DS4_TP_PROTOCOL_VERSION == 22);
    /* An image in the live KV only sends its identity. The next image still
     * carries all its rows, immediately after the first image header. */
    {
        leader.n_embd = worker.n_embd = 2;
        int tokens[] = {1, 2, 3, 4};
        float values[] = {1, 2, 3, 4};
        ds4_vision_span images[] = {
            {.token_start = 0, .embedding = {.width = 32, .token_count = 1, .fingerprint = {17}}},
            {.token_start = 2, .embedding = {.width = 48, .token_count = 2, .data = values, .fingerprint = {23}}},
        };
        assert(ds4_tp_send_sync_multimodal(&leader, 42, tokens, 4, images, 2));
        assert(ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
        assert(cmd.n_images == 2 && cmd.session_id == 42);
        assert(cmd.images[0].embedding.data == NULL);
        assert(cmd.images[0].embedding.token_count == 1 && cmd.images[0].embedding.fingerprint[0] == 17);
        assert(cmd.images[1].token_start == 2 && cmd.images[1].embedding.fingerprint[0] == 23);
        assert(!memcmp(cmd.images[1].embedding.data, values, sizeof(values)));
        ds4_tp_command_free(&cmd);
    }
    assert(DS4_TP_FRAME_SPEC_RESTORE == 24);
    for (int i = 0; i < 4; i++) {
        assert(ds4_tp_send_eval(&leader, 42, 2*i, 100+i));
        assert(ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_EVAL && cmd.value == 100+i);
        assert(cmd.limit == 0 && cmd.session_id == 42 && cmd.seq == (uint64_t)2*i);
        ds4_tp_command_free(&cmd);
        const int limit = 1 + i%2;
        assert(ds4_tp_send_glm_mtp(&leader, 42, 2*i+1, 200+i, limit));
        assert(ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_GLM_MTP && cmd.value == 200+i);
        assert(cmd.limit == limit && cmd.session_id == 42 && cmd.seq == (uint64_t)2*i+1);
        ds4_tp_command_free(&cmd);
    }
    assert(!ds4_tp_send_glm_mtp(&leader, 42, 9, 1, 0));
    assert(!ds4_tp_send_glm_mtp(&leader, 42, 9, 1, 3));
    for (uint32_t bad = 0; bad <= 3; bad += 3) {
        ds4_tp_eval_command msg = {42, 9, 1, bad};
        assert(tp_send_frame(fd[0], DS4_TP_FRAME_GLM_MTP, &msg, sizeof(msg)));
        assert(!ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
        ds4_tp_command_free(&cmd);
    }
    ds4_tp_eval_command bad_eval = {42, 9, 1, 2};
    assert(tp_send_frame(fd[0], DS4_TP_FRAME_EVAL, &bad_eval, sizeof(bad_eval)));
    assert(!ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
    ds4_tp_command_free(&cmd);
    assert(ds4_tp_send_rewind(&leader, 42, 123));
    assert(ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
    assert(cmd.type == DS4_TP_FRAME_REWIND && cmd.value == 123);
    ds4_tp_command_free(&cmd);
    assert(ds4_tp_send_invalidate(&leader, 42));
    assert(ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
    assert(cmd.type == DS4_TP_FRAME_INVALIDATE && cmd.session_id == 42);
    ds4_tp_command_free(&cmd);
    const int tokens[] = {7, 19, 5};
    assert(ds4_tp_send_sync(&leader, 42, tokens, 3));
    assert(ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
    assert(cmd.type == DS4_TP_FRAME_SYNC && cmd.n_tokens == 3);
    assert(memcmp(cmd.tokens, tokens, sizeof(tokens)) == 0);
    ds4_tp_command_free(&cmd);
    for (uint32_t flags = 0; flags <= DS4_TP_VERIFY_FLAGS; flags++) {
        /* Three rows can hold only an alternative to the second token. */
        const bool valid = flags == DS4_TP_VERIFY_MIN_P ||
            flags == (DS4_TP_VERIFY_MIN_P | (1u << DS4_TP_VERIFY_SIBLING_SHIFT)) ||
            (!(flags & (DS4_TP_VERIFY_MIN_P | DS4_TP_VERIFY_SIBLING)) &&
             (!(flags & DS4_TP_VERIFY_DSPARK_SEED) || (flags & DS4_TP_VERIFY_DSPARK_TP)));
        assert(ds4_tp_send_verify_flags(&leader, 42, tokens, 3, flags) == valid);
        if (!valid) continue;
        assert(ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_VERIFY && cmd.n_tokens == 3 &&
               cmd.session_id == 42 && (uint32_t)cmd.value == flags);
        assert(!memcmp(cmd.tokens, tokens, sizeof(tokens)));
        ds4_tp_command_free(&cmd);
    }
    const int branch[9] = {0, 1, 2, 3, 4};
    for (unsigned j = 1; j <= 3; j++) {
        const uint32_t flags = DS4_TP_VERIFY_MIN_P | (j << DS4_TP_VERIFY_SIBLING_SHIFT);
        assert(!ds4_tp_send_verify_flags(&leader, 42, branch, 9, flags));
        assert(!ds4_tp_send_verify_flags(&leader, 42, branch, j + 1, flags));
        assert(ds4_tp_send_verify_flags(&leader, 42, branch, j + 2, flags));
        assert(ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
        assert((uint32_t)cmd.value == flags && cmd.n_tokens == j + 2);
        ds4_tp_command_free(&cmd);
    }
    assert(!ds4_tp_send_verify_flags(&leader, 42, tokens, 3, DS4_TP_VERIFY_FLAGS + 1u));
    assert(!ds4_tp_send_verify_flags(&leader, 42, tokens, 3, DS4_TP_VERIFY_DSPARK_SEED));
    const uint32_t invalid_types[] = {DS4_TP_FRAME_VERIFY, DS4_TP_FRAME_VERIFY,
                                      DS4_TP_FRAME_VERIFY, DS4_TP_FRAME_SYNC};
    const uint32_t invalid_flags[] = {DS4_TP_VERIFY_FLAGS + 1u, DS4_TP_VERIFY_DSPARK_SEED,
                                      DS4_TP_VERIFY_HEAD_SPLIT | DS4_TP_VERIFY_DSPARK_SEED,
                                      DS4_TP_VERIFY_HEAD_SPLIT};
    for (unsigned i = 0; i < sizeof(invalid_types) / sizeof(invalid_types[0]); i++) {
        assert(tp_send_token_command_flags(&leader, invalid_types[i], 42,
                                           tokens, 3, invalid_flags[i]));
        assert(!ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
        ds4_tp_command_free(&cmd);
    }
    for (int i = 0; i < 4; i++) {
        const uint32_t mode = i % 2 ? DS4_TP_DSPARK_DRAFT : DS4_TP_DSPARK_MAINTAIN;
        assert(ds4_tp_send_dspark_draft(&leader, 43, 300 + i, 1 + 7 * i, mode));
        assert(ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
        assert(cmd.type == DS4_TP_FRAME_DSPARK_DRAFT && cmd.session_id == 43 &&
               cmd.value == 300 + i && cmd.limit == 1 + 7 * i && cmd.seq == mode);
        ds4_tp_command_free(&cmd);
    }
    assert(!ds4_tp_send_dspark_draft(&leader, 43, 1, 0, DS4_TP_DSPARK_DRAFT));
    assert(!ds4_tp_send_dspark_draft(&leader, 43, -1, 5, DS4_TP_DSPARK_DRAFT));
    assert(!ds4_tp_send_dspark_draft(&leader, 43, 1, 5, 0));
    assert(!ds4_tp_send_dspark_draft(&leader, 43, 1, 5, 3));
    const ds4_tp_dspark_draft_command bad_drafts[] = {
        {43, 1, 0, DS4_TP_DSPARK_DRAFT, 0}, {43, -1, 5, DS4_TP_DSPARK_DRAFT, 0},
        {43, 1, 5, 0, 0}, {43, 1, 5, 3, 0}, {43, 1, 5, DS4_TP_DSPARK_DRAFT, 1},
    };
    for (unsigned i = 0; i < sizeof(bad_drafts) / sizeof(bad_drafts[0]); i++) {
        assert(tp_send_frame(fd[0], DS4_TP_FRAME_DSPARK_DRAFT, &bad_drafts[i],
                             sizeof(bad_drafts[i])));
        assert(!ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
        ds4_tp_command_free(&cmd);
    }
    assert(tp_send_frame(fd[0], DS4_TP_FRAME_DSPARK_DRAFT, &bad_drafts[0],
                         sizeof(bad_drafts[0]) - 4u));
    assert(!ds4_tp_recv_command(&worker, &cmd, err, sizeof(err)));
    ds4_tp_command_free(&cmd);
    assert(ds4_tp_send_command_ack(&worker, 42, 0));
    assert(ds4_tp_wait_command_ack(&leader, 42, "rebuild", err, sizeof(err)));
    assert(ds4_tp_send_command_ack(&worker, 42, 1));
    assert(!ds4_tp_wait_command_ack(&leader, 42, "GLM MTP", err, sizeof(err)));
    close(fd[0]);
    close(fd[1]);
    puts("TP command tests: ok");
    return 0;
}
