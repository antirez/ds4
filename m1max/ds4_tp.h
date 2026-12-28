#ifndef DS4_TP_H
#define DS4_TP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include "ds4.h"

/* Tensor-parallel transport and lockstep protocol.
 *
 * Two ranks run the same logical model, each with one contiguous half of the
 * routed experts resident. Rank 0 (leader) is a normal frontend session that
 * mirrors every ds4_session_sync()/ds4_session_eval() call to rank 1 (worker)
 * over a TCP control socket, so both engines execute the identical graph
 * sequence.
 * Inside each decoded token, partial block outputs are exchanged through a
 * registered memory slab: two-sided RDMA SEND/RECV when RDMA over
 * Thunderbolt is available, or a full-duplex TCP exchange as fallback.
 *
 * Layering: ds4.c calls the session-mirroring and slab entry points;
 * ds4_metal.m only ever sees ds4_tp_gate_exchange() through a callback
 * registered with the GPU gate machinery.  Nothing here touches tensors.
 */

typedef struct ds4_tp ds4_tp;

enum {
    DS4_TP_GATE_ATTN = 0,
    DS4_TP_GATE_FFN = 1,
    DS4_TP_GATES_PER_LAYER = 2,

    DS4_TP_BATCH_MAX_ROWS = 1024,
    DS4_TP_BATCH_GATES_PER_LAYER = 2,
};
bool ds4_tp_failed(const ds4_tp *tp);
void ds4_tp_mark_failed(ds4_tp *tp);
/* Stop the data plane before freeing its registered buffers. No more gates
 * may be issued; free the transport after the engine has been unbound. */
void ds4_tp_detach_slab(ds4_tp *tp);
/* Negotiate one or two batch gates per layer before encoding the block.
 * Both ranks receive the smaller offered count. Slots are then consecutive
 * gate indices, not layer indices. Works with RDMA and TCP. */
int ds4_tp_batch_block_begin_gates(ds4_tp *tp, uint32_t rows, uint32_t n_layers,
                                  uint32_t *gates_per_layer);
int ds4_tp_batch_block_end(ds4_tp *tp);

int ds4_tp_send_session_create(ds4_tp *tp, uint64_t session_id, int ctx_size);
int ds4_tp_send_session_destroy(ds4_tp *tp, uint64_t session_id);
int ds4_tp_send_sync(ds4_tp *tp, uint64_t session_id,
                     const int *tokens, uint32_t n_tokens);
int ds4_tp_send_sync_multimodal(ds4_tp *tp, uint64_t session_id,
                                const int *tokens, uint32_t n_tokens,
                                const ds4_vision_span *images,
                                uint32_t image_count);
int ds4_tp_send_eval(ds4_tp *tp, uint64_t session_id,
                     uint64_t seq, int token);
int ds4_tp_send_rewind(ds4_tp *tp, uint64_t session_id, int pos);
/* State-only restore: ACK status 0 restored, 1 unavailable, -1 failed (closes).
 * No TP collectives or logits reply. Await ds4_tp_wait_command_status() before
 * mirroring replay EVALs; status 1 requires invalidation and full sync. */
int ds4_tp_send_spec_restore(ds4_tp *tp, uint64_t session_id, int pos);
int ds4_tp_send_invalidate(ds4_tp *tp, uint64_t session_id);
int ds4_tp_wait_command_ack(ds4_tp *tp, uint64_t session_id,
                            const char *operation, char *err, size_t errlen);
int ds4_tp_wait_command_status(ds4_tp *tp, uint64_t session_id, int *status,
                               const char *operation, char *err, size_t errlen);
/* Both ranks call at matching prefill boundaries. Cancellation is agreed
 * here, never sampled independently while either rank is inside a GPU gate. */
int ds4_tp_sync_checkpoint(ds4_tp *tp, uint32_t point, int current, int total,
                            bool requested, bool *cancelled);

/* Worker: blocks for the next mirrored command.  Frame types below; for
 * DS4_TP_FRAME_SYNC the token array is returned in *tokens / *n_tokens
 * (malloc'd, caller frees), for DS4_TP_FRAME_EVAL seq/token are filled. */
typedef enum {
    DS4_TP_FRAME_ERROR = -1,
    DS4_TP_FRAME_SYNC = 1,
    DS4_TP_FRAME_EVAL = 2,
    DS4_TP_FRAME_REWIND = 3,
    DS4_TP_FRAME_INVALIDATE = 4,
    DS4_TP_FRAME_STOP = 5,
    DS4_TP_FRAME_HASH = 6,
    DS4_TP_FRAME_RDMA_INFO = 7,
    DS4_TP_FRAME_SYNC_ACK = 8,
    DS4_TP_FRAME_RDMA_READY = 9,
    DS4_TP_FRAME_LOGITS = 10,
    DS4_TP_FRAME_VERIFY = 11,
    DS4_TP_FRAME_VERIFY_COMMIT = 12,
    DS4_TP_FRAME_SESSION_CREATE = 13,
    DS4_TP_FRAME_SESSION_DESTROY = 14,
    DS4_TP_FRAME_EVAL_BATCH = 15,
    DS4_TP_FRAME_MIXED_BATCH = 16,
    DS4_TP_FRAME_COMMAND_ACK = 17,
    DS4_TP_FRAME_SYNC_MULTIMODAL = 18,
    DS4_TP_FRAME_RDMA_WARM = 19,
    DS4_TP_FRAME_RDMA_POSTED = 20,
    DS4_TP_FRAME_GLM_MTP = 21,
    DS4_TP_FRAME_SYNC_CHECKPOINT = 22,
    DS4_TP_FRAME_DSPARK_DRAFT = 23,
    DS4_TP_FRAME_SPEC_RESTORE = 24,
} ds4_tp_frame_type;

/* Speculative verify mirroring.  The leader announces a draft block right
 * before both ranks run the expert-split batch verify; the worker then blocks
 * on the commit frame. A full commit keeps the entire verified block, a prefix
 * commit restores the matching verifier prefix on both ranks, and rollback
 * restores the original frontier before replaying token_count tokens. */
typedef enum {
    DS4_TP_VERIFY_ROLLBACK_REPLAY = 0,
    DS4_TP_VERIFY_COMMIT_FULL = 1,
    DS4_TP_VERIFY_COMMIT_PREFIX = 2,
} ds4_tp_verify_commit_mode;

int ds4_tp_send_verify(ds4_tp *tp, uint64_t session_id,
                       const int *drafts, uint32_t n);
/* VERIFY flags.  DS4_TP_VERIFY_HEAD_SPLIT: greedy block, each rank computes
 * the verify head on its vocabulary half and the ranks combine row top-1s
 * (ds4_tp_small_exchange); the worker then sends its half of the one row
 * the leader commits (ds4_tp_head_row_send/recv). */
#define DS4_TP_VERIFY_HEAD_SPLIT 1u
/* DS4_TP_VERIFY_DSPARK_TP: the block holds at least one row of the last
 * lockstep DRAFT's proposal, which the worker also holds and checks (a block
 * trimmed to its seed is unmarked); DS4_TP_VERIFY_DSPARK_SEED: the block
 * starts with the seed, so the proposal rows are drafts[1..]. */
#define DS4_TP_VERIFY_DSPARK_TP 2u
#define DS4_TP_VERIFY_DSPARK_SEED 4u
#define DS4_TP_VERIFY_FLAGS \
    (DS4_TP_VERIFY_HEAD_SPLIT | DS4_TP_VERIFY_DSPARK_TP | DS4_TP_VERIFY_DSPARK_SEED)
int ds4_tp_send_verify_flags(ds4_tp *tp, uint64_t session_id,
                             const int *drafts, uint32_t n, uint32_t flags);
int ds4_tp_send_verify_commit(ds4_tp *tp, int32_t mode, int32_t token_count);

#endif
