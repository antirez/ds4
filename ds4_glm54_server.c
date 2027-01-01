/* Reuse ds4's tokenizer, session checkpoints and sampler without opening a GGUF. */
#define DS4_GLM54_SERVER 1
#include "ds4_glm54_server.h"

static int glm54_server_prefill(ds4_session *s, const ds4_tokens *prompt,
                                char *err, size_t errlen);
#include "ds4_glm54.c"

typedef struct {
    ds4_engine engine;
    const char *root;
    char *vocab_storage;
} glm54_server_engine;

ds4_engine *glm54_server_open(const ds4_engine_options *opt) {
    ds4_acquire_instance_lock();
    glm54_server_engine *owner = xcalloc(1, sizeof(*owner));
    ds4_engine *e = &owner->engine;
    owner->root = opt->model_path;
    g_ds4_shape = DS4_SHAPE_GLM52;
    g_ds4_shape.name = "GLM 5.4";
    /* The output projection includes padding with no corresponding token. */
    g_ds4_shape.n_vocab = GLM54_TEXT_TOKENS;
    if (!glm54_init_vocab(&e->vocab, owner->root, &owner->vocab_storage) ||
        !glm54_open(owner->root, opt->context_size, opt->glm_mtp)) {
        fprintf(stderr, "ds4-glm54-server: cannot open checkpoint %s\n", owner->root);
        vocab_free(&e->vocab);
        free(owner->vocab_storage);
        free(owner);
        ds4_release_instance_lock();
        return NULL;
    }
    e->vocab.endoftext_id = e->vocab.eos_id;
    e->backend = DS4_BACKEND_METAL;
    e->glm_mtp = opt->glm_mtp;
    e->prefill_chunk = GLM54_BATCH;
    e->vision_ready = true;
    e->vision_start_token = 154830;
    e->vision_end_token = 154831;
    e->vision_image_token = 154854;
    return e;
}

void glm54_server_close(ds4_engine *e) {
    glm54_server_engine *owner = (glm54_server_engine *)e;
    glm54_close();
    vocab_free(&e->vocab);
    free(owner->vocab_storage);
    free(owner);
    ds4_release_instance_lock();
}

bool glm54_server_image(ds4_engine *e, const uint8_t *bytes, size_t size,
                        ds4_vision_embedding *out, char *err, size_t errlen) {
    const glm54_server_engine *owner = (const glm54_server_engine *)e;
    return glm54_encode_image(owner->root, bytes, size, out, err, errlen);
}

ds4_session *glm54_server_session(ds4_engine *e, int ctx_size) {
    ds4_session *s = xcalloc(1, sizeof(*s));
    s->engine = e;
    s->ctx_size = ctx_size;
    s->prefill_cap = GLM54_BATCH;
    s->logits = xmalloc(GLM54_TEXT_TOKENS * sizeof(float));
    s->sample_probs = xmalloc(GLM54_TEXT_TOKENS * sizeof(float));
    return s;
}

/* The image encoder shares the runtime and can run between decode steps. Keep
 * a session-owned logit row even when the next request reuses the whole KV. */
static int glm54_server_commit(ds4_session *s, const int *tokens, int count,
                               const float *logits, char *err, size_t errlen) {
    for (int i = 0; i < GLM54_TEXT_TOKENS; i++) {
        if (!isfinite(logits[i])) {
            snprintf(err, errlen, "GLM-5.4 returned a nonfinite score at token %d", i);
            ds4_session_invalidate(s);
            return 1;
        }
    }
    for (int i = 0; i < count; i++) token_vec_push(&s->checkpoint, tokens[i]);
    memcpy(s->logits, logits, GLM54_TEXT_TOKENS * sizeof(float));
    s->checkpoint_valid = true;
    return 0;
}

/* ds4_session_sync validates image identities before entering this path. */
static int glm54_server_prefill(ds4_session *s, const ds4_tokens *prompt,
                                char *err, size_t errlen) {
    if (!s->checkpoint_valid || !ds4_tokens_starts_with(prompt, &s->checkpoint)) {
        glm54_reset();
        ds4_session_invalidate(s);
    }
    const int start = s->checkpoint.len;
    if (start == prompt->len) return 0;
    // Appending user text moves the final assistant and thinking controls.
    const ds4_vocab *v = &s->engine->vocab;
    int anchor = prompt->len;
    if (anchor && prompt->v[anchor-1] == v->think_end_id) anchor--;
    if (anchor && prompt->v[anchor-1] == v->think_start_id) anchor--;
    if (anchor && prompt->v[anchor-1] == v->assistant_id) anchor--;
    else anchor = prompt->len;
    if (s->sync_image_count) {
        glm54_forget_prompt();
        anchor = 0;
    }
    const float *logits = NULL;
    for (int pos = start; pos < prompt->len;) {
        if (ds4_session_cancelled(s)) {
            ds4_session_invalidate(s);
            snprintf(err, errlen, "interrupted");
            return DS4_SESSION_SYNC_INTERRUPTED;
        }
        const int remaining = prompt->len - pos;
        const int count = remaining < GLM54_BATCH ? remaining : GLM54_BATCH;
        const int save = pos < anchor && anchor <= pos + count ? anchor - pos : 0;
        if (!glm54_prefill(prompt->v + pos, count, s->sync_images, (uint32_t)s->sync_image_count,
                           save, count == remaining ? &logits : NULL)) {
            ds4_session_invalidate(s);
            snprintf(err, errlen, "GLM prefill failed at token %d", pos);
            return 1;
        }
        pos += count;
        const bool report = pos == prompt->len || (pos - start) % 256 == 0;
        ds4_session_report_progress(s, report ? "prefill_chunk" : "prefill_display", pos, prompt->len);
    }
    return glm54_server_commit(s, prompt->v + start, prompt->len - start, logits, err, errlen);
}

int glm54_server_decode(ds4_session *s, int token, bool verify, int accepted[2],
                        int *count, char *err, size_t errlen) {
    const int room = s->ctx_size - s->checkpoint.len;
    if (!s->checkpoint_valid || room < (verify ? 2 : 1) || (unsigned)token >= GLM54_TEXT_TOKENS) {
        snprintf(err, errlen, "invalid GLM decode at token %d", s->checkpoint.len);
        return 1;
    }
    const float *logits = NULL;
    accepted[0] = token;
    int n = 1;
    if (verify) n = glm54_verify(token, &accepted[1], &logits);
    else logits = glm54_step(token, true);
    if (n < 1 || !logits || (n == 2 && (unsigned)accepted[1] >= GLM54_TEXT_TOKENS)) {
        snprintf(err, errlen, "GLM decode failed at token %d", s->checkpoint.len);
        ds4_session_invalidate(s);
        return 1;
    }
    *count = n;
    return glm54_server_commit(s, accepted, n, logits, err, errlen);
}
