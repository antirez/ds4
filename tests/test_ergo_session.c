/* Run against the fixture and last-axis F32 reference written by
 * test_ergo_reference.py. Exercise the same public APIs as CLI and server. */
#include "../ds4.h"
#include "../ds4_gpu_mgpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int compare(const float *out, const float *ref, int n, int pos) {
    double dot = 0, a = 0, b = 0, worst = 0;
    int actual = 0, expected = 0;
    for (int i = 0; i < n; i++) {
        dot += (double)out[i] * ref[i];
        a += (double)out[i] * out[i];
        b += (double)ref[i] * ref[i];
        worst = fmax(worst, fabs((double)out[i] - ref[i]));
        if (out[i] > out[actual])
            actual = i;
        if (ref[i] > ref[expected])
            expected = i;
    }
    double cosine = dot / sqrt(a * b);
    if (!(cosine > 0.9995) || worst > 0.06 || actual != expected) {
        fprintf(stderr, "prefix %d: token %d (reference %d), cosine %.8f, max %.6f\n", pos, actual, expected,
                cosine, worst);
        return 0;
    }
    return 1;
}

static void collect_token(void *arg, int token) {
    ds4_tokens_push(arg, token);
}

/* The CLI's --temp 0 path uses the public one-shot generator. Exercise both
 * its prefill and subsequent greedy steps against ordinary session decode. */
static bool check_greedy(ds4_engine *e, ds4_session *s, const ds4_tokens *prompt) {
    ds4_tokens emitted = {0};
    ds4_tokens first = {.v = prompt->v, .len = 2};
    char err[160] = {0};
    bool ok = ds4_engine_generate_argmax(e, &first, 3, 24, collect_token, NULL, &emitted, NULL, NULL) == 0 &&
              emitted.len == 3 && ds4_session_sync(s, &first, err, sizeof(err)) == 0;
    for (int i = 0; ok && i < emitted.len; i++) {
        int token = ds4_session_argmax(s);
        ok = token == emitted.v[i] && ds4_session_eval(s, token, err, sizeof(err)) == 0;
    }
    ds4_tokens_free(&emitted);
    ds4_session_invalidate(s);
    return ok;
}

static int check_batch(ds4_engine *e, const int *ids, const float *ref, int n) {
    ds4_session *a = NULL, *b = NULL;
    float *out = malloc((size_t)n * sizeof(float));
    char err[160] = "";
    ds4_tokens two = {.v = (int *)ids, .len = 2}, three = {.v = (int *)ids, .len = 3};
    ds4_tokens six = {.v = (int *)ids, .len = 6};
    int ok = out && !ds4_session_create(&a, e, 12) && !ds4_session_create(&b, e, 12) &&
             !ds4_session_sync(a, &two, err, sizeof(err)) && !ds4_session_sync(b, &three, err, sizeof(err));
    ds4_decode_item items[] = {{a, ids[2]}, {b, ids[3]}};
    if (ok)
        ok = !ds4_sessions_eval_batch(items, 2, err, sizeof(err)) &&
             ds4_session_copy_logits(a, out, n) == n && compare(out, ref + 2 * n, n, 3) &&
             ds4_session_copy_logits(b, out, n) == n && compare(out, ref + 3 * n, n, 4);
    items[0].token = ids[3];
    if (ok)
        ok = !ds4_sessions_eval_batch_with_prefill(items, 1, b, &six, err, sizeof(err)) &&
             ds4_session_copy_logits(a, out, n) == n && compare(out, ref + 3 * n, n, 4) &&
             ds4_session_copy_logits(b, out, n) == n && compare(out, ref + 5 * n, n, 6);
    if (!ok) fprintf(stderr, "Ergo batched sessions failed: %s\n", err);
    ds4_session_free(b);
    ds4_session_free(a);
    free(out);
    return ok;
}

/* Older Ergo payloads serialized the same BF16 values as 32-bit words. */
static bool load_legacy_snapshot(ds4_session *s, const ds4_session_snapshot *snap, int pos, int vocab,
                                 char *err, size_t errlen) {
    size_t base = (DS4_SESSION_PAYLOAD_U32_FIELDS + (size_t)pos + vocab) * sizeof(uint32_t) + 64;
    if (snap->len <= base || (snap->len - base) % 2 || snap->ptr[10 * sizeof(uint32_t)] != 1)
        return false;
    ds4_session_snapshot old = {.len = base + 2 * (snap->len - base)};
    old.ptr = malloc(old.len);
    if (!old.ptr)
        return false;
    memcpy(old.ptr, snap->ptr, base);
    memset(old.ptr + 10 * sizeof(uint32_t), 0, sizeof(uint32_t));
    for (size_t j = 0; j < snap->len - base; j += sizeof(uint16_t)) {
        uint16_t half;
        memcpy(&half, snap->ptr + base + j, sizeof(half));
        uint32_t word = (uint32_t)half << 16;
        memcpy(old.ptr + base + 2 * j, &word, sizeof(word));
    }
    bool ok = ds4_session_load_snapshot(s, &old, err, errlen) == 0;
    ds4_session_snapshot_free(&old);
    return ok;
}

typedef struct {
    ds4_session *session;
    const float *ref;
    float *out;
    int vocab, target, shown, chunks;
    bool stop, bad;
} progress_check;

static void check_progress(void *arg, const char *event, int current, int total) {
    progress_check *p = arg;
    if (total != p->target || current < p->shown || current > total)
        p->bad = true;
    p->shown = current;
    if (!strcmp(event, "prefill_chunk")) {
        p->chunks++;
        if (current < 1 || ds4_session_pos(p->session) != current ||
            ds4_session_copy_logits(p->session, p->out, p->vocab) != p->vocab ||
            !compare(p->out, p->ref + (size_t)(current - 1) * p->vocab, p->vocab, current))
            p->bad = true;
    } else if (strcmp(event, "prefill_display")) {
        p->bad = true;
    }
}

static bool stop_mid_chunk(void *arg) {
    progress_check *p = arg;
    return p->stop && p->shown > 1;
}

static bool check_interrupt(ds4_session *s, ds4_tokens *tokens, float *out, const float *ref, int vocab) {
    progress_check p = {.session = s, .target = tokens->len, .ref = ref, .out = out, .vocab = vocab, .stop = true};
    char err[160] = "";
    ds4_tokens first = {.v = tokens->v, .len = 1};
    ds4_session_invalidate(s);
    if (ds4_session_sync(s, &first, err, sizeof(err))) return false;
    ds4_session_set_progress(s, check_progress, &p);
    ds4_session_set_display_progress(s, check_progress, &p);
    ds4_session_set_cancel(s, stop_mid_chunk, &p);
    bool ok = ds4_session_sync(s, tokens, err, sizeof(err)) == DS4_SESSION_SYNC_INTERRUPTED &&
              !p.bad && !p.chunks && p.shown > 1;
    p.stop = false;
    p.shown = 0;
    ok = ok && !ds4_session_sync(s, tokens, err, sizeof(err)) && !p.bad && p.chunks > 1 && p.shown == tokens->len;
    ds4_session_set_cancel(s, NULL, NULL);
    ds4_session_set_progress(s, NULL, NULL);
    ds4_session_set_display_progress(s, NULL, NULL);
    return ok;
}

/* Remove the last routed down projection from a private copy of the fixture.
 * A short SSD read must fail the current request. Once the file is restored,
 * retrying the token in the same session must reproduce every original logit. */
static bool check_read_retry(ds4_engine_options options, const int *ids, int n) {
    char path[] = "/tmp/ds4-ergo-read-XXXXXX", err[160] = "";
    FILE *src = fopen(options.model_path, "rb");
    int fd = mkstemp(path);
    ds4_engine *e = NULL;
    ds4_session *s = NULL;
    ds4_session_snapshot snap = {0};
    unsigned char *data = NULL;
    size_t logits_bytes = (size_t)n * sizeof(float);
    float *expected = malloc(logits_bytes), *got = malloc(logits_bytes);
    bool ok = false;
    /* Six 256x256 Q2_K matrices rounded to the fixture's 16 KiB alignment. */
    const long tail = 128 * 1024;
    if (!src || fd < 0 || !expected || !got || fseek(src, 0, SEEK_END)) goto done;
    long size = ftell(src);
    if (size <= tail || size > 16 * 1024 * 1024 || fseek(src, 0, SEEK_SET)) goto done;
    data = malloc((size_t)size);
    if (!data || fread(data, 1, (size_t)size, src) != (size_t)size ||
        write(fd, data, (size_t)size) != size) goto done;
    options.model_path = path;
    options.ssd_streaming_cache_experts = 1;
    options.ssd_streaming_cold = true;
    ds4_tokens first = {.v = (int *)ids, .len = 1};
    if (ds4_engine_open(&e, &options) || ds4_session_create(&s, e, 24) ||
        ds4_session_sync(s, &first, err, sizeof(err)) || ds4_session_save_snapshot(s, &snap, err, sizeof(err)) ||
        ds4_session_eval(s, ids[1], err, sizeof(err)) || ds4_session_copy_logits(s, expected, n) != n ||
        ds4_session_load_snapshot(s, &snap, err, sizeof(err)) || ftruncate(fd, size - tail)) goto done;
    if (!ds4_session_eval(s, ids[1], err, sizeof(err)) ||
        !ds4_session_eval(s, ids[1], err, sizeof(err)) ||
        pwrite(fd, data + size - tail, (size_t)tail, size - tail) != tail ||
        ds4_session_eval(s, ids[1], err, sizeof(err)) || ds4_session_copy_logits(s, got, n) != n) goto done;
    ok = memcmp(got, expected, logits_bytes) == 0;
done:
    if (!ok) fprintf(stderr, "Ergo SSD read retry failed: %s\n", err);
    ds4_session_snapshot_free(&snap);
    ds4_session_free(s);
    ds4_engine_close(e);
    free(expected);
    free(got);
    free(data);
    if (src) fclose(src);
    if (fd >= 0) { close(fd); unlink(path); }
    return ok;
}

/* A smaller GPU allocation can still run the same context by prefilling in
 * shorter chunks. Explicit chunk sizes retain their admission semantics. */
static bool check_prefill_budget(ds4_engine_options options) {
    ds4_gpu_config gpu = {.n_gpus = 1, .vram_bytes = {6u << 20}};
    ds4_engine *e = NULL;
    ds4_session *s = NULL;
    ds4_tokens prompt = {0};
    char err[160] = "";
    options.prefill_chunk = 512;
    bool ok = !ds4_engine_create_with_gpu_config(&e, &options, &gpu) && ds4_session_create(&s, e, 512);
    ds4_session_free(s);
    ds4_engine_close(e);
    e = NULL;
    s = NULL;
    options.prefill_chunk = 0;
    ok = ok && !ds4_engine_create_with_gpu_config(&e, &options, &gpu) && !ds4_session_create(&s, e, 512);
    if (ok) {
        ds4_tokenize_text(e, "ab ab xyz!?", &prompt);
        ok = ds4_session_prefill_cap(s) > 0 && ds4_session_prefill_cap(s) < 512 &&
             !ds4_session_sync(s, &prompt, err, sizeof(err));
    }
    ds4_tokens_free(&prompt);
    ds4_session_free(s);
    ds4_engine_close(e);
    return ok;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s model.gguf reference.f32\n", argv[0]);
        return 2;
    }
#ifdef __APPLE__
    const ds4_backend backend = DS4_BACKEND_METAL;
#else
    const ds4_backend backend = DS4_BACKEND_CUDA;
#endif
    ds4_engine_options options = {.model_path = argv[1],
                                  .backend = backend,
                                  .ssd_streaming = true,
                                  .ssd_streaming_cache_experts = 2,
                                  .ssd_streaming_preload_experts = 2,
                                  .prefill_chunk = 3};
    ds4_engine *e = NULL;
    ds4_session *s = NULL;
    ds4_session_snapshot snap = {0};
    ds4_tokens tokens = {0};
    char err[256] = "";
    float *out = NULL, *ref = NULL, *saved = NULL;
    FILE *f = NULL;
    int rc = 1;
    if (!check_prefill_budget(options)) goto done;
    ds4_engine_options wrong = options;
    wrong.backend = backend == DS4_BACKEND_METAL ? DS4_BACKEND_CUDA : DS4_BACKEND_METAL;
    if (!ds4_engine_open(&e, &wrong))
        goto done;
    ds4_gpu_config gpu = {.n_gpus = 1, .vram_bytes = {1}};
    if (!ds4_engine_create_with_gpu_config(&e, &options, &gpu))
        goto done;
    gpu.vram_bytes[0] = UINT64_C(1) << 30;
    gpu.device_indices[0] = 1000;
    if (!ds4_engine_create_with_gpu_config(&e, &options, &gpu))
        goto done;
    gpu.device_indices[0] = 0;
    /* A byte budget smaller than a pair must fail without reserving the
     * device. A one-pair cache then exercises routing in multiple waves. */
    options.ssd_streaming_cache_bytes = 1;
    if (ds4_engine_open(&e, &options) || !ds4_session_create(&s, e, 24))
        goto done;
    ds4_engine_close(e);
    e = NULL;
    options.ssd_streaming_cache_bytes = 0;
    options.ssd_streaming_cache_experts = 1;
    if (ds4_engine_create_with_gpu_config(&e, &options, &gpu) || ds4_session_create(&s, e, 24))
        goto done;
    /* Three local rings hold window + chunk rows. The fourth layer keeps all
     * 24 rows. Both planes use two heads of 32 BF16 elements per row. */
    ds4_context_memory memory = ds4_context_memory_estimate_with_prefill_mode(backend, 24, 3, true);
    if (memory.raw_bytes != (3 * (4 + 3) + 24) * 2 * 2 * 32 * sizeof(uint16_t))
        goto done;
    ds4_tokenize_text(e, "ab ab xyz!?", &tokens);
    const int ids[] = {333, 334, 328, 289, 290, 291, 331, 332};
    const int n = ds4_engine_vocab_size(e);
    if (tokens.len != 8 || memcmp(tokens.v, ids, sizeof(ids)) || ds4_engine_routed_quant_bits(e) != 2)
        goto done;
    if (ds4_engine_head_test(e, &tokens) == 0 || ds4_engine_metal_graph_full_test(e, &tokens) == 0)
        goto done;
    size_t bytes = (size_t)n * sizeof(float);
    ref = malloc(bytes * tokens.len);
    out = malloc(bytes);
    saved = malloc(bytes);
    f = fopen(argv[2], "rb");
    if (!ref || !out || !saved || !f || fread(ref, bytes, tokens.len, f) != (size_t)tokens.len ||
        fgetc(f) != EOF)
        goto done;
    if (!check_interrupt(s, &tokens, out, ref, n) || !check_batch(e, ids, ref, n) ||
        !check_greedy(e, s, &tokens))
        goto done;
    for (int i = 0; i < tokens.len; i++) {
        ds4_tokens first = {.v = tokens.v, .len = 1};
        int status =
            i ? ds4_session_eval(s, ids[i], err, sizeof(err)) : ds4_session_sync(s, &first, err, sizeof(err));
        if (status || ds4_session_copy_logits(s, out, n) != n || !compare(out, ref + (size_t)i * n, n, i + 1))
            goto done;
    }
    /* Full prefill across multiple cache evictions and a wrapped local ring. */
    ds4_session_invalidate(s);
    if (ds4_session_sync(s, &tokens, err, sizeof(err)) || ds4_session_copy_logits(s, out, n) != n ||
        !compare(out, ref + 7 * n, n, 8) || ds4_session_save_snapshot(s, &snap, err, sizeof(err)))
        goto done;
    if (ds4_session_eval(s, ids[0], err, sizeof(err)) || ds4_session_copy_logits(s, saved, n) != n)
        goto done;
    ds4_session_free(s);
    s = NULL;
    if (ds4_session_create(&s, e, 12) || ds4_session_load_snapshot(s, &snap, err, sizeof(err)) ||
        ds4_session_eval(s, ids[0], err, sizeof(err)) || ds4_session_copy_logits(s, out, n) != n ||
        memcmp(out, saved, bytes))
        goto done;
    if (!load_legacy_snapshot(s, &snap, tokens.len, n, err, sizeof(err)) ||
        ds4_session_eval(s, ids[0], err, sizeof(err)) || ds4_session_copy_logits(s, out, n) != n ||
        memcmp(out, saved, bytes))
        goto done;
    ds4_session_rewind(s, 2);
    if (ds4_session_eval(s, ids[2], err, sizeof(err)) || ds4_session_copy_logits(s, out, n) != n ||
        !compare(out, ref + 2 * n, n, 3))
        goto done;
    if (ds4_session_sync(s, &tokens, err, sizeof(err)) || ds4_session_copy_logits(s, out, n) != n ||
        !compare(out, ref + 7 * n, n, 8))
        goto done;
    ds4_tokens edit = {.v = tokens.v + 2, .len = tokens.len - 2};
    if (ds4_session_sync(s, &edit, err, sizeof(err)) || ds4_session_copy_logits(s, saved, n) != n)
        goto done;
    ds4_session_invalidate(s);
    if (ds4_session_sync(s, &edit, err, sizeof(err)) || ds4_session_copy_logits(s, out, n) != n ||
        memcmp(out, saved, bytes))
        goto done;
    /* A corrupt payload must not appear usable. A fresh sync must still work. */
    snap.len--;
    if (!ds4_session_load_snapshot(s, &snap, err, sizeof(err)))
        goto done;
    if (ds4_session_sync(s, &tokens, err, sizeof(err)) || ds4_session_copy_logits(s, out, n) != n ||
        !compare(out, ref + 7 * n, n, 8))
        goto done;
    /* The fixture has three routed layers of six experts each. Fourteen
     * slots can stage two layers and retain two independent LRU entries. */
    ds4_tokens long_prompt = {0};
    for (int j = 0; j < 96; j++)
        ds4_tokens_push(&long_prompt, ids[j % 8]);
    bool match = true;
    for (int pass = 0; pass < 2 && match; pass++) {
        ds4_session_free(s); s = NULL;
        ds4_engine_close(e); e = NULL;
        options.ssd_streaming_cache_experts = pass ? 14 : 2;
        options.prefill_chunk = 48;
        if (ds4_engine_open(&e, &options) || ds4_session_create(&s, e, 112) ||
            ds4_session_sync(s, &long_prompt, err, sizeof(err)) ||
            ds4_session_eval(s, ids[0], err, sizeof(err)) ||
            ds4_session_copy_logits(s, pass ? out : saved, n) != n)
            match = false;
    }
    ds4_tokens_free(&long_prompt);
    if (!match || memcmp(out, saved, bytes)) goto done;
    ds4_session_free(s); s = NULL;
    ds4_engine_close(e); e = NULL;
    if (!check_read_retry(options, ids, n)) goto done;
    puts("Ergo reference, SSD eviction and retry, prefill, decode, rewind and snapshots passed");
    rc = 0;
done:
    if (rc)
        fprintf(stderr, "Ergo session check failed: %s\n", err);
    if (f)
        fclose(f);
    free(out);
    free(saved);
    free(ref);
    ds4_session_snapshot_free(&snap);
    ds4_tokens_free(&tokens);
    ds4_session_free(s);
    if (e)
        ds4_engine_close(e);
    return rc;
}
