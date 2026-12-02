/* End-to-end tests for Amazon Ergo DSpark speculative decoding.
 * Usage: test_ergo_dspark <target.gguf> <dspark.gguf> [oracle_dir] */
#include "../ds4.h"
#include "../ds4_gpu_mgpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int ds4_session_ergo_dspark_probe(ds4_session *s, int first_token, int *out_tokens,
                                         float *out_step_logits, float *out_conf_probs, int max_steps);

static bool parse_int_array_json(const char *path, int *out, int max_n, int *out_n) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return false;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return false;
    }
    long sz = ftell(f);
    if (sz <= 0 || sz > (1 << 20) || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return false;
    }
    char *buf = malloc((size_t)sz + 1);
    if (!buf) {
        fclose(f);
        return false;
    }
    size_t rd = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[rd] = '\0';
    int count = 0;
    const char *p = buf;
    while (*p && count < max_n) {
        while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == '[' || *p == ','))
            p++;
        if (!*p || *p == ']')
            break;
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p)
            break;
        out[count++] = (int)v;
        p = end;
    }
    free(buf);
    *out_n = count;
    return count > 0;
}

static bool parse_float_array_json(const char *path, float *out, int max_n, int *out_n) {
    FILE *f = fopen(path, "rb");
    if (!f)
        return false;
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return false;
    }
    long sz = ftell(f);
    if (sz <= 0 || sz > (1 << 20) || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        return false;
    }
    char *buf = malloc((size_t)sz + 1);
    if (!buf) {
        fclose(f);
        return false;
    }
    size_t rd = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    buf[rd] = '\0';
    int count = 0;
    const char *p = buf;
    while (*p && count < max_n) {
        while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == '[' || *p == ','))
            p++;
        if (!*p || *p == ']')
            break;
        char *end = NULL;
        float v = strtof(p, &end);
        if (end == p)
            break;
        out[count++] = v;
        p = end;
    }
    free(buf);
    *out_n = count;
    return count > 0;
}

static bool check_logits_finite(const float *logits, int vocab) {
    for (int i = 0; i < vocab; i++) {
        if (!isfinite(logits[i]))
            return false;
    }
    return true;
}

static double cosine_f32(const float *a, const float *b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i]))
            return -1.0;
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    if (na <= 0.0 || nb <= 0.0)
        return 0.0;
    return dot / sqrt(na * nb);
}

static bool test_oracle(ds4_engine *e, const char *oracle_dir) {
    char path[512], err[160] = "";
    int prompt_ids[64] = {2, 10, 11, 12};
    int prompt_len = 4;
    snprintf(path, sizeof(path), "%s/tokens.json", oracle_dir);
    int parsed_n = 0;
    if (parse_int_array_json(path, prompt_ids, 64, &parsed_n) && parsed_n >= 2)
        prompt_len = parsed_n;

    int ref_tokens[32] = {0}, n_ref_tok = 0;
    float ref_conf[32] = {0};
    int n_ref_conf = 0;
    snprintf(path, sizeof(path), "%s/draft_tokens.json", oracle_dir);
    if (!parse_int_array_json(path, ref_tokens, 32, &n_ref_tok)) {
        fprintf(stderr, "oracle: cannot read %s\n", path);
        return false;
    }
    snprintf(path, sizeof(path), "%s/confidence_probs.json", oracle_dir);
    if (!parse_float_array_json(path, ref_conf, 32, &n_ref_conf) || n_ref_conf != n_ref_tok) {
        fprintf(stderr, "oracle: cannot read %s\n", path);
        return false;
    }

    int vocab = ds4_engine_vocab_size(e);
    size_t step_bytes = (size_t)n_ref_tok * (size_t)vocab * sizeof(float);
    float *ref_logits = malloc(step_bytes);
    float *got_logits = malloc(step_bytes);
    if (!ref_logits || !got_logits) {
        free(ref_logits);
        free(got_logits);
        return false;
    }
    snprintf(path, sizeof(path), "%s/draft_step_logits.f32", oracle_dir);
    FILE *fl = fopen(path, "rb");
    if (!fl || fread(ref_logits, 1, step_bytes, fl) != step_bytes) {
        fprintf(stderr, "oracle: cannot read %s\n", path);
        if (fl)
            fclose(fl);
        free(ref_logits);
        free(got_logits);
        return false;
    }
    fclose(fl);

    ds4_session *s = NULL;
    bool ok = false;
    ds4_tokens ctx_toks = {.v = prompt_ids, .len = prompt_len - 1};
    int anchor = prompt_ids[prompt_len - 1];
    int got_tokens[32] = {0};
    float got_conf[32] = {0};

    if (ds4_session_create(&s, e, 128) ||
        ds4_session_sync(s, &ctx_toks, err, sizeof(err))) {
        fprintf(stderr, "oracle: session setup failed: %s\n", err);
        goto done;
    }

    int steps = ds4_session_ergo_dspark_probe(s, anchor, got_tokens, got_logits, got_conf, n_ref_tok);
    if (steps != n_ref_tok) {
        fprintf(stderr, "oracle: probe returned %d steps, expected %d\n", steps, n_ref_tok);
        goto done;
    }

    ok = true;
    for (int i = 0; i < steps; i++) {
        double cos_sim = cosine_f32(got_logits + (size_t)i * vocab, ref_logits + (size_t)i * vocab, vocab);
        float conf_err = fabsf(got_conf[i] - ref_conf[i]);
        if (!(cos_sim > 0.999) || got_tokens[i] != ref_tokens[i] || !(conf_err < 1e-3f)) {
            fprintf(stderr,
                    "oracle mismatch step %d: tok=%d (ref %d), cos=%.6f, conf=%.6f (ref %.6f, err=%.6f)\n",
                    i, got_tokens[i], ref_tokens[i], cos_sim, got_conf[i], ref_conf[i], conf_err);
            ok = false;
        }
    }
    if (ok)
        printf("PASS: oracle comparison (%d draft steps matched)\n", steps);

done:
    ds4_session_free(s);
    free(ref_logits);
    free(got_logits);
    return ok;
}

static bool test_greedy_identity(const char *target_path, const char *dspark_path, bool ssd_streaming) {
    ds4_engine_options opt = {0};
    opt.backend = DS4_BACKEND_CUDA;
    opt.model_path = target_path;
    opt.mtp_path = dspark_path;
    opt.dspark = true;
    opt.ssd_streaming = ssd_streaming;
    if (ssd_streaming) {
        opt.ssd_streaming_cache_experts = 2;
        opt.ssd_streaming_cold = true;
    }

    ds4_engine *e = NULL;
    if (ds4_engine_open(&e, &opt)) {
        fprintf(stderr, "greedy: ds4_engine_open failed (ssd=%d)\n", (int)ssd_streaming);
        return false;
    }

    int draft_tokens = ds4_engine_mtp_draft_tokens(e);
    if (draft_tokens <= 1) {
        fprintf(stderr, "greedy: expected draft_tokens > 1, got %d\n", draft_tokens);
        ds4_engine_close(e);
        return false;
    }

    ds4_session *base = NULL, *spec = NULL;
    char err[160] = "";
    int prompt_arr[] = {2, 10, 11, 12, 13, 14};
    ds4_tokens prompt = {.v = prompt_arr, .len = 6};
    int baseline[24] = {0}, speculative[24] = {0};
    bool ok = false;

    if (ds4_session_create(&base, e, 128) || ds4_session_create(&spec, e, 128) ||
        ds4_session_sync(base, &prompt, err, sizeof(err)) ||
        ds4_session_sync(spec, &prompt, err, sizeof(err))) {
        fprintf(stderr, "greedy: session init/sync failed: %s\n", err);
        goto done;
    }

    for (int i = 0; i < 24; i++) {
        int tok = ds4_session_argmax(base);
        baseline[i] = tok;
        if (ds4_session_eval(base, tok, err, sizeof(err))) {
            fprintf(stderr, "greedy: baseline eval failed at %d: %s\n", i, err);
            goto done;
        }
    }

    int pos = 0;
    while (pos < 24) {
        int first = ds4_session_argmax(spec);
        int accepted[32] = {0};
        int n = ds4_session_eval_speculative_argmax(spec, first, 24 - pos, -1, accepted, 32, err,
                                                    sizeof(err));
        if (n <= 0) {
            fprintf(stderr, "greedy: speculative eval failed at %d: %s\n", pos, err);
            goto done;
        }
        for (int j = 0; j < n && pos < 24; j++)
            speculative[pos++] = accepted[j];
    }

    ok = memcmp(baseline, speculative, sizeof(baseline)) == 0;
    if (!ok) {
        fprintf(stderr, "greedy: token mismatch (ssd=%d)\n", (int)ssd_streaming);
        for (int i = 0; i < 24; i++) {
            if (baseline[i] != speculative[i]) {
                fprintf(stderr, "  first diff at %d: base=%d spec=%d\n", i, baseline[i], speculative[i]);
                break;
            }
        }
    } else {
        printf("PASS: greedy identity 24 tokens (ssd=%d)\n", (int)ssd_streaming);
    }

done:
    ds4_session_free(spec);
    ds4_session_free(base);
    ds4_engine_close(e);
    return ok;
}

static bool test_exact_sampling_and_rewind(const char *target_path, const char *dspark_path) {
    ds4_engine_options opt = {0};
    opt.backend = DS4_BACKEND_CUDA;
    opt.model_path = target_path;
    opt.mtp_path = dspark_path;
    opt.dspark = true;
    opt.dspark_exact_sampling = true;

    ds4_engine *e = NULL;
    if (ds4_engine_open(&e, &opt)) {
        fprintf(stderr, "exact: ds4_engine_open failed\n");
        return false;
    }

    ds4_session *s = NULL;
    char err[160] = "";
    int prompt_arr[] = {2, 10, 11, 12, 13, 14};
    ds4_tokens prompt = {.v = prompt_arr, .len = 6};
    int vocab = ds4_engine_vocab_size(e);
    float *logits = malloc((size_t)vocab * sizeof(float));
    bool ok = false;

    if (!logits || ds4_session_create(&s, e, 128) ||
        ds4_session_sync(s, &prompt, err, sizeof(err))) {
        fprintf(stderr, "exact: setup failed: %s\n", err);
        goto done;
    }

    uint64_t rng = 0x123456789abcdef0ULL;
    int total = 0;
    int last_pos_before = 6;
    while (total < 24) {
        int first = ds4_session_sample(s, 0.8f, 0, 0.95f, 0.0f, &rng);
        if (first < 0 || first >= vocab) {
            fprintf(stderr, "exact: invalid sampled first token %d\n", first);
            goto done;
        }
        last_pos_before = ds4_session_pos(s);
        int accepted[32] = {0};
        int n = ds4_session_eval_speculative(s, first, 24 - total, -1, 0.8f, 0, 0.95f, 0.0f, &rng,
                                             accepted, 32, err, sizeof(err));
        if (n <= 0) {
            fprintf(stderr, "exact: speculative eval failed: %s\n", err);
            goto done;
        }
        for (int j = 0; j < n; j++) {
            if (accepted[j] < 0 || accepted[j] >= vocab) {
                fprintf(stderr, "exact: invalid accepted token %d\n", accepted[j]);
                goto done;
            }
        }
        if (ds4_session_copy_logits(s, logits, vocab) != vocab || !check_logits_finite(logits, vocab)) {
            fprintf(stderr, "exact: non-finite logits\n");
            goto done;
        }
        total += n;
        if (ds4_session_pos(s) != 6 + total) {
            fprintf(stderr, "exact: pos mismatch %d != %d\n", ds4_session_pos(s), 6 + total);
            goto done;
        }
    }

    if (!ds4_session_rewind_speculative(s, last_pos_before)) {
        fprintf(stderr, "exact: ds4_session_rewind_speculative(%d) failed\n", last_pos_before);
        goto done;
    }
    if (ds4_session_pos(s) != last_pos_before ||
        ds4_session_copy_logits(s, logits, vocab) != vocab || !check_logits_finite(logits, vocab)) {
        fprintf(stderr, "exact: post-rewind state invalid\n");
        goto done;
    }

    ok = true;
    printf("PASS: exact sampling + speculative rewind\n");

done:
    free(logits);
    ds4_session_free(s);
    ds4_engine_close(e);
    return ok;
}

static bool test_confidence_pruning(const char *target_path, const char *dspark_path) {
    ds4_engine_options opt = {0};
    opt.backend = DS4_BACKEND_CUDA;
    opt.model_path = target_path;
    opt.mtp_path = dspark_path;
    opt.dspark = true;
    opt.dspark_confidence_threshold = 0.9999f;
    opt.dspark_confidence_threshold_set = true;

    ds4_engine *e = NULL;
    ds4_session *s = NULL;
    char err[160] = "";
    int prompt_arr[] = {2, 10, 11, 12};
    ds4_tokens prompt = {.v = prompt_arr, .len = 4};
    bool ok = false;

    if (ds4_engine_open(&e, &opt) || ds4_session_create(&s, e, 64) ||
        ds4_session_sync(s, &prompt, err, sizeof(err))) {
        fprintf(stderr, "conf: setup failed: %s\n", err);
        goto done;
    }
    int first = ds4_session_argmax(s);
    int accepted[32] = {0};
    int n = ds4_session_eval_speculative_argmax(s, first, 16, -1, accepted, 32, err, sizeof(err));
    if (n != 1 || accepted[0] != first) {
        fprintf(stderr, "conf: expected n=1 under threshold=0.9999, got n=%d\n", n);
        goto done;
    }
    ok = true;
    printf("PASS: confidence pruning fallback\n");

done:
    ds4_session_free(s);
    ds4_engine_close(e);
    return ok;
}

static bool test_long_context_wrap_and_snapshot(const char *target_path, const char *dspark_path) {
    ds4_engine_options opt = {0};
    opt.backend = DS4_BACKEND_CUDA;
    opt.model_path = target_path;
    opt.mtp_path = dspark_path;
    opt.dspark = true;

    ds4_engine *e = NULL;
    ds4_session *s = NULL;
    ds4_session_snapshot snap = {0};
    char err[160] = "";
    int vocab = 0;
    float *expected = NULL, *got = NULL;
    bool ok = false;

    if (ds4_engine_open(&e, &opt)) {
        fprintf(stderr, "wrap: ds4_engine_open failed\n");
        return false;
    }
    vocab = ds4_engine_vocab_size(e);
    expected = malloc((size_t)vocab * sizeof(float));
    got = malloc((size_t)vocab * sizeof(float));
    if (!expected || !got || ds4_session_create(&s, e, 1280)) {
        fprintf(stderr, "wrap: session create failed\n");
        goto done;
    }

    int long_arr[1100];
    for (int i = 0; i < 1100; i++)
        long_arr[i] = 2 + (i % 15);
    ds4_tokens long_prompt = {.v = long_arr, .len = 1100};

    if (ds4_session_sync(s, &long_prompt, err, sizeof(err))) {
        fprintf(stderr, "wrap: long sync failed: %s\n", err);
        goto done;
    }

    int accepted[32] = {0};
    int first = ds4_session_argmax(s);
    int n = ds4_session_eval_speculative_argmax(s, first, 16, -1, accepted, 32, err, sizeof(err));
    if (n <= 0) {
        fprintf(stderr, "wrap: speculative eval after wrap failed: %s\n", err);
        goto done;
    }

    if (ds4_session_save_snapshot(s, &snap, err, sizeof(err))) {
        fprintf(stderr, "snapshot: save failed: %s\n", err);
        goto done;
    }
    int tok_after = ds4_session_argmax(s);
    if (ds4_session_eval(s, tok_after, err, sizeof(err)) ||
        ds4_session_copy_logits(s, expected, vocab) != vocab) {
        fprintf(stderr, "snapshot: reference eval failed: %s\n", err);
        goto done;
    }
    if (ds4_session_load_snapshot(s, &snap, err, sizeof(err))) {
        fprintf(stderr, "snapshot: load failed: %s\n", err);
        goto done;
    }
    int snap_acc[32] = {0};
    int snap_n = ds4_session_eval_speculative_argmax(s, tok_after, 16, -1, snap_acc, 32, err, sizeof(err));
    if (snap_n != 1 || snap_acc[0] != tok_after ||
        ds4_session_copy_logits(s, got, vocab) != vocab ||
        memcmp(expected, got, (size_t)vocab * sizeof(float)) != 0) {
        fprintf(stderr, "snapshot: post-load fallback/logits mismatch (snap_n=%d)\n", snap_n);
        goto done;
    }

    ok = true;
    printf("PASS: long-context wrap-around + snapshot fallback\n");

done:
    free(expected);
    free(got);
    ds4_session_snapshot_free(&snap);
    ds4_session_free(s);
    ds4_engine_close(e);
    return ok;
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 4) {
        fprintf(stderr, "usage: %s <target.gguf> <dspark.gguf> [oracle_dir]\n", argv[0]);
        return 1;
    }
    const char *target_path = argv[1];
    const char *dspark_path = argv[2];
    const char *oracle_dir = argc == 4 ? argv[3] : NULL;

    if (oracle_dir) {
        ds4_engine_options opt = {0};
        opt.backend = DS4_BACKEND_CUDA;
        opt.model_path = target_path;
        opt.mtp_path = dspark_path;
        opt.dspark = true;
        ds4_engine *e = NULL;
        if (ds4_engine_open(&e, &opt)) {
            fprintf(stderr, "oracle: ds4_engine_open failed\n");
            return 1;
        }
        bool ok = test_oracle(e, oracle_dir);
        ds4_engine_close(e);
        if (!ok)
            return 1;
    }

    if (!test_greedy_identity(target_path, dspark_path, false))
        return 1;
    if (!test_greedy_identity(target_path, dspark_path, true))
        return 1;
    if (!test_exact_sampling_and_rewind(target_path, dspark_path))
        return 1;
    if (!test_confidence_pruning(target_path, dspark_path))
        return 1;
    if (!test_long_context_wrap_and_snapshot(target_path, dspark_path))
        return 1;

    puts("ALL ERGO DSPARK TESTS PASSED");
    return 0;
}
