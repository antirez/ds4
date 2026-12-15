/* End-to-end tests for Amazon Ergo DSpark speculative decoding.
 * Usage: test_ergo_dspark <target.gguf> <dspark.gguf> [oracle_dir] [--expect-accept] */
#include "../ds4.h"
#include "../ds4_gpu_mgpu.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int ds4_session_ergo_dspark_probe(ds4_session *s, int first_token, int *out_tokens,
                                         float *out_step_logits, float *out_conf_probs, int max_steps);
extern void ds4_session_ergo_dspark_get_stats(const ds4_session *s, uint64_t *proposed_out,
                                              uint64_t *accepted_out, uint64_t *cycles_out);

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

static bool test_greedy_identity(const char *target_path, const char *dspark_path, bool ssd_streaming,
                                 bool require_accept) {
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
    int vocab = ds4_engine_vocab_size(e);
    float *logits = malloc((size_t)vocab * sizeof(float));
    bool ok = false;

    if (!logits || ds4_session_create(&base, e, 128) || ds4_session_create(&spec, e, 128) ||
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
        if (ds4_session_copy_logits(spec, logits, vocab) != vocab || !check_logits_finite(logits, vocab)) {
            fprintf(stderr, "greedy: non-finite logits at %d (ssd=%d)\n", pos, (int)ssd_streaming);
            goto done;
        }
        for (int j = 0; j < n && pos < 24; j++)
            speculative[pos++] = accepted[j];
    }

    uint64_t proposed = 0, accepted_cnt = 0, cycles = 0;
    ds4_session_ergo_dspark_get_stats(spec, &proposed, &accepted_cnt, &cycles);
    if (proposed == 0) {
        fprintf(stderr, "greedy: expected proposed > 0, got 0 (ssd=%d, cycles=%llu)\n",
                (int)ssd_streaming, (unsigned long long)cycles);
        goto done;
    }
    if (require_accept && accepted_cnt == 0) {
        fprintf(stderr, "greedy: --expect-accept set but accepted == 0 (ssd=%d, proposed=%llu)\n",
                (int)ssd_streaming, (unsigned long long)proposed);
        goto done;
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
        printf("PASS: greedy identity 24 tokens (ssd=%d, proposed=%llu, accepted=%llu)\n",
               (int)ssd_streaming, (unsigned long long)proposed, (unsigned long long)accepted_cnt);
    }

done:
    free(logits);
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
    float *logits_before = malloc((size_t)vocab * sizeof(float));
    bool ok = false;

    if (!logits || !logits_before || ds4_session_create(&s, e, 128) ||
        ds4_session_sync(s, &prompt, err, sizeof(err))) {
        fprintf(stderr, "exact: setup failed: %s\n", err);
        goto done;
    }

    uint64_t rng = 0x123456789abcdef0ULL;
    int total = 0;
    bool tested_mid_rewind = false;
    while (total < 24) {
        int first = ds4_session_sample(s, 0.8f, 0, 0.95f, 0.0f, &rng);
        if (first < 0 || first >= vocab) {
            fprintf(stderr, "exact: invalid sampled first token %d\n", first);
            goto done;
        }
        int pos_before = ds4_session_pos(s);
        uint64_t prop_before = 0;
        ds4_session_ergo_dspark_get_stats(s, &prop_before, NULL, NULL);
        if (ds4_session_copy_logits(s, logits_before, vocab) != vocab) {
            fprintf(stderr, "exact: failed to copy logits before step\n");
            goto done;
        }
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
        uint64_t prop_after = 0;
        ds4_session_ergo_dspark_get_stats(s, &prop_after, NULL, NULL);
        if (!tested_mid_rewind && n >= 2 && prop_after > prop_before &&
            pos_before + 1 < ds4_session_pos(s)) {
            if (!ds4_session_rewind_speculative(s, pos_before + 1) ||
                ds4_session_pos(s) != pos_before + 1 ||
                ds4_session_copy_logits(s, logits, vocab) != vocab ||
                !check_logits_finite(logits, vocab)) {
                fprintf(stderr, "exact: mid-block rewind(%d) failed\n", pos_before + 1);
                goto done;
            }
            if (!ds4_session_rewind_speculative(s, pos_before) ||
                ds4_session_pos(s) != pos_before ||
                ds4_session_copy_logits(s, logits, vocab) != vocab ||
                memcmp(logits, logits_before, (size_t)vocab * sizeof(float)) != 0) {
                fprintf(stderr, "exact: rewind(%d) after mid-block failed\n", pos_before);
                goto done;
            }
            total -= n;
            tested_mid_rewind = true;
        }
    }

    uint64_t proposed_total = 0;
    ds4_session_ergo_dspark_get_stats(s, &proposed_total, NULL, NULL);
    if (proposed_total == 0) {
        fprintf(stderr, "exact: expected proposed > 0 over 24 tokens\n");
        goto done;
    }

    /* Dedicated speculative rewind check immediately after a cap=8 speculative step */
    int pos_before = ds4_session_pos(s);
    if (ds4_session_copy_logits(s, logits_before, vocab) != vocab) {
        fprintf(stderr, "exact: copy logits_before failed\n");
        goto done;
    }
    int first = ds4_session_sample(s, 0.8f, 0, 0.95f, 0.0f, &rng);
    uint64_t prop_before = 0, prop_after = 0;
    ds4_session_ergo_dspark_get_stats(s, &prop_before, NULL, NULL);
    int accepted[32] = {0};
    int n = ds4_session_eval_speculative(s, first, 8, -1, 0.8f, 0, 0.95f, 0.0f, &rng,
                                         accepted, 32, err, sizeof(err));
    if (n <= 0) {
        fprintf(stderr, "exact: cap=8 speculative eval failed: %s\n", err);
        goto done;
    }
    ds4_session_ergo_dspark_get_stats(s, &prop_after, NULL, NULL);
    if (prop_after <= prop_before) {
        fprintf(stderr, "exact: cap=8 step did not propose drafts (before=%llu after=%llu)\n",
                (unsigned long long)prop_before, (unsigned long long)prop_after);
        goto done;
    }
    if (n >= 2 && pos_before + 1 < ds4_session_pos(s)) {
        if (!ds4_session_rewind_speculative(s, pos_before + 1) ||
            ds4_session_pos(s) != pos_before + 1 ||
            ds4_session_copy_logits(s, logits, vocab) != vocab ||
            !check_logits_finite(logits, vocab)) {
            fprintf(stderr, "exact: ds4_session_rewind_speculative(%d) failed\n", pos_before + 1);
            goto done;
        }
    }
    if (!ds4_session_rewind_speculative(s, pos_before)) {
        fprintf(stderr, "exact: ds4_session_rewind_speculative(%d) failed\n", pos_before);
        goto done;
    }
    if (ds4_session_pos(s) != pos_before ||
        ds4_session_copy_logits(s, logits, vocab) != vocab ||
        memcmp(logits, logits_before, (size_t)vocab * sizeof(float)) != 0) {
        fprintf(stderr, "exact: post-rewind state/logits mismatch\n");
        goto done;
    }

    /* Continue decoding cleanly after rewind and verify zero NaN/Inf */
    for (int step = 0; step < 4; step++) {
        int next_first = ds4_session_sample(s, 0.8f, 0, 0.95f, 0.0f, &rng);
        int next_n = ds4_session_eval_speculative(s, next_first, 8, -1, 0.8f, 0, 0.95f, 0.0f, &rng,
                                                  accepted, 32, err, sizeof(err));
        if (next_n <= 0 || ds4_session_copy_logits(s, logits, vocab) != vocab ||
            !check_logits_finite(logits, vocab)) {
            fprintf(stderr, "exact: post-rewind decode failed at step %d: %s\n", step, err);
            goto done;
        }
    }

    ok = true;
    printf("PASS: exact sampling + speculative rewind (proposed=%llu)\n",
           (unsigned long long)prop_after);

done:
    free(logits_before);
    free(logits);
    ds4_session_free(s);
    ds4_engine_close(e);
    return ok;
}

static bool test_confidence_pruning(const char *target_path, const char *dspark_path) {
    char err[160] = "";
    int prompt_arr[] = {2, 10, 11, 12};
    ds4_tokens prompt = {.v = prompt_arr, .len = 4};
    bool ok = false;

    /* 1. Default threshold (0.0f) must propose drafts */
    ds4_engine_options opt_def = {0};
    opt_def.backend = DS4_BACKEND_CUDA;
    opt_def.model_path = target_path;
    opt_def.mtp_path = dspark_path;
    opt_def.dspark = true;

    ds4_engine *e_def = NULL;
    ds4_session *s_def = NULL;
    if (ds4_engine_open(&e_def, &opt_def) || ds4_session_create(&s_def, e_def, 64) ||
        ds4_session_sync(s_def, &prompt, err, sizeof(err))) {
        fprintf(stderr, "conf: default setup failed: %s\n", err);
        ds4_session_free(s_def);
        ds4_engine_close(e_def);
        return false;
    }
    int first_def = ds4_session_argmax(s_def);
    int accepted_def[32] = {0};
    int n_def = ds4_session_eval_speculative_argmax(s_def, first_def, 16, -1, accepted_def, 32, err,
                                                    sizeof(err));
    uint64_t prop_def = 0;
    ds4_session_ergo_dspark_get_stats(s_def, &prop_def, NULL, NULL);
    ds4_session_free(s_def);
    ds4_engine_close(e_def);
    if (n_def <= 0 || prop_def == 0) {
        fprintf(stderr, "conf: expected proposed > 0 under default threshold, got prop=%llu n=%d\n",
                (unsigned long long)prop_def, n_def);
        return false;
    }

    /* 2. High threshold (0.9999f) must prune all drafts (proposed == 0, n == 1) */
    ds4_engine_options opt = {0};
    opt.backend = DS4_BACKEND_CUDA;
    opt.model_path = target_path;
    opt.mtp_path = dspark_path;
    opt.dspark = true;
    opt.dspark_confidence_threshold = 0.9999f;
    opt.dspark_confidence_threshold_set = true;

    ds4_engine *e = NULL;
    ds4_session *s = NULL;
    if (ds4_engine_open(&e, &opt) || ds4_session_create(&s, e, 64) ||
        ds4_session_sync(s, &prompt, err, sizeof(err))) {
        fprintf(stderr, "conf: pruned setup failed: %s\n", err);
        goto done;
    }
    int first = ds4_session_argmax(s);
    int accepted[32] = {0};
    int n = ds4_session_eval_speculative_argmax(s, first, 16, -1, accepted, 32, err, sizeof(err));
    uint64_t prop_pruned = 0;
    ds4_session_ergo_dspark_get_stats(s, &prop_pruned, NULL, NULL);
    if (n != 1 || accepted[0] != first || prop_pruned != 0) {
        fprintf(stderr, "conf: expected n=1, prop=0 under threshold=0.9999, got n=%d prop=%llu\n",
                n, (unsigned long long)prop_pruned);
        goto done;
    }
    ok = true;
    printf("PASS: confidence pruning fallback (default proposed=%llu, pruned proposed=0)\n",
           (unsigned long long)prop_def);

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
    ds4_session *base = NULL, *spec = NULL;
    ds4_session_snapshot snap = {0};
    char err[160] = "";
    int vocab = 0;
    float *expected1 = NULL, *expected2 = NULL, *got = NULL;
    bool ok = false;

    if (ds4_engine_open(&e, &opt)) {
        fprintf(stderr, "wrap: ds4_engine_open failed\n");
        return false;
    }
    vocab = ds4_engine_vocab_size(e);
    expected1 = malloc((size_t)vocab * sizeof(float));
    expected2 = malloc((size_t)vocab * sizeof(float));
    got = malloc((size_t)vocab * sizeof(float));
    if (!expected1 || !expected2 || !got ||
        ds4_session_create(&base, e, 1280) || ds4_session_create(&spec, e, 1280)) {
        fprintf(stderr, "wrap: session create failed\n");
        goto done;
    }

    int long_arr[1100];
    for (int i = 0; i < 1100; i++)
        long_arr[i] = 2 + (i % 15);
    ds4_tokens long_prompt = {.v = long_arr, .len = 1100};

    if (ds4_session_sync(base, &long_prompt, err, sizeof(err)) ||
        ds4_session_sync(spec, &long_prompt, err, sizeof(err))) {
        fprintf(stderr, "wrap: long sync failed: %s\n", err);
        goto done;
    }

    int baseline[16] = {0}, speculative[16] = {0};
    for (int i = 0; i < 16; i++) {
        int tok = ds4_session_argmax(base);
        baseline[i] = tok;
        if (ds4_session_eval(base, tok, err, sizeof(err))) {
            fprintf(stderr, "wrap: baseline eval failed at %d: %s\n", i, err);
            goto done;
        }
    }

    int pos = 0;
    while (pos < 16) {
        int accepted[32] = {0};
        int first = ds4_session_argmax(spec);
        int n = ds4_session_eval_speculative_argmax(spec, first, 16 - pos, -1, accepted, 32, err,
                                                    sizeof(err));
        if (n <= 0) {
            fprintf(stderr, "wrap: speculative eval after wrap failed: %s\n", err);
            goto done;
        }
        for (int j = 0; j < n && pos < 16; j++)
            speculative[pos++] = accepted[j];
    }

    uint64_t wrap_proposed = 0;
    ds4_session_ergo_dspark_get_stats(spec, &wrap_proposed, NULL, NULL);
    if (wrap_proposed == 0) {
        fprintf(stderr, "wrap: expected proposed > 0 after long-context wrap-around\n");
        goto done;
    }
    if (memcmp(baseline, speculative, sizeof(baseline)) != 0) {
        fprintf(stderr, "wrap: greedy token mismatch after long-context wrap-around\n");
        goto done;
    }

    if (ds4_session_save_snapshot(spec, &snap, err, sizeof(err))) {
        fprintf(stderr, "snapshot: save failed: %s\n", err);
        goto done;
    }
    int tok1 = ds4_session_argmax(spec);
    if (ds4_session_eval(spec, tok1, err, sizeof(err)) ||
        ds4_session_copy_logits(spec, expected1, vocab) != vocab) {
        fprintf(stderr, "snapshot: reference eval 1 failed: %s\n", err);
        goto done;
    }
    int tok2 = ds4_session_argmax(spec);
    if (ds4_session_eval(spec, tok2, err, sizeof(err)) ||
        ds4_session_copy_logits(spec, expected2, vocab) != vocab) {
        fprintf(stderr, "snapshot: reference eval 2 failed: %s\n", err);
        goto done;
    }

    if (ds4_session_load_snapshot(spec, &snap, err, sizeof(err))) {
        fprintf(stderr, "snapshot: load failed: %s\n", err);
        goto done;
    }

    uint64_t prop_before_snap = 0, prop_after_snap = 0;
    ds4_session_ergo_dspark_get_stats(spec, &prop_before_snap, NULL, NULL);

    int snap_acc1[32] = {0};
    int snap_n1 = ds4_session_eval_speculative_argmax(spec, tok1, 16, -1, snap_acc1, 32, err, sizeof(err));
    if (snap_n1 != 1 || snap_acc1[0] != tok1 ||
        ds4_session_copy_logits(spec, got, vocab) != vocab ||
        memcmp(expected1, got, (size_t)vocab * sizeof(float)) != 0) {
        fprintf(stderr, "snapshot: post-load step 1 fallback/logits mismatch (snap_n1=%d)\n", snap_n1);
        goto done;
    }

    int snap_acc2[32] = {0};
    int snap_n2 = ds4_session_eval_speculative_argmax(spec, tok2, 16, -1, snap_acc2, 32, err, sizeof(err));
    if (snap_n2 != 1 || snap_acc2[0] != tok2 ||
        ds4_session_copy_logits(spec, got, vocab) != vocab ||
        memcmp(expected2, got, (size_t)vocab * sizeof(float)) != 0) {
        fprintf(stderr, "snapshot: post-load step 2 fallback/logits mismatch (snap_n2=%d)\n", snap_n2);
        goto done;
    }

    ds4_session_ergo_dspark_get_stats(spec, &prop_after_snap, NULL, NULL);
    if (prop_after_snap != prop_before_snap) {
        fprintf(stderr, "snapshot: drafter unexpectedly proposed after snapshot load (%llu -> %llu)\n",
                (unsigned long long)prop_before_snap, (unsigned long long)prop_after_snap);
        goto done;
    }

    ok = true;
    printf("PASS: long-context wrap-around + snapshot fallback (proposed=%llu)\n",
           (unsigned long long)wrap_proposed);

done:
    free(expected1);
    free(expected2);
    free(got);
    ds4_session_snapshot_free(&snap);
    ds4_session_free(spec);
    ds4_session_free(base);
    ds4_engine_close(e);
    return ok;
}

int main(int argc, char **argv) {
    if (argc < 3 || argc > 5) {
        fprintf(stderr, "usage: %s <target.gguf> <dspark.gguf> [oracle_dir] [--expect-accept]\n", argv[0]);
        return 1;
    }
    const char *target_path = argv[1];
    const char *dspark_path = argv[2];
    const char *oracle_dir = NULL;
    bool require_accept = false;
    for (int i = 3; i < argc; i++) {
        if (strcmp(argv[i], "--expect-accept") == 0) {
            require_accept = true;
        } else if (!oracle_dir) {
            oracle_dir = argv[i];
        } else {
            fprintf(stderr, "usage: %s <target.gguf> <dspark.gguf> [oracle_dir] [--expect-accept]\n", argv[0]);
            return 1;
        }
    }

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

    if (!test_greedy_identity(target_path, dspark_path, false, require_accept))
        return 1;
    if (!test_greedy_identity(target_path, dspark_path, true, require_accept))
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
