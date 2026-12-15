#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "../ds4.h"
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static ds4_backend default_backend(void) {
#ifdef __APPLE__
    return DS4_BACKEND_METAL;
#else
    return DS4_BACKEND_CUDA;
#endif
}

static bool parse_ids_csv(const char *csv, ds4_tokens *out) {
    memset(out, 0, sizeof(*out));
    if (!csv || !*csv)
        return false;
    const char *p = csv;
    while (*p) {
        char *end = NULL;
        long val = strtol(p, &end, 10);
        if (end == p || val < 0)
            goto fail;
        ds4_tokens_push(out, (int)val);
        if (*end == ',')
            p = end + 1;
        else if (*end == '\0')
            break;
        else
            goto fail;
    }
    return out->len > 0;
fail:
    ds4_tokens_free(out);
    return false;
}

typedef struct {
    int nan_count;
    int inf_count;
    double cosine;
    double max_abs;
    int argmax_a;
    int argmax_b;
    bool top1_match;
} logits_cmp_t;

static void check_finite(const float *v, int n, int *nan_count, int *inf_count) {
    int nans = 0, infs = 0;
    for (int i = 0; i < n; i++) {
        if (isnan(v[i]))
            nans++;
        else if (isinf(v[i]))
            infs++;
    }
    *nan_count = nans;
    *inf_count = infs;
}

static logits_cmp_t compare_logits(const float *a, const float *b, int n) {
    logits_cmp_t r = {0};
    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
    int arg_a = 0, arg_b = 0;
    for (int i = 0; i < n; i++) {
        float va = a[i], vb = b[i];
        if (isnan(va) || isnan(vb))
            r.nan_count++;
        else if (isinf(va) || isinf(vb))
            r.inf_count++;
        dot += (double)va * (double)vb;
        na += (double)va * (double)va;
        nb += (double)vb * (double)vb;
        double d = fabs((double)va - (double)vb);
        if (d > max_abs)
            max_abs = d;
        if (va > a[arg_a])
            arg_a = i;
        if (vb > b[arg_b])
            arg_b = i;
    }
    double denom = sqrt(na * nb);
    r.cosine = denom > 0.0 ? dot / denom : 0.0;
    r.max_abs = max_abs;
    r.argmax_a = arg_a;
    r.argmax_b = arg_b;
    r.top1_match = (arg_a == arg_b);
    return r;
}

static void collect_token(void *ud, int token) {
    ds4_tokens_push((ds4_tokens *)ud, token);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void read_proc_mem_mib(double *rss_mib, double *hwm_mib) {
    *rss_mib = 0.0;
    *hwm_mib = 0.0;
    FILE *fp = fopen("/proc/self/status", "r");
    if (!fp)
        return;
    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        unsigned long kb = 0;
        if (sscanf(line, "VmRSS: %lu kB", &kb) == 1)
            *rss_mib = (double)kb / 1024.0;
        else if (sscanf(line, "VmHWM: %lu kB", &kb) == 1)
            *hwm_mib = (double)kb / 1024.0;
    }
    fclose(fp);
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median_double(const double *vals, int n) {
    if (n <= 0)
        return 0.0;
    double *tmp = malloc((size_t)n * sizeof(double));
    if (!tmp)
        return 0.0;
    memcpy(tmp, vals, (size_t)n * sizeof(double));
    qsort(tmp, (size_t)n, sizeof(double), cmp_double);
    double med = (n % 2 == 1) ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
    free(tmp);
    return med;
}

static int run_sync_and_copy(const ds4_engine_options *opt,
                             const ds4_tokens *tokens,
                             int ctx_size,
                             float *out,
                             int vocab,
                             char *err,
                             size_t errlen) {
    ds4_engine *e = NULL;
    ds4_session *s = NULL;
    int rc = -1;
    if (ds4_engine_open(&e, opt) != 0) {
        snprintf(err, errlen, "ds4_engine_open failed");
        goto done;
    }
    if (ds4_session_create(&s, e, ctx_size) != 0) {
        snprintf(err, errlen, "ds4_session_create failed");
        goto done;
    }
    if (ds4_session_sync(s, tokens, err, errlen) != 0)
        goto done;
    if (ds4_session_copy_logits(s, out, vocab) != vocab) {
        snprintf(err, errlen, "ds4_session_copy_logits failed");
        goto done;
    }
    rc = 0;
done:
    ds4_session_free(s);
    ds4_engine_close(e);
    return rc;
}

static int mode_oracle(int argc, char **argv) {
    if (argc < 5 || argc > 6) {
        fprintf(stderr, "usage: %s --oracle <model.gguf> <ids_csv> <expected_logits.f32> [min_cosine]\n", argv[0]);
        return 2;
    }
    const char *model_path = argv[2];
    const char *ids_csv = argv[3];
    const char *ref_path = argv[4];
    double min_cosine = (argc == 6) ? strtod(argv[5], NULL) : 0.999;

    ds4_tokens tokens = {0};
    if (!parse_ids_csv(ids_csv, &tokens)) {
        fprintf(stderr, "invalid ids_csv: %s\n", ids_csv);
        return 2;
    }

    int rc = 1;
    char err[256] = "";
    ds4_engine *e = NULL;
    ds4_session *s = NULL;
    ds4_session_snapshot snap = {0};
    float *ref = NULL, *out = NULL, *resident_final = NULL, *resident_chunked = NULL, *stream_buf = NULL;
    float *snap_expected = NULL, *snap_got = NULL;
    FILE *fp = NULL;

    ds4_engine_options opt = {
        .model_path = model_path,
        .backend = default_backend(),
        .ssd_streaming = false,
        .reuse_gating_alpha = 0.0f,
    };
    if (ds4_engine_open(&e, &opt) != 0) {
        fprintf(stderr, "failed opening %s\n", model_path);
        goto done;
    }
    const int vocab = ds4_engine_vocab_size(e);
    const int ctx_size = tokens.len + 64;
    const size_t logits_bytes = (size_t)vocab * sizeof(float);

    fp = fopen(ref_path, "rb");
    if (!fp || fseek(fp, 0, SEEK_END) != 0) {
        fprintf(stderr, "failed opening %s\n", ref_path);
        goto done;
    }
    long fsz = ftell(fp);
    if (fsz <= 0 || fseek(fp, 0, SEEK_SET) != 0) {
        fprintf(stderr, "invalid reference file size: %ld\n", fsz);
        goto done;
    }
    bool all_steps = false;
    if ((size_t)fsz == (size_t)tokens.len * logits_bytes) {
        all_steps = true;
    } else if ((size_t)fsz != logits_bytes) {
        fprintf(stderr, "reference size %ld != %zu or %zu\n",
                fsz, logits_bytes, (size_t)tokens.len * logits_bytes);
        goto done;
    }

    ref = malloc((size_t)fsz);
    out = malloc(logits_bytes);
    resident_final = malloc(logits_bytes);
    resident_chunked = malloc(logits_bytes);
    stream_buf = malloc(logits_bytes);
    snap_expected = malloc(logits_bytes);
    snap_got = malloc(logits_bytes);
    if (!ref || !out || !resident_final || !resident_chunked || !stream_buf || !snap_expected || !snap_got)
        goto done;
    if (fread(ref, 1, (size_t)fsz, fp) != (size_t)fsz)
        goto done;
    fclose(fp);
    fp = NULL;

    if (ds4_session_create(&s, e, ctx_size) != 0)
        goto done;

    /* Step-by-step prefill + decode check against reference oracle */
    double worst_cosine = 1.0, worst_abs = 0.0;
    int top1_matches = 0, steps_checked = 0, total_nan = 0, total_inf = 0;

    ds4_tokens first = {.v = tokens.v, .len = 1};
    if (ds4_session_sync(s, &first, err, sizeof(err)) != 0) {
        fprintf(stderr, "initial sync failed: %s\n", err);
        goto done;
    }
    for (int i = 0; i < tokens.len; i++) {
        if (i > 0 && ds4_session_eval(s, tokens.v[i], err, sizeof(err)) != 0) {
            fprintf(stderr, "eval step %d failed: %s\n", i, err);
            goto done;
        }
        if (ds4_session_copy_logits(s, out, vocab) != vocab)
            goto done;
        if (all_steps || i == tokens.len - 1) {
            const float *rptr = all_steps ? (ref + (size_t)i * vocab) : ref;
            logits_cmp_t cmp = compare_logits(out, rptr, vocab);
            total_nan += cmp.nan_count;
            total_inf += cmp.inf_count;
            if (cmp.cosine < worst_cosine)
                worst_cosine = cmp.cosine;
            if (cmp.max_abs > worst_abs)
                worst_abs = cmp.max_abs;
            if (cmp.top1_match)
                top1_matches++;
            steps_checked++;
            if (cmp.nan_count || cmp.inf_count || cmp.cosine < min_cosine) {
                fprintf(stderr, "oracle step %d failed: cosine=%.6f max_abs=%.6f nan=%d inf=%d arg=%d/%d\n",
                        i, cmp.cosine, cmp.max_abs, cmp.nan_count, cmp.inf_count,
                        cmp.argmax_a, cmp.argmax_b);
                goto done;
            }
        }
    }

    /* Full prefill in resident mode as baseline for bit-exact streaming memcmp */
    ds4_session_invalidate(s);
    if (ds4_session_sync(s, &tokens, err, sizeof(err)) != 0 ||
        ds4_session_copy_logits(s, resident_final, vocab) != vocab) {
        fprintf(stderr, "resident full sync failed: %s\n", err);
        goto done;
    }

    /* Snapshot save + load + rewind + eval on compact GGUF */
    bool snapshot_exact = false;
    bool rewind_ok = false;
    if (ds4_session_save_snapshot(s, &snap, err, sizeof(err)) != 0 ||
        ds4_session_eval(s, tokens.v[0], err, sizeof(err)) != 0 ||
        ds4_session_copy_logits(s, snap_expected, vocab) != vocab ||
        ds4_session_load_snapshot(s, &snap, err, sizeof(err)) != 0 ||
        ds4_session_eval(s, tokens.v[0], err, sizeof(err)) != 0 ||
        ds4_session_copy_logits(s, snap_got, vocab) != vocab) {
        fprintf(stderr, "snapshot cycle failed: %s\n", err);
        goto done;
    }
    snapshot_exact = (memcmp(snap_got, snap_expected, logits_bytes) == 0);
    if (!snapshot_exact) {
        fprintf(stderr, "snapshot restore logits mismatch\n");
        goto done;
    }
    ds4_session_rewind(s, tokens.len - 1);
    if (ds4_session_eval(s, tokens.v[tokens.len - 1], err, sizeof(err)) != 0 ||
        ds4_session_copy_logits(s, out, vocab) != vocab) {
        fprintf(stderr, "rewind+eval failed: %s\n", err);
        goto done;
    }
    int r_nan = 0, r_inf = 0;
    check_finite(out, vocab, &r_nan, &r_inf);
    logits_cmp_t rcmp = compare_logits(out, resident_final, vocab);
    rewind_ok = (r_nan == 0 && r_inf == 0 && rcmp.cosine >= min_cosine);
    if (!rewind_ok) {
        fprintf(stderr, "rewind logits bad: cosine=%.6f nan=%d inf=%d\n", rcmp.cosine, r_nan, r_inf);
        goto done;
    }

    ds4_session_free(s); s = NULL;
    ds4_engine_close(e); e = NULL;

    /* Chunked resident baseline (prefill_chunk = 3) for scalar kernel parity */
    ds4_engine_options ropt_chunk = opt;
    ropt_chunk.prefill_chunk = 3;
    if (run_sync_and_copy(&ropt_chunk, &tokens, ctx_size, resident_chunked, vocab, err, sizeof(err)) != 0) {
        fprintf(stderr, "resident chunk=3 sync failed: %s\n", err);
        goto done;
    }
    logits_cmp_t r_chunk_cmp = compare_logits(resident_final, resident_chunked, vocab);
    if (r_chunk_cmp.nan_count || r_chunk_cmp.inf_count || r_chunk_cmp.cosine < 0.9999) {
        fprintf(stderr, "resident chunk=0 vs chunk=3 mismatch: cosine=%.8f nan=%d inf=%d\n",
                r_chunk_cmp.cosine, r_chunk_cmp.nan_count, r_chunk_cmp.inf_count);
        goto done;
    }

    /* Streaming bit-exactness checks: chunked (prefill_chunk = 3) */
    unsetenv("DS4_ERGO_NO_PREFETCH");
    ds4_engine_options sopt = {
        .model_path = model_path,
        .backend = default_backend(),
        .ssd_streaming = true,
        .ssd_streaming_cold = true,
        .ssd_streaming_cache_experts = 2,
        .prefill_chunk = 3,
    };
    if (run_sync_and_copy(&sopt, &tokens, ctx_size, stream_buf, vocab, err, sizeof(err)) != 0) {
        fprintf(stderr, "streaming cache=2 failed: %s\n", err);
        goto done;
    }
    bool exact_cache2 = (memcmp(stream_buf, resident_chunked, logits_bytes) == 0);

    sopt.ssd_streaming_cache_experts = 20;
    if (run_sync_and_copy(&sopt, &tokens, ctx_size, stream_buf, vocab, err, sizeof(err)) != 0) {
        fprintf(stderr, "streaming cache=20 prefetch ON (chunk=3) failed: %s\n", err);
        goto done;
    }
    bool exact_cache20_pf_on = (memcmp(stream_buf, resident_chunked, logits_bytes) == 0);

    setenv("DS4_ERGO_NO_PREFETCH", "1", 1);
    if (run_sync_and_copy(&sopt, &tokens, ctx_size, stream_buf, vocab, err, sizeof(err)) != 0) {
        fprintf(stderr, "streaming cache=20 prefetch OFF (chunk=3) failed: %s\n", err);
        unsetenv("DS4_ERGO_NO_PREFETCH");
        goto done;
    }
    bool exact_cache20_pf_off = (memcmp(stream_buf, resident_chunked, logits_bytes) == 0);
    unsetenv("DS4_ERGO_NO_PREFETCH");

    /* Streaming bit-exactness checks: unchunked tiled path (prefill_chunk = 0) */
    sopt.prefill_chunk = 0;
    sopt.ssd_streaming_cache_experts = 20;
    if (run_sync_and_copy(&sopt, &tokens, ctx_size, stream_buf, vocab, err, sizeof(err)) != 0) {
        fprintf(stderr, "streaming cache=20 prefetch ON (chunk=0) failed: %s\n", err);
        goto done;
    }
    bool exact_unchunked_pf_on = (memcmp(stream_buf, resident_final, logits_bytes) == 0);

    setenv("DS4_ERGO_NO_PREFETCH", "1", 1);
    if (run_sync_and_copy(&sopt, &tokens, ctx_size, stream_buf, vocab, err, sizeof(err)) != 0) {
        fprintf(stderr, "streaming cache=20 prefetch OFF (chunk=0) failed: %s\n", err);
        unsetenv("DS4_ERGO_NO_PREFETCH");
        goto done;
    }
    bool exact_unchunked_pf_off = (memcmp(stream_buf, resident_final, logits_bytes) == 0);
    unsetenv("DS4_ERGO_NO_PREFETCH");

    if (!exact_cache2 || !exact_cache20_pf_on || !exact_cache20_pf_off ||
        !exact_unchunked_pf_on || !exact_unchunked_pf_off) {
        fprintf(stderr,
                "streaming bit-exact mismatch: c2=%d c20_on=%d c20_off=%d unchunked_on=%d unchunked_off=%d\n",
                exact_cache2, exact_cache20_pf_on, exact_cache20_pf_off,
                exact_unchunked_pf_on, exact_unchunked_pf_off);
        goto done;
    }

    /* Argmax must strictly ignore reuse_gating_alpha */
    ds4_tokens gen0 = {0}, gen1 = {0};
    ds4_engine_options gopt = {
        .model_path = model_path,
        .backend = default_backend(),
        .ssd_streaming = true,
        .ssd_streaming_cold = true,
        .ssd_streaming_cache_experts = 8,
        .reuse_gating_alpha = 0.0f,
    };
    if (ds4_engine_open(&e, &gopt) != 0)
        goto done;
    if (ds4_engine_generate_argmax(e, &tokens, 4, ctx_size, collect_token, NULL, &gen0, NULL, NULL) != 0) {
        ds4_tokens_free(&gen0);
        goto done;
    }
    ds4_engine_close(e); e = NULL;

    gopt.reuse_gating_alpha = 0.25f;
    if (ds4_engine_open(&e, &gopt) != 0) {
        ds4_tokens_free(&gen0);
        goto done;
    }
    if (ds4_engine_generate_argmax(e, &tokens, 4, ctx_size, collect_token, NULL, &gen1, NULL, NULL) != 0) {
        ds4_tokens_free(&gen0);
        ds4_tokens_free(&gen1);
        goto done;
    }
    ds4_engine_close(e); e = NULL;

    bool argmax_ignores_reuse = (gen0.len == 4 && gen1.len == 4 &&
                                 memcmp(gen0.v, gen1.v, 4 * sizeof(int)) == 0);
    ds4_tokens_free(&gen0);
    ds4_tokens_free(&gen1);
    if (!argmax_ignores_reuse) {
        fprintf(stderr, "argmax did not ignore reuse_gating_alpha\n");
        goto done;
    }

    /* Non-argmax path with reuse_gating_alpha = 0.15f under ssd_streaming */
    gopt.reuse_gating_alpha = 0.15f;
    if (ds4_engine_open(&e, &gopt) != 0 || ds4_session_create(&s, e, ctx_size) != 0)
        goto done;
    if (ds4_session_sync(s, &tokens, err, sizeof(err)) != 0)
        goto done;
    for (int step = 0; step < 2; step++) {
        int tok = ds4_session_argmax(s);
        if (ds4_session_eval(s, tok, err, sizeof(err)) != 0 ||
            ds4_session_copy_logits(s, out, vocab) != vocab)
            goto done;
        int nans = 0, infs = 0;
        check_finite(out, vocab, &nans, &infs);
        if (nans || infs)
            goto done;
    }

    rc = 0;
    printf("JSON_RESULT: {\"mode\":\"oracle\",\"passed\":true,\"steps_checked\":%d,"
           "\"min_cosine\":%.8f,\"max_abs\":%.6f,\"top1_matches\":%d,"
           "\"nan_count\":%d,\"inf_count\":%d,\"resident_chunk_cosine\":%.8f,"
           "\"exact_cache2\":%s,\"exact_cache20_pf_on\":%s,\"exact_cache20_pf_off\":%s,"
           "\"exact_unchunked_pf_on\":%s,\"exact_unchunked_pf_off\":%s,"
           "\"argmax_ignores_reuse\":%s,\"reuse_015_finite\":true,"
           "\"snapshot_exact\":%s,\"rewind_ok\":%s}\n",
           steps_checked, worst_cosine, worst_abs, top1_matches,
           total_nan, total_inf, r_chunk_cmp.cosine,
           exact_cache2 ? "true" : "false",
           exact_cache20_pf_on ? "true" : "false",
           exact_cache20_pf_off ? "true" : "false",
           exact_unchunked_pf_on ? "true" : "false",
           exact_unchunked_pf_off ? "true" : "false",
           argmax_ignores_reuse ? "true" : "false",
           snapshot_exact ? "true" : "false",
           rewind_ok ? "true" : "false");

done:
    if (fp)
        fclose(fp);
    free(ref);
    free(out);
    free(resident_final);
    free(resident_chunked);
    free(stream_buf);
    free(snap_expected);
    free(snap_got);
    ds4_session_snapshot_free(&snap);
    ds4_tokens_free(&tokens);
    ds4_session_free(s);
    ds4_engine_close(e);
    return rc;
}

static int mode_parity(int argc, char **argv) {
    if (argc < 5 || argc > 6) {
        fprintf(stderr, "usage: %s --parity <baseline_bf16.gguf> <compact_q8.gguf> <ids_csv> [min_cosine]\n", argv[0]);
        return 2;
    }
    const char *path_a = argv[2];
    const char *path_b = argv[3];
    const char *ids_csv = argv[4];
    double min_cosine = (argc == 6) ? strtod(argv[5], NULL) : 0.999;

    ds4_tokens tokens = {0};
    if (!parse_ids_csv(ids_csv, &tokens)) {
        fprintf(stderr, "invalid ids_csv: %s\n", ids_csv);
        return 2;
    }

    int rc = 1;
    char err[256] = "";
    ds4_engine *ea = NULL, *eb = NULL;
    ds4_session *sa = NULL, *sb = NULL;
    float *logits_a = NULL, *logits_b = NULL;
    const int total_steps = 5; /* prefill + 4 greedy decode steps */
    int next_tok[5] = {0};
    int vocab = 0;
    const int ctx_size = tokens.len + 32;

    /* 1. Run baseline model A */
    ds4_engine_options opt_a = {.model_path = path_a, .backend = default_backend(), .ssd_streaming = false};
    if (ds4_engine_open(&ea, &opt_a) != 0)
        goto done;
    vocab = ds4_engine_vocab_size(ea);
    logits_a = malloc((size_t)total_steps * (size_t)vocab * sizeof(float));
    logits_b = malloc((size_t)total_steps * (size_t)vocab * sizeof(float));
    if (!logits_a || !logits_b)
        goto done;
    if (ds4_session_create(&sa, ea, ctx_size) != 0 ||
        ds4_session_sync(sa, &tokens, err, sizeof(err)) != 0) {
        fprintf(stderr, "parity sync A failed: %s\n", err);
        goto done;
    }
    for (int step = 0; step < total_steps; step++) {
        float *dst = logits_a + (size_t)step * vocab;
        if (ds4_session_copy_logits(sa, dst, vocab) != vocab)
            goto done;
        if (step + 1 < total_steps) {
            next_tok[step] = ds4_session_argmax(sa);
            if (ds4_session_eval(sa, next_tok[step], err, sizeof(err)) != 0) {
                fprintf(stderr, "parity eval A step %d failed: %s\n", step, err);
                goto done;
            }
        }
    }
    ds4_session_free(sa); sa = NULL;
    ds4_engine_close(ea); ea = NULL;

    /* 2. Run compact model B sequentially on the same token trajectory */
    ds4_engine_options opt_b = {.model_path = path_b, .backend = default_backend(), .ssd_streaming = false};
    if (ds4_engine_open(&eb, &opt_b) != 0)
        goto done;
    if (vocab != ds4_engine_vocab_size(eb)) {
        fprintf(stderr, "vocab mismatch: %d vs %d\n", vocab, ds4_engine_vocab_size(eb));
        goto done;
    }
    if (ds4_session_create(&sb, eb, ctx_size) != 0 ||
        ds4_session_sync(sb, &tokens, err, sizeof(err)) != 0) {
        fprintf(stderr, "parity sync B failed: %s\n", err);
        goto done;
    }
    for (int step = 0; step < total_steps; step++) {
        float *dst = logits_b + (size_t)step * vocab;
        if (ds4_session_copy_logits(sb, dst, vocab) != vocab)
            goto done;
        if (step + 1 < total_steps) {
            if (ds4_session_eval(sb, next_tok[step], err, sizeof(err)) != 0) {
                fprintf(stderr, "parity eval B step %d failed: %s\n", step, err);
                goto done;
            }
        }
    }
    ds4_session_free(sb); sb = NULL;
    ds4_engine_close(eb); eb = NULL;

    /* 3. Compare all 5 steps */
    double worst_cosine = 1.0, worst_abs = 0.0;
    int top1_matches = 0, total_nan = 0, total_inf = 0;
    for (int step = 0; step < total_steps; step++) {
        const float *la = logits_a + (size_t)step * vocab;
        const float *lb = logits_b + (size_t)step * vocab;
        logits_cmp_t cmp = compare_logits(la, lb, vocab);
        total_nan += cmp.nan_count;
        total_inf += cmp.inf_count;
        if (cmp.cosine < worst_cosine)
            worst_cosine = cmp.cosine;
        if (cmp.max_abs > worst_abs)
            worst_abs = cmp.max_abs;
        if (cmp.top1_match)
            top1_matches++;
        if (cmp.nan_count || cmp.inf_count || cmp.cosine < min_cosine) {
            fprintf(stderr, "parity step %d failed: cosine=%.6f max_abs=%.6f nan=%d inf=%d\n",
                    step, cmp.cosine, cmp.max_abs, cmp.nan_count, cmp.inf_count);
            goto done;
        }
    }

    rc = 0;
    printf("JSON_RESULT: {\"mode\":\"parity\",\"passed\":true,\"total_steps\":%d,"
           "\"min_cosine\":%.8f,\"max_abs\":%.6f,\"top1_matches\":%d,"
           "\"nan_count\":%d,\"inf_count\":%d}\n",
           total_steps, worst_cosine, worst_abs, top1_matches, total_nan, total_inf);

done:
    free(logits_a);
    free(logits_b);
    ds4_tokens_free(&tokens);
    ds4_session_free(sa);
    ds4_session_free(sb);
    ds4_engine_close(ea);
    ds4_engine_close(eb);
    return rc;
}

static int mode_bench(int argc, char **argv) {
    if (argc != 10) {
        fprintf(stderr,
                "usage: %s --bench <model.gguf> <prefill_len> <decode_steps> <runs> "
                "<ssd_streaming:0|1> <cache_experts> <reuse_alpha> <disable_prefetch:0|1>\n",
                argv[0]);
        return 2;
    }
    const char *model_path = argv[2];
    int prefill_len = atoi(argv[3]);
    int decode_steps = atoi(argv[4]);
    int runs = atoi(argv[5]);
    int ssd_streaming = atoi(argv[6]);
    uint32_t cache_experts = (uint32_t)strtoul(argv[7], NULL, 10);
    float reuse_alpha = strtof(argv[8], NULL);
    int disable_prefetch = atoi(argv[9]);
    if (prefill_len <= 0 || decode_steps <= 0)
        return 2;
    if (runs <= 0)
        runs = 3;

    if (disable_prefetch)
        setenv("DS4_ERGO_NO_PREFETCH", "1", 1);
    else
        unsetenv("DS4_ERGO_NO_PREFETCH");

    int rc = 1;
    char err[256] = "";
    ds4_engine *e = NULL;
    ds4_tokens prompt = {0};
    float *out = NULL;
    double *pf_ms = calloc((size_t)runs, sizeof(double));
    double *dc_ms = calloc((size_t)runs, sizeof(double));
    double *pf_tps = calloc((size_t)runs, sizeof(double));
    double *dc_tps = calloc((size_t)runs, sizeof(double));
    if (!pf_ms || !dc_ms || !pf_tps || !dc_tps)
        goto done;

    ds4_engine_options opt = {
        .model_path = model_path,
        .backend = default_backend(),
        .ssd_streaming = (ssd_streaming != 0),
        .ssd_streaming_cold = (ssd_streaming != 0),
        .ssd_streaming_cache_experts = cache_experts,
        .reuse_gating_alpha = reuse_alpha,
    };
    if (ds4_engine_open(&e, &opt) != 0) {
        fprintf(stderr, "bench open failed for %s\n", model_path);
        goto done;
    }
    const int vocab = ds4_engine_vocab_size(e);
    const int ctx_size = prefill_len + decode_steps + 32;
    out = malloc((size_t)vocab * sizeof(float));
    if (!out)
        goto done;

    for (int i = 0; i < prefill_len; i++)
        ds4_tokens_push(&prompt, (i * 17 + 13) % vocab);

    /* Warmup */
    {
        ds4_session *ws = NULL;
        if (ds4_session_create(&ws, e, ctx_size) != 0 ||
            ds4_session_sync(ws, &prompt, err, sizeof(err)) != 0) {
            ds4_session_free(ws);
            goto done;
        }
        for (int d = 0; d < decode_steps; d++) {
            int tok = ds4_session_argmax(ws);
            if (ds4_session_eval(ws, tok, err, sizeof(err)) != 0) {
                ds4_session_free(ws);
                goto done;
            }
        }
        ds4_session_free(ws);
    }

    int total_nan = 0, total_inf = 0;
    for (int r = 0; r < runs; r++) {
        ds4_session *s = NULL;
        if (ds4_session_create(&s, e, ctx_size) != 0)
            goto done;

        double t0 = now_ms();
        if (ds4_session_sync(s, &prompt, err, sizeof(err)) != 0) {
            ds4_session_free(s);
            goto done;
        }
        double t1 = now_ms();
        if (ds4_session_copy_logits(s, out, vocab) != vocab) {
            ds4_session_free(s);
            goto done;
        }
        int nans = 0, infs = 0;
        check_finite(out, vocab, &nans, &infs);
        total_nan += nans;
        total_inf += infs;

        double t2 = now_ms();
        for (int d = 0; d < decode_steps; d++) {
            int tok = ds4_session_argmax(s);
            if (ds4_session_eval(s, tok, err, sizeof(err)) != 0 ||
                ds4_session_copy_logits(s, out, vocab) != vocab) {
                ds4_session_free(s);
                goto done;
            }
            check_finite(out, vocab, &nans, &infs);
            total_nan += nans;
            total_inf += infs;
        }
        double t3 = now_ms();
        ds4_session_free(s);

        pf_ms[r] = t1 - t0;
        dc_ms[r] = t3 - t2;
        pf_tps[r] = pf_ms[r] > 0.0 ? (double)prefill_len / (pf_ms[r] * 1e-3) : 0.0;
        dc_tps[r] = dc_ms[r] > 0.0 ? (double)decode_steps / (dc_ms[r] * 1e-3) : 0.0;
    }

    if (total_nan || total_inf) {
        fprintf(stderr, "bench produced non-finite logits: nan=%d inf=%d\n", total_nan, total_inf);
        goto done;
    }

    double rss_mib = 0.0, hwm_mib = 0.0;
    read_proc_mem_mib(&rss_mib, &hwm_mib);
    double model_mib = (double)ds4_engine_model_bytes(e) / (1024.0 * 1024.0);

    printf("JSON_RESULT: {\"mode\":\"bench\",\"passed\":true,\"runs\":%d,"
           "\"prefill_len\":%d,\"decode_steps\":%d,\"ssd_streaming\":%s,"
           "\"cache_experts\":%u,\"reuse_alpha\":%.4f,\"disable_prefetch\":%s,"
           "\"median_prefill_ms\":%.3f,\"median_prefill_tok_s\":%.2f,"
           "\"median_decode_ms\":%.3f,\"median_decode_tok_s\":%.2f,"
           "\"rss_mib\":%.2f,\"hwm_mib\":%.2f,\"model_mib\":%.2f,"
           "\"nan_count\":%d,\"inf_count\":%d,\"prefill_tok_s_runs\":[",
           runs, prefill_len, decode_steps,
           ssd_streaming ? "true" : "false", cache_experts, (double)reuse_alpha,
           disable_prefetch ? "true" : "false",
           median_double(pf_ms, runs), median_double(pf_tps, runs),
           median_double(dc_ms, runs), median_double(dc_tps, runs),
           rss_mib, hwm_mib, model_mib, total_nan, total_inf);
    for (int r = 0; r < runs; r++)
        printf("%s%.2f", r ? "," : "", pf_tps[r]);
    printf("],\"decode_tok_s_runs\":[");
    for (int r = 0; r < runs; r++)
        printf("%s%.2f", r ? "," : "", dc_tps[r]);
    printf("]}\n");
    rc = 0;

done:
    unsetenv("DS4_ERGO_NO_PREFETCH");
    free(pf_ms);
    free(dc_ms);
    free(pf_tps);
    free(dc_tps);
    free(out);
    ds4_tokens_free(&prompt);
    ds4_engine_close(e);
    return rc;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s --oracle|--parity|--bench ...\n", argv[0]);
        return 2;
    }
    if (strcmp(argv[1], "--oracle") == 0)
        return mode_oracle(argc, argv);
    if (strcmp(argv[1], "--parity") == 0)
        return mode_parity(argc, argv);
    if (strcmp(argv[1], "--bench") == 0)
        return mode_bench(argc, argv);
    fprintf(stderr, "unknown mode: %s\n", argv[1]);
    return 2;
}
