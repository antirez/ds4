enum { LC_CAP = 1u << 20, LC_KV = 648, LC_KEY = 144 };

static ds4_gpu_tensor *lc_tensor(size_t bytes) {
    ds4_gpu_tensor *t = ds4_gpu_tensor_alloc(bytes);
    assert(t);
    return t;
}

// Keep the input off rounding boundaries and include an all-zero group.
static void lc_input(float *x, unsigned n, unsigned seed) {
    for (unsigned i = 0; i < n; i++) {
        int code = (int)((i * 73 + seed * 29) % 249) - 124;
        float unit = (i / 32 % 4 + 1) / 256.0f;
        x[i] = i / 32 == 1 ? 0 : unit * (i % 32 ? code + 0.75f : -127.0f);
    }
}

static void lc_pack(uint8_t *row, const float *x, unsigned n) {
    for (unsigned i = 0; i < n; i += 32) {
        float peak = 0;
        for (unsigned j = i; j < i + 32; j++) peak = fmaxf(peak, fabsf(x[j]));
        float scale = peak / 127;
        ((float *)(row + n))[i / 32] = scale;
        for (unsigned j = i; j < i + 32; j++)
            ((int8_t *)row)[j] = scale ? (int8_t)lrintf(x[j] / scale) : 0;
    }
}

static float lc_value(const uint8_t *row, unsigned n, unsigned i) {
    return ((const int8_t *)row)[i] * ((const float *)(row + n))[i / 32];
}

static void lc_check_row(const uint8_t *row, const float *x, unsigned n) {
    _Alignas(float) uint8_t ref[LC_KV];
    lc_pack(ref, x, n);
    assert(memcmp(row, ref, n) == 0);
    for (unsigned j = 0; j < n / 32; j++)
        assert(fabsf(((const float *)(row+n))[j] - ((const float *)(ref+n))[j]) < 1e-8f);
}

static double lc_score(const uint8_t *row, const float *q, const float *weights) {
    double sum = 0;
    for (unsigned h = 0; h < 32; h++) {
        double dot = 0;
        for (unsigned j = 0; j < 128; j++) dot += (double)q[128*h+j] * lc_value(row, 128, j);
        sum += weights[h] * fmax(0, dot / 64);
    }
    return sum;
}

static void lc_index(ds4_gpu_tensor *picks) {
    ds4_gpu_tensor *rows = lc_tensor(LC_CAP * LC_KEY), *key = lc_tensor(128 * sizeof(float));
    ds4_gpu_tensor *query = lc_tensor(4096 * sizeof(float)), *weights = lc_tensor(32 * sizeof(float));
    ds4_gpu_tensor *scores = lc_tensor(LC_CAP * sizeof(float));
    float *x = ds4_gpu_tensor_contents(key), *q = ds4_gpu_tensor_contents(query);
    float *w = ds4_gpu_tensor_contents(weights), *s = ds4_gpu_tensor_contents(scores);
    uint8_t *data = ds4_gpu_tensor_contents(rows);
    memset(data, 0, LC_CAP * LC_KEY);
    lc_input(x, 128, 3);
    for (unsigned h = 0; h < 32; h++) {
        w[h] = ((int)(h % 7) - 2) / 8.0f;
        for (unsigned j = 0; j < 128; j++) q[128*h+j] = x[j] * ((int)h - 11) / 16;
    }
    uint32_t visible = 19, slot = visible - 1;
    for (unsigned i = 0; i < slot; i++) {
        float v[128];
        lc_input(v, 128, i);
        lc_pack(data + i * LC_KEY, v, 128);
    }
    s[visible] = -123;
    assert(ds4_gpu_begin_commands());
    RUN(INDEX_STORE_Q8, 1, 128, slot, tensor(key), tensor(rows));
    RUN(SCORES_Q8, (visible + 15) / 16, 128, visible, tensor(query), tensor(weights), tensor(rows), tensor(scores));
    assert(ds4_gpu_end_commands());
    lc_check_row(data + slot * LC_KEY, x, 128);
    assert(s[visible] == -123);
    for (unsigned i = 0; i < visible; i++)
        assert(fabs(s[i] - lc_score(data + i * LC_KEY, q, w)) < 2e-5);

    // Scatter one more candidate than fits. The highest score belongs to the final slot.
    const double best = lc_score(data + slot * LC_KEY, q, w);
    assert(best > 0);
    memset(data, 0, visible * LC_KEY);
    visible = LC_CAP;
    slot = visible - 1;
    for (unsigned i = 1; i <= TOP_K; i++) {
        uint8_t *row = data + (slot - i * 509) * LC_KEY;
        lc_pack(row, x, 128);
        for (unsigned j = 0; j < 4; j++) ((float *)(row + 128))[j] *= 1 - i / 4096.0f;
    }
    assert(ds4_gpu_begin_commands());
    RUN(INDEX_STORE_Q8, 1, 128, slot, tensor(key), tensor(rows));
    RUN(SCORES_Q8, (visible + 15) / 16, 128, visible, tensor(query), tensor(weights), tensor(rows), tensor(scores));
    assert(ds4_gpu_indexer_topk_tensor(picks, scores, visible, 1, TOP_K));
    assert(ds4_gpu_end_commands());
    const uint32_t *ids = ds4_gpu_tensor_contents(picks);
    for (unsigned i = 0; i < TOP_K; i++) {
        assert(ids[i] == slot - i * 509);
        assert(fabs(s[ids[i]] - best * (1 - i / 4096.0)) < 2e-5);
    }
    ds4_gpu_tensor_free(rows);
    ds4_gpu_tensor_free(key);
    ds4_gpu_tensor_free(query);
    ds4_gpu_tensor_free(weights);
    ds4_gpu_tensor_free(scores);
}

static void lc_rotate(float *v, const float *cs) {
    for (unsigned j = 0; j < 64; j += 2) {
        float a = v[j], b = v[j+1];
        v[j] = a * cs[j] - b * cs[j+1];
        v[j+1] = b * cs[j] + a * cs[j+1];
    }
}

static void check_prompt_attention(void) {
    const unsigned heads = BATCH * HEADS;
    const size_t bytes = heads * 512 * sizeof(float);
    ds4_gpu_tensor *q = lc_tensor(bytes / 2), *low = lc_tensor(bytes);
    ds4_gpu_tensor *angles = lc_tensor(BATCH * 64 * sizeof(float));
    const unsigned cap = TOP_K + BATCH;
    ds4_gpu_tensor *rows = lc_tensor((cap + WINDOW) * 576 * sizeof(float));
    ds4_gpu_tensor *serial = lc_tensor(bytes), *batch = lc_tensor(bytes);
    ds4_gpu_tensor *picks = lc_tensor(BATCH * TOP_K * sizeof(uint32_t));
    uint32_t *ids = ds4_gpu_tensor_contents(picks);
    for (unsigned t = 0; t < BATCH; t++) {
        for (unsigned i = 0; i < TOP_K; i++) ids[t * TOP_K + i] = (i * 73 + t) % TOP_K;
        ids[t * TOP_K] = TOP_K + (t % (BATCH/2));
    }
    lc_input(ds4_gpu_tensor_contents(q), heads * 256, 3);
    lc_input(ds4_gpu_tensor_contents(low), heads * 512, 7);
    lc_input(ds4_gpu_tensor_contents(angles), BATCH * 64, 11);
    for (int q8 = 0; q8 < 2; q8++) {
        uint8_t *data = ds4_gpu_tensor_contents(rows);
        for (unsigned i = 0; i < cap + WINDOW; i++) {
            float v[576];
            lc_input(v, 576, i);
            if (q8) lc_pack(data + i * LC_KV, v, 576);
            else memcpy(data + i * sizeof(v), v, sizeof(v));
        }
        const unsigned starts[] = {0, WINDOW - BATCH, TOP_K - BATCH/2, TOP_K};
        for (unsigned k = 0; k < (q8 ? 4u : 2u); k++) {
            const unsigned start = starts[k];
            const bool second = k == 1;
            qwen4_bind query = tensor(q), latent = tensor(low), cs = tensor(angles), out = tensor(serial);
            qwen4_bind sel = tensor(picks);
            memset(ds4_gpu_tensor_contents(batch), 0xff, bytes);
            assert(ds4_gpu_begin_commands());
            attend(q8, start, cap, second, heads, query, latent, cs, tensor(rows), sel, tensor(batch));
            for (unsigned t = 0; t < BATCH; t++) {
                attend(q8, start+t, cap, second, HEADS, query, latent, cs, tensor(rows), sel, out);
                sel.off += TOP_K * sizeof(uint32_t);
                query.off += HEADS * 256 * sizeof(float);
                latent.off += HEADS * 512 * sizeof(float);
                cs.off += 64 * sizeof(float);
                out.off += HEADS * 512 * sizeof(float);
            }
            assert(ds4_gpu_end_commands());
            assert(!memcmp(ds4_gpu_tensor_contents(serial), ds4_gpu_tensor_contents(batch), bytes));
        }
    }
    ds4_gpu_tensor_free(picks);
    ds4_gpu_tensor_free(batch);
    ds4_gpu_tensor_free(serial);
    ds4_gpu_tensor_free(rows);
    ds4_gpu_tensor_free(angles);
    ds4_gpu_tensor_free(low);
    ds4_gpu_tensor_free(q);
}

static void check_long_cache(void) {
    ds4_gpu_tensor *picks = lc_tensor(TOP_K * sizeof(uint32_t));
    lc_index(picks);
    const uint32_t *ids = ds4_gpu_tensor_contents(picks);
    ds4_gpu_tensor *rows = lc_tensor((LC_CAP + WINDOW) * LC_KV), *kv = lc_tensor(576 * sizeof(float));
    ds4_gpu_tensor *query = lc_tensor(2 * 256 * sizeof(float)), *low = lc_tensor(2 * 512 * sizeof(float));
    ds4_gpu_tensor *angles = lc_tensor(64 * sizeof(float)), *out = lc_tensor(2 * 512 * sizeof(float));
    uint8_t *data = ds4_gpu_tensor_contents(rows);
    float *x = ds4_gpu_tensor_contents(kv), *cs = ds4_gpu_tensor_contents(angles);
    float *q = ds4_gpu_tensor_contents(query), *l = ds4_gpu_tensor_contents(low);
    for (unsigned i = 0; i < 64; i += 2) { cs[i] = 0; cs[i+1] = i % 4 ? -1 : 1; }
    lc_input(q, 512, 5);
    lc_input(l, 1024, 13);
    lc_input(x, 576, 31);
    float rotated[576];
    memcpy(rotated, x, sizeof(rotated));
    lc_rotate(rotated + 512, cs);
    for (unsigned test = 0; test < 3; test++) {
        const uint32_t pos = test ? LC_CAP - 1 : 1;
        const uint32_t first = test ? TOP_K : 2, recent = test == 1 ? 0 : test ? WINDOW : 2;
        const uint32_t slot = recent ? LC_CAP + pos % WINDOW : pos;
        const uint8_t *ref[TOP_K + WINDOW];
        for (unsigned i = 0; i < first + recent; i++) {
            uint32_t r = i < first ? (test ? ids[i] : i) : LC_CAP + i - first;
            uint8_t *row = data + r * LC_KV;
            ref[i] = row;
            if (r == slot) continue;
            float v[576];
            lc_input(v, 576, i);
            lc_pack(row, v, 576);
        }
        assert(ds4_gpu_begin_commands());
        RUN(STORE_Q8, 3, 256, slot, tensor(kv), tensor(angles), tensor(rows));
        attend(true, pos, LC_CAP, recent != 0, 2, tensor(query), tensor(low), tensor(angles),
               tensor(rows), tensor(picks), tensor(out));
        assert(ds4_gpu_end_commands());
        lc_check_row(data + slot * LC_KV, rotated, 576);
        const float *got = ds4_gpu_tensor_contents(out);
        for (unsigned h = 0; h < 2; h++) {
            float qr[64];
            memcpy(qr, q + h * 256 + 192, sizeof(qr));
            lc_rotate(qr, cs);
            double sum[512] = {0}, total = 0;
            for (unsigned i = 0; i < first + recent; i++) {
                double dot = 0;
                for (unsigned j = 0; j < 576; j++) {
                    double v = j < 512 ? l[h * 512 + j] : qr[j - 512];
                    dot += v * lc_value(ref[i], 576, j);
                }
                double weight = exp(dot / 16);
                total += weight;
                for (unsigned j = 0; j < 512; j++) sum[j] += weight * lc_value(ref[i], 576, j);
            }
            for (unsigned j = 0; j < 512; j++) assert(fabs(got[h * 512 + j] - sum[j] / total) < 5e-5);
        }
    }
    ds4_gpu_tensor_free(picks);
    ds4_gpu_tensor_free(rows);
    ds4_gpu_tensor_free(kv);
    ds4_gpu_tensor_free(query);
    ds4_gpu_tensor_free(low);
    ds4_gpu_tensor_free(angles);
    ds4_gpu_tensor_free(out);
}
