/* Two-pass recurrent decoder for the public sushi-dsv41-loop-v1 geometry.
 * The converter validates the source manifest and emits packed F32 factors.
 * Original model weights and the encoder's compressed KV remain shared. */
#include <CommonCrypto/CommonDigest.h>

enum {
    DS41_LOOP_CODA = 36, DS41_LOOP_END = 40,
    DS41_LOOP_WIDTH = 5120, DS41_LOOP_HC = 4, DS41_LOOP_ENTRY_RANK = 128,
    DS41_LOOP_RANK = 16, DS41_LOOP_WINDOW = 128 * 512,
    DS41_LOOP_HIDDEN = DS41_LOOP_WIDTH * DS41_LOOP_HC,
};
enum {
    DS41_LOOP_WQA = 0, DS41_LOOP_WKV, DS41_LOOP_WQB, DS41_LOOP_WOA,
    DS41_LOOP_WOB, DS41_LOOP_W1, DS41_LOOP_W2, DS41_LOOP_W3
};
#define DS41_LOOP_SITES (DS41_LOOP_W3 + 1)
#define DS41_LOOP_ENTRY_WORDS (2u * DS41_LOOP_HIDDEN + 3u * DS41_LOOP_WIDTH * DS41_LOOP_ENTRY_RANK)

static const struct { uint32_t input, output, groups; } ds41_loop_shape[] = {
    {5120, 1280, 1}, {5120, 512, 1}, {1280, 32768, 1}, {4096, 1024, 8},
    {8192, 5120, 1}, {5120, 2304, 1}, {2304, 5120, 1}, {5120, 2304, 1},
};

struct ds41_loop {
    ds4_gpu_tensor *weights, *entry, *entry_gates;
    ds4_gpu_tensor *factor[DS41_LOOP_END - DS41_LOOP_FIRST][DS41_LOOP_SITES];
    ds4_gpu_tensor *window[DS41_LOOP_CODA - DS41_LOOP_FIRST];
    ds4_gpu_tensor *anchor, *anchor_pre, *first, *normalized, *metrics, *delta, *rank;
    unsigned char digest[CC_SHA256_DIGEST_LENGTH];
    float omega;
    bool identity, batch_prefill;
};

static void ds41_loop_free(ds41_loop *loop) {
    if (!loop) return;
    for (size_t i = 0; i < DS41_LOOP_END - DS41_LOOP_FIRST; i++)
        for (size_t j = 0; j < DS41_LOOP_SITES; j++)
            ds4_gpu_tensor_free(loop->factor[i][j]);
    for (size_t i = 0; i < DS41_LOOP_CODA - DS41_LOOP_FIRST; i++)
        ds4_gpu_tensor_free(loop->window[i]);
    ds4_gpu_tensor_free(loop->entry);
    ds4_gpu_tensor_free(loop->entry_gates);
    ds4_gpu_tensor_free(loop->weights);
    ds4_gpu_tensor_free(loop->anchor);
    ds4_gpu_tensor_free(loop->anchor_pre);
    ds4_gpu_tensor_free(loop->first);
    ds4_gpu_tensor_free(loop->normalized);
    ds4_gpu_tensor_free(loop->metrics);
    ds4_gpu_tensor_free(loop->delta);
    ds4_gpu_tensor_free(loop->rank);
    free(loop);
}

static uint64_t ds41_loop_factor_words(size_t site) {
    return (uint64_t)DS41_LOOP_RANK * ds41_loop_shape[site].groups *
        (ds41_loop_shape[site].input + ds41_loop_shape[site].output);
}

static uint64_t ds41_loop_weight_bytes(void) {
    uint64_t layer = 0;
    for (size_t i = 0; i < DS41_LOOP_SITES; i++) layer += ds41_loop_factor_words(i);
    return (DS41_LOOP_ENTRY_WORDS + (DS41_LOOP_END - DS41_LOOP_FIRST) * layer) * sizeof(float);
}

static uint64_t ds41_loop_bytes(void) {
    return sizeof(ds41_loop) + ds41_loop_weight_bytes() +
        ((DS41_LOOP_CODA - DS41_LOOP_FIRST) * DS41_LOOP_WINDOW +
         5u * DS41_LOOP_HIDDEN + DS41_LOOP_HC * (2u + DS41_LOOP_ENTRY_RANK)) * sizeof(float);
}

static bool ds41_loop_finite(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}

static ds41_loop *ds41_loop_load(const ds4_model *model, const char *path, float omega) {
    struct stat model_st;
    if (fstat(model->fd, &model_st) != 0) {
        fprintf(stderr, "ds4: could not identify the V4.1 base GGUF: %s\n", strerror(errno));
        return NULL;
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "ds4: could not open V4.1 loop adapter '%s': %s\n", path, strerror(errno));
        return NULL;
    }
    char header[8];
    struct stat st;
    const uint64_t bytes = ds41_loop_weight_bytes();
    const bool sized = fstat(fileno(fp), &st) == 0 && S_ISREG(st.st_mode) &&
        (uint64_t)st.st_size == bytes + sizeof(header);
    if (!sized || fread(header, 1, sizeof(header), fp) != sizeof(header) ||
        memcmp(header, "DS41LP1", 7) || (header[7] != 0 && header[7] != 1)) {
        fprintf(stderr, "ds4: invalid V4.1 loop adapter header or size '%s'\n", path);
        fclose(fp);
        return NULL;
    }

    ds41_loop *loop = calloc(1, sizeof(*loop));
    if (!loop) {
        fclose(fp);
        return NULL;
    }
    loop->omega = omega;
    loop->identity = header[7] == 1;
    loop->batch_prefill = !loop->identity && getenv("DS4_V41_LOOP_BATCH_PREFILL") &&
        !getenv("DS4_METAL_DISABLE_V41_LAYER_PREFILL");
    loop->weights = ds4_gpu_tensor_alloc_weights(bytes);
    float *contents = loop->weights ? ds4_gpu_tensor_contents(loop->weights) : NULL;
    const bool read = contents && fread(contents, 1, (size_t)bytes, fp) == bytes;
    fclose(fp);
    if (!read) goto fail;
    for (uint64_t i = 0; i < bytes / sizeof(float); i++)
        if (!ds41_loop_finite(contents[i]) || (loop->identity && contents[i] != 0.0f)) goto fail;

    /* Identify the opened base GGUF as well as the exact adapter payload.
     * The file identity avoids hashing hundreds of GB at session startup. */
    const uint64_t base_file[] = {
        model_st.st_dev, model_st.st_ino, model_st.st_size,
        model_st.st_mtimespec.tv_sec, model_st.st_mtimespec.tv_nsec,
        model_st.st_ctimespec.tv_sec, model_st.st_ctimespec.tv_nsec,
    };
    unsigned char fingerprint[CC_SHA256_DIGEST_LENGTH + sizeof(base_file) +
                              sizeof(header) + sizeof(omega) + 1];
    CC_SHA256(contents, (CC_LONG)bytes, fingerprint);
    size_t cursor = CC_SHA256_DIGEST_LENGTH;
    memcpy(fingerprint + cursor, base_file, sizeof(base_file));
    cursor += sizeof(base_file);
    memcpy(fingerprint + cursor, header, sizeof(header));
    cursor += sizeof(header);
    memcpy(fingerprint + cursor, &omega, sizeof(omega));
    cursor += sizeof(omega);
    fingerprint[cursor] = loop->batch_prefill;
    CC_SHA256(fingerprint, sizeof(fingerprint), loop->digest);

    const uint64_t gates = 2u * DS41_LOOP_HIDDEN * sizeof(float);
    uint64_t offset = DS41_LOOP_ENTRY_WORDS * sizeof(float);
    loop->entry_gates = ds4_gpu_tensor_view(loop->weights, 0, gates);
    loop->entry = ds4_gpu_tensor_view(loop->weights, gates, offset - gates);
    if (!loop->entry_gates || !loop->entry) goto fail;
    for (size_t i = 0; i < DS41_LOOP_END - DS41_LOOP_FIRST; i++)
        for (size_t j = 0; j < DS41_LOOP_SITES; j++) {
            const uint64_t length = ds41_loop_factor_words(j) * sizeof(float);
            loop->factor[i][j] = ds4_gpu_tensor_view(loop->weights, offset, length);
            if (!loop->factor[i][j]) goto fail;
            offset += length;
        }
    for (size_t i = 0; i < DS41_LOOP_CODA - DS41_LOOP_FIRST; i++) {
        loop->window[i] = ds4_gpu_tensor_alloc(DS41_LOOP_WINDOW * sizeof(float));
        if (!loop->window[i]) goto fail;
    }
    loop->anchor = ds4_gpu_tensor_alloc(DS41_LOOP_HIDDEN * sizeof(float));
    loop->anchor_pre = ds4_gpu_tensor_alloc(DS41_LOOP_HC * sizeof(float));
    loop->first = ds4_gpu_tensor_alloc(DS41_LOOP_HIDDEN * sizeof(float));
    loop->normalized = ds4_gpu_tensor_alloc(2u * DS41_LOOP_HIDDEN * sizeof(float));
    loop->metrics = ds4_gpu_tensor_alloc(DS41_LOOP_HC * sizeof(float));
    loop->delta = ds4_gpu_tensor_alloc(DS41_LOOP_HIDDEN * sizeof(float));
    loop->rank = ds4_gpu_tensor_alloc(DS41_LOOP_HC * DS41_LOOP_ENTRY_RANK * sizeof(float));
    if (loop->anchor && loop->anchor_pre && loop->first && loop->normalized &&
        loop->metrics && loop->delta && loop->rank) return loop;
fail:
    fprintf(stderr, "ds4: unable to load V4.1 loop adapter '%s'\n", path);
    ds41_loop_free(loop);
    return NULL;
}

/* Convert activations back into the stock BF16 representation once each
 * output is formed. The entry branch's low-rank intermediate stays F32. */
static bool ds41_loop_entry(ds41_loop *loop, ds4_gpu_tensor *hidden, ds4_gpu_tensor *pre) {
    const uint64_t bytes = DS41_LOOP_HIDDEN * sizeof(float);
    if (!ds4_gpu_tensor_copy(loop->first, 0, hidden, 0, bytes) ||
        !ds4_gpu_tensor_copy(pre, 0, loop->anchor_pre, 0, DS41_LOOP_HC * sizeof(float)))
        return false;
    if (loop->identity) return ds4_gpu_tensor_copy(hidden, 0, loop->anchor, 0, bytes);
    return ds4_gpu_dsv41_loop_normalize(loop->normalized, loop->metrics, loop->anchor, loop->first) &&
        ds4_gpu_dsv41_loop_lora(loop->delta, loop->normalized, loop->entry, loop->rank,
            2u * DS41_LOOP_WIDTH, DS41_LOOP_WIDTH, DS41_LOOP_ENTRY_RANK, DS41_LOOP_HC, 1, 1.0f, false) &&
        ds4_gpu_dsv41_loop_entry(hidden, loop->anchor, loop->normalized, loop->metrics,
            loop->delta, loop->entry_gates);
}

static bool ds41_loop_delta(ds41_gpu_graph *g, int target, ds4_gpu_tensor *out,
                            const ds4_gpu_tensor *in) {
    const size_t site = (size_t)target;
    return ds4_gpu_dsv41_loop_lora(out, in, g->loop->factor[g->loop_layer - DS41_LOOP_FIRST][site],
        g->loop->rank, ds41_loop_shape[site].input, ds41_loop_shape[site].output,
        DS41_LOOP_RANK, ds41_loop_shape[site].groups, ds41_loop_shape[site].groups, 2.0f, true) != 0;
}

static bool ds41_loop_delta_pair(ds41_gpu_graph *g, int site0, int site1,
                                ds4_gpu_tensor *out0, ds4_gpu_tensor *out1,
                                const ds4_gpu_tensor *in) {
    ds4_gpu_tensor **factor = g->loop->factor[g->loop_layer - DS41_LOOP_FIRST];
    return ds4_gpu_dsv41_loop_lora_pair(out0, out1, in, factor[site0], factor[site1], g->loop->rank,
        ds41_loop_shape[site0].input, DS41_LOOP_RANK, ds41_loop_shape[site0].output,
        ds41_loop_shape[site1].output, 2.0f) != 0;
}
