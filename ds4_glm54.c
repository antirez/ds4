/* Use ds4's private GLM tokenizer and process lock without opening a GGUF. */
#include "ds4.c"
#include "ds4_glm54.h"
#include "ds4_glm54_vocab.h"

enum { GLM54_CONTEXT = 1048576 };

bool glm54_add_piece(ds4_vocab *vocab, int id, const char *bytes, size_t len) {
    if (vocab->token[id].ptr) return false;
    ds4_str piece = {bytes, len};
    vocab->token[id] = piece;
    uint64_t before = vocab->token_to_id.used;
    table_put(&vocab->token_to_id, piece, id);
    return vocab->token_to_id.used != before;
}

bool glm54_init_vocab(ds4_vocab *v, const char *root, char **storage) {
    v->n_vocab = GLM54_TEXT_TOKENS;
    v->token = xcalloc(v->n_vocab, sizeof(*v->token));
    table_init(&v->token_to_id, v->n_vocab);
    *storage = glm54_read_vocab(root, v);
    if (!*storage) return false;
    v->tiktoken_bpe = true;
    v->tiktoken_bpe_max_id = GLM54_BASE_TOKENS;
    for (int b = 0; b < 256; b++) {
        char bytes[4], *end = bytes;
        utf8_put(&end, gpt2_byte_to_codepoint((uint8_t)b));
        int id;
        if (!table_get(&v->token_to_id, bytes, end - bytes, &id) || id >= 256) {
            fprintf(stderr, "ds4-glm54: invalid BPE byte token for 0x%02x\n", b);
            return false;
        }
    }
    v->bos_id = vocab_lookup_optional(v, "[gMASK]");
    v->sop_id = vocab_lookup_optional(v, "<sop>");
    v->system_id = vocab_lookup_optional(v, "<|system|>");
    v->user_id = vocab_lookup_optional(v, "<|user|>");
    v->assistant_id = vocab_lookup_optional(v, "<|assistant|>");
    v->observation_id = vocab_lookup_optional(v, "<|observation|>");
    v->eos_id = vocab_lookup_optional(v, "<|endoftext|>");
    v->think_start_id = vocab_lookup_optional(v, "<think>");
    v->think_end_id = vocab_lookup_optional(v, "</think>");
    if (v->bos_id != 154822 || v->sop_id != 154824 || v->system_id != 154826 ||
        v->user_id != 154827 || v->assistant_id != 154828 || v->observation_id != 154829 ||
        v->eos_id != 154820 || v->think_start_id != 154841 || v->think_end_id != 154842) {
        fprintf(stderr, "ds4-glm54: tokenizer.json has incompatible control token IDs\n");
        return false;
    }
    return true;
}

#ifndef DS4_GLM54_SERVER
static int greedy(const float *logits) {
    int best = 0;
    for (int i = 0; i < GLM54_VOCAB; i++) {
        if (!isfinite(logits[i])) {
            fprintf(stderr, "ds4-glm54: nonfinite logit for token %d\n", i);
            return -1;
        }
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

static bool save_logits(const char *path, const float *logits) {
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0) {
        perror(path);
        return false;
    }
    const char *p = (const char *)logits;
    size_t left = GLM54_VOCAB * sizeof(*logits);
    while (left) {
        ssize_t n = write(fd, p, left);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        left -= n;
        p += n;
    }
    if (close(fd) != 0 || left) {
        fprintf(stderr, "ds4-glm54: incomplete logits file: %s\n", path);
        return false;
    }
    return true;
}

static bool emit_piece(ds4_engine *text, int token) {
    if (token < 0 || token >= text->vocab.n_vocab) {
        fprintf(stderr, "ds4-glm54: model selected undefined token %d\n", token);
        return false;
    }
    size_t len;
    char *piece = ds4_token_text(text, token, &len);
    bool ok = fwrite(piece, 1, len, stdout) == len && fflush(stdout) == 0;
    free(piece);
    if (!ok) perror("ds4-glm54: stdout");
    return ok;
}

static bool generate(ds4_engine *text, const token_vec *prompt, int limit, const char *path,
                     int chunk, bool mtp, const ds4_vision_span *image) {
    const double start = now_sec();
    const float *logits = NULL;
    for (int i = 0; i < prompt->len; i += chunk) {
        int rows = prompt->len - i < chunk ? prompt->len - i : chunk;
        logits = glm54_prefill(prompt->v + i, rows, image, image ? 1 : 0);
        if (!logits) {
            fprintf(stderr, "ds4-glm54: prefill failed at position %d\n", i);
            return false;
        }
    }
    const double prefill = now_sec() - start;
    int token = greedy(logits);
    if (token < 0 || (path && !save_logits(path, logits))) return false;

    const double decode_start = now_sec();
    int generated = 0, steps = 0, pairs = 0, attempts = 0;
    while (token != text->vocab.eos_id && token != text->vocab.user_id && token != text->vocab.observation_id) {
        if (!emit_piece(text, token)) return false;
        if (++generated == limit) break;
        if (mtp) {
            int second;
            int n = glm54_verify(token, &second, &logits);
            if (n < 1) return false;
            attempts++;
            steps += n;
            if (n == 2) {
                pairs++;
                if (!emit_piece(text, second)) return false;
                if (++generated == limit) break;
            }
        } else {
            logits = glm54_step(token, true);
            if (!logits) {
                fprintf(stderr, "ds4-glm54: decode failed after %d tokens\n", generated);
                return false;
            }
            steps++;
        }
        token = greedy(logits);
        if (token < 0) return false;
    }
    double decode = now_sec() - decode_start;
    fprintf(stderr, "ds4-glm54: prefill %d tokens (%.2f tok/s), generated %d tokens, decode %.2f tok/s\n",
            prompt->len, prefill > 0 ? prompt->len / prefill : 0, generated, decode > 0 ? steps / decode : 0);
    if (mtp) fprintf(stderr, "ds4-glm54: MTP accepted %d/%d\n", pairs, attempts);
    return true;
}

static bool insert_image(const char *root, const char *file, token_vec *prompt, int user_id,
                         int remaining, ds4_vision_span *image) {
    char err[256] = {0};
    uint8_t *data = NULL;
    size_t len = 0;
    bool ok = ds4_image_read_file(file, &data, &len, err, sizeof(err)) &&
              glm54_encode_image(root, data, len, &image->embedding, err, sizeof(err));
    free(data);
    if (!ok) {
        fprintf(stderr, "ds4-glm54: image: %s\n", err);
        return false;
    }
    const int count = image->embedding.token_count;
    if (count + 2 > remaining) {
        fprintf(stderr, "ds4-glm54: image does not fit the context\n");
        return false;
    }
    token_vec result = {0};
    for (int i = 0; i < prompt->len; i++) {
        token_vec_push(&result, prompt->v[i]);
        if (prompt->v[i] != user_id) continue;
        token_vec_push(&result, 154830);
        image->token_start = result.len;
        for (int j = 0; j < count; j++) token_vec_push(&result, 154854);
        token_vec_push(&result, 154831);
    }
    token_vec_free(prompt);
    *prompt = result;
    return true;
}

static int usage(FILE *out) {
    fputs("usage: ds4-glm54 -m DIR (-p TEXT | --prompt-file PATH) [-n N] [--raw | --image FILE] [--mtp]\n"
          "                 [--ctx N] [--prefill-chunk N] [--logits FILE] [--tokenize]\n"
          "  --ctx N       Set the context capacity (maximum 1048576).\n"
          "  --prefill-chunk N  Process 1 to 8 prompt tokens together (default 8).\n"
          "  --image FILE  Insert an image before the user text.\n"
          "  --nothink     Close the reasoning prefix before generating an answer.\n"
          "  --mtp         Verify one token from the built-in draft layer.\n"
          "  -n N          Generate up to N tokens (default 32).\n"
          "  --raw         Prefix TEXT with [gMASK]<sop> only.\n"
          "  --logits FILE Save the first 154880 float32 logits to a new file.\n"
          "  --tokenize    Print prompt token IDs without loading weights.\n", out);
    return out == stdout ? 0 : 2;
}

int main(int argc, char **argv) {
    const char *root = NULL, *input = NULL, *path = NULL, *file = NULL, *prompt_file = NULL;
    int limit = 32, ctx = 0, chunk = GLM54_BATCH;
    bool raw = false, tokenize = false, mtp = false, nothink = false;
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (!strcmp(arg, "--help") || !strcmp(arg, "-h")) return usage(stdout);
        if (!strcmp(arg, "--raw")) raw = true;
        else if (!strcmp(arg, "--tokenize")) tokenize = true;
        else if (!strcmp(arg, "--mtp")) mtp = true;
        else if (!strcmp(arg, "--nothink")) nothink = true;
        else if (i + 1 == argc) return usage(stderr);
        else if (!strcmp(arg, "-m")) root = argv[++i];
        else if (!strcmp(arg, "-p")) input = argv[++i];
        else if (!strcmp(arg, "--prompt-file")) prompt_file = argv[++i];
        else if (!strcmp(arg, "--logits")) path = argv[++i];
        else if (!strcmp(arg, "--image")) file = argv[++i];
        else if (!strcmp(arg, "-n") || !strcmp(arg, "--ctx") || !strcmp(arg, "--prefill-chunk")) {
            const char *s = argv[++i];
            char *end;
            long n = strtol(s, &end, 10);
            if (!isdigit((unsigned char)*s) || *end || n <= 0 || n > GLM54_CONTEXT) return usage(stderr);
            if (!strcmp(arg, "--ctx")) ctx = (int)n;
            else if (!strcmp(arg, "-n")) limit = (int)n;
            else if (n <= GLM54_BATCH) chunk = (int)n;
            else return usage(stderr);
        } else return usage(stderr);
    }
    if (!root || !*root || (input == NULL) == (prompt_file == NULL) || (path && (tokenize || !*path)) ||
        (file && (tokenize || raw || !*file)) || (raw && nothink)) return usage(stderr);

    static ds4_engine text;
    token_vec prompt = {0};
    char *storage = NULL, *owned = NULL;
    int result = 1;
    if (prompt_file) {
        FILE *fp = fopen(prompt_file, "rb");
        if (!fp) { perror(prompt_file); return 1; }
        size_t cap = 0;
        ssize_t n = getdelim(&owned, &cap, 0, fp);
        bool ok = n > 0 && owned[n-1] != 0 && !ferror(fp);
        if (fclose(fp) != 0 || !ok) {
            fprintf(stderr, "ds4-glm54: expected a nonempty text file: %s\n", prompt_file);
            goto done;
        }
        input = owned;
    }
    g_ds4_shape = DS4_SHAPE_GLM52;
    if (!glm54_init_vocab(&text.vocab, root, &storage)) goto done;
    if (raw) {
        chat_push_bos_sequence(&text.vocab, &prompt);
        bpe_tokenize_text(&text.vocab, input, &prompt);
    } else {
        encode_chat_prompt(&text.vocab, NULL, input, nothink ? DS4_THINK_NONE : DS4_THINK_MAX, &prompt);
    }
    table_free(&text.vocab.token_to_id);
    if (!ctx) {
        ctx = prompt.len + limit + (file ? 8002 : 0);
        if (ctx > GLM54_CONTEXT) ctx = GLM54_CONTEXT;
    }
    if (prompt.len > ctx - limit) {
        fprintf(stderr, "ds4-glm54: prompt and generation exceed %d tokens\n", ctx);
        result = 2;
        goto done;
    }
    if (tokenize) {
        for (int i = 0; i < prompt.len; i++) printf("%s%d", i ? " " : "", prompt.v[i]);
        if (putchar('\n') != EOF && fflush(stdout) == 0 && !ferror(stdout)) result = 0;
        else perror("ds4-glm54: stdout");
        goto done;
    }

    struct stat st;
    if (path && lstat(path, &st) == 0) {
        fprintf(stderr, "ds4-glm54: refusing to overwrite %s\n", path);
        goto done;
    }
    if (path && errno != ENOENT) {
        perror(path);
        goto done;
    }
    ds4_acquire_instance_lock();
    if (glm54_open(root, ctx, mtp)) {
        ds4_vision_span image = {0};
        if ((!file || insert_image(root, file, &prompt, text.vocab.user_id, ctx - prompt.len - limit, &image)) &&
            generate(&text, &prompt, limit, path, chunk, mtp, file ? &image : NULL)) result = 0;
        ds4_vision_embedding_free(&image.embedding);
        glm54_close();
    } else {
        fprintf(stderr, "ds4-glm54: cannot open checkpoint %s\n", root);
    }
done:
    token_vec_free(&prompt);
    vocab_free(&text.vocab);
    free(storage);
    free(owned);
    return result;
}
#endif
