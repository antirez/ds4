/* Ergo's BPE operates on Unicode characters, with spaces replaced by U+2581
 * and byte fallback for missing characters. Merge rank and then the leftmost
 * position break ties. Entries made stale by adjacent merges are discarded. */
typedef struct {
    int next, prev;
    size_t begin, end;
} ergo_symbol;
typedef struct {
    int rank, left, right;
    size_t end;
} ergo_pair;

static bool ergo_pair_before(ergo_pair a, ergo_pair b) {
    return a.rank < b.rank || (a.rank == b.rank && a.left < b.left);
}

static void ergo_offer_pair(const ds4_vocab *v, const char *text, ergo_symbol *s, int left, ergo_pair *heap,
                            int *n) {
    if (left < 0 || s[left].next < 0)
        return;
    int right = s[left].next;
    owned_str a = {(char *)text + s[left].begin, s[left].end - s[left].begin};
    owned_str b = {(char *)text + s[right].begin, s[right].end - s[right].begin};
    int rank = bpe_rank(v, &a, &b);
    if (rank < 0)
        return;
    ergo_pair p = {rank, left, right, s[right].end};
    int i = (*n)++;
    while (i && ergo_pair_before(p, heap[(i - 1) / 2])) {
        heap[i] = heap[(i - 1) / 2];
        i = (i - 1) / 2;
    }
    heap[i] = p;
}

static void ergo_bpe_span(const ds4_vocab *v, const char *text, size_t len, token_vec *out) {
    if (!len)
        return;
    if (len > INT_MAX / 3)
        ds4_die("Ergo tokenizer input too long");
    ergo_symbol *s = xcalloc(len, sizeof(*s));
    ergo_pair *heap = xcalloc(3 * len, sizeof(*heap));
    int count = 0, n = 0;
    for (size_t i = 0; i < len;) {
        unsigned width = utf8_len_from_first_byte((uint8_t)text[i]);
        if (width > len - i)
            width = 1;
        s[count] = (ergo_symbol){count + 1, count - 1, i, i + width};
        count++;
        i += width;
    }
    s[count - 1].next = -1;
    for (int i = 0; i < count - 1; i++)
        ergo_offer_pair(v, text, s, i, heap, &n);
    while (n) {
        ergo_pair best = heap[0], last = heap[--n];
        int i = 0;
        while (2 * i + 1 < n) {
            int c = 2 * i + 1;
            if (c + 1 < n && ergo_pair_before(heap[c + 1], heap[c]))
                c++;
            if (!ergo_pair_before(heap[c], last))
                break;
            heap[i] = heap[c];
            i = c;
        }
        heap[i] = last;
        int l = best.left, r = best.right;
        if (s[l].next != r || s[r].end != best.end)
            continue;
        s[l].end = s[r].end;
        s[l].next = s[r].next;
        s[r].next = -2;
        if (s[l].next >= 0)
            s[s[l].next].prev = l;
        ergo_offer_pair(v, text, s, s[l].prev, heap, &n);
        ergo_offer_pair(v, text, s, l, heap, &n);
    }
    for (int i = 0; i >= 0; i = s[i].next) {
        int token;
        if (table_get(&v->token_to_id, text + s[i].begin, s[i].end - s[i].begin, &token)) {
            token_vec_push(out, token);
        } else {
            for (size_t j = s[i].begin; j < s[i].end; j++)
                token_vec_push(out, v->ergo_byte_id[(uint8_t)text[j]]);
        }
    }
    free(heap);
    free(s);
}

static void ergo_tokenize(const ds4_vocab *v, const char *text, token_vec *out) {
    size_t len = strlen(text);
    if (len > INT_MAX / 3)
        ds4_die("Ergo tokenizer input too long");
    char *buf = xmalloc(3 * len + 1);
    size_t n = 0;
    for (size_t i = 0; i < len; i++) {
        if (text[i] == ' ') {
            memcpy(buf + n, "▁", 3);
            n += 3;
        } else
            buf[n++] = text[i];
    }
    size_t start = 0;
    for (size_t i = 0; i < n;) {
        size_t matched = 0;
        int id = -1;
        if (v->ergo_added_start[(uint8_t)buf[i]]) {
            for (int j = 0; j < v->ergo_added_count; j++) {
                ds4_str t = v->token[j];
                if (t.len > matched && t.len <= n - i && !memcmp(buf + i, t.ptr, t.len)) {
                    matched = t.len;
                    id = j;
                }
            }
        }
        if (id < 0) {
            i++;
            continue;
        }
        ergo_bpe_span(v, buf + start, i - start, out);
        token_vec_push(out, id);
        i += matched;
        start = i;
    }
    ergo_bpe_span(v, buf + start, n - start, out);
    free(buf);
}

const char ds4_ergo_default_system[] =
    "You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. "
    "Do not present yourself as a real human being; act as a helpful assistant.";

static void ergo_chat_message(const ds4_vocab *v, token_vec *out, const char *role, const char *content) {
    if (out->len)
        ergo_tokenize(v, "\n", out);
    const char *label = !strcmp(role, "assistant")                             ? "Assistant"
                        : !strcmp(role, "user")                                ? "User"
                        : (!strcmp(role, "tool") || !strcmp(role, "function")) ? "CodeExecutor"
                                                                               : "System";
    ergo_tokenize(v, label, out);
    token_vec_push(out, v->im_start_id);
    if (!strcmp(role, "assistant")) {
        token_vec_push(out, v->think_start_id);
        token_vec_push(out, v->think_end_id);
    }
    ergo_tokenize(v, content, out);
    token_vec_push(out, v->eos_id);
}

static void ergo_chat_assistant(const ds4_vocab *v, token_vec *out, ds4_think_mode mode) {
    if (!out->len)
        ergo_chat_message(v, out, "system", ds4_ergo_default_system);
    ergo_tokenize(v, "\nAssistant<ctrl0><ctrl1>", out);
    if (!ds4_think_mode_enabled(mode))
        token_vec_push(out, v->think_end_id);
}
