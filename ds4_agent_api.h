/* Chat Completions backend for ds4-agent. A remote model gives us messages,
 * not a tokenizer, token IDs or a KV cache. Keep that distinction here. The
 * editor, renderer, tool implementations and searchable log are shared. */

#ifdef DS4_AGENT_CURL
#include <curl/curl.h>

/* Only the remote side needs a message list. Keep the original API JSON
 * for linked calls and a plain transcript for replay by any local tokenizer. */
typedef struct {
    const char *role;
    char *text, *json, *reasoning;
    agent_image_file image;
} api_message;

typedef struct agent_api {
    CURL *curl;
    struct curl_slist *headers;
    char *url, *model, *tools;
    api_message *messages;
    int count, synced;             /* First message not yet in the local cache. */
    int native_len;
    char native_digest[41];
    bool rebuild;                  /* /new or remote compaction replaced history. */
    char *system;
    int64_t used;                  /* Last usage plus estimates for new messages. */
} agent_api;

typedef struct {
    agent_buf id, name, args;
    agent_tool_call call;
} api_call;

typedef struct {
    agent_worker *w;
    agent_token_renderer renderer;
    agent_buf text, line, event, details, reasoning;
    api_call *calls;
    int count, prompt_tokens, completion_tokens;
    curl_off_t received, sent;
    double last_progress;
    bool summary, sse, done;
    char *finish;
    char error[256];
} api_reply;

static void api_reply_free(api_reply *r) {
    for (int i = 0; i < r->count; i++) {
        api_call *c = r->calls + i;
        free(c->id.ptr);
        free(c->name.ptr);
        free(c->args.ptr);
        agent_tool_call_free(&c->call);
    }
    free(r->calls);
    free(r->text.ptr);
    free(r->details.ptr);
    free(r->reasoning.ptr);
    free(r->line.ptr);
    free(r->event.ptr);
    free(r->finish);
}

/* File contents and shell output need not be UTF-8. Never send ill-formed
 * JSON because a read ended in the middle of a character. */
static void api_quote(agent_buf *b, const char *s) {
    agent_buf_puts(b, "\"");
    size_t left = s ? strlen(s) : 0;
    while (left) {
        size_t n = 1;
        unsigned char c = *s;
        if (c < 32) {
            char escape[7];
            snprintf(escape, sizeof(escape), "\\u%04x", c);
            agent_buf_puts(b, escape);
        } else if (c >= 128) {
            uint32_t cp;
            n = linenoiseUtf8Decode(s, left, &cp);
            if (n <= 1) {
                n = 1;
                agent_buf_puts(b, "\\ufffd");
            } else agent_buf_append(b, s, n);
        } else {
            if (c == '"' || c == '\\') agent_buf_puts(b, "\\");
            agent_buf_append(b, s, 1);
        }
        left -= n;
        s += n;
    }
    agent_buf_puts(b, "\"");
}

/* Some providers require their opaque reasoning blocks to be echoed with
 * tool results. They belong to this provider and this turn alone. */
static void api_forget_reasoning(agent_api *a) {
    for (int i = a->count-1; i >= 0; i--) {
        api_message *m = a->messages+i;
        if (!strcmp(m->role, "user") && !m->image.data) break;
        free(m->reasoning);
        m->reasoning = NULL;
    }
}

static void api_clear(agent_api *a) {
    for (int i = 0; i < a->count; i++) {
        free(a->messages[i].reasoning);
        free(a->messages[i].text);
        free(a->messages[i].json);
        free(a->messages[i].image.data);
    }
    free(a->messages);
    a->messages = NULL;
    a->synced = a->count = a->native_len = 0;
}

static api_message *api_add(agent_api *a, const char *role, const char *text) {
    if (a->count % 64 == 0)
        a->messages = xrealloc(a->messages, (a->count + 64) * sizeof(api_message));
    api_message *m = &a->messages[a->count++];
    *m = (api_message){.role = role, .text = xstrdup(text)};
    a->used += 5 + strlen(text) / 3;
    return m;
}

static void api_usage(agent_worker *w) {
    pthread_mutex_lock(&w->mu);
    w->status.ctx_used = w->api->used > INT_MAX ? INT_MAX : (int)w->api->used;
    agent_wake_locked(w);
    pthread_mutex_unlock(&w->mu);
}

static void api_system(agent_worker *w) {
    agent_api *a = w->api;
    free(a->system);
    char *rules = agent_build_tools_prompt(NULL, w->cfg->edit_upto);
    char when[256];
    agent_format_datetime_context(when, sizeof(when), time(NULL));
    agent_buf b = {0};
    agent_buf_puts(&b, rules);
    free(rules);
    if (w->cfg->gen.system && *w->cfg->gen.system) {
        agent_buf_puts(&b, "\n\n");
        agent_buf_puts(&b, w->cfg->gen.system);
    }
    agent_buf_puts(&b, "\n\n");
    agent_buf_puts(&b, when);
    a->system = agent_buf_take(&b);
    a->used = (strlen(a->system) + strlen(a->tools)) / 3;
}

static void api_free(agent_api *a) {
    if (!a) return;
    curl_easy_cleanup(a->curl);
    curl_slist_free_all(a->headers);
    free(a->url);
    free(a->tools);
    free(a->system);
    free(a->model);
    api_clear(a);
    free(a);
}

/* Do not follow redirects or forward a provider's environment key to a
 * different origin. DS4_API_KEY is an explicit choice for --api only. */
static bool api_open(agent_worker *w, const char *base, const char *model,
                     const char *key) {
    const char *p = !strncmp(base, "https://", 8) ? base + 8 :
                    !strncmp(base, "http://", 7) ? base + 7 : NULL;
    if (!p || !*p || *p == '/' || strpbrk(p, "@?#\\ \t\r\n") ||
        !*model || strpbrk(model, " \t\r\n")) {
        fprintf(stderr, "ds4-agent: expected an HTTP(S) base URL and model ID\n");
        return false;
    }
    if (!key && !strncmp(base, "https://openrouter.ai/", 22))
        key = getenv("OPENROUTER_API_KEY");
    if (!key && !strncmp(base, "https://api.openai.com/", 23))
        key = getenv("OPENAI_API_KEY");
    if (key && strpbrk(key, "\r\n")) {
        fprintf(stderr, "ds4-agent: invalid API key\n");
        return false;
    }
    agent_api *a = xmalloc(sizeof(*a));
    *a = (agent_api){.curl = curl_easy_init()};
    if (!a->curl) {
        free(a);
        fprintf(stderr, "ds4-agent: could not initialize libcurl\n");
        return false;
    }
    size_t n = strlen(base);
    while (n && base[n-1] == '/') n--;
    const char *suffix = "/chat/completions";
    a->url = xmalloc(n + strlen(suffix) + 1);
    memcpy(a->url, base, n);
    strcpy(a->url+n, suffix);
    a->headers = curl_slist_append(NULL, "Content-Type: application/json");
    a->headers = curl_slist_append(a->headers, "Accept: text/event-stream");
    if (key && *key) {
        agent_buf h = {0};
        agent_buf_puts(&h, "Authorization: Bearer ");
        agent_buf_puts(&h, key);
        a->headers = curl_slist_append(a->headers, h.ptr);
        free(h.ptr);
    }
    a->tools = agent_function_tools(true);
    a->model = xstrdup(model);
    agent_api *old = w->connection;
    w->connection = w->api = a;
    api_system(w);
    if (old) {
        api_forget_reasoning(old);
        a->messages = old->messages;
        a->count = old->count;
        a->synced = old->synced;
        a->rebuild = old->rebuild;
        a->native_len = old->native_len;
        memcpy(a->native_digest, old->native_digest, sizeof(a->native_digest));
        a->used = old->used;
        old->messages = NULL;
        old->count = 0;
        api_free(old);
    }
    return true;
}

/* Return a borrowed pointer to a field in an already validated object. */
static const char *api_field(const char *p, const char *key) {
    if (!p || !json_lit(&p, "{")) return NULL;
    do {
        char *name;
        if (!json_string(&p, &name)) break;
        bool found = !strcmp(name, key);
        free(name);
        json_ws(&p);
        if (!json_lit(&p, ":")) break;
        json_ws(&p);
        if (found) return p;
        if (!json_skip_value(&p)) break;
        json_ws(&p);
    } while (json_lit(&p, ","));
    return NULL;
}

static char *api_string(const char *p, const char *key) {
    const char *v = api_field(p, key);
    char *s = NULL;
    if (v) json_string(&v, &s);
    return s;
}

static int api_int(const char *p, const char *key, int fallback) {
    const char *v = api_field(p, key);
    if (!v) return fallback;
    char *end;
    long i = strtol(v, &end, 10);
    if (v == end || i < 0 || i > INT_MAX || !strchr(",} \t\r\n", *end)) return -1;
    return (int)i;
}

static bool api_object(const char *p) {
    if (!p) return false;
    json_ws(&p);
    if (*p != '{' || !json_skip_value(&p)) return false;
    json_ws(&p);
    return !*p;
}

static bool api_fragment(agent_buf *b, const char *obj, const char *key) {
    const char *p = api_field(obj, key);
    if (!p || !strncmp(p, "null", 4)) return true;
    char *s;
    if (!json_string(&p, &s)) return false;
    agent_buf_puts(b, s);
    free(s);
    return true;
}

/* Fragments for several calls can arrive interleaved. The index, not the
 * order of arrival or the presence of a call ID, identifies a partial call. */
static bool api_calls(api_reply *r, const char *p, bool streaming) {
    if (!p || !strncmp(p, "null", 4)) return true;
    if (!json_lit(&p, "[")) return false;
    json_ws(&p);
    if (*p == ']') return true;
    int ordinal = 0;
    do {
        json_ws(&p);
        int i = api_int(p, "index", streaming ? -1 : ordinal++);
        if (i < 0 || i >= 128) return false;
        if (i >= r->count) {
            r->calls = xrealloc(r->calls, (i+1) * sizeof(api_call));
            memset(r->calls+r->count, 0, (i+1-r->count) * sizeof(api_call));
            r->count = i+1;
        }
        api_call *c = &r->calls[i];
        const char *fn = api_field(p, "function");
        const char *type = api_field(p, "type");
        if ((type && !json_lit(&type, "\"function\"")) ||
            !api_fragment(&c->id, p, "id") ||
            !api_fragment(&c->name, fn, "name") ||
            !api_fragment(&c->args, fn, "arguments") ||
            !json_skip_value(&p)) return false;
        json_ws(&p);
    } while (json_lit(&p, ","));
    return *p == ']';
}

static void api_render(api_reply *r, const char *s, bool thinking) {
    if (r->summary || !s || !*s) return;
    agent_token_renderer *renderer = &r->renderer;
    if (thinking && !renderer->in_think) renderer_begin_thinking(renderer);
    if (!thinking && renderer->in_think) renderer_end_thinking(renderer);
    for (; *s; s++) {
        if ((unsigned char)*s >= 32 || *s == '\n' || *s == '\t')
            renderer_write_char(renderer, *s);
    }
}

/* OpenRouter may repeat the finish reason in the final usage event.
 * Only accept an empty delta there. In particular a late tool fragment
 * would mean the arguments we were about to execute are incomplete. */
static bool api_empty_delta(const char *p) {
    if (!p || json_lit(&p, "null")) return true;
    if (!json_lit(&p, "{")) return false;
    json_ws(&p);
    if (*p == '}') return true;
    do {
        json_ws(&p);
        bool role = json_lit(&p, "\"role\"");
        if (!role && !json_lit(&p, "\"content\"")) return false;
        json_ws(&p);
        if (!json_lit(&p, ":")) return false;
        json_ws(&p);
        if (role) {
            if (!json_lit(&p, "\"assistant\"")) return false;
        } else if (!json_lit(&p, "\"\"") && !json_lit(&p, "null")) return false;
        json_ws(&p);
    } while (json_lit(&p, ","));
    return *p == '}';
}

static bool api_chunk(api_reply *r, const char *p) {
    if (!p || r->done) return false;
    if (!strcmp(p, "[DONE]")) {
        r->done = true;
        return true;
    }
    if (!api_object(p)) return false;
    json_ws(&p);
    const char *error = api_field(p, "error");
    if (error && *error != 'n') {
        char *msg = api_string(error, "message");
        snprintf(r->error, sizeof(r->error), "API error: %s", msg ? msg : "unknown");
        free(msg);
        return false;
    }
    const char *usage = api_field(p, "usage");
    if (usage && *usage == '{') {
        r->prompt_tokens = api_int(usage, "prompt_tokens", 0);
        r->completion_tokens = api_int(usage, "completion_tokens", 0);
    }
    const char *choice = api_field(p, "choices");
    if (!choice) return usage != NULL;
    if (!json_lit(&choice, "[")) return false;
    json_ws(&choice);
    if (*choice == ']') return true; /* usage-only event */
    if (*choice != '{' || api_int(choice, "index", 0) != 0) return false;
    const char *delta = api_field(choice, r->sse ? "delta" : "message");
    char *finish = api_string(choice, "finish_reason");
    if (r->finish) {
        bool ok = usage && *usage == '{' && finish && !strcmp(r->finish, finish) &&
                  api_empty_delta(delta);
        free(finish);
        return ok;
    }
    r->finish = finish;
    if (!delta || *delta == 'n') return r->finish != NULL;
    char *reasoning = api_string(delta, "reasoning_content");
    if (reasoning) agent_buf_puts(&r->reasoning, reasoning);
    else reasoning = api_string(delta, "reasoning");
    const char *details = api_field(delta, "reasoning_details");
    if (details && json_lit(&details, "[")) {
        json_ws(&details);
        while (*details != ']') {
            const char *start = details;
            if (!json_skip_value(&details)) { free(reasoning); return false; }
            if (r->details.len) agent_buf_puts(&r->details, ",");
            agent_buf_append(&r->details, start, details-start);
            json_ws(&details);
            if (!json_lit(&details, ",")) break;
        }
    }
    api_render(r, reasoning, true);
    free(reasoning);
    char *content = api_string(delta, "content");
    if (content) {
        agent_buf_puts(&r->text, content);
        api_render(r, content, false);
        free(content);
    }
    return api_calls(r, api_field(delta, "tool_calls"), r->sse);
}

/* curl callbacks have no relationship to either UTF-8 or SSE boundaries.
 * Keep one partial line and one partial event, including multiline data.
 * Some servers ignore stream:true and return one ordinary JSON object. */
static bool api_line(api_reply *r, char *line) {
    size_t n = strlen(line);
    if (n && line[n-1] == '\r') line[--n] = 0;
    if (!n) {
        if (r->sse && r->event.len) {
            if (!api_chunk(r, r->event.ptr)) return false;
            r->event.len = 0;
        }
    } else if (!strncmp(line, "data:", 5)) {
        r->sse = true;
        const char *data = line+5;
        if (*data == ' ') data++;
        if (r->event.len) agent_buf_puts(&r->event, "\n");
        agent_buf_puts(&r->event, data);
    } else if (*line != ':' && strncmp(line, "event:", 6) &&
               strncmp(line, "id:", 3) && strncmp(line, "retry:", 6)) {
        if (r->sse) return false;
        agent_buf_append(&r->event, line, n);
        agent_buf_puts(&r->event, "\n");
    }
    return !r->event.truncated;
}

static size_t api_receive(char *p, size_t size, size_t count, void *data) {
    api_reply *r = data;
    size_t len = size * count;
    if (memchr(p, 0, len) || worker_should_interrupt(r->w)) return 0;
    const char *end = p + len;
    while (p < end) {
        char *lf = memchr(p, '\n', end-p);
        agent_buf_append(&r->line, p, lf ? lf-p : end-p);
        if (r->line.truncated) return 0;
        if (!lf) break;
        if (!api_line(r, r->line.len ? r->line.ptr : "")) {
            if (!*r->error) strcpy(r->error, "Invalid API stream. No tools executed.");
            return 0;
        }
        r->line.len = 0;
        p = lf+1;
    }
    return len;
}

/* A dead connection can leave us blocked after connect, even mid-upload.
 * Limit silence, not the length of a turn. SSE keepalives count too. */
static int api_cancel(void *data, curl_off_t dt, curl_off_t dn, curl_off_t ut, curl_off_t un) {
    (void)dt; (void)ut;
    api_reply *r = data;
    if (worker_should_interrupt(r->w)) return 1;
    double now = now_sec();
    if (dn != r->received || un != r->sent) {
        r->received = dn;
        r->sent = un;
        r->last_progress = now;
    } else if (now - r->last_progress >= 600) {
        strcpy(r->error, "No API traffic for 10 minutes. No tools executed.");
        return 1;
    }
    return 0;
}

static void api_number(agent_buf *b, const char *field, double value) {
    char part[96];
    snprintf(part, sizeof(part), ",\"%s\":%.9g", field, value);
    agent_buf_puts(b, part);
}

static void api_encode_message(agent_buf *b, const api_message *m);

static char *api_request(agent_worker *w, bool summary) {
    agent_api *a = w->api;
    agent_config *cfg = w->cfg;
    agent_buf b = {0};
    agent_buf_puts(&b, "{\"model\":");
    api_quote(&b, a->model);
    agent_buf_puts(&b, ",\"stream\":true,\"stream_options\":{\"include_usage\":true},"
                       "\"messages\":[{\"role\":\"system\",\"content\":");
    api_quote(&b, a->system);
    agent_buf_puts(&b, "}");
    for (int i = 0; i < a->count; i++) api_encode_message(&b, a->messages+i);
    if (summary) {
        char *prompt = agent_compact_make_prompt("context compaction");
        agent_buf_puts(&b, ",{\"role\":\"user\",\"content\":");
        api_quote(&b, prompt);
        free(prompt);
        agent_buf_puts(&b, "}]");
        /* Chat Completions charges thinking and the visible summary to one
         * limit. Allow the same extra thinking as local compaction, leaving
         * space for the handoff prompt. Only r.text survives compaction. */
        int budget = agent_compact_summary_budget(cfg->gen.ctx_size);
        int64_t extra = cfg->gen.ctx_size - a->used - budget - 512;
        if (extra > AGENT_COMPACT_THINK_MAX_TOKENS)
            extra = AGENT_COMPACT_THINK_MAX_TOKENS;
        if (extra > 0) budget += (int)extra;
        api_number(&b, "max_tokens", budget);
    } else {
        agent_buf_puts(&b, "],\"tools\":");
        agent_buf_puts(&b, a->tools);
        if (cfg->tokens_set) api_number(&b, "max_tokens", cfg->gen.n_predict);
        ds4_sampling_options s = cfg->gen.sampling;
        if (s.temperature_set) api_number(&b, "temperature", s.temperature);
        if (s.top_p_set) api_number(&b, "top_p", s.top_p);
        if (s.top_k_set) api_number(&b, "top_k", s.top_k);
        if (s.min_p_set) api_number(&b, "min_p", s.min_p);
        if (s.presence_penalty_set) api_number(&b, "presence_penalty", s.presence_penalty);
        if (cfg->seed_set) {
            char seed[48];
            snprintf(seed, sizeof(seed), ",\"seed\":%llu", (unsigned long long)cfg->gen.seed);
            agent_buf_puts(&b, seed);
        }
        if (cfg->api_effort) {
            agent_buf_puts(&b, ",\"reasoning_effort\":");
            api_quote(&b, cfg->api_effort);
        }
    }
    agent_buf_puts(&b, "}");
    return agent_buf_take(&b);
}

/* No tool in the batch can run until the HTTP transfer, finish reason
 * and every single set of arguments have been checked. */
static bool api_validate(api_reply *r) {
    if (!r->finish || (r->sse && !r->done)) {
        snprintf(r->error, sizeof(r->error), "API response ended early. No tools executed.");
        return false;
    }
    if (!strcmp(r->finish, "stop") && !r->count && r->text.len) return true;
    if (r->summary || strcmp(r->finish, "tool_calls") || !r->count) {
        snprintf(r->error, sizeof(r->error), "Incomplete API response (finish_reason: %.64s). No tools executed.", r->finish);
        return false;
    }
    for (int i = 0; i < r->count; i++) {
        api_call *c = &r->calls[i];
        if (!c->name.len || !c->id.len || !api_object(c->args.ptr)) return false;
        for (int j = 0; j < i; j++)
            if (!strcmp(c->id.ptr, r->calls[j].id.ptr)) return false;
        c->call.name = xstrdup(c->name.ptr);
        const char *args = c->args.ptr;
        json_ws(&args);
        if (!agent_mistral_args(&c->call, args)) return false;
    }
    return true;
}

static bool api_complete(agent_worker *w, api_reply *r, bool summary) {
    agent_api *a = w->api;
    CURL *curl = a->curl;
    bool color = isatty(STDOUT_FILENO);
    r->w = w;
    r->summary = summary;
    r->line.limit = r->event.limit = 16*1024*1024;
    r->renderer = (agent_token_renderer){
        .worker = w, .chatlog = &w->chatlog, .use_color = color,
        .format_thinking = true, .format_markdown = color, .last_output_newline = true,
    };
    agent_set_status(w, summary ? AGENT_WORKER_COMPACTING : AGENT_WORKER_GENERATING);
    char *body = api_request(w, summary);
    curl_easy_setopt(curl, CURLOPT_URL, a->url);
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, a->headers);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body);
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 30L);
    curl_easy_setopt(curl, CURLOPT_TCP_KEEPALIVE, 1L);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, api_receive);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, r);
    curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, api_cancel);
    curl_easy_setopt(curl, CURLOPT_XFERINFODATA, r);
    curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
    r->last_progress = now_sec();
    CURLcode rc = curl_easy_perform(curl);
    long status = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    curl_easy_reset(curl); /* Keep the connection, forget stack and body pointers. */
    free(body);
    bool ok = rc == CURLE_OK;
    if (ok && r->line.len) ok = api_line(r, r->line.ptr);
    if (ok && r->event.len) ok = api_chunk(r, r->event.ptr);
    if (!summary) renderer_finish(&r->renderer);
    if (status && status != 200) {
        char detail[160];
        snprintf(detail, sizeof(detail), "%.159s", r->error);
        snprintf(r->error, sizeof(r->error), "HTTP %ld %s", status, detail);
        ok = false;
    } else if (rc && rc != CURLE_WRITE_ERROR && !*r->error) {
        snprintf(r->error, sizeof(r->error), "API request failed: %s", curl_easy_strerror(rc));
    }
    agent_trace(w, "API HTTP %ld prompt=%d completion=%d tool_calls=%d",
                status, r->prompt_tokens, r->completion_tokens, r->count);
    if (ok && api_validate(r) && !worker_should_interrupt(w)) return true;
    if (!worker_should_interrupt(w)) {
        if (!*r->error) strcpy(r->error, "Invalid API response or tool arguments. No tools executed.");
        for (char *p = r->error; *p; p++)
            if ((unsigned char)*p < 32 || *p == 127) *p = ' ';
        agent_set_error(w, r->error);
    }
    return false;
}

static const char *api_mime(agent_image_file file) {
    if (file.len >= 8 && !memcmp(file.data, "\x89PNG\r\n\x1a\n", 8)) return "image/png";
    if (file.len >= 3 && !memcmp(file.data, "\xff\xd8\xff", 3)) return "image/jpeg";
    if (file.len >= 12 && !memcmp(file.data, "RIFF", 4) &&
        !memcmp(file.data+8, "WEBP", 4)) return "image/webp";
    if (file.len >= 6 && !memcmp(file.data, "GIF8", 4)) return "image/gif";
    return NULL;
}

static void api_encode_message(agent_buf *b, const api_message *m) {
    agent_buf_puts(b, ",");
    if (m->json) {
        agent_buf_append(b, m->json, strlen(m->json) - 1);
        if (m->reasoning) agent_buf_puts(b, m->reasoning);
        agent_buf_puts(b, "}");
        return;
    }
    agent_buf_puts(b, "{\"role\":");
    api_quote(b, m->role);
    agent_buf_puts(b, ",\"content\":");
    if (!m->image.data) {
        api_quote(b, m->text);
    } else {
        static const char digits[] =
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        agent_buf_puts(b, "[{\"type\":\"text\",\"text\":");
        api_quote(b, m->text);
        agent_buf_puts(b, "},{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:");
        agent_buf_puts(b, api_mime(m->image));
        agent_buf_puts(b, ";base64,");
        for (size_t i = 0; i < m->image.len; i += 3) {
            size_t left = m->image.len-i;
            const uint8_t *p = m->image.data+i;
            unsigned v = (p[0] << 16) | (left > 1 ? p[1] << 8 : 0) | (left > 2 ? p[2] : 0);
            char out[] = {digits[v >> 18], digits[(v >> 12) & 63],
                          left > 1 ? digits[(v >> 6) & 63] : '=',
                          left > 2 ? digits[v & 63] : '='};
            agent_buf_append(b, out, 4);
        }
        agent_buf_puts(b, "\"}}]");
    }
    agent_buf_puts(b, "}");
}

static bool api_user(agent_worker *w, const char *text) {
    if (!w->chatlog.fp && !chatlog_new(&w->chatlog)) {
        agent_set_error(w, "Cannot open the chat log");
        return false;
    }
    w->chatlog.turn++;
    chatlog_record(&w->chatlog, "user", text, strlen(text));
    if (ferror(w->chatlog.fp)) {
        agent_set_error(w, "Cannot write to the chat log");
        return false;
    }
    if (!w->session_sha[0]) {
        w->session_title = agent_session_title_from_prompt(text, 0);
        w->session_created_at = (uint64_t)time(NULL);
        agent_session_identity_sha(w->session_title, w->session_created_at, w->session_sha);
    }
    agent_trace_text(w, "user", text, strlen(text));
    api_forget_reasoning(w->api);
    api_add(w->api, "user", text);
    pthread_mutex_lock(&w->mu);
    w->user_activity = true;
    w->session_dirty = true;
    pthread_mutex_unlock(&w->mu);
    api_usage(w);
    return true;
}

/* Retain native tool IDs for the API, and keep an ordinary text description
 * for replay into a model with a different syntax. Replaying a conversation
 * never goes through the tool dispatcher. */
static void api_assistant(agent_worker *w, api_reply *r) {
    agent_buf json = {0}, text = {0};
    agent_buf_puts(&json, "{\"role\":\"assistant\",\"content\":");
    api_quote(&json, r->text.ptr);
    if (r->text.len) agent_buf_puts(&text, r->text.ptr);
    if (r->count) agent_buf_puts(&json, ",\"tool_calls\":[");
    for (int i = 0; i < r->count; i++) {
        api_call *c = r->calls+i;
        if (i) agent_buf_puts(&json, ",");
        agent_buf_puts(&json, "{\"type\":\"function\",\"id\":");
        api_quote(&json, c->id.ptr);
        agent_buf_puts(&json, ",\"function\":{\"name\":");
        api_quote(&json, c->name.ptr);
        agent_buf_puts(&json, ",\"arguments\":");
        api_quote(&json, c->args.ptr);
        agent_buf_puts(&json, "}}");
        if (text.len) agent_buf_puts(&text, "\n");
        agent_buf_puts(&text, "[Earlier tool call] ");
        agent_buf_puts(&text, c->name.ptr);
        agent_buf_puts(&text, " ");
        agent_buf_puts(&text, c->args.ptr);
    }
    agent_buf_puts(&json, r->count ? "]}" : "}");
    agent_trace_text(w, "assistant", text.ptr, text.len);
    api_message *m = api_add(w->api, "assistant", text.ptr);
    m->json = agent_buf_take(&json);
    if (r->count && (r->details.len || r->reasoning.len)) {
        agent_buf b = {0};
        if (r->details.len) {
            agent_buf_puts(&b, ",\"reasoning_details\":[");
            agent_buf_puts(&b, r->details.ptr);
            agent_buf_puts(&b, "]");
        } else {
            agent_buf_puts(&b, ",\"reasoning_content\":");
            api_quote(&b, r->reasoning.ptr);
        }
        m->reasoning = agent_buf_take(&b);
    }
    free(text.ptr);
    if (r->prompt_tokens > 0 && r->completion_tokens > 0)
        w->api->used = (int64_t)r->prompt_tokens + r->completion_tokens;
}

static void api_show_call(api_reply *r, agent_tool_call *call) {
    agent_stream_renderer sr = {.renderer = &r->renderer};
    agent_tool_viz_start(&sr);
    agent_tool_viz_tool(&sr, call->name);
    for (int i = 0; i < call->argc; i++) {
        agent_tool_viz_param_begin(&sr, call->args[i].name);
        const char *s = call->args[i].value;
        for (; *s; s++) agent_tool_viz_param_raw_byte(&sr, *s);
        agent_tool_viz_param_end(&sr);
    }
    agent_tool_viz_finish(&sr, NULL);
}

static char *api_view_image(agent_tool_call *call, agent_image_file *file) {
    const char *path = agent_tool_arg_value(call, "path");
    char error[256] = {0};
    if (!ds4_image_read_file(path, &file->data, &file->len, error, sizeof(error)))
        return xstrdup(error[0] ? error : "Tool error: cannot read image");
    const char *mime = api_mime(*file);
    if (!mime) {
        free(file->data);
        *file = (agent_image_file){0};
        return xstrdup("Tool error: expected PNG, JPEG, GIF or WebP");
    }
    /* A broken screenshot in history makes the provider reject every
     * subsequent request. Check ordinary 8-bit, non-interlaced PNGs here.
     * Leave other encodings to providers with a wider range of decoders. */
    if (!strcmp(mime, "image/png") &&
        (file->len < 33 || (file->data[24] == 8 && file->data[28] == 0))) {
        ds4_image image;
        if (!ds4_image_decode_memory(&image, file->data, file->len, error, sizeof(error))) {
            free(file->data);
            *file = (agent_image_file){0};
            return xstrdup(error);
        }
        ds4_image_free(&image);
    }
    return xstrdup("Image attached after this batch of tool results.");
}

static void api_execute(agent_worker *w, api_reply *r) {
    agent_api *a = w->api;
    agent_image_file images[128] = {0};
    for (int i = 0; i < r->count; i++) {
        api_call *c = r->calls+i;
        char *result;
        if (worker_should_interrupt(w)) {
            /* The API requires one result for every ID even after Ctrl-C. */
            result = xstrdup("Cancelled by user before execution.");
        } else {
            api_show_call(r, &c->call);
            result = !strcmp(c->call.name, "view_image") ?
                api_view_image(&c->call, &images[i]) : agent_execute_tool_call(w, &c->call);
        }
        chatlog_tool(&w->chatlog, &c->call, result);
        agent_trace_text(w, "tool", result, strlen(result));
        agent_buf json = {0};
        agent_buf_puts(&json, "{\"role\":\"tool\",\"tool_call_id\":");
        api_quote(&json, c->id.ptr);
        agent_buf_puts(&json, ",\"content\":");
        api_quote(&json, result);
        agent_buf_puts(&json, "}");
        api_add(a, "tool", result)->json = agent_buf_take(&json);
        free(result);
    }
    /* A tool response can only contain text on some providers. Never
     * interpose a user message between outstanding tool_call_ids. */
    for (int i = 0; i < r->count; i++) {
        if (!images[i].data) continue;
        api_add(a, "user", "Image returned by view_image:")->image = images[i];
        a->used += 1024;
    }
}

static bool api_compact(agent_worker *w) {
    agent_api *a = w->api;
    if (!a->count) return true;
    api_reply r = {0};
    bool ok = api_complete(w, &r, true);
    if (ok) {
        agent_buf b = {0};
        agent_buf_puts(&b, "[ds4-agent compacted earlier conversation. Durable task-state summary follows.]\n");
        agent_buf_puts(&b, r.text.ptr);
        agent_buf_puts(&b, "\nContinue any unfinished task from here.");
        api_clear(a);
        a->rebuild = true;
        a->used = (strlen(a->system) + strlen(a->tools)) / 3;
        api_add(a, "user", b.ptr);
        free(b.ptr);
        api_usage(w);
        agent_publish_system_status(w, "Conversation compacted.");
    }
    api_reply_free(&r);
    return ok;
}

static void api_note_interrupted(agent_worker *w) {
    if (worker_should_interrupt(w)) {
        worker_clear_interrupt(w);
        agent_publish_system_status(w, "Interrupted.");
    }
}

static bool api_turn(agent_worker *w, const char *cmd) {
    agent_api *a = w->api;
    /* Keep a newly arrived prompt verbatim even if it causes compaction. */
    const int64_t threshold = (int64_t)w->cfg->gen.ctx_size * AGENT_COMPACT_SOFT_PERCENT / 100;
    if (a->count && a->used + (int64_t)strlen(cmd) / 3 >= threshold && !api_compact(w)) {
        if (worker_should_interrupt(w)) {
            api_note_interrupted(w);
            return true;
        }
        return false;
    }
    if (!api_user(w, cmd)) return false;
    bool first = true;
    while (!worker_should_interrupt(w)) {
        if (worker_take_compact_requested(w) ||
            (!first && a->used >= threshold)) {
            if (!api_compact(w)) {
                if (worker_should_interrupt(w)) {
                    api_note_interrupted(w);
                    return true;
                }
                return false;
            }
        }
        first = false;
        api_reply r = {0};
        bool ok = api_complete(w, &r, false);
        bool tools = r.count != 0;
        if (ok) {
            api_assistant(w, &r);
            if (tools) api_execute(w, &r);
            api_usage(w);
        }
        api_reply_free(&r);
        if (!ok) {
            if (worker_should_interrupt(w)) {
                api_note_interrupted(w);
                return true;
            }
            return false;
        }
        if (!tools || worker_should_interrupt(w)) break;
        char *queued = worker_request_queued_user_drain(w);
        ok = !queued || !*queued || api_user(w, queued);
        free(queued);
        if (!ok) return false;
    }
    api_note_interrupted(w);
    return true;
}

/* Switching is possible only between turns. Keep the local token prefix
 * (including its KV) and append only the API messages generated since the
 * last switch. In the other direction, compare the token prefix first:
 * compaction, /new or loading a session can replace it completely. */
static void api_export_text(agent_api *a, agent_role role, agent_buf *text) {
    if (!text->len) return;
    if (role == AGENT_ROLE_USER || role == AGENT_ROLE_ASSISTANT) {
        api_add(a, role == AGENT_ROLE_USER ? "user" : "assistant", text->ptr);
    } else if (role == AGENT_ROLE_TOOL) {
        /* Local tool observations don't have OpenAI call IDs. Quote them
         * as observations, never as an orphan role:tool message. */
        agent_buf result = {0};
        agent_buf_puts(&result, "[Earlier local tool result]\n");
        agent_buf_puts(&result, text->ptr);
        api_add(a, "user", result.ptr);
        free(result.ptr);
    }
    text->len = 0;
}

static void api_export_local(agent_worker *w) {
    agent_api *a = w->api;
    ds4_tokens *t = &w->transcript;
    char digest[41] = {0};
    if (a->native_len && a->native_len <= t->len)
        ds4_kvstore_sha1_bytes_hex(t->v, (size_t)a->native_len * sizeof(int), digest);
    if (!*digest || strcmp(digest, a->native_digest)) {
        api_clear(a);
        api_system(w);
    }
    agent_chat_headers h = agent_get_chat_headers(w->engine);
    bool mistral = ds4_engine_is_mistral5(w->engine);
    if (mistral) ds4_tokenize_rendered_chat(w->engine, "[TOOL_RESULTS]", &h.header[AGENT_ROLE_TOOL]);
    agent_compact_output visible = {
        .think_start = agent_special_token_id(w->engine, mistral ? "[THINK]" : "<think>"),
        .think_end = agent_special_token_id(w->engine, mistral ? "[/THINK]" : "</think>"),
    };
    agent_buf text = {0};
    agent_role role = AGENT_ROLE_OTHER;
    size_t image = 0;
    for (int i = a->native_len; i < t->len;) {
        while (image < w->images.count && w->images.spans[image].token_start < (uint32_t)i) image++;
        if (image < w->images.count && w->images.spans[image].token_start == (uint32_t)i) {
            api_export_text(a, role, &text);
            agent_image_file f = w->images.files[image];
            if (api_mime(f)) {
                api_message *m = api_add(a, "user", "Image returned by view_image:");
                m->image.data = xmalloc(f.len);
                memcpy(m->image.data, f.data, f.len);
                m->image.len = f.len;
                a->used += 1024;
            } else {
                api_add(a, "user", "[Earlier image unavailable in this format]");
            }
            i += w->images.spans[image++].embedding.token_count;
            continue;
        }
        agent_role next = agent_role_at(&h, t->v+i, t->len-i);
        bool result_end = agent_header_matches(&h.mistral_result_end, t->v+i, t->len-i);
        if (next != AGENT_ROLE_OTHER || result_end) {
            api_export_text(a, role, &text);
            i += result_end ? h.mistral_result_end.len : h.header[next].len;
            role = result_end ? AGENT_ROLE_ASSISTANT : next;
            visible.thinking = false;
            if (role == AGENT_ROLE_USER && agent_header_matches(&h.wrapped_tool, t->v+i, t->len-i))
                role = AGENT_ROLE_TOOL;
            continue;
        }
        int id = t->v[i++];
        if (role != AGENT_ROLE_USER && role != AGENT_ROLE_ASSISTANT && role != AGENT_ROLE_TOOL) continue;
        if (role == AGENT_ROLE_ASSISTANT && !agent_compact_keep_token(&visible, id)) continue;
        size_t n = 0;
        char *piece = ds4_token_text(w->engine, id, &n);
        if (piece) agent_buf_append(&text, piece, n);
        free(piece);
    }
    api_export_text(a, role, &text);
    free(text.ptr);
    agent_free_chat_headers(&h);
    a->synced = a->count;
}

/* Stage the suffix and image embeddings before committing anything. A
 * failed switch must leave a usable API chat and the previous KV intact. */
static bool api_import(agent_worker *w, char *error, size_t cap) {
    agent_api *a = w->api;
    ds4_tokens t = {0};
    agent_images images = {0};
    /* A switch before the first local turn has only the cached rules. */
    const bool rebuild = a->rebuild || !w->transcript.len ||
                         (!w->datetime_context_injected && ds4_engine_is_mistral5(w->engine));
    if (rebuild)
        agent_worker_build_system_tokens(w, &t);
    else ds4_tokens_copy(&t, &w->transcript);
    for (int i = a->synced; i < a->count; i++) {
        api_message *m = a->messages+i;
        if (m->image.data) {
            ds4_vision_embedding embedding = {0};
            ds4_vision_span span = {0};
            const char *parts[] = {m->text, ""};
            if (!ds4_engine_has_vision(w->engine)) {
                ds4_chat_append_message(w->engine, &t, "user", "[Image unavailable to text-only model]");
                agent_publish_system_status(w, "Local model cannot see the earlier image.");
                continue;
            }
            if (!ds4_engine_vision_encode_memory(w->engine, m->image.data, m->image.len,
                                                 &embedding, error, cap) ||
                !ds4_chat_append_multimodal_message(w->engine, &t, "user", parts, &embedding,
                                                     1, &span, error, cap)) {
                ds4_vision_embedding_free(&embedding);
                goto failed;
            }
            agent_image_file copy = {.data = xmalloc(m->image.len), .len = m->image.len};
            memcpy(copy.data, m->image.data, copy.len);
            agent_images_append(&images, span, copy);
        } else if (!strcmp(m->role, "assistant")) {
            /* Never let literal control tokens in a past reply create roles. */
            ds4_chat_append_assistant_prefix(w->engine, &t, DS4_THINK_NONE);
            ds4_tokenize_text(w->engine, m->text, &t);
            agent_tool_syntax syntax = agent_tool_syntax_for_engine(w->engine);
            if (agent_tool_syntax_assistant_turn_uses_eos(syntax))
                ds4_tokens_push(&t, ds4_token_eos(w->engine));
            if (syntax == AGENT_TOOL_SYNTAX_QWEN) ds4_tokenize_text(w->engine, "\n", &t);
        } else ds4_chat_append_message(w->engine, &t, m->role, m->text);
        if (t.len >= agent_worker_effective_ctx_size(w)) {
            snprintf(error, cap, "Chat exceeds local context. Use /compact before /local.");
            goto failed;
        }
    }
    if (rebuild) {
        agent_images_free(&w->images);
        ds4_session_invalidate(w->session);
        w->datetime_context_injected = ds4_engine_is_mistral5(w->engine);
    }
    for (size_t i = 0; i < images.count; i++)
        agent_images_append(&w->images, images.spans[i], images.files[i]);
    free(images.files);
    free(images.spans);
    ds4_tokens_free(&w->transcript);
    w->transcript = t;
    const bool dirty = a->rebuild || a->synced != a->count;
    api_forget_reasoning(a);
    a->rebuild = false;
    a->native_len = t.len;
    ds4_kvstore_sha1_bytes_hex(t.v, (size_t)t.len * sizeof(int), a->native_digest);
    a->synced = a->count;
    pthread_mutex_lock(&w->mu);
    w->session_dirty |= dirty;
    w->user_activity = a->count > 0;
    w->status.ctx_used = w->transcript.len;
    w->status.api = false;
    pthread_mutex_unlock(&w->mu);
    w->api = NULL;
    return true;
failed:
    ds4_tokens_free(&t);
    agent_images_free(&images);
    return false;
}

static void api_local(agent_worker *w, char *path) {
    if (!w->api) {
        puts("Already using local inference.");
        return;
    }
    if (!w->engine) {
        if (!*path) path = "ds4flash.gguf";
        /* The native loader fails fast on bad paths. Catch typos here
         * before risking a running conversation. */
        FILE *fp = agent_open_regular_file(path);
        char header[32];
        bool gguf = fp && fread(header, 1, sizeof(header), fp) == sizeof(header) &&
                    !memcmp(header, "GGUF", 4);
        if (fp) fclose(fp);
        if (!gguf) {
            puts("Can't read a GGUF there. Still using the API. Try /local FILE.gguf");
            return;
        }
        ds4_engine_options options = w->cfg->engine;
        options.model_path = xstrdup(path);
        ds4_engine *engine = NULL;
        if (ds4_engine_open(&engine, &options) || ds4_session_create(&w->session, engine, w->cfg->gen.ctx_size)) {
            ds4_engine_close(engine);
            free((char *)options.model_path);
            puts("Can't open local model. Still using the API. Try /local FILE.gguf");
            return;
        }
        w->engine = engine;
        w->local_path = (char *)options.model_path;
        w->cfg->engine.model_path = w->local_path;
        agent_apply_model_sampling_defaults(engine, &w->cfg->gen);
    } else if (*path && strcmp(path, w->cfg->engine.model_path)) {
        puts("A local model is already loaded. Use /local to return to it.");
        return;
    }
    char err[256] = "";
    if (!api_import(w, err, sizeof(err))) {
        printf("Still using the API. %s\n", err);
        return;
    }
    printf("Local inference with %s. Conversation retained.\n", w->cfg->engine.model_path);
}

/* The command itself is never submitted as a prompt or added to history.
 * A bare /connect reuses the last endpoint, including its credentials. */
static void api_connect(agent_worker *w, char *args) {
    char *save = NULL, *base = strtok_r(args, " \t", &save);
    char *model = strtok_r(NULL, " \t", &save);
    char *key = strtok_r(NULL, " \t", &save);
    char url[1024];
    bool from_local = !w->api;
    if (!base) {
        if (!w->connection) goto usage;
        w->api = w->connection;
    } else {
        /* HOST PORT [KEY [MODEL]] is shorthand for a /v1 server. A full
         * base URL supports providers with a different path or TLS port. */
        if (!strstr(base, "://")) {
            if (!model || strspn(model, "0123456789") != strlen(model) ||
                strlen(model) > 5) goto usage;
            int port = atoi(model);
            if (port < 1 || port > 65535 || strpbrk(base, "/?#@")) goto usage;
            int n = snprintf(url, sizeof(url), "%s://%s:%d/v1",
                             port == 443 ? "https" : "http", base, port);
            if (n < 0 || (size_t)n >= sizeof(url)) goto usage;
            base = url;
            model = strtok_r(NULL, " \t", &save);
            if (!model) model = "default";
        }
        if (!model || strtok_r(NULL, " \t", &save)) goto usage;
        if (key && !strcmp(key, "-")) key = "";
        if (key && !strcmp(key, "@DS4_API_KEY")) {
            key = getenv("DS4_API_KEY");
            if (!key || !*key) {
                puts("DS4_API_KEY is unset.");
                return;
            }
        }
        if (!api_open(w, base, model, key)) return;
    }
    if (from_local) api_export_local(w);
    pthread_mutex_lock(&w->mu);
    w->status.api = true;
    pthread_mutex_unlock(&w->mu);
    api_usage(w);
    printf("API %s at %s\nThe next request includes this conversation. Tools still run here.\n",
           w->api->model, w->api->url);
    return;
usage:
    puts("Usage: /connect HOST PORT [KEY [MODEL]] or /connect BASE_URL MODEL [KEY]");
}

static void api_new(agent_worker *w) {
    chatlog_close(&w->chatlog);
    agent_worker_clear_session_identity(w);
    api_clear(w->api);
    w->api->rebuild = true;
    pthread_mutex_lock(&w->mu);
    w->session_dirty = w->user_activity = false;
    pthread_mutex_unlock(&w->mu);
    w->more_valid = false;
    api_system(w);
    api_usage(w);
    puts("New API conversation.");
}

#else
/* Local-only build. */
static bool api_open(agent_worker *w, const char *url, const char *model, const char *key) {
    (void)w; (void)url; (void)model; (void)key;
    fprintf(stderr, "ds4-agent: install libcurl development files and rebuild for API support\n");
    return false;
}
static void api_free(struct agent_api *a) { (void)a; }
static void api_usage(agent_worker *w) { (void)w; }
static void api_connect(agent_worker *w, char *args) { (void)args; api_open(w, NULL, NULL, NULL); }
static void api_local(agent_worker *w, char *args) { (void)w; (void)args; puts("Using local inference."); }
static void api_new(agent_worker *w) { (void)w; }
static bool api_turn(agent_worker *w, const char *cmd) { (void)w; (void)cmd; return true; }
static bool api_compact(agent_worker *w) { (void)w; return false; }
static void api_note_interrupted(agent_worker *w) { (void)w; }
#endif
