
#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "ds4.h"
#include "ds4_help.h"
#include "ds4_kvstore.h"
#include "ds4_tool_text.h"

#ifndef LATE
#define LATE 60
#endif
enum { CLIENTS = 32, BODY = 1 << 25, NODES = 1 << 21, ARENA = 1 << 27, OUT = 1 << 25, TURNS = 1 << 15, CALLS = 1 << 15, KEPT = 4096, KEPT_TOKENS = 1 << 22, MINE = 64, STOPS = 16, KEEP_FROM = 2048, STEP = 8192, PORT = 8000 };
#define MARK "｜DSML｜"
#define OPENS "<" MARK " parameter"
#define SHUTS "</" MARK " parameter>"

static ds4_engine_options opt = {.model_path = "ds4flash.gguf", .backend = DS4_BACKEND_METAL, .mtp_draft_tokens = 1, .mtp_margin = 3.0f};
static ds4_engine *engine;
static ds4_session *session;
static ds4_tokens ctx, want, piece;
static int ctx_size = 100000, most = 393216, id_open, id_blank, id_shut, id_mark, id_user, id_assistant, id_system, id_eos, stored, head_n;
static uint64_t rng;
static char why[256];
static ds4_kvstore disk;
extern int ds4_idle_fd;
extern void (*ds4_idle)(void);
void ds4_gpu_behind_deep(int on);

static struct client { int fd, n, body, need; bool whole; double heard; } cl[CLIENTS];
static char in_[CLIENTS][BODY + 1], method[16], path[1024];
static int line_[CLIENTS], line_n, ear = -1, wake[2], me = -1, port = PORT;
static const char *host = "127.0.0.1", *trace_path, *model_name = "deepseek-v4.1-flash", *disk_dir;
static bool gone, quit;
static uint64_t disk_mb = 16384;
static FILE *trace_to;

static struct node { int at, end, next, first, key; } node[NODES];
static int nodes;
static const char *src;
static char arena[ARENA];
static size_t used;
enum { CHAT, COMPLETION, RESPONSES, MESSAGES } api;
enum { SYSTEM, USER, TOOL, ASSISTANT };
static struct turn { int role, call, calls; size_t last; char *text, *thought, *id; } m[TURNS];
static size_t piece_at; static char block_[1 << 16];
static struct call { char *id, *name, *args; bool plain; } c_[CALLS];
static struct tool { char *name, *space, *bare; bool plain; } tool_[1024];
static int m_n, c_n, tool_n, limit, stop_n, stop_most;
static char *tools, *stops[STOPS], *asked_model;
static bool stream, usage_wanted, no_tool;
static bool undecided;
static ds4_think_mode think;
static ds4_sampling how;

enum { THINK, WORDS, CALLING, OVER };
static int state, made, thought_made, prompt_n, cached_n, mine_n, seq, item_n, block_open;
static char out[OUT], thought[OUT], words[OUT], raw[OUT], args[OUT], seg[ARENA], id_[40], b_[1 << 16];
static size_t out_n, out_at, thought_n, thought_sent, words_n, words_sent, raw_n, raw_at, args_n, seg_n, value_at;
static struct mine { char id[48], name[256]; size_t from, sent; int len; bool over, plain; const char *space, *bare; } mine[MINE];
static bool in_value, value_text, in_call, first_key;
static const char *ends;
static double wrote, began;

static struct kept { uint64_t key; int at, n; } kept[KEPT];
static int kept_tokens[KEPT_TOKENS], kept_next, kept_at;

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (double)t.tv_sec + t.tv_nsec / 1e9; }
static bool look(int ms);
static uint64_t hash_(const char *s, size_t n) { uint64_t h = 14695981039346656037ull; for (size_t i = 0; i < n; i++) h = (h ^ (unsigned char)s[i]) * 1099511628211ull; return h ? h : 1; }
static void trace(const char *fmt, ...) { if (!trace_to) return; struct timespec t; struct tm z; va_list a; clock_gettime(CLOCK_REALTIME, &t); localtime_r(&t.tv_sec, &z); fprintf(trace_to, "%02d:%02d:%02d.%03ld ", z.tm_hour, z.tm_min, z.tm_sec, t.tv_nsec / 1000000); va_start(a, fmt); vfprintf(trace_to, fmt, a); va_end(a); fputc('\n', trace_to); fflush(trace_to); }

static void push_out(void) { while (me >= 0 && out_at < out_n && !gone) { const ssize_t k = send(cl[me].fd, out + out_at, out_n - out_at, 0); if (k > 0) out_at += (size_t)k; else if (errno == EAGAIN || errno == EINTR) break; else gone = true; } if (out_at == out_n || gone) out_at = out_n = 0; }
static void say(const char *s, size_t n) { while (n && !gone) { if (out_n == OUT) { push_out(); if (out_n == OUT) { memmove(out, out + out_at, out_n - out_at); out_n -= out_at; out_at = 0; if (out_n == OUT) look(50); } continue; } const size_t k = n < OUT - out_n ? n : OUT - out_n; memcpy(out + out_n, s, k); out_n += k; s += k; n -= k; } wrote = now(); }
static void says(const char *s) { say(s, strlen(s)); }
static void sayf(const char *fmt, ...) { va_list a; va_start(a, fmt); const int n = vsnprintf(b_, sizeof b_, fmt, a); va_end(a); say(b_, (size_t)(n < (int)sizeof b_ ? n : (int)sizeof b_ - 1)); }
static size_t quote_to(char *o, const char *s, size_t n) {
    size_t k = 0; for (size_t i = 0; i < n; i++) { const unsigned char c = (unsigned char)s[i]; if (c == '"' || c == '\\') { o[k++] = '\\'; o[k++] = (char)c; } else if (c == '\n') { o[k++] = '\\'; o[k++] = 'n'; } else if (c == '\t') { o[k++] = '\\'; o[k++] = 't'; } else if (c == '\r') { o[k++] = '\\'; o[k++] = 'r'; } else if (c < 32) k += (size_t)sprintf(o + k, "\\u%04x", c); else o[k++] = (char)c; } return k;
}
static void quoted(const char *s, size_t n) { static char q[6 * 4096]; says("\""); for (size_t i = 0; i < n; i += 4096) say(q, quote_to(q, s + i, n - i < 4096 ? n - i : 4096)); says("\""); }
static size_t whole_(const char *s, size_t n) {
    size_t i = n; while (i && ((unsigned char)s[i - 1] & 0xc0) == 0x80 && n - i < 3) i--; if (!i) return n; const unsigned char c = (unsigned char)s[i - 1]; const size_t len = c < 0x80 ? 1 : c >= 0xf0 ? 4 : c >= 0xe0 ? 3 : c >= 0xc0 ? 2 : 1; return i - 1 + len > n ? i - 1 : n;
}
static void random_id(char *to, const char *kind) { static const char L[] = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"; unsigned char r[24]; arc4random_buf(r, sizeof r); char *p = stpcpy(to, kind); for (int i = 0; i < 24; i++) *p++ = L[r[i] % 62]; *p = 0; }

static const char *header(int i, const char *name) { snprintf(b_, 128, "\r\n%s:", name); const char *p = strcasestr(in_[i], b_); if (!p || p > in_[i] + cl[i].body) return NULL; p += strlen(b_); while (*p == ' ') p++; return p; }
static void hang_up(int i) { close(cl[i].fd); cl[i].fd = 0; cl[i].n = cl[i].body = cl[i].need = 0; cl[i].whole = false; for (int k = 0; k < line_n; k++) if (line_[k] == i) { memmove(line_ + k, line_ + k + 1, (size_t)(--line_n - k) * sizeof *line_); break; } }
static void at_once(int i, int code, const char *body) {
    static char a[1 << 16]; const int n = snprintf(a, sizeof a, "HTTP/1.1 %d %s\r\nContent-Length: %zu\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n%s", code, code == 200 ? "OK" : code == 204 ? "No Content" : code == 400 ? "Bad Request" : code == 404 ? "Not Found" : code == 408 ? "Request Timeout" : code == 413 ? "Content Too Large" : "Internal Server Error", strlen(body), body);
    for (int at = 0, tries = 0; at < n && tries < 200;) { const ssize_t k = send(cl[i].fd, a + at, (size_t)(n - at), 0); if (k > 0) at += (int)k; else if (errno == EAGAIN) { usleep(5000); tries++; } else break; } hang_up(i);
}
static void refuse(int i, int code, const char *what) { static char e[1024], q[700]; q[quote_to(q, what, strnlen(what, 100))] = 0; snprintf(e, sizeof e, strstr(path, "/messages") ? "{\"type\":\"error\",\"error\":{\"type\":\"%s\",\"message\":\"%s\"}}" : "{\"error\":{\"type\":\"%s\",\"message\":\"%s\"}}", code == 500 ? "api_error" : "invalid_request_error", q); at_once(i, code, e); }
static void whole(int i) {
    static char a[4096]; cl[i].whole = true; if (sscanf(in_[i], "%15s %1023s", method, path) != 2) { refuse(i, 400, "this is no HTTP request"); return; } path[strcspn(path, "?")] = 0;
    if (!strcmp(method, "OPTIONS")) { at_once(i, 204, ""); return; }
    if (!strcmp(method, "GET") && (!strcmp(path, "/health") || !strcmp(path, "/"))) { at_once(i, 200, "{\"status\":\"ok\"}"); return; }
    if (!strcmp(method, "GET") && !strncmp(path, "/v1/models", 10)) {
        const bool one = path[10] == '/'; char o[1500]; snprintf(o, sizeof o, "{\"id\":\"%s\",\"object\":\"model\",\"created\":1797206400,\"owned_by\":\"local\",\"name\":\"%s\",\"context_length\":%d,\"max_completion_tokens\":%d,\"architecture\":{\"input_modalities\":[\"text\"],\"output_modalities\":[\"text\"]},\"supported_parameters\":[\"tools\",\"tool_choice\",\"max_tokens\",\"temperature\",\"top_p\",\"top_k\",\"min_p\",\"stop\",\"seed\",\"stream\",\"reasoning_effort\"]}", one ? path + 11 : model_name, ds4_engine_model_name(engine), ctx_size, most); snprintf(a, sizeof a, one ? "%s" : "{\"object\":\"list\",\"data\":[%s]}", o); at_once(i, 200, a); return; }
    if (strcmp(method, "POST") || (strcmp(path, "/v1/chat/completions") && strcmp(path, "/v1/completions") && strcmp(path, "/v1/responses") && strcmp(path, "/v1/messages") && strcmp(path, "/v1/messages/count_tokens"))) { refuse(i, 404, "there is nothing at this address"); return; }
    line_[line_n++] = i;
}
static void hear(int i) {
    struct client *c = &cl[i]; if (c->whole) { char x[256]; const ssize_t k = recv(c->fd, x, sizeof x, 0); if (!k || (k < 0 && errno != EAGAIN && errno != EINTR)) { if (i == me) gone = true; else hang_up(i); } return; }
    const ssize_t k = recv(c->fd, in_[i] + c->n, (size_t)(BODY - c->n), 0); if (k < 0 && (errno == EAGAIN || errno == EINTR)) return; if (k <= 0) { hang_up(i); return; } c->n += (int)k; c->heard = now(); in_[i][c->n] = 0;
    if (!c->body) { const char *e = strstr(in_[i], "\r\n\r\n"); if (!e) { if (c->n > 1 << 16) refuse(i, 400, "the header is too long"); return; } c->body = (int)(e - in_[i]) + 4; const char *l = header(i, "Content-Length"), *t = header(i, "Transfer-Encoding"); c->need = t && !strncasecmp(t, "chunked", 7) ? -1 : l ? atoi(l) : 0; if (c->need > BODY - c->body) { refuse(i, 413, "the request is larger than 32 MB"); return; } if (header(i, "Expect")) (void)!write(c->fd, "HTTP/1.1 100 Continue\r\n\r\n", 25); }
    if (c->need >= 0) { if (c->n - c->body >= c->need) { in_[i][c->body + c->need] = 0; whole(i); } return; }
    char *p = in_[i] + c->body, *end = in_[i] + c->n; for (;;) { char *z; const long n = strtol(p, &z, 16); if (z == p || !(z = strstr(z, "\r\n"))) return; z += 2; if (!n) break; if (z + n + 2 > end) return; p = z + n + 2; }
    char *w = in_[i] + c->body; for (p = w;;) { char *z; const long n = strtol(p, &z, 16); z = strstr(z, "\r\n") + 2; if (!n) break; memmove(w, z, (size_t)n); w += n; p = z + n + 2; } *w = 0; whole(i);
}
static void woken(int sig) { const int e = errno; if (sig == SIGINT || sig == SIGTERM) quit = true; if (write(wake[1], "", 1) < 0) {} errno = e; }
static bool look(int ms) {
    static struct pollfd p[2 + CLIENTS]; static char x[4096]; int free_ = -1; for (int i = 0; i < CLIENTS && free_ < 0; i++) if (!cl[i].fd) free_ = i;
    for (int i = 0; i < CLIENTS; i++) if (cl[i].fd && !cl[i].whole) { if (now() - cl[i].heard > LATE) refuse(i, 408, "the rest of the request has not come within a minute"); else if (ms < 0 || ms > 1000) ms = 1000; }
    push_out(); p[0] = (struct pollfd){wake[0], POLLIN, 0}; p[1] = (struct pollfd){free_ < 0 ? -1 : ear, POLLIN, 0}; for (int i = 0; i < CLIENTS; i++) p[2 + i] = (struct pollfd){cl[i].fd ? cl[i].fd : -1, (short)(POLLIN | (i == me && out_n > out_at ? POLLOUT : 0)), 0};
    if (poll(p, 2 + CLIENTS, ms) <= 0) return gone || quit;
    if (p[0].revents) while (read(wake[0], x, sizeof x) > 0) {}
    if (p[1].revents) { const int f = accept(ear, NULL, NULL); if (f >= 0) { const int one = 1; fcntl(f, F_SETFL, O_NONBLOCK); fcntl(f, F_SETFD, FD_CLOEXEC); setsockopt(f, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one); setsockopt(f, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one); cl[free_] = (struct client){.fd = f, .heard = now()}; } }
    for (int i = 0; i < CLIENTS; i++) if (cl[i].fd && p[2 + i].fd == cl[i].fd && p[2 + i].revents & (POLLIN | POLLHUP | POLLERR)) hear(i);
    push_out(); return gone || quit;
}
static void while_busy(void) { look(4); }

static int ws(int p) { while (src[p] == ' ' || src[p] == '\n' || src[p] == '\r' || src[p] == '\t') p++; return p; }
static int value(int p, int deep) {
    p = ws(p); if (nodes >= NODES - 1 || deep > 200) return -1; const int v = nodes++; node[v] = (struct node){p, p, 0, 0, 0}; const char c = src[p];
    if (c == '"') { for (p++; src[p] != '"'; p++) { if (!src[p]) return -1; if (src[p] == '\\' && src[p + 1]) p++; } node[v].end = p + 1; return p + 1; }
    if (c == '{' || c == '[') {
        const char shut = c == '{' ? '}' : ']'; int last = 0; p = ws(p + 1); if (src[p] == shut) { node[v].end = p + 1; return p + 1; }
        for (;;) { int key = 0; if (c == '{') { p = ws(p); if (src[p] != '"') return -1; key = nodes; if ((p = value(p, deep + 1)) < 0) return -1; p = ws(p); if (src[p++] != ':') return -1; }
            const int k = nodes; if ((p = value(p, deep + 1)) < 0) return -1; node[k].key = key; if (last) node[last].next = k; else node[v].first = k; last = k; p = ws(p); if (src[p] == ',') { p++; continue; } if (src[p] != shut) return -1; node[v].end = p + 1; return p + 1; }
    }
    while (src[p] && !strchr(",]} \n\r\t", src[p])) p++; node[v].end = p; return p > node[v].at ? p : -1;
}
static char kind(int v) { return v ? src[node[v].at] : 0; }
static int get(int o, const char *k) { const int n = (int)strlen(k); if (kind(o) == '{') for (int i = node[o].first; i; i = node[i].next) { const struct node *q = &node[node[i].key]; if (q->end - q->at - 2 == n && !memcmp(src + q->at + 1, k, (size_t)n)) return i; } return 0; }
static char *hold(const char *s, size_t n) { if (used + n + 1 > ARENA) return arena; char *t = arena + used; memcpy(t, s, n); t[n] = 0; used += n + 1; return t; }
static char *slice(int v) { return hold(src + node[v].at, (size_t)(node[v].end - node[v].at)); }
static unsigned hex4(const char *p) { unsigned u = 0; for (int i = 0; i < 4; i++) { const int c = tolower((unsigned char)p[i]); u = u << 4 | (unsigned)(c <= '9' ? c - '0' : c - 'a' + 10); } return u; }
static char *text(int v) {
    if (kind(v) != '"' || used + (size_t)(node[v].end - node[v].at) > ARENA) return NULL; const char *p = src + node[v].at + 1, *e = src + node[v].end - 1; char *t = arena + used, *o = t;
    while (p < e) { if (*p != '\\') { *o++ = *p++; continue; } p++; const char c = *p++; if (c == 'n') *o++ = '\n'; else if (c == 't') *o++ = '\t'; else if (c == 'r') *o++ = '\r'; else if (c == 'b') *o++ = '\b'; else if (c == 'f') *o++ = '\f'; else if (c == 'u' && e - p >= 4) { unsigned u = hex4(p); p += 4; if (u >= 0xd800 && u < 0xdc00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') { u = 0x10000 + ((u - 0xd800) << 10) + (hex4(p + 2) - 0xdc00); p += 6; } if (u < 0x80) { if (u) *o++ = (char)u; } else if (u < 0x800) { *o++ = (char)(0xc0 | u >> 6); *o++ = (char)(0x80 | (u & 63)); } else if (u < 0x10000) { *o++ = (char)(0xe0 | u >> 12); *o++ = (char)(0x80 | (u >> 6 & 63)); *o++ = (char)(0x80 | (u & 63)); } else { *o++ = (char)(0xf0 | u >> 18); *o++ = (char)(0x80 | (u >> 12 & 63)); *o++ = (char)(0x80 | (u >> 6 & 63)); *o++ = (char)(0x80 | (u & 63)); } } else *o++ = c; }
    *o = 0; used += (size_t)(o - t) + 1; return t;
}
static bool is(int v, const char *s) { const size_t n = strlen(s); return kind(v) == '"' ? (size_t)(node[v].end - node[v].at - 2) == n && !memcmp(src + node[v].at + 1, s, n) : v && (size_t)(node[v].end - node[v].at) == n && !memcmp(src + node[v].at, s, n); }
static double num(int v, double other) { return v && (isdigit((unsigned char)kind(v)) || kind(v) == '-') ? strtod(src + node[v].at, NULL) : other; }
static char *join(char *a, const char *gap, char *b) { if (!b) return a; if (!a || !*a) return b; const size_t n = strlen(a), g = strlen(gap), k = strlen(b); if (used + n + g + k + 1 > ARENA) return a; char *t = arena + used; memcpy(t, a, n); memcpy(t + n, gap, g); memcpy(t + n + g, b, k + 1); used += n + g + k + 1; return t; }
static char *content(int v) {
    piece_at = 0; if (kind(v) == '"') return text(v); if (kind(v) == '{') { char *t = text(get(v, "text")); return t ? t : slice(v); } if (kind(v) != '[') return NULL; char *all = NULL;
    for (int i = node[v].first; i; i = node[i].next) { char *t = kind(i) == '"' ? text(i) : text(get(i, "text")); if (!t) t = text(get(i, "refusal")); if (!t && kind(get(i, "content")) == '"') t = text(get(i, "content")); if (!t && get(i, "type") && strstr(slice(get(i, "type")), "image")) t = "[an image, which this model cannot see]"; if (t && !strncmp(t, "x-anthropic-billing-header:", 27)) continue; if (t && *t && all) piece_at = strlen(all); all = join(all, "", t); }     return all ? all : "";
}
static struct turn *turn(int role, char *t) { if (m_n == TURNS) m_n--; m[m_n] = (struct turn){.role = role, .call = c_n, .text = t ? t : ""}; return &m[m_n++]; }
static struct turn *speaker(void) { return m_n && m[m_n - 1].role == ASSISTANT ? &m[m_n - 1] : turn(ASSISTANT, NULL); }
static void add_call(struct turn *t, char *id, char *name, char *a, bool plain) { if (c_n == CALLS) return; c_[c_n++] = (struct call){id ? id : "", name ? name : "", a ? a : "{}", plain}; t->calls++; }
static bool level(int v, ds4_think_mode *to) {
    static const struct { const char *name; int as; } L[] = {{"none", DS4_THINK_NONE}, {"minimal", DS4_THINK_LOW}, {"low", DS4_THINK_LOW}, {"medium", DS4_THINK_MEDIUM}, {"high", DS4_THINK_HIGH}, {"xhigh", DS4_THINK_HIGH}, {"max", DS4_THINK_MAX}}; if (!v || is(v, "null")) return false; for (size_t i = 0; i < sizeof L / sizeof *L; i++) if (is(v, L[i].name)) { *to = (ds4_think_mode)L[i].as; return true; } char *t = kind(v) == '"' ? text(v) : slice(v); return ds4_think_mode_parse_level(t, to);
}
static void add_tool(const char *raw_, char *name, char *space, char *bare, bool plain) { if (tool_n < 1024) tool_[tool_n++] = (struct tool){name, space, bare, plain}; tools = join(tools, "\n", (char *)raw_); }
static void read_tools(int list) {
    for (int t = kind(list) == '[' ? node[list].first : 0; t; t = node[t].next) {
        const int f = get(t, "function"), type = get(t, "type"); if (f && kind(f) == '{') { add_tool(slice(f), text(get(f, "name")), NULL, NULL, false); continue; }
        if (is(type, "namespace")) { char *space = text(get(t, "name")); for (int k = kind(get(t, "tools")) == '[' ? node[get(t, "tools")].first : 0; k; k = node[k].next) { const int g = get(k, "function") ? get(k, "function") : k; char *bare = text(get(g, "name")), *wire = join(join(hold(space ? space : "", strlen(space ? space : "")), "", "__"), "", bare), *d = get(g, "description") ? slice(get(g, "description")) : "\"\"", *q = get(g, "parameters") ? slice(get(g, "parameters")) : "{\"type\":\"object\",\"properties\":{}}"; char *line = join(join(join(join(hold("{\"name\":\"", 9), "", wire), "\",\"description\":", d), ",\"parameters\":", q), "", "}"); add_tool(line, wire, space, bare, false); } continue; }
        char *name = text(get(t, "name")); if (is(type, "custom")) { char *d = get(t, "description") ? slice(get(t, "description")) : "\"\""; const int g = get(get(t, "format"), "definition"); if (g) { d = hold(d, strlen(d) - 1); d = join(d, "\\n\\nIts input follows this grammar:\\n", hold(src + node[g].at + 1, (size_t)(node[g].end - node[g].at - 1))); } char *line = join(join(join(hold("{\"name\":\"", 9), "", name), "\",\"description\":", d), "", ",\"parameters\":{\"type\":\"object\",\"properties\":{\"input\":{\"type\":\"string\"}},\"required\":[\"input\"]}}"); add_tool(line, name, NULL, NULL, true); continue; }
        if (is(type, "tool_search")) { char *d = get(t, "description") ? slice(get(t, "description")) : "\"Search available tools.\"", *q = get(t, "parameters") ? slice(get(t, "parameters")) : "{\"type\":\"object\",\"properties\":{}}"; add_tool(join(join(join(hold("{\"name\":\"tool_search\",\"description\":", 37), "", d), ",\"parameters\":", q), "", "}"), "tool_search", NULL, NULL, false); continue; }
        if (name) add_tool(slice(t), name, NULL, NULL, false);
    }
}
static const char *read_request(void) {
    nodes = 1; used = 0; m_n = c_n = tool_n = stop_n = stop_most = 0; tools = NULL; no_tool = usage_wanted = stream = false; if (value(0, 0) < 0 || kind(1) != '{') return "this is no JSON"; int v; bool said = false; think = ds4_default_thinking(); asked_model = text(get(1, "model")); if (!asked_model) asked_model = (char *)model_name;
    how = (ds4_sampling){(float)num(get(1, "temperature"), DS4_DEFAULT_TEMPERATURE), (int)num(get(1, "top_k"), 0), (float)num(get(1, "top_p"), DS4_DEFAULT_TOP_P), (float)num(get(1, "min_p"), DS4_DEFAULT_MIN_P)}; if (get(1, "seed") && !is(get(1, "seed"), "null")) rng = (uint64_t)num(get(1, "seed"), 1) * 0x9e3779b97f4a7c15ull + 1;
    limit = (int)num(get(1, "max_completion_tokens"), num(get(1, "max_tokens"), num(get(1, "max_output_tokens"), most))); if (limit < 1 || limit > most) limit = most; stream = is(get(1, "stream"), "true"); usage_wanted = is(get(get(1, "stream_options"), "include_usage"), "true");
    v = get(1, api == MESSAGES ? "stop_sequences" : "stop"); if (kind(v) == '"') stops[stop_n++] = text(v); else for (int i = kind(v) == '[' ? node[v].first : 0; i && stop_n < STOPS; i = node[i].next) { char *t = text(i); if (t && *t) stops[stop_n++] = t; } for (int i = 0; i < stop_n; i++) if ((int)strlen(stops[i]) > stop_most) stop_most = (int)strlen(stops[i]);
    v = get(1, "thinking"); const int type = kind(v) == '{' ? get(v, "type") : v; if (is(type, "disabled") || is(type, "false")) think = DS4_THINK_NONE, said = true; else if (is(type, "enabled") || is(type, "true") || is(type, "adaptive")) think = DS4_THINK_HIGH, said = true;
    const int kw = get(1, "chat_template_kwargs"); if (is(get(kw, "enable_thinking"), "false")) think = DS4_THINK_NONE, said = true; const bool off = said && think == DS4_THINK_NONE; ds4_think_mode l = think; if (level(get(1, "reasoning_effort"), &l) || level(get(get(1, "reasoning"), "effort"), &l) || level(get(get(1, "output_config"), "effort"), &l) || level(get(kw, "reasoning_effort"), &l)) { if (!off) think = l; said = true; } const char *open_ = getenv("LLMS_DS4_OPEN"); undecided = !said && api != COMPLETION && !get(1, "tools") && !(open_ && *open_ == '0'); if (undecided && !ds4_think_mode_parse_level("30", &think)) think = DS4_THINK_HIGH; think = ds4_think_mode_for_context(think, ctx_size);
    read_tools(get(1, "tools")); v = get(1, "tool_choice"); no_tool = is(v, "none") || is(get(v, "type"), "none"); const int first = get(1, api == RESPONSES ? "input" : api == COMPLETION ? "prompt" : "messages"); if (!first) return api == COMPLETION ? "prompt is missing" : api == RESPONSES ? "input is missing" : "messages is missing";
    if (api == COMPLETION) { turn(USER, kind(first) == '[' ? content(node[first].first) : text(first)); return m[0].text ? NULL : "prompt is no text"; }
    char *sys = content(get(1, api == RESPONSES ? "instructions" : "system")); if (api != CHAT && sys && *sys) turn(SYSTEM, sys); if (kind(first) == '"') { turn(USER, text(first)); return NULL; } if (kind(first) != '[') return "a list is expected";
    for (int i = node[first].first; i; i = node[i].next) {
        const int role = get(i, "role"), t = get(i, "type"), body = get(i, "content"); struct turn *w;
        if (api == RESPONSES && t && !is(t, "message")) {
            if (is(t, "reasoning")) { char *r = content(get(i, "content")); if (!r || !*r) r = content(get(i, "summary")); w = speaker(); w->thought = join(w->thought, "", r); }
            else if (is(t, "function_call")) { char *space = text(get(i, "namespace")), *name = text(get(i, "name")); add_call(speaker(), text(get(i, "call_id")), space ? join(join(hold(space, strlen(space)), "", "__"), "", name) : name, text(get(i, "arguments")), false); } else if (is(t, "custom_tool_call")) add_call(speaker(), text(get(i, "call_id")), text(get(i, "name")), text(get(i, "input")), true);
            else if (is(t, "tool_search_call")) add_call(speaker(), text(get(i, "call_id")), "tool_search", kind(get(i, "arguments")) == '"' ? text(get(i, "arguments")) : get(i, "arguments") ? slice(get(i, "arguments")) : NULL, false);
            else if (get(i, "call_id")) { const int o = get(i, "output") ? get(i, "output") : get(i, "tools"); w = turn(TOOL, kind(o) == '"' || kind(o) == '[' ? content(o) : o ? slice(o) : NULL); w->id = text(get(i, "call_id")); } continue;
        }
        if (is(role, "assistant")) {
            char *r = text(get(i, "reasoning_content")); if (!r) r = text(get(i, "reasoning")); w = api == RESPONSES ? speaker() : turn(ASSISTANT, NULL); if (r) w->thought = r;
            if (api == MESSAGES && kind(body) == '[') { for (int k = node[body].first; k; k = node[k].next) { const int y = get(k, "type"); if (is(y, "thinking")) w->thought = join(w->thought, "", text(get(k, "thinking"))); else if (is(y, "tool_use")) add_call(w, text(get(k, "id")), text(get(k, "name")), get(k, "input") ? slice(get(k, "input")) : NULL, false); else if (get(k, "text")) w->text = join(w->text, "", text(get(k, "text"))); } continue; }
            w->text = join(w->text, "", content(body)); if (!w->text) w->text = ""; for (int k = kind(get(i, "tool_calls")) == '[' ? node[get(i, "tool_calls")].first : 0; k; k = node[k].next) { const int f = get(k, "function"); add_call(w, text(get(k, "id")), text(get(f, "name")), kind(get(f, "arguments")) == '"' ? text(get(f, "arguments")) : get(f, "arguments") ? slice(get(f, "arguments")) : NULL, false); } continue;
        }
        if (is(role, "tool") || is(role, "function")) { w = turn(TOOL, content(body)); w->id = text(get(i, "tool_call_id")); continue; }
        if (is(role, "system") || is(role, "developer")) { turn(SYSTEM, content(body)); continue; }
        if (api == MESSAGES && kind(body) == '[') { char *rest = NULL; size_t at = 0; for (int k = node[body].first; k; k = node[k].next) if (is(get(k, "type"), "tool_result")) { if (rest) { turn(USER, rest); rest = NULL; } w = turn(TOOL, get(k, "content") ? content(get(k, "content")) : NULL); w->id = text(get(k, "tool_use_id")); } else { char *x = text(get(k, "text")); rest = join(rest, "\n\n", x ? x : get(k, "source") ? "[an image, which this model cannot see]" : NULL); if (x && *x && strlen(rest) > strlen(x)) at = strlen(rest) - strlen(x); } if (rest) turn(USER, rest)->last = at; continue; }
        w = turn(USER, content(body)); w->last = piece_at;
    }
    return m_n ? NULL : "there is no message in it";
}

static void t_(const char *s) { const size_t n = s ? strlen(s) : 0; if (seg_n + n < ARENA) { memcpy(seg + seg_n, s, n); seg_n += n; } }
static void flush_(void) { if (!seg_n) return; seg[seg_n] = 0; seg_n = 0; piece.len = 0; ds4_tokenize_text(engine, seg, &piece); for (int i = 0; i < piece.len; i++) ds4_tokens_push(&ctx, piece.v[i]); }
static void mark(int id) { flush_(); ds4_tokens_push(&ctx, id); }
static void rendered(const char *s) { flush_(); ds4_tokenize_rendered_chat(engine, s, &ctx); }
static void tag(const char *a, const char *b) { t_(a); mark(id_mark); t_(b); }
static void lay_value(const char *s) { for (; *s; s++) if (*s == '<' && !strncmp(s, SHUTS, sizeof SHUTS - 1)) t_("&lt;"); else if (seg_n + 1 < ARENA) seg[seg_n++] = *s; }
static void lay_calls(const struct turn *t) {
    tag("\n\n<", " calls>\n");
    for (int k = t->call; k < t->call + t->calls; k++) {
        tag("<", " invoke name=\""); t_(c_[k].name); t_("\">\n"); const char *was = src; const int n0 = nodes; src = c_[k].args; const int v = nodes;
        if (c_[k].plain || value(0, 0) < 0 || kind(v) != '{') { tag("<", c_[k].plain ? " parameter name=\"input\" string=\"true\">" : " parameter name=\"arguments\" string=\"true\">"); lay_value(c_[k].args); tag("</", " parameter>\n"); }
        else for (int i = node[v].first; i; i = node[i].next) { tag("<", " parameter name=\""); t_(text(node[i].key)); const bool s = kind(i) == '"'; t_(s ? "\" string=\"true\">" : "\" string=\"false\">"); lay_value(s ? text(i) : slice(i)); tag("</", " parameter>\n"); }
        src = was; nodes = n0; tag("</", " invoke>\n");
    }
    tag("</", " calls>");
}
static const struct kept *find_kept(const struct turn *t) {
    size_t n = strlen(t->text), a = 0; while (n && isspace((unsigned char)t->text[n - 1])) n--; while (a < n && isspace((unsigned char)t->text[a])) a++; const uint64_t h = t->calls ? hash_(c_[t->call].id, strlen(c_[t->call].id)) : n - a > 1 ? hash_(t->text + a, n - a) : 0;
    if (h) for (int i = 0; i < KEPT; i++) { const struct kept *k = &kept[(kept_next - 1 - i + 2 * KEPT) % KEPT]; if (k->key == h) return k; } return NULL;
}
static int by_place(const void *a, const void *b) { const struct turn *x = a, *y = b; return (x->call > y->call) - (x->call < y->call); }
static void lay_down(void) {
    ctx.len = head_n = 0; bool context = tools != NULL, pending = false, open = false, first = true, answered = false; int last = -1; const char *effort = ds4_deepseek41_reasoning_effort_text(think);
    for (int i = 0; i < m_n; i++) { if (m[i].role == TOOL || m[i].calls) context = true; if (m[i].role != ASSISTANT && (m[i].role != SYSTEM || i)) last = i; }
    for (int i = 0; i < m_n; i++) if (m[i].role == TOOL) {
        int e = i; while (e < m_n && m[e].role == TOOL) { m[e].call = 1 << 20; for (int k = 0; k < c_n; k++) if (m[e].id && !strcmp(c_[k].id, m[e].id)) m[e].call = k; e++; } if (e - i > 1) mergesort(&m[i], (size_t)(e - i), sizeof *m, by_place); i = e; }
    ds4_chat_begin(engine, &ctx);
    if (effort || tools) { mark(id_system); if (effort) t_(effort); if (tools) { if (m[0].role != SYSTEM) t_(DS41_ACTION_POLICY "\n\n"); rendered("## Tools\n\nYou can invoke tools using this format:\n\n<" MARK " calls>\n<" MARK " invoke name=\"$TOOL_NAME\">\n" OPENS " name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE" SHUTS "\n</" MARK " invoke>\n</" MARK " calls>\n\n" DS41_STRING_EXAMPLE "\nFinish reasoning with </think> before tool calls or a final response.\n\n### Available Tool Schemas\n\n"); t_(tools); t_("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls. Use the exact parameter names from the schemas."); } first = false; }
    for (int i = 0; i < m_n; i++) {
        const struct turn *t = &m[i];
        if (t->role == SYSTEM) { if (i || first) mark(id_system); else if (tools) t_("\n\n"); t_(t->text); pending = i > 0; open = false; }
        else if (t->role == ASSISTANT) {
            const struct kept *k = pending ? find_kept(t) : NULL; if (k) { mark(id_assistant); for (int q = 0; q < k->n; q++) ds4_tokens_push(&ctx, kept_tokens[k->at + q]); }
            else { if (pending) { mark(id_assistant); if (ds4_think_mode_enabled(think) && (context || i > last)) { mark(id_open); if (t->thought) t_(t->thought); } mark(id_shut); } t_(t->text); if (t->calls) lay_calls(t); }
            mark(id_eos); pending = open = false; answered = true;
        } else { if (open) t_("\n\n"); else mark(id_user); if (t->role == TOOL) { t_("<tool_result>"); t_(t->text); t_("</tool_result>"); } else { size_t at = 0; if (!answered) { at = t->last; if (seg_n + at < ARENA) { memcpy(seg + seg_n, t->text, at); seg_n += at; } flush_(); head_n = ctx.len; } t_(t->text + at); } pending = open = true; }
    }
    if (no_tool && tools) { mark(id_system); t_("No tool can be called for this reply. Answer in plain text."); } mark(id_assistant); mark(ds4_think_mode_enabled(think) ? id_open : id_shut);
}

static bool asked(void *u) { (void)u; return look(0); }
static void read_on(void *u, const char *event, int done, int total) { (void)u; (void)event; if (stream && out_n == out_at && now() - wrote > 5) sayf(api == MESSAGES ? "event: ping\ndata: {\"type\":\"ping\"}\n\n" : ": %d of %d tokens are read\n\n", done, total); }
static void keep_state(const char *reason) { const int n = ds4_session_pos(session); if (disk.enabled && n >= KEEP_FROM && n > stored + stored / 8) { char e[200] = ""; ds4_tokens_copy(&want, ds4_session_tokens(session)); if (ds4_kvstore_store_live_prefix_text(&disk, engine, session, &want, n, reason, NULL, 0, NULL, NULL, e, sizeof e)) stored = n; trace("kept on the disk: %d tokens (%s) %s", n, reason, e); } }
static int shared(void) {
    size_t n = 0, far = 0; char *s = ds4_kvstore_render_tokens_text(engine, &ctx, &n);
    for (int i = 0; i < disk.len; i++) {
        FILE *f = fopen(disk.entry[i].path, "rb"); if (!f) continue; ds4_kvstore_entry e = {0}; uint32_t t = 0; size_t at = 0, k = 0, q = 0;
        if (ds4_kvstore_read_header(f, &e, &t)) while (q == k && at < t && at < n && (k = fread(block_, 1, t - at < sizeof block_ ? t - at : sizeof block_, f)) > 0) { for (q = 0; q < k && at + q < n && block_[q] == s[at + q]; q++) {} at += q; }
        fclose(f); if (at > far) far = at;
    }
    int k = 0; for (size_t b = 0; k < ctx.len; k++) { size_t l = 0; free(ds4_token_text(engine, ctx.v[k], &l)); if ((b += l) > far) break; } free(s); return k;
}
static bool ready(void) {
    const int pos = ds4_session_pos(session), alike = ds4_session_common_prefix(session, &ctx); const double t0 = now(); cached_n = alike == pos ? pos : 0;
    if (cached_n != pos || !pos) {
        if (pos) keep_state("evict"); stored = 0;
        if (disk.enabled && ctx.len > KEEP_FROM) { size_t n = 0; char *s = ds4_kvstore_render_tokens_text(engine, &ctx, &n); ds4_kvstore_load_result r = {0}; want.len = 0; const int got = ds4_kvstore_try_load_text(&disk, engine, session, s, &want, &r, NULL, false); if (got > 0 && ds4_session_common_prefix(session, &ctx) == ds4_session_pos(session)) cached_n = stored = ds4_session_pos(session); else if (got > 0) ds4_session_invalidate(session); trace("fetched from the disk: %d tokens in %.0f ms", cached_n, (now() - t0) * 1e3); ds4_kvstore_load_result_free(&r); free(s); }
    }
    ds4_session_set_cancel(session, asked, NULL); ds4_session_set_progress(session, read_on, NULL); ds4_session_set_display_progress(session, read_on, NULL); why[0] = 0;
    bool anew = false; if (disk.enabled && head_n >= KEEP_FROM && cached_n < head_n && ctx.len > head_n) {
        const int part = shared();
        for (int n = cached_n, to; n < head_n; n = to) {
            to = (n / STEP + 1) * STEP; if (to > head_n - 512) to = head_n; if (part >= KEEP_FROM && part >= n + 512 && part < to) to = part;
            anew = true; ds4_tokens_copy(&want, &ctx); want.len = to; char e[200] = ""; if (ds4_session_sync(session, &want, why, sizeof why)) break;
            if (ds4_kvstore_store_live_prefix_text(&disk, engine, session, &want, to, "cold", NULL, 0, NULL, NULL, e, sizeof e)) stored = to;
            trace("%d of the %d tokens in front of his first words: %.2f s %s", to, head_n, now() - t0, e);
        }
    }
    if (ctx.len >= 264) {

        const bool question = ctx.v[ctx.len-1]==id_assistant || ctx.v[ctx.len-2]==id_assistant;
        if (question)
            ds4_session_keep_inside(session,(ctx.len-128+32+1)&~1,ctx.len);
        else if (api==COMPLETION)
            ds4_session_keep_inside(session,ctx.len-8,ctx.len);
    }
    const int rc = ds4_session_sync(session, &ctx, why, sizeof why); ds4_session_set_cancel(session, NULL, NULL); ds4_session_set_progress(session, NULL, NULL); ds4_session_set_display_progress(session, NULL, NULL);
    if (!rc && !anew && ds4_session_resumed_rows(session)>=0) cached_n=ds4_session_resumed_rows(session);
    trace("prompt %d tokens, %d of them stood there, %.2f s, rc %d", ctx.len, cached_n, now() - t0, rc); if (!rc && ctx.len >= KEEP_FROM && ctx.len > stored + stored / 2) if (!undecided) keep_state("cold"); return !rc;
}
static bool back(int pos) { ds4_session_rewind(session, pos); ds4_tokens_copy(&want, ds4_session_tokens(session)); return ds4_session_common_prefix(session, &want) == want.len || !ds4_session_sync(session, &want, why, sizeof why); }

static void event(const char *name) { if (api == MESSAGES || api == RESPONSES) sayf("event: %s\ndata: {\"type\":\"%s\"", name, name); if (api == RESPONSES) sayf(",\"sequence_number\":%d", seq++); }
static void chunk(void) { sayf("data: {\"id\":\"%s\",\"object\":\"%s\",\"created\":%lld,\"model\":", id_, api == CHAT ? "chat.completion.chunk" : "text_completion", (long long)began); quoted(asked_model, strlen(asked_model)); }
static void head(const char *type) { sayf("HTTP/1.1 200 OK\r\nContent-Type: %s\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n", type); }
static void usage(void) {
    if (api == MESSAGES) sayf("\"usage\":{\"input_tokens\":%d,\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":%d,\"output_tokens\":%d}", prompt_n - cached_n, cached_n, made);
    else if (api == RESPONSES) sayf("\"usage\":{\"input_tokens\":%d,\"input_tokens_details\":{\"cached_tokens\":%d},\"output_tokens\":%d,\"output_tokens_details\":{\"reasoning_tokens\":%d},\"total_tokens\":%d}", prompt_n, cached_n, made, thought_made, prompt_n + made);
    else sayf("\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d},\"completion_tokens_details\":{\"reasoning_tokens\":%d}}", prompt_n, made, prompt_n + made, cached_n, thought_made);
}
static void call_item(int k, bool done) {
    const struct mine *c = &mine[k]; if (c->plain) { sayf("{\"id\":\"ct%s\",\"type\":\"custom_tool_call\",\"status\":\"%s\",\"call_id\":\"%s\",\"name\":", c->id, done ? "completed" : "in_progress", c->id); quoted(c->name, strlen(c->name)); says(",\"input\":"); if (!done) { says("\"\"}"); return; }
        const char *was = src; const int n0 = nodes; const size_t u0 = used; src = args + c->from; args[c->from + (size_t)c->len] = 0; const char *t = value(0, 0) > 0 ? text(get(n0, "input")) : NULL; if (!t) t = args + c->from; quoted(t, strlen(t)); says("}"); src = was; nodes = n0; used = u0; return; }
    sayf(!strcmp(c->name, "tool_search") ? "{\"id\":\"ts%s\",\"type\":\"tool_search_call\",\"status\":\"%s\",\"execution\":\"client\",\"call_id\":\"%s\",\"arguments\":" : "{\"id\":\"fc%s\",\"type\":\"function_call\",\"status\":\"%s\",\"call_id\":\"%s\",\"arguments\":", c->id, done ? "completed" : "in_progress", c->id); if (!strcmp(c->name, "tool_search")) { if (done) say(args + c->from, (size_t)c->len); else says("{}"); says("}"); return; }
    quoted(done ? args + c->from : "", done ? (size_t)c->len : 0); says(",\"name\":"); const char *n = c->bare ? c->bare : c->name; quoted(n, strlen(n)); if (c->space) { says(",\"namespace\":"); quoted(c->space, strlen(c->space)); } says("}");
}
static void word_item(bool done) { sayf("{\"id\":\"msg%s\",\"type\":\"message\",\"status\":\"%s\",\"role\":\"assistant\",\"content\":[", id_ + 4, done ? "completed" : "in_progress"); if (done) { says("{\"type\":\"output_text\",\"annotations\":[],\"logprobs\":[],\"text\":"); quoted(words, words_n); says("}"); } says("]}"); }
static void thought_item(bool done) { sayf("{\"id\":\"rs%s\",\"type\":\"reasoning\",\"summary\":[", id_ + 4); if (done) { says("{\"type\":\"summary_text\",\"text\":"); quoted(thought, thought_n); says("}"); } says("]}"); }
static void response(const char *status, bool done) {
    sayf("{\"id\":\"%s\",\"object\":\"response\",\"created_at\":%lld,\"status\":\"%s\",\"error\":null,\"incomplete_details\":%s,\"parallel_tool_calls\":true,\"model\":", id_, (long long)began, status, !strcmp(status, "incomplete") ? "{\"reason\":\"max_output_tokens\"}" : "null"); quoted(asked_model, strlen(asked_model)); says(",\"output\":["); if (done) { bool any = false; if (thought_n) { thought_item(true); any = true; } if (words_n) { if (any) says(","); word_item(true); any = true; } for (int k = 0; k < mine_n; k++) { if (any) says(","); call_item(k, true); any = true; } } says("]"); if (done) { says(","); usage(); } says("}");
}
static void begin(void) {
    if (!stream) return; head("text/event-stream"); says("\r\n");
    if (api == CHAT) { chunk(); says(",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}\n\n"); }
    if (api == MESSAGES) { event("message_start"); sayf(",\"message\":{\"id\":\"%s\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"model\":", id_); quoted(asked_model, strlen(asked_model)); says(","); usage(); says("}}\n\n"); }
    if (api == RESPONSES) { event("response.created"); says(",\"response\":"); response("in_progress", false); says("}\n\n"); event("response.in_progress"); says(",\"response\":"); response("in_progress", false); says("}\n\n"); }
}
static void close_block(void) {
    const int was = block_open; block_open = 0; if (!stream || !was) return;
    if (api == MESSAGES) { if (was == 1) { event("content_block_delta"); sayf(",\"index\":%d,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"%s\"}}\n\n", item_n, id_ + 4); } event("content_block_stop"); sayf(",\"index\":%d}\n\n", item_n); item_n++; }
    if (api != RESPONSES) return; const char *e4 = id_ + 4;
    if (was == 1) { event("response.reasoning_summary_text.done"); sayf(",\"item_id\":\"rs%s\",\"output_index\":%d,\"summary_index\":0,\"text\":", e4, item_n); quoted(thought, thought_n); says("}\n\n"); event("response.reasoning_summary_part.done"); sayf(",\"item_id\":\"rs%s\",\"output_index\":%d,\"summary_index\":0,\"part\":{\"type\":\"summary_text\",\"text\":", e4, item_n); quoted(thought, thought_n); says("}}\n\n"); }
    if (was == 2) { event("response.output_text.done"); sayf(",\"item_id\":\"msg%s\",\"output_index\":%d,\"content_index\":0,\"logprobs\":[],\"text\":", e4, item_n); quoted(words, words_n); says("}\n\n"); event("response.content_part.done"); sayf(",\"item_id\":\"msg%s\",\"output_index\":%d,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"annotations\":[],\"logprobs\":[],\"text\":", e4, item_n); quoted(words, words_n); says("}}\n\n"); }
    if (was == 3) { const struct mine *c = &mine[mine_n - 1]; if (!c->plain && strcmp(c->name, "tool_search")) { event("response.function_call_arguments.done"); sayf(",\"item_id\":\"fc%s\",\"output_index\":%d,\"arguments\":", c->id, item_n); quoted(args + c->from, (size_t)c->len); says("}\n\n"); } }
    event("response.output_item.done"); sayf(",\"output_index\":%d,\"item\":", item_n); if (was == 1) thought_item(true); else if (was == 2) word_item(true); else call_item(mine_n - 1, true); says("}\n\n"); item_n++;
}
static void open_block(int what) {
    if (block_open == what && what != 3) return; close_block(); block_open = what; if (!stream) return;
    if (api == MESSAGES) { event("content_block_start"); sayf(",\"index\":%d,\"content_block\":", item_n); if (what == 1) says("{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}"); else if (what == 2) says("{\"type\":\"text\",\"text\":\"\"}"); else { const struct mine *c = &mine[mine_n - 1]; sayf("{\"type\":\"tool_use\",\"id\":\"%s\",\"input\":{},\"name\":", c->id); quoted(c->name, strlen(c->name)); says("}"); } says("}\n\n"); }
    if (api == CHAT && what == 3) { const struct mine *c = &mine[mine_n - 1]; chunk(); sayf(",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"id\":\"%s\",\"type\":\"function\",\"function\":{\"arguments\":\"\",\"name\":", mine_n - 1, c->id); quoted(c->name, strlen(c->name)); says("}}]},\"finish_reason\":null}]}\n\n"); }
    if (api != RESPONSES) return; const char *e4 = id_ + 4; event("response.output_item.added"); sayf(",\"output_index\":%d,\"item\":", item_n); if (what == 1) thought_item(false); else if (what == 2) word_item(false); else call_item(mine_n - 1, false); says("}\n\n");
    if (what == 1) { event("response.reasoning_summary_part.added"); sayf(",\"item_id\":\"rs%s\",\"output_index\":%d,\"summary_index\":0,\"part\":{\"type\":\"summary_text\",\"text\":\"\"}}\n\n", e4, item_n); }
    if (what == 2) { event("response.content_part.added"); sayf(",\"item_id\":\"msg%s\",\"output_index\":%d,\"content_index\":0,\"part\":{\"type\":\"output_text\",\"annotations\":[],\"logprobs\":[],\"text\":\"\"}}\n\n", e4, item_n); }
}
static void delta(const char *s, size_t n) {
    if (!stream || !n) return; const int k = mine_n - 1;
    if (api == CHAT) { chunk(); if (block_open == 3) { sayf(",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"function\":{\"arguments\":", k); quoted(s, n); says("}}]},\"finish_reason\":null}]}\n\n"); } else { sayf(",\"choices\":[{\"index\":0,\"delta\":{\"%s\":", block_open == 1 ? "reasoning_content" : "content"); quoted(s, n); says("},\"finish_reason\":null}]}\n\n"); } }
    if (api == COMPLETION) { chunk(); says(",\"choices\":[{\"index\":0,\"logprobs\":null,\"finish_reason\":null,\"text\":"); quoted(s, n); says("}]}\n\n"); }
    if (api == MESSAGES) { event("content_block_delta"); sayf(",\"index\":%d,\"delta\":{\"type\":\"%s\":", item_n, block_open == 1 ? "thinking_delta\",\"thinking" : block_open == 2 ? "text_delta\",\"text" : "input_json_delta\",\"partial_json"); quoted(s, n); says("}}\n\n"); }
    if (api == RESPONSES && (block_open != 3 || (!mine[k].plain && strcmp(mine[k].name, "tool_search")))) { event(block_open == 1 ? "response.reasoning_summary_text.delta" : block_open == 2 ? "response.output_text.delta" : "response.function_call_arguments.delta"); sayf(block_open == 1 ? ",\"item_id\":\"rs%s\",\"output_index\":%d,\"summary_index\":0,\"delta\":" : block_open == 2 ? ",\"item_id\":\"msg%s\",\"output_index\":%d,\"content_index\":0,\"logprobs\":[],\"delta\":" : ",\"item_id\":\"fc%s\",\"output_index\":%d,\"delta\":", block_open == 3 ? mine[k].id : id_ + 4, item_n); quoted(s, n); says("}\n\n"); }
}
static void finish(void) {
    const bool cut = !strcmp(ends, "length"), stopped = !strcmp(ends, "stop_sequence");
    if (stream) {
        close_block(); if (api == CHAT || api == COMPLETION) { chunk(); sayf(api == CHAT ? ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}\n\n" : ",\"choices\":[{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":\"%s\"}]}\n\n", stopped ? "stop" : ends); if (usage_wanted) { chunk(); says(",\"choices\":[],"); usage(); says("}\n\n"); } says("data: [DONE]\n\n"); }
        if (api == MESSAGES) { event("message_delta"); sayf(",\"delta\":{\"stop_reason\":\"%s\",\"stop_sequence\":null},", cut ? "max_tokens" : stopped ? "stop_sequence" : mine_n ? "tool_use" : "end_turn"); usage(); says("}\n\n"); event("message_stop"); says("}\n\n"); }
        if (api == RESPONSES) { event(cut ? "response.incomplete" : "response.completed"); says(",\"response\":"); response(cut ? "incomplete" : "completed", true); says("}\n\n"); }
        return;
    }
    static char all[OUT]; size_t from = out_n; says("");
    if (api == CHAT) { sayf("{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%lld,\"model\":", id_, (long long)began); quoted(asked_model, strlen(asked_model)); says(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":"); if (!words_n && mine_n) says("null"); else quoted(words, words_n); if (thought_n) { says(",\"reasoning_content\":"); quoted(thought, thought_n); } if (mine_n) { says(",\"tool_calls\":["); for (int k = 0; k < mine_n; k++) { sayf("%s{\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":", k ? "," : "", mine[k].id); quoted(mine[k].name, strlen(mine[k].name)); says(",\"arguments\":"); quoted(args + mine[k].from, (size_t)mine[k].len); says("}}"); } says("]"); } sayf("},\"logprobs\":null,\"finish_reason\":\"%s\"}],", stopped ? "stop" : ends); usage(); says("}"); }
    if (api == COMPLETION) { sayf("{\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,\"model\":", id_, (long long)began); quoted(asked_model, strlen(asked_model)); says(",\"choices\":[{\"index\":0,\"text\":"); quoted(words, words_n); sayf(",\"logprobs\":null,\"finish_reason\":\"%s\"}],", stopped ? "stop" : ends); usage(); says("}"); }
    if (api == MESSAGES) { sayf("{\"id\":\"%s\",\"type\":\"message\",\"role\":\"assistant\",\"model\":", id_); quoted(asked_model, strlen(asked_model)); says(",\"content\":["); bool any = false; if (thought_n) { says("{\"type\":\"thinking\",\"thinking\":"); quoted(thought, thought_n); sayf(",\"signature\":\"%s\"}", id_ + 4); any = true; } if (words_n || !mine_n) { says(any ? ",{\"type\":\"text\",\"text\":" : "{\"type\":\"text\",\"text\":"); quoted(words, words_n); says("}"); any = true; } for (int k = 0; k < mine_n; k++) { sayf("%s{\"type\":\"tool_use\",\"id\":\"%s\",\"name\":", any ? "," : "", mine[k].id); quoted(mine[k].name, strlen(mine[k].name)); says(",\"input\":"); say(args + mine[k].from, (size_t)mine[k].len); says("}"); any = true; } sayf("],\"stop_reason\":\"%s\",\"stop_sequence\":null,", cut ? "max_tokens" : stopped ? "stop_sequence" : mine_n ? "tool_use" : "end_turn"); usage(); says("}"); }
    if (api == RESPONSES) response(cut ? "incomplete" : "completed", true);
    const size_t n = out_n - from; memcpy(all, out + from, n); out_n = from; head("application/json"); sayf("Content-Length: %zu\r\n\r\n", n); say(all, n);
}

static void put_arg(const char *s, size_t n) { if (args_n + 6 * n + 8 < OUT) args_n += quote_to(args + args_n, s, n); }
static void put_raw(const char *s) { const size_t n = strlen(s); if (args_n + n < OUT) { memcpy(args + args_n, s, n); args_n += n; } }
static bool attr(const char *t, size_t n, const char *name, char *to, size_t room) { snprintf(b_, 64, "%s=\"", name); const char *p = memmem(t, n, b_, strlen(b_)); if (!p) return false; p += strlen(b_); const char *e = memchr(p, '"', n - (size_t)(p - t)); if (!e) return false; snprintf(to, room, "%.*s", (int)(e - p), p); return true; }
static void digest(void) {
    static char key[256], q[1600], kind_[16];
    for (;;) {
        if (in_value) {
            raw[raw_n] = 0; const char *e = memmem(raw + raw_at, raw_n - raw_at, SHUTS, sizeof SHUTS - 1); size_t to = e ? (size_t)(e - raw) : raw_n;
            if (!e) { for (size_t k = raw_n > sizeof SHUTS ? raw_n - sizeof SHUTS : 0; k < raw_n; k++) if (k >= raw_at && raw[k] == '<') { to = k; break; } to = raw_at + whole_(raw + raw_at, to > raw_at ? to - raw_at : 0); }
            if (value_text) { put_arg(raw + raw_at, to - raw_at); raw_at = to; } if (!e) return;
            if (value_text) put_raw("\""); else { const char *was = src; const int n0 = nodes; src = hold(raw + value_at, (size_t)(e - raw) - value_at); const int v = nodes, z = value(0, 0); if (z > 0 && !src[ws(z)]) put_raw(slice(v)); else { put_raw("\""); put_arg(src, strlen(src)); put_raw("\""); } src = was; nodes = n0; }
            raw_at = (size_t)(e - raw) + sizeof SHUTS - 1; in_value = false; continue;
        }
        while (raw_at < raw_n && raw[raw_at] != '<') raw_at++; const char *t = raw + raw_at, *e = raw_at < raw_n ? memchr(t, '>', raw_n - raw_at) : NULL; if (!e) return; const size_t n = (size_t)(e - t) + 1; raw_at += n;
        if (n > sizeof "<" MARK " invoke" && !memcmp(t, "<" MARK " invoke", sizeof "<" MARK " invoke" - 1) && mine_n < MINE) {
            struct mine *c = &mine[mine_n++]; *c = (struct mine){.from = args_n, .sent = args_n}; random_id(c->id, api == MESSAGES ? "toolu_" : "call_"); attr(t, n, "name", c->name, sizeof c->name); for (int i = 0; i < tool_n; i++) if (tool_[i].name && !strcmp(tool_[i].name, c->name)) { c->plain = tool_[i].plain; c->space = tool_[i].space; c->bare = tool_[i].bare; } put_raw("{"); in_call = first_key = true; open_block(3);
        } else if (in_call && n > sizeof OPENS && !memcmp(t, OPENS, sizeof OPENS - 1) && attr(t, n, "name", key, sizeof key)) {
            value_text = !attr(t, n, "string", kind_, sizeof kind_) || strcmp(kind_, "false"); if (!first_key) put_raw(","); first_key = false; put_raw("\""); q[quote_to(q, key, strlen(key))] = 0; put_raw(q); put_raw(value_text ? "\":\"" : "\":"); in_value = true; value_at = raw_at;
        } else if (in_call && !memcmp(t, "</" MARK " invoke", n < sizeof "</" MARK " invoke" ? n : sizeof "</" MARK " invoke" - 1)) { put_raw("}"); struct mine *c = &mine[mine_n - 1]; c->len = (int)(args_n - c->from); c->over = true; in_call = false; delta(args + c->sent, args_n - c->sent); c->sent = args_n; close_block(); }
        else if (!in_call && !memcmp(t, "</" MARK " calls", n < sizeof "</" MARK " calls" ? n : sizeof "</" MARK " calls" - 1)) { state = OVER; return; }
    }
}
static void feed(int id) {
    size_t n = 0; char *t = ds4_token_text(engine, id, &n); made++;
    if (state == THINK) { thought_made++; if (id == id_shut) state = WORDS; else if (thought_n + n < OUT) { memcpy(thought + thought_n, t, n); thought_n += n; } }
    else if (state == WORDS) { if (id == id_mark && api != COMPLETION && words_n && words[words_n - 1] == '<') { state = CALLING; words_n--; raw_n = raw_at = 0; memcpy(raw, "<", 1); raw_n = 1; memcpy(raw + raw_n, t, n); raw_n += n; } else if (words_n + n < OUT) { memcpy(words + words_n, t, n); words_n += n; } }
    else if (state == CALLING && raw_n + n < OUT - 1) { memcpy(raw + raw_n, t, n); raw_n += n; } free(t);
}
static void send_new(bool last) {
    size_t e = last ? thought_n : thought_sent + whole_(thought + thought_sent, thought_n - thought_sent); if (e > thought_sent) { open_block(1); delta(thought + thought_sent, e - thought_sent); thought_sent = e; }
    e = words_n; if (state != WORDS || !last) while (e > words_sent && (isspace((unsigned char)words[e - 1]) || words[e - 1] == '<') && api != COMPLETION) e--; if (state == CALLING || state == OVER) words_n = e; if (!last && stop_most > 1 && state == WORDS) e = words_n > (size_t)stop_most - 1 && words_n - (size_t)stop_most + 1 < e ? words_n - (size_t)stop_most + 1 : e; if (!last && e > words_sent) e = words_sent + whole_(words + words_sent, e - words_sent);
    if (e > words_sent) { open_block(2); delta(words + words_sent, e - words_sent); words_sent = e; }
    if (state == CALLING || state == OVER) { digest(); if (mine_n && in_call) { struct mine *c = &mine[mine_n - 1]; if (args_n > c->sent) { delta(args + c->sent, args_n - c->sent); c->sent = args_n; } } }
}

static bool settle(void) {
    static int yes, no; if (!yes) { piece.len = 0; ds4_tokenize_rendered_chat(engine, "A", &piece); no = piece.v[0]; piece.len = 0; ds4_tokenize_rendered_chat(engine, "B", &piece); yes = piece.v[0]; }
    const int at = ctx.len - 2; ctx.len = at; mark(id_system); t_("Before you answer, one letter. A: you can answer this at once and be right. B: it has to be worked out first, step by step. Answer with the letter alone."); mark(id_assistant); mark(id_shut);
    const bool ok = ready(); const double o = ok ? (double)ds4_session_logit(session, yes) - ds4_session_logit(session, no) : 0; if (o < 0) think = DS4_THINK_NONE; ctx.len = at; mark(id_assistant); mark(o < 0 ? id_shut : id_open); trace("to be worked out first: %.2f", o);
    if (!ok || ds4_session_sync(session, &ctx, why, sizeof why)) return false; if (ctx.len >= KEEP_FROM && ctx.len > stored + stored / 2) keep_state("cold"); return true;
}
static void write_answer(void) {
    int toks[DS4_DECODE_CAP], pick = -1; const int from = ctx.len - 1; state = api != COMPLETION && ds4_think_mode_enabled(think) ? THINK : WORDS; made = thought_made = mine_n = item_n = block_open = 0; thought_n = thought_sent = words_n = words_sent = raw_n = raw_at = args_n = 0; in_value = in_call = false; ends = "stop"; const bool deep = state == THINK;
    #define ENDS(t) ds4_token_is_stop_for_think_mode(engine, t, deep ? DS4_THINK_HIGH : DS4_THINK_NONE)
    bool begun = false; const char *room_ = getenv("LLMS_DS4_ROOM"); const int room = room_ && *room_ == '0' ? 0 : limit / 4 < 4096 ? limit / 4 : 4096;
    #define EMPTY (deep && !begun && state == WORDS && !mine_n && !words_n)
    for (bool over = false; !over && state != OVER;) {
        if (look(0)) break; if (made >= limit) { ends = "length"; break; }
        if (state == THINK && pick < 0 && room && (made >= limit - room || (made >= limit - room - room / 4 && thought_n && thought[thought_n - 1] == '\n'))) { pick = id_shut; trace("the thought ends here, %d of %d tokens are left for the answer", limit - made, limit); }
        ds4_session_end_token(state == THINK ? id_shut : state == WORDS ? id_eos : -1);
        const ds4_sampling p = state == THINK ? (ds4_sampling){1.f, 0, 1.f, .1f} : state == CALLING && how.temperature > .3f ? (ds4_sampling){.3f, 0, 1.f, .1f} : how;     const bool given = pick >= 0; int id = given ? pick : ds4_decode_pick(session, p, &rng); pick = -1; if (ENDS(id)) { if (state == THINK) id = id_shut; else if (EMPTY) { id = id_blank; begun = true; } else break; } if (state == THINK && id == id_mark) id = id_shut;
        const int at = ds4_session_pos(session); ds4_session_set_route_class(session, state < CALLING); ds4_gpu_behind_deep(state == THINK ? 1 : state == WORDS ? 2 : 0);
        const int n = ds4_decode_block(session, id, given || limit - made < 1 ? 1 : limit - made, p, &rng, toks, why, sizeof why); if (n <= 0) { if (!*why) snprintf(why, sizeof why, "the engine returned no token"); break; }
        for (int i = 0; i < n && !over; i++) {
            if (i && (ENDS(toks[i]) || (state == THINK && toks[i] == id_mark))) { if (!back(at + i)) over = true; if (state == THINK) pick = id_shut; else if (EMPTY) { pick = id_blank; begun = true; } else over = true; break; }
            ds4_tokens_push(&ctx, toks[i]); ds4_session_dry_feed(toks[i], state == THINK); feed(toks[i]); if (state == CALLING) digest();
            for (int s = 0; s < stop_n && state == WORDS; s++) { const size_t k = strlen(stops[s]), a = words_n > k + 64 ? words_n - k - 64 : 0; const char *z = memmem(words + a, words_n - a, stops[s], k); if (z) { words_n = (size_t)(z - words); ends = "stop_sequence"; over = true; } }
            if ((over || state == OVER) && i + 1 < n) (void)back(at + i + 1);
        }
        if (!gone && !quit) send_new(false);
    }
    #undef ENDS
    #undef EMPTY
    if (mine_n && strcmp(ends, "length")) ends = "tool_calls"; if (mine_n && in_call) { if (in_value && value_text) put_raw("\""); put_raw("}"); struct mine *c = &mine[mine_n - 1]; c->len = (int)(args_n - c->from); in_call = false; } if (words_n && state == WORDS && api != COMPLETION && mine_n) while (words_n && isspace((unsigned char)words[words_n - 1])) words_n--; send_new(true);
    if (!gone && api != COMPLETION && ctx.len - from < KEPT_TOKENS / 4) {
        const int n = ctx.len - from; if (kept_at + n > KEPT_TOKENS) kept_at = 0; for (int i = 0; i < KEPT; i++) if (kept[i].key && kept[i].at < kept_at + n && kept[i].at + kept[i].n > kept_at) kept[i].key = 0; memcpy(kept_tokens + kept_at, ctx.v + from, (size_t)n * sizeof(int));
        size_t e = words_n, a = 0; while (e && isspace((unsigned char)words[e - 1])) e--; while (a < e && isspace((unsigned char)words[a])) a++; if (mine_n) for (int k = 0; k < mine_n; k++) kept[kept_next++ % KEPT] = (struct kept){hash_(mine[k].id, strlen(mine[k].id)), kept_at, n}; else if (e - a > 1) kept[kept_next++ % KEPT] = (struct kept){hash_(words + a, e - a), kept_at, n}; kept_next %= KEPT; kept_at += n;
    }
    ds4_session_end_token(-1);
}
static void serve(void) {
    me = line_[0]; line_n--; memmove(line_, line_ + 1, (size_t)line_n * sizeof *line_); gone = false; out_n = out_at = 0; why[0] = 0; const double t0 = now(); began = (double)time(NULL); seq = 0;
    sscanf(in_[me], "%15s %1023s", method, path); path[strcspn(path, "?")] = 0; src = in_[me] + cl[me].body; api = strstr(path, "/messages") ? MESSAGES : strstr(path, "/responses") ? RESPONSES : strstr(path, "/chat/") ? CHAT : COMPLETION; random_id(id_, api == MESSAGES ? "msg_" : api == RESPONSES ? "resp_" : api == CHAT ? "chatcmpl-" : "cmpl-");
    const char *wrong = read_request(); if (!wrong) { if (api == COMPLETION) { ctx.len = 0; ds4_chat_begin(engine, &ctx); if (!strncmp(m[0].text, "<｜begin▁of▁sentence｜>", sizeof "<｜begin▁of▁sentence｜>" - 1)) ctx.len = 0; rendered(m[0].text); } else lay_down(); prompt_n = ctx.len; if (ctx.len >= ctx_size - 16) { snprintf(why, sizeof why, "the request has %d tokens, the context holds %d", ctx.len, ctx_size); wrong = why; } else if (limit > ctx_size - 8 - ctx.len) limit = ctx_size - 8 - ctx.len; }
    trace("request %s %s: %d messages, %d tools, %d bytes%s%s", method, path, m_n, tool_n, cl[me].need, wrong ? ", " : "", wrong ? wrong : "");
    if (wrong) { const int i = me; me = -1; refuse(i, 400, wrong); return; }
    if (strstr(path, "count_tokens")) { const int i = me; char a[64]; snprintf(a, sizeof a, "{\"input_tokens\":%d}", ctx.len); me = -1; at_once(i, 200, a); return; }
    cached_n = 0; made = 0; wrote = now(); if (stream) begin(); const bool ok = undecided ? settle() : ready(); const double t1 = now(); if (ok) write_answer(); if (*why && !gone && !ok && !stream) { const int i = me; me = -1; ds4_session_invalidate(session); refuse(i, 500, why); trace("error: %s", why); return; }
    if (!gone && !quit && ok) finish(); for (const double t2 = now(); out_n > out_at && !gone && now() - t2 < 30;) look(100);
    trace("answer %s: %d tokens, %d of them thought, %d calls; read %.2f s, written %.2f s (%.1f tok/s)%s%s%s", ends ? ends : "none", made, thought_made, mine_n, t1 - t0, now() - t1, made / (now() - t1 + 1e-9), gone ? ", the client is gone" : "", *why ? ", " : "", why); if (*why) ds4_session_invalidate(session); if (cl[me].fd) { const int i = me; me = -1; hang_up(i); } me = -1;
}
static const char help_text[] =
    "Usage: ds4-server [options]     the model behind HTTP, for programs that speak to OpenAI or Anthropic\n\n"
    "  --host ADDRESS         127.0.0.1; 0.0.0.0 lets other machines in\n"
    "  --port N               8000\n"
    "  -c, --ctx N            tokens of context\n"
    "  -n, --tokens N         most tokens of one answer\n"
    "  --kv-disk-dir DIR      where conversations are kept (~/.ds4/server)\n"
    "  --kv-disk-space-mb N   how much of the disk they may take (16384; 0: none are kept)\n"
    "  -m, --model FILE\n"
    "  --trace FILE           one line for every request and answer\n\n"
    "POST /v1/chat/completions, /v1/completions, /v1/responses, /v1/messages; GET /v1/models, /health\n";
int main(int argc, char **argv) {
    bool sized = false; static char dir[PATH_MAX]; const char *home = getenv("HOME") ? getenv("HOME") : ".";
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : "";
        #define IS(x, y) (!strcmp(a, x) || !strcmp(a, y))
        if (IS("-h", "--help")) { fputs(help_text, stdout); return 0; } else if (IS("-m", "--model")) opt.model_path = v, i++; else if (IS("-c", "--ctx")) ctx_size = atoi(v), sized = true, i++; else if (IS("-n", "--tokens")) most = atoi(v), i++; else if (IS("--host", "--host")) host = v, i++; else if (IS("--port", "--port")) port = atoi(v), i++; else if (IS("--kv-disk-dir", "--kv-dir")) disk_dir = v, i++; else if (IS("--kv-disk-space-mb", "--kv-mb")) disk_mb = strtoull(v, NULL, 10), i++; else if (IS("--trace", "--trace")) trace_path = v, i++; else if (IS("-t", "--threads")) opt.n_threads = atoi(v), i++; else if (IS("--chdir", "-C")) { if (chdir(v)) { perror(v); return 1; } i++; } else if (IS("--cors", "--metal") || IS("--quality", "--ssd-streaming")) {} else { fprintf(stderr, "ds4-server: unknown option %s\n", a); return 2; }
    }
    if (ds4_apply_pack(&opt) && !sized) ctx_size = DS4_PACK_CONTEXT; opt.context_size = opt.placement_ctx_hint = ctx_size; llms_adopted_engine_defaults(&opt); if (trace_path && !(trace_to = fopen(trace_path, "a"))) { perror(trace_path); return 1; }
    if (pipe(wake)) return 1; for (int i = 0; i < 2; i++) { fcntl(wake[i], F_SETFL, O_NONBLOCK); fcntl(wake[i], F_SETFD, FD_CLOEXEC); } struct sigaction s = {.sa_handler = woken}; sigaction(SIGINT, &s, NULL); sigaction(SIGTERM, &s, NULL); signal(SIGPIPE, SIG_IGN);
    ear = socket(AF_INET, SOCK_STREAM, 0); const int one = 1; setsockopt(ear, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one); fcntl(ear, F_SETFL, O_NONBLOCK); fcntl(ear, F_SETFD, FD_CLOEXEC); struct sockaddr_in at = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port)}; if (inet_pton(AF_INET, !strcmp(host, "localhost") ? "127.0.0.1" : host, &at.sin_addr) != 1) { fprintf(stderr, "ds4-server: %s is no address\n", host); return 2; } if (bind(ear, (struct sockaddr *)&at, sizeof at) || listen(ear, 64)) { fprintf(stderr, "ds4-server: %s:%d: %s\n", host, port, strerror(errno)); return 1; }
    if (ds4_engine_open(&engine, &opt)) return 1; if (ds4_session_create(&session, engine, ctx_size)) { fprintf(stderr, "ds4-server: no session\n"); return 1; } ds4_repetition_any(session); rng = (uint64_t)time(NULL) ^ (uint64_t)getpid() << 32;
    id_mark = ds4_dsml_marker(engine); id_shut = ds4_token_think_end(engine); id_eos = ds4_token_eos(engine); id_user = ds4_token_user(engine); id_assistant = ds4_token_assistant(engine); piece.len = 0; ds4_tokenize_rendered_chat(engine, "<think><｜System｜>", &piece); id_open = piece.v[0]; id_system = piece.v[1]; piece.len = 0; ds4_tokenize_rendered_chat(engine, "\n\n", &piece); id_blank = piece.v[0];
    if (!disk_dir) { snprintf(dir, sizeof dir, "%s/.ds4", home); mkdir(dir, 0755); strcat(dir, "/server"); mkdir(dir, 0755); disk_dir = dir; }
    if (disk_mb && *ds4_e5b_cache_tag()) {
        static char e5b_dir[PATH_MAX];
        if (snprintf(e5b_dir,sizeof e5b_dir,"%s/mode%s",disk_dir,ds4_e5b_cache_tag()) >= (int)sizeof e5b_dir) return 1;
        disk_dir=e5b_dir;
    }
    if (disk_mb) ds4_kvstore_open(&disk, disk_dir, disk_mb, true, ds4_kvstore_default_options(), "ds4-server", NULL, NULL);
    ds4_idle_fd = wake[1]; ds4_idle = while_busy; fprintf(stderr, "ds4-server: listening on http://%s:%d, context %d tokens\n", host, port, ctx_size);
    while (!quit) if (line_n) serve(); else look(-1);
    keep_state("shutdown"); return 0;
}
