
#include <copyfile.h>
#include <sys/clonefile.h>
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <fnmatch.h>
#include <libproc.h>
#include <regex.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/wait.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
enum { BIG = 1 << 27, MOST_LINES = 1 << 21, WHOLE_LINES = 600, WHOLE_BYTES = 24000, VIEW_BYTES = 16000, WIDE = 400, HITS = 60, FILES = 100000, ASKED = 64, SHOWN = 90, HELD = 2000, CODE_ROOM = 11000 };
struct text { char b[BIG + 2]; int n, lines, at[MOST_LINES + 2]; };
static struct text now, old, body, two;
static char say_[600], out[BIG + 2], path[4096], line[4096], word[1024], name_[256], cmd[8192];
static int outn, first, last, runs[12], nruns, usual, shown_in[8], run, his, printed[8192][2], nprinted;
static const char *state;
static char files[FILES][256], ask[ASKED][48];
static int nfiles, asked;
static long sizes[FILES], whens[FILES];
static uint64_t gram_a[64], gram_b[64];
static const char *const SKIP[] = {".git", ".hg", ".svn", "node_modules", "__pycache__", "venv", ".venv", "dist", "build", "target", "vendor", "site-packages", ".next", ".cache", "DerivedData", ".build", "Pods", ".tox", ".mypy_cache", ".pytest_cache", ".idea", ".vscode", NULL};
static const char *const MODIFIER[] = {"export", "default", "public", "private", "protected", "internal", "static", "final", "abstract", "async", "override", "open", "fileprivate", "pub", "inline", "extern", "unsafe", "virtual", "constexpr", "mutating", "nonisolated", "declare", "readonly", "convenience", "required", "indirect", "CREATE", "create", "TEMP", "TEMPORARY", "UNIQUE", "OR", "REPLACE", "IF", "NOT", "EXISTS", NULL};
static const char *const KEYWORD[] = {"def", "class", "func", "function", "fn", "struct", "enum", "interface", "trait", "impl", "protocol", "extension", "type", "module", "namespace", "record", "object", "mod", "sub", "proc", "actor", "TABLE", "TRIGGER", "VIEW", "INDEX", "PROCEDURE", "FUNCTION", "init", "typedef", "union", NULL};
static const char *const CONTROL[] = {"if", "for", "while", "switch", "return", "catch", "else", "do", "try", "with", "elif", "except", "case", "guard", "match", "await", "throw", "new", "assert", "print", "delete", "typeof", "using", "foreach", "until", "unless", "sizeof", "defer", "yield", "and", "or", "not", "in", "raise", "del", "lambda", NULL};
static bool in(const char *const *list, const char *w) { for (; *list; list++) if (!strcmp(*list, w)) return true; return false; }
static bool ours;
static void shut(void) { if (ours) { putchar(2); fflush(stdout); } }
static void die(const char *fmt, ...) { fflush(stdout); va_list a; if (ours) fputc(1, stderr); va_start(a, fmt); vfprintf(stderr, fmt, a); va_end(a); fputs(ours ? "\n\2" : "\n", stderr); exit(1); }
static bool ident(int c) { return isalnum(c) || c == '_' || c == '$' || (c & 128); }
static void index_(struct text *t) { t->lines = 0; for (int i = 0; i < t->n && t->lines < MOST_LINES;) { t->at[++t->lines] = i; char *e = memchr(t->b + i, '\n', (size_t)(t->n - i)); i = e ? (int)(e - t->b) + 1 : t->n; } t->at[t->lines + 1] = t->n; }

static const char *tail_of(const char *f); static int widest = WIDE; static bool wordy;
static bool load(struct text *t, const char *where) {
    static const char *const WORDS[] = {".md", ".txt", ".rst", ".tex", ".org", ".markdown", NULL}; if (t == &now) wordy = where && in(WORDS, tail_of(where));
    int fd = where ? open(where, O_RDONLY | O_CLOEXEC) : 0;
    t->n = t->lines = 0; t->b[0] = 0; t->at[1] = 0;
    if (fd < 0) return false;
    for (ssize_t k; t->n < BIG && (k = read(fd, t->b + t->n, (size_t)(BIG - t->n))) > 0;) t->n += (int)k;
    char more; const bool cut = t->n == BIG && read(fd, &more, 1) > 0; if (where) close(fd); if (cut) { t->n = 0; t->b[0] = 0; return false; }
    t->b[t->n] = 0;
    if (memchr(t->b, 0, (size_t)(t->n < 8000 ? t->n : 8000))) return false;
    index_(t); return true;
}
static int width(const struct text *t, int l) { int n = t->at[l + 1] - t->at[l]; while (n && (t->b[t->at[l] + n - 1] == '\n' || t->b[t->at[l] + n - 1] == '\r')) n--; return n; }
static bool same(const struct text *x, int i, const struct text *y, int j) {
    const bool ix = i >= 1 && i <= x->lines, iy = j >= 1 && j <= y->lines;
    if (!ix || !iy) return ix == iy;
    const int n = width(x, i); return n == width(y, j) && !memcmp(x->b + x->at[i], y->b + y->at[j], (size_t)n);
}
static int indent(const struct text *t, int l) { int k = 0; for (const char *p = t->b + t->at[l]; *p == ' ' || *p == '\t'; p++) k += *p == '\t' ? 4 : 1; return k; }
static bool blank(const struct text *t, int l) { const char *p = t->b + t->at[l]; p += strspn(p, " \t\r"); return *p == '\n' || !*p; }

static bool defines(const struct text *t, int l) {
    const char *p = t->b + t->at[l], *e = p + width(t, l), *paren = memchr(p, '(', (size_t)(e - p)), *w0 = NULL;
    const int in_ = indent(t, l);
    int n = 0, words = 0;
    name_[0] = 0;
    while (p < e) {
        while (p < e && (isspace((unsigned char)*p) || *p == '*' || *p == '"' || *p == '\x60' || *p == '\'')) p++;
        if (*p == '@') { while (p < e && !isspace((unsigned char)*p)) p++; continue; }
        const char *w = p; while (p < e && (ident((unsigned char)*p) || *p == '#')) p++;
        n = (int)(p - w); if (!n || n > 200) break;
        snprintf(word, sizeof word, "%.*s", n, w); if (!w0) w0 = w;
        if (in(MODIFIER, word)) { if (*p == '(') while (p < e && *p++ != ')') {} continue; }
        if (in(CONTROL, word)) break;
        if (in(KEYWORD, word)) {
            if (!strcmp(word, "init") && *p == '(') { strcpy(name_, "init"); return true; }
            if (p < e && *p != ' ' && *p != '\t') break;
            while (p < e) {
                while (p < e && (isspace((unsigned char)*p) || *p == '*' || *p == '&')) p++;
                if (*p == '(') { while (p < e && *p++ != ')') {} continue; }
                if (*p == '<') { while (p < e && *p++ != '>') {} continue; }
                w = p; while (p < e && (ident((unsigned char)*p) || *p == '.' || *p == '#')) p++;
                n = (int)(p - w); if (!n) return false;
                snprintf(name_, sizeof name_, "%.*s", n > 200 ? 200 : n, w); if (!in(MODIFIER, name_)) return true;
            }
            return false;
        }
        if (!strcmp(word, "const") || !strcmp(word, "let") || !strcmp(word, "var") || !strcmp(word, "val")) {
            p += strspn(p, " \t"); w = p; while (p < e && ident((unsigned char)*p)) p++;
            n = (int)(p - w); if (!n || n > 200) return false;
            snprintf(name_, sizeof name_, "%.*s", n, w);
            return !in_ || memmem(p, (size_t)(e - p), "=>", 2) || memmem(p, (size_t)(e - p), "function", 8);
        }
        words++;
        if (p < e && *p == '(' && paren == p) {
            const char *z = e; while (z > p && isspace((unsigned char)z[-1])) z--;
            if (z[-1] != '{' && !(words > 1 && !in_ && z[-1] != ';' && z[-1] != ',')) return false;
            if (z[-1] == '{' && z > p + 2 && (z[-2] == '>' || (z[-2] == ' ' && z[-3] == '>'))) return false;
            snprintf(name_, sizeof name_, "%s", word); return true;
        }
        if (p < e && (*p == '=' || *p == ':' || *p == '.' || *p == ',' || *p == ';' || *p == '[')) return false;
    }
    return false;
}
static int triple(const struct text *t, int l) { int k = 0; for (int i = t->at[l]; i + 2 < t->at[l] + width(t, l); i++) if ((t->b[i] == '"' || t->b[i] == '\'') && t->b[i + 1] == t->b[i] && t->b[i + 2] == t->b[i]) k++, i += 2; return k; }

static int closes(const struct text *t, int l) {
    const int in_ = indent(t, l); int end = l; bool deep = false; const char *h = t->b + t->at[l]; h += strspn(h, " \t");
    if (!strncasecmp(h, "create ", 7)) {
        bool begun = false; for (int i = l; i <= t->lines && i < l + 200; i++) { const char *p = t->b + t->at[i], *z = p + width(t, i); p += strspn(p, " \t"); while (z > p && isspace((unsigned char)z[-1])) z--; if (!strncasecmp(p, "begin", 5)) begun = true; if (z > p && z[-1] == ';' && (!begun || (!strncasecmp(p, "end", 3) && indent(t, i) <= in_))) return i; }
    }
    int quotes = triple(t, l);
    for (int i = l + 1; i <= t->lines; i++) {
        const bool inside = quotes & 1; quotes += triple(t, i); if (inside) { deep = true; end = i; continue; }
        if (blank(t, i)) continue;
        const int k = indent(t, i); const char *p = t->b + t->at[i]; p += strspn(p, " \t");
        if (k > in_) { deep = true; end = i; continue; }
        if (k < in_) break;
        if (*p == ')' || *p == ']' || *p == '}' || *p == '\x60' || (!strncmp(p, "end", 3) && !ident((unsigned char)p[3])) || !strncmp(p, "END", 3)) { end = i; const char *z = p + width(t, i) - (int)(p - (t->b + t->at[i])); while (z > p && isspace((unsigned char)z[-1])) z--; if (z[-1] == '{' || z[-1] == ':' || z[-1] == '(') continue; if (*p == ')' && z == p + 1) continue; break; }
        if (*p == '{') { end = i; continue; }
        if (!deep && i == l + 1 && !defines(t, i) && t->b[t->at[l + 1] - 2] == ',') { end = i; continue; }
        break;
    }
    return end;
}

static bool span(const struct text *t, const char *name) {
    const char *dot = strrchr(name, '.'); int from = 1, to = t->lines;
    if (dot && dot > name && dot[1]) {
        char head[256]; snprintf(head, sizeof head, "%.*s", (int)(dot - name), name);
        if (span(t, head)) { from = first + 1; to = last; name = dot + 1; } else name = dot + 1;
    }
    for (int i = from; i <= to; i++) if (memmem(t->b + t->at[i], (size_t)width(t, i), name, strlen(name)) && defines(t, i) && !strcmp(name_, name)) {
        first = i; last = closes(t, i);
        if (last == i && i < to && t->b[t->at[i + 1] - 2] == ';' && !dot) { int f = i; for (int j = i + 1; j <= to; j++) if (defines(t, j) && !strcmp(name_, name) && closes(t, j) > j) { f = j; break; } first = f; last = closes(t, f); }
        while (first > from && (t->b[t->at[first - 1] + strspn(t->b + t->at[first - 1], " \t")] == '@')) first--;
        return true;
    }
    return false;
}

static int around(const struct text *t, int l) {
    int k = blank(t, l) ? 1 << 30 : indent(t, l);
    if (defines(t, l)) return l;
    for (int i = l - 1; i >= 1; i--) { if (blank(t, i)) continue; const int d = indent(t, i); if (d >= k) continue; k = d; if (defines(t, i) && closes(t, i) >= l) return i; if (!d) break; }
    return 0;
}
static void show(const struct text *t, int a, int b) {
    if (a < 1) a = 1; if (b > t->lines) b = t->lines; if (a <= b && nprinted < 8192) printed[nprinted][0] = a, printed[nprinted++][1] = b;
    for (int i = a; i <= b; i++) { const int n = width(t, i), most = wordy ? 10 * WIDE : widest; int k = n > most ? most : n; while (k < n && k > 0 && (t->b[t->at[i] + k] & 0xc0) == 0x80) k--; if (n > most) printf("%d %.*s ... (%d characters)\n", i, k, t->b + t->at[i], n); else printf("%d %.*s\n", i, n, t->b + t->at[i]); }
}
static bool numbers(const char *s, int *a, int *b);

static struct { char f[256], key[320]; int a, b; long size; } asks_[64]; static int nasks_ = -1;
static void asked_for(void) {
    static char w_[1024]; int a, b, k; struct stat s; const char *z = getenv("HANDS_SCRIPT"), *all = z; if (nasks_ >= 0) return; nasks_ = 0;
    while (z && (z = strstr(z, "read ")) && nasks_ < 63) {
        const bool own_ = z == all || strchr(" \n;&(", z[-1]); const int top = nasks_;
        for (z += 5; own_ && nasks_ < 63 && *z && !strchr("\n|;&<>)", *z); z += k) { z += strspn(z, " \t"); k = (int)strcspn(z, " \t\n|;&<>)"); if (!k || k > 250) break; snprintf(w_, sizeof w_, "%.*s", k, z); if (*w_ == '"' || *w_ == '\'') { w_[strlen(w_) - 1] = 0; memmove(w_, w_ + 1, strlen(w_)); }
            if (!numbers(w_, &a, &b) && !stat(w_, &s) && S_ISREG(s.st_mode)) { snprintf(asks_[nasks_].f, 256, "%s", w_); snprintf(asks_[nasks_].key, 320, "%s ", w_); asks_[nasks_].a = asks_[nasks_].b = 0; asks_[nasks_++].size = s.st_size > WHOLE_BYTES ? WHOLE_BYTES : (long)s.st_size; continue; }
            if (nasks_ == top) continue; const bool by_ = numbers(w_, &a, &b); const long most = by_ ? 45L * (b - a + 1) : 3000; asks_[nasks_ - 1].a = by_ ? a : -1; asks_[nasks_ - 1].b = by_ ? b : -1; if (asks_[nasks_ - 1].size > most) asks_[nasks_ - 1].size = most; strlcat(asks_[nasks_ - 1].key, w_, 320); }
        for (int i = top; i < nasks_;) { bool twice = false; for (int j = 0; j < i; j++) twice |= !strcmp(asks_[j].key, asks_[i].key); if (twice) { memmove(&asks_[i], &asks_[i + 1], (size_t)(nasks_ - i - 1) * sizeof *asks_); nasks_--; } else i++; }
    }
}

static long whole_to = BIG;
static long level(long room) {
    static long ask_[64]; long sum = 0; asked_for(); const int n = nasks_; for (int i = 0; i < n; i++) sum += ask_[i] = asks_[i].size + asks_[i].size / 8; whole_to = BIG; if (sum <= room || n < 2) return BIG;
    for (int i = 1; i < n; i++) for (int j = i; j && ask_[j] < ask_[j - 1]; j--) { const long t = ask_[j]; ask_[j] = ask_[j - 1]; ask_[j - 1] = t; }
    long own_ = 0, left_ = room; int k = 0; while (k < n && own_ + ask_[k] <= room * 3 / 5) own_ += ask_[k++];
    for (int i = 0; i < n; i++) { if (ask_[i] * (n - i) > left_) { whole_to = left_ / (n - i); if (k > i) { whole_to = ask_[k - 1]; return (room - own_) / (n - k); } return whole_to; } left_ -= ask_[i]; } return BIG;
}

static bool twice_(int argc, char **argv) {
    static char key[2048], l_[2100]; struct stat s; int n = snprintf(key, sizeof key, "%d", run); if (!state) return false;
    for (int i = 1; i < argc; i++) { n += snprintf(key + n, sizeof key - (size_t)n, "\x1f%s", argv[i]); if (n > 1900) return false; if (!stat(argv[i], &s)) n += snprintf(key + n, sizeof key - (size_t)n, " %lld %ld.%ld", (long long)s.st_size, (long)s.st_mtimespec.tv_sec, (long)s.st_mtimespec.tv_nsec); }
    snprintf(path, sizeof path, "%s/reads", state); FILE *f = fopen(path, "r"); bool now_ = false, again = false; while (f && fgets(l_, sizeof l_, f)) { l_[strcspn(l_, "\n")] = 0; now_ = atoi(l_) == run; again |= !strcmp(l_, key); } if (f) fclose(f);
    if (!again && (f = fopen(path, now_ ? "a" : "w"))) { fprintf(f, "%s\n", key); fclose(f); } return again;
}

static bool parts_first(const char *f, int a, int b, long left);

static void shared_(void) {
    int r = -1; if (!state || nasks_ < 2) return; snprintf(path, sizeof path, "%s/shared", state); FILE *z = fopen(path, "r"); if (z) { if (fscanf(z, "%d", &r) != 1) r = -1; fclose(z); } if (r == run) return;
    if ((z = fopen(path, "w"))) { fprintf(z, "%d", run); fclose(z); } printf("(The %d reads of this script share one room, in their order. A place that is asked for alone is shown whole.)\n", nasks_);
}

static struct { int a, b; } had_[4096]; static int nhad_; static const char *kept(const char *file, int r);
static void had(const char *f) {
    nhad_ = 0; if (!state || !ours || now.n > 1 << 20) return; int from_ = 0, r, a, b, last_ = -1; bool same_ = false; snprintf(path, sizeof path, "%s/shown", state); FILE *z = fopen(path, "r"); if (z) { if (fscanf(z, "%d", &from_) != 1) from_ = 0; fclose(z); }
    snprintf(path, sizeof path, "%s/v/%sat", state, kept(f, -1)); if (!(z = fopen(path, "r"))) return; if (!fgets(line, sizeof line, z)) { fclose(z); return; }
    while (nhad_ < 4096 && fscanf(z, "%d %d %d", &r, &a, &b) == 3) { if (r >= run || r < from_) continue; if (r != last_) { last_ = r; same_ = load(&old, kept(f, r)) && old.n == now.n && !memcmp(old.b, now.b, (size_t)now.n); } if (same_) { had_[nhad_].a = a; had_[nhad_++].b = b; } }
    fclose(z);
}
static bool had_it(int a, int b) { if (!nhad_) return false; for (int l = a; l <= b; l++) { bool in_ = blank(&now, l); for (int i = 0; i < nhad_ && !in_; i++) in_ = l >= had_[i].a && l <= had_[i].b; if (!in_) return false; } return true; }
static void show_room(const char *f, int a, int b) {
    const bool all_ = ours && !wordy && a == 1 && b == now.lines; nhad_ = 0; if (all_) had(f); if (all_ && had_it(1, b)) { printf("%s: all of its %d lines stand above as they are now\n", f, b); return; }
    asked_for(); const bool by_ = nasks_ > 1 && 10L * (b - a + 1) < 9L * now.lines;     struct stat s; const char *room = getenv("HANDS_ROOM"); fflush(stdout); long left = ours && room && !fstat(1, &s) ? atol(room) - (long)s.st_size - 300 : (long)BIG; const long most_ = left < BIG ? by_ ? (atol(room) - 300) * 3 / 5 : level(atol(room) - 300) : (long)BIG; if (by_ && left < 240) { printf("(%s, lines %d-%d: no room left)\n", f, a, b); shared_(); return; } if (left > most_ && !(!by_ && a == 1 && b == now.lines && now.n + now.n / 8 <= whole_to && left > now.n + 10L * now.lines)) left = most_; if (!wordy && left > CODE_ROOM && left < BIG && a == 1 && b == now.lines) left = CODE_ROOM; const long mine_ = left; int z = a, k = 0; bool code = false;
    for (; z <= b; z++) { const int n = width(&now, z), most = wordy ? 10 * WIDE : widest; left -= (n > most ? most + 24 : n) + 8; if (left < 0) break; }
    if (z <= b && mine_ < BIG && 10L * (b - a + 1) >= 9L * now.lines && parts_first(f, a, b, mine_)) return;
    if (all_ && z <= b) { had(f); int s_ = 1; while (nhad_ && s_ < b && had_it(s_, s_)) s_++; if (s_ > 1) { a = z = s_; left = mine_; for (; z <= b; z++) { const int n = width(&now, z), most = widest; left -= (n > most ? most + 24 : n) + 8; if (left < 0) break; } } }
    if (z <= b && a == 1 && b == now.lines && most_ < 2500) for (int l = 1; l <= b; l++) { const char *p = now.b + now.at[l]; if (wordy ? *p == '#' : strchr("*/", p[strspn(p, " \t")]) == NULL && indent(&now, l) <= 4 && defines(&now, l)) { z = a; break; } }
    if (z > b && a == 1 && b == now.lines) printf("%s: lines 1-%d (end of file)\n", f, b); else if (z > a) printf("%s: lines %d-%d of %d\n", f, a, z - 1, now.lines); if (z > a) show(&now, a, z - 1); if (z > b) return; printf(z > a ? "(%s goes on to line %d" : "(%s, %d lines, not shown", f, b); static char was_[256]; was_[0] = 0;
    for (int l = z; l <= b; l++) { const char *p = now.b + now.at[l]; if (wordy && !strncmp(p, "\x60\x60\x60", 3)) code = !code; const int h = wordy && !code ? (int)strspn(p, "#") : 0; if (wordy ? h < 1 || h > 3 || p[h] != ' ' : strchr("*/", p[strspn(p, " \t")]) || (p[strspn(p, " \t")] == '#' && !ident((unsigned char)p[strspn(p, " \t") + 1])) || !(indent(&now, l) <= 4 && defines(&now, l)) || !strcmp(name_, "from") || !strcmp(name_, was_)) continue; snprintf(was_, sizeof was_, "%s", name_); if (k > (z > a ? 700 : 1400)) { printf(" ..."); break; } int w = width(&now, l) - h - 1; if (w > 60) w = 60; while (wordy && w > 0 && (p[h + 1 + w] & 0xc0) == 0x80) w--; k += wordy ? printf("%s%.*s %d", k ? ", " : ": ", w, p + h + 1, l) : printf("%s%s %d", k ? ", " : ": ", name_, l); }
    printf(")\n"); if (by_) shared_();
}

static int beside = 200; static bool says_, whole_;
static void glimpse(int l, int at, int len) {
    const int from = now.at[l], end = from + width(&now, l); int a = at - beside > from ? at - beside : from, z = at + len + beside < end ? at + len + beside : end; if (z - a > 2 * beside + 500) z = a + 2 * beside + 500;
    if (says_ && whole_) {
        for (int k = 0; k < 240 && a > from && !(a > from + 1 && now.b[a - 1] == ' ' && strchr(".:;!?", now.b[a - 2])); k++) a--; for (int k = 0; k < 240 && z < end && !(now.b[z] == ' ' && strchr(".;!?", now.b[z - 1])); k++) z++; }
    if (says_) { while (a > from && a < at && now.b[a - 1] != ' ') a++; while (z < end && z > at + len && now.b[z] != ' ') z--; }
    while (a > from && (now.b[a] & 0xc0) == 0x80) a--; while (z < end && (now.b[z] & 0xc0) == 0x80) z++; if (nprinted < 8192) printed[nprinted][0] = l, printed[nprinted++][1] = l;
    printf("%d %s%.*s%s (%d characters)\n", l, a > from ? "... " : "", z - a, now.b + a, z < end ? " ..." : "", end - from);
}

static int part_of(const char *file, const char *name, int a, int b, int left) {
    int s = 0, e = 0; if (b - a >= left) { for (int l = a; l <= b && !e; l++) { const int k = triple(&now, l); if (!s) { if (k & 1) s = l; else if (l > a + 40) break; } else if (k) e = l; } if (e - s < 6) s = e = 0; }
    int from = e ? e + 1 : a, room = left - (e ? s - a + 1 : 0), z = b - from >= room ? from + room - 1 : b; if (z < from) z = from;
    printf("%s: lines %d-%d of %d\n", file, a, z, now.lines); if (e) { show(&now, a, s); printf("... (its description, to line %d)\n", e); } show(&now, from, z); if (z < b) printf("(%s goes on to line %d)\n", name, b);
    return (e ? s - a + 1 : 0) + z - from + 1;
}
static uint64_t hash_of(const char *p) { uint64_t h = 14695981039346656037ull; for (; *p; p++) h = (h ^ (unsigned char)*p) * 1099511628211ull; return h; }
static const char *kept(const char *file, int r) {
    static char where[4096]; char full[4096];
    if (!realpath(file, full)) { full[0] = 0; if (*file != '/' && getcwd(full, sizeof full)) strlcat(full, "/", sizeof full); strlcat(full, file, sizeof full); } const uint64_t h = hash_of(full);
    if (r < 0) snprintf(where, sizeof where, "%016llx.", (unsigned long long)h); else snprintf(where, sizeof where, "%s/v/%016llx.%d", state, (unsigned long long)h, r);
    return where;
}

static const char *at_home(const char *file) {
    static char full[4096]; const char *r = getenv("HANDS_AT"); const size_t n = r ? strlen(r) : 0; if (!n || !realpath(file, full)) return file;
    return !strncmp(full, r, n) && full[n] == '/' ? full + n + 1 : full;
}
static void keep(const struct text *t, const char *file, int r) {
    if (!state) return;
    int fd = open(kept(file, r), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd >= 0) { if (write(fd, t->b, (size_t)t->n) < 0) perror("hands"); close(fd); }
}
static void seen(const struct text *t, const char *file) {
    keep(t, file, run); char name[4096]; snprintf(name, sizeof name, "%s/v/%sat", state ? state : ".", kept(file, -1)); const bool there = !access(name, F_OK);
    FILE *f = state ? fopen(name, "a") : NULL; if (f) { if (!there) fprintf(f, "%s\n", at_home(file)); for (int i = 0; i < nprinted; i++) fprintf(f, "%d %d %d\n", run, printed[i][0], printed[i][1]); fclose(f); } nprinted = 0;
}
static void versions(const char *file, int l) {
    nruns = 0; if (!state) return;
    char dir[4096], head[64]; snprintf(dir, sizeof dir, "%s/v", state); snprintf(head, sizeof head, "%s", kept(file, -1)); int oldest = 1 << 30, a = -1, b = -1, at = -1, r, x, y, ns = 0;
    snprintf(cmd, sizeof cmd, "%s/%sat", dir, head); FILE *f = l ? fopen(cmd, "r") : NULL; if (f) { if (fgets(line, sizeof line, f)) while (fscanf(f, "%d %d %d", &r, &x, &y) == 3) if (r < run && l >= x && l <= y) shown_in[ns++ & 7] = at = r; fclose(f); }
    DIR *d = opendir(dir); if (!d) return;
    for (struct dirent *e; (e = readdir(d));) if (!strncmp(e->d_name, head, strlen(head)) && isdigit((unsigned char)e->d_name[strlen(head)])) { r = atoi(e->d_name + strlen(head)); if (r >= run) continue; if (r < oldest) oldest = r; if (r > a) { b = a; a = r; } else if (r > b) b = r; }
    closedir(d); const int all[4] = {at, a, b, oldest < a ? oldest : -1};
    for (int i = 0; i < 4; i++) { bool twice = all[i] < 0; for (int k = 0; k < nruns; k++) twice = twice || runs[k] == all[i]; if (!twice) runs[nruns++] = all[i]; }
    usual = nruns; for (int i = ns - 1; i >= 0 && i >= ns - 8; i--) { bool twice = false; for (int k = 0; k < nruns; k++) twice = twice || runs[k] == shown_in[i & 7]; if (!twice) runs[nruns++] = shown_in[i & 7]; }
}

static int image(int l) {
    long best = -1; int at = 0;
    if (l < 1 || l > old.lines) return 0;
    for (int j = 1; j <= now.lines; j++) if (same(&old, l, &now, j)) {
        long s = 0; for (int d = 1; d <= 6; d++) s += (long)(7 - d) * (same(&old, l - d, &now, j - d) + same(&old, l + d, &now, j + d));
        s = s * 1000000 - labs((long)j - l); if (!at || s > best) { best = s; at = j; }
    }
    return at;
}
static void grams(const char *s, int n, uint64_t g[64]) {
    memset(g, 0, 64 * sizeof *g); unsigned h = 0; int k = 0;
    for (int i = 0; i < n; i++) if (!isspace((unsigned char)s[i])) { h = (h << 8 | (unsigned char)tolower((unsigned char)s[i])) & 0xffffff; if (++k > 2) { const unsigned x = h * 2654435761u >> 20; g[x >> 6] |= 1ull << (x & 63); } }
}
static double alike(void) { int a = 0, b = 0, c = 0; for (int i = 0; i < 64; i++) { a += __builtin_popcountll(gram_a[i]); b += __builtin_popcountll(gram_b[i]); c += __builtin_popcountll(gram_a[i] & gram_b[i]); } return a + b ? 2. * c / (a + b) : 0; }

static bool meets(int l, int k) {
    double best = 0; int at = 0; grams(body.b + body.at[k], width(&body, k), gram_b);
    for (int i = l - 1; i <= l + 1; i++) if (i > 0 && i <= now.lines) { grams(now.b + now.at[i], width(&now, i), gram_a); const double x = alike(); if (x > best) best = x, at = i; }
    return at == l && best >= .4;
}
static double like_line(int x, bool beside) {
    double best = 0; grams(now.b + now.at[x], width(&now, x), gram_b); for (int k = 1; k <= body.lines && k <= 60; k++) { if (beside && same(&body, k, &now, x)) continue; grams(body.b + body.at[k], width(&body, k), gram_a); const double z = alike(); if (z > best) best = z; } grams(body.b, body.n, gram_a); return best;
}
static bool lost(int l, const char *s, int n); static int kind_of(const char *p); static int letters(const struct text *t, int l);

static bool closing(const struct text *t, int l) { const char *s = t->b + t->at[l]; const int n = width(t, l); return n && (int)strspn(s, " \t})];,") >= n && (int)strcspn(s, "})]") < n; }
static int left_open(void) { int k = 0, low = 0; for (int i = 0; i < body.n; i++) { const char c = body.b[i]; k += (c == '{' || c == '(' || c == '[') - (c == '}' || c == ')' || c == ']'); if (k < low) low = k; } return low ? low : k; }
static bool own_block(void) { int e = body.lines; while (e > 1 && blank(&body, e)) e--; return e > 1 && closing(&body, e) && !left_open(); }

static void meant(const char *file, int a, int b, bool text) {
    double top = -1, plain = -1; int fa = 0, fb = 0, pa = 0, how = 0;
    versions(file, a);
    if (text) grams(body.b, body.n, gram_a);
    for (int v = 0; v < (nruns ? nruns : 1); v++) {
        if (v >= usual && v && (!text || plain >= .1)) break;
        if (nruns ? !load(&old, kept(file, runs[v])) : !load(&old, file)) continue;
        for (int k = 0; k < 7; k++) {
            const int s = k & 1 ? -(k + 1) / 2 : k / 2; if (s && (!text || pa == 0 || v >= usual || kind_of(file) == 1)) break;
            const int x = image(a + s), y = a == b ? x : image(b + s); if (!x || y < x || y - x > (b - a) * 2 + 8) continue;
            double q = 0; if (text) { grams(now.b + now.at[x], now.at[y + 1] - now.at[x], gram_b); q = alike() - (y > x ? .15 * (lost(x, body.b, body.n) + lost(y, body.b, body.n)) : 0); grams(body.b, body.n, gram_a); }
            const int kind = !pa ? 0 : s ? 2 : v ? 1 : 0; if (!pa) { pa = x; plain = q; if (text && ((a == b && (blank(&now, x) || (closing(&now, x) && own_block()))) || !strncmp(now.b + now.at[x], "<<<<<<<", 7) || !strncmp(now.b + now.at[y], ">>>>>>>", 7))) { fa = x; fb = y; v = 1 << 20; break; } }
            q -= .04 * abs(s) + .02 * (v < 3 ? v : 3);
            if (kind == 2 && a == b) { const double z = like_line(x, true); if (z < .7 || z < like_line(pa, false) + .15) continue; q = z - .04 * abs(s); if (q <= plain) q = plain + .001; }
            else if (kind && (q < (kind == 1 && plain < .1 ? .14 : .45) || q < plain + (kind == 1 ? .08 : .25))) continue;
            if (q > top) { top = q; fa = x; fb = y; how = kind; }
        }
    }
    if (pa && fa == pa && fb == fa && text && a == b && !how && body.lines > 1 && kind_of(file) != 1 && !blank(&now, pa) && like_line(pa, false) < .5)
        for (int s = -1; s < 2; s += 2) if (pa + s >= 1 && pa + s <= now.lines && same(&body, s < 0 ? body.lines : 1, &now, pa + s) && letters(&now, pa + s) >= 6) { fa = fb = pa + s; how = 2; break; }
    if (!pa) {
        if (a > now.lines) die("%s has only %d lines", file, now.lines);
        printf("%s: line %d is not what you have seen any more. Nothing was changed. It reads now:\n", file, a); show(&now, a - 3, b + 3); seen(&now, file); fflush(stdout); die("name the lines anew");
    }
    first = fa; last = fb;
    if (how) printf("(The new text is written for line %d as it is now, not for line %d: it was put there.)\n", first, pa);
}

static const char *side(const char *file, char c) { static char where[2][4200]; static int k; k ^= 1; snprintf(where[k], sizeof where[k], "%s/v/%s%c%d", state, kept(file, -1), c, his); return where[k]; }

static bool retry_text(const struct text *t, int start) {
    if (start < 1 || start > t->lines - body.lines + 1) return false;
    for (int l = 1; l <= body.lines; l++) if (!same(&body, l, t, start+l-1)) return false;
    return true;
}
static bool retry_edit(const char *file, int a, int b) {
    int e[5]; FILE *p = fopen(side(file, 'e'), "rb"); if (!p) return false;
    const bool match = fread(e, sizeof e, 1, p) && e[0] == a && e[1] == b && e[3] == body.lines && e[4] < run;
    fclose(p);
    return match && retry_text(&now, e[2]) && load(&old, side(file, 'a')) && old.n == now.n && !memcmp(now.b, old.b, (size_t)now.n);
}
static void put(const char *file) {
    const bool there = !access(file, F_OK); if (state && there && access(side(file, 'b'), F_OK) && access(side(file, 'n'), F_OK)) copyfile(file, side(file, 'b'), NULL, COPYFILE_DATA);
    int fd = open(file, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644); if (fd < 0) die("%s: %s", file, strerror(errno));
    for (int i = 0; i < outn;) { const ssize_t k = write(fd, out + i, (size_t)(outn - i)); if (k <= 0) die("%s: %s", file, strerror(errno)); i += (int)k; }
    close(fd); if (!state) return; if (!there && access(side(file, 'b'), F_OK) && (fd = open(side(file, 'n'), O_WRONLY | O_CREAT, 0600)) >= 0) close(fd);
    unlink(side(file, 'e')); unlink(side(file, 'a')); copyfile(file, side(file, 'a'), NULL, COPYFILE_DATA);
}
static void record(const char *file, const char *was, int nwas, const char *is, int nis, int at) {
    if (!state) return; char where[4096]; snprintf(where, sizeof where, "%s/log", state); FILE *f = fopen(where, "a"); if (!f) return;
    fprintf(f, "@ %d %d %s\n", at, run, at_home(file));
    for (int k = 0; k < 2; k++) for (const char *p = k ? is : was, *e = p + (k ? nis : nwas); p < e;) { const char *z = memchr(p, '\n', (size_t)(e - p)); if (!z) z = e; fprintf(f, "%c%.*s\n", k ? '+' : '-', (int)(z - p), p); p = z + 1; }
    fclose(f);
}

static int letters(const struct text *t, int l) { int c = 0; for (const char *p = t->b + t->at[l], *e = p + width(t, l); p < e; p++) c += isalnum((unsigned char)*p) != 0; return c; }
static bool lost(int l, const char *s, int n) {
    int k = 0; for (int i = now.at[l]; i < now.at[l + 1]; i++) k += isalnum((unsigned char)now.b[i]) != 0; if (k < 4) return false;
    grams(now.b + now.at[l], now.at[l + 1] - now.at[l], gram_a);
    for (const char *p = s, *e = s + n; p < e;) { const char *z = memchr(p, '\n', (size_t)(e - p)); if (!z) z = e; grams(p, (int)(z - p), gram_b); if (alike() >= .35) return false; p = z + 1; }
    return true;
}
static bool strange(int l, const char *s, int n, int had) { int k = 0, back = 0, w = 0; for (int i = 0; i < n; i++) had -= s[i] == '\n' || i == n - 1; for (int i = now.at[l]; i <= now.at[l + 1]; i++) { if (i < now.at[l + 1] && isalpha((unsigned char)now.b[i])) { w++; continue; } if (w > 3) { k++; back += memmem(s, (size_t)n, now.b + i - w, (size_t)w) != NULL; } w = 0; } return had > 0 ? 3 * back < 2 * k : k && !back; }

static void owe(int when, const char *file, const char *what) { if (!state) return; snprintf(path, sizeof path, "%s/owed", state); FILE *z = fopen(path, "a"); if (z) { fprintf(z, "%d\t%s\t%.*s\n", when, file, (int)strcspn(what, "\r\n"), what); fclose(z); } }

static bool brings_in(const struct text *t, int l) {
    const char *s = t->b + t->at[l]; int n = width(t, l); while (n && (*s == ' ' || *s == '\t')) s++, n--;
    #define OPENS(w) (n > (int)sizeof w - 1 && !strncmp(s, w, sizeof w - 1))
    return OPENS("import ") || OPENS("from ") || OPENS("#include") || OPENS("use ") || OPENS("using ") || ((OPENS("const ") || OPENS("export ") || OPENS("let ") || OPENS("var ")) && (memmem(s, (size_t)n, "require(", 8) || memmem(s, (size_t)n, " from ", 6)));
}
static bool stands_in(const struct text *t, const char *w, int n, int but) {
    for (const char *p = t->b, *e = t->b + t->n; (p = memmem(p, (size_t)(e - p), w, (size_t)n)); p += n) { if (but && p >= t->b + t->at[but] && p < t->b + t->at[but + 1]) continue; if ((p == t->b || !ident((unsigned char)p[-1])) && (p + n >= e || !ident((unsigned char)p[n]))) return true; }
    return false;
}
static bool wanted_still(int l) {
    static const char *const SAYS[] = { "import", "from", "type", "as", "const", "let", "var", "export", "default", "require", "use", "using", "static", "crate", "self", "super", "std", NULL };
    char q = 0; if (memmem(now.b + now.at[l], (size_t)width(&now, l), "#include", 8)) return true;
    for (int i = now.at[l], w = 0; i <= now.at[l] + width(&now, l); i++) { const char c = i < now.n ? now.b[i] : '\n'; if (q) { if (c == q) q = 0; continue; } if (ident((unsigned char)c)) { w++; continue; }
        if (w > 1) { const char *p = now.b + i - w; char name[128]; snprintf(name, sizeof name, "%.*s", w < 127 ? w : 127, p); if (!in(SAYS, name) && stands_in(&now, p, w, l) && !stands_in(&body, p, w, 0)) return true; }
        w = 0; if (c == '"' || c == '\'' || c == '\x60') q = c; }
    return false;
}

static void splice(const char *file, int a, int b, const char *s, int n, const char *what) {
    const int from = a > now.lines ? now.n : now.at[a], to = b >= a ? now.at[b + 1] : from;
    const bool open_ = from == now.n && now.n && now.b[now.n - 1] != '\n';
    const bool rn = now.lines > 1 && now.at[2] > 1 && now.b[now.at[2] - 2] == '\r'; memcpy(out, now.b, (size_t)from); outn = from; if (open_ && n) { if (rn) out[outn++] = '\r'; out[outn++] = '\n'; }
    for (int i = 0; i < n; i++) { if (rn && s[i] == '\n' && !(i && s[i - 1] == '\r')) out[outn++] = '\r'; out[outn++] = s[i]; } if (n && s[n - 1] != '\n' && (to < now.n || (now.n && now.b[now.n - 1] == '\n') || !now.n)) { if (rn) out[outn++] = '\r'; out[outn++] = '\n'; }
    memcpy(out + outn, now.b + to, (size_t)(now.n - to)); outn += now.n - to; out[outn] = 0; versions(file, 0); if (!nruns) keep(&now, file, run - 1);
    record(file, now.b + from, to - from, s, n, a); put(file);
    load(&two, file); seen(&two, file); printf("%s: %s\n", file, what);
    if (n && b >= a && b - a < 40) for (int l = a; l <= b; l += b > a ? b - a : 1) if (lost(l, s, n)) { printf("  gone with it, line %d: %.*s", l, now.at[l + 1] - now.at[l], now.b + now.at[l]); if (strange(l, s, n, b - a + 1)) { snprintf(say_, sizeof say_, "%.*s", width(&now, l), now.b + now.at[l]); owe(his, file, say_); } }
}
static bool numbers(const char *s, int *a, int *b) { char *e; if (!isdigit((unsigned char)*s)) return false; *a = *b = (int)strtol(s, &e, 10); if (*e == '-' || *e == ',' || *e == ':') *b = (int)strtol(e + 1, &e, 10); return !*e && *b >= *a; }
static bool away(const char *f) { struct stat s; return !lstat(f, &s) && (s.st_flags & SF_DATALESS); }
static bool skipped(const char *n) { if (in(SKIP, n)) return true; return n[0] == '.' && strncmp(n, ".env.", 5) && strcmp(n, ".github") && strcmp(n, ".gitignore") && strncmp(n, ".eslintrc", 9) && strncmp(n, ".prettierrc", 11) && strcmp(n, ".editorconfig") && strcmp(n, ".dockerignore"); }
static int by_name(const struct dirent **a, const struct dirent **b) { return strcmp((*a)->d_name, (*b)->d_name); }
static const char *tail_of(const char *f);
static time_t begun; static bool tired, looks;
static void walk(const char *dir, int deep) {
    struct stat st; if (!begun) begun = time(NULL); if ((tired = tired || (looks && time(NULL) - begun > 3))) return; if ((deep ? lstat(dir, &st) : stat(dir, &st)) || nfiles >= FILES || strlen(dir) > 250) return;
    if (S_ISREG(st.st_mode)) { if (st.st_size < BIG) { sizes[nfiles] = (long)st.st_size; strcpy(files[nfiles++], !strncmp(dir, "./", 2) ? dir + 2 : dir); } return; }
    if (!S_ISDIR(st.st_mode) || deep > 12) return;
    struct dirent **e; const int n = scandir(dir, &e, NULL, by_name);
    for (int k = 0; k < 2; k++) for (int i = 0; i < n; i++) { const bool d = e[i]->d_type == DT_DIR; char in_[600]; if (d != (k == 1) || skipped(e[i]->d_name)) continue; snprintf(in_, sizeof in_, "%s/%s", dir, e[i]->d_name); walk(in_, deep + 1); }
}
static bool by_git, wide;
static bool taken(const char *p) { char at[256]; if (strlen(p) > 250) return false; strcpy(at, p); for (char *w = strtok(at, "/"); w; w = strtok(NULL, "/")) if (skipped(w) && (!wide || *w == '.')) return false; return true; }

static bool git_knows(void) { static int knows = -1; if (knows < 0) { knows = 0; for (int k = 0; k < 2 && !knows; k++) { FILE *g = popen(k ? "git ls-files -o --exclude-standard 2>/dev/null" : "git ls-files 2>/dev/null", "r"); knows = g && getc(g) != EOF; if (g) pclose(g); } } return knows; }
static int kind_of(const char *p) { static const char *const TEXTS[] = {".md", ".txt", ".rst", ".html", ".tex", ""  , NULL}, *const DATA_[] = {".json", ".jsonl", ".log", ".csv", ".tsv", ".out", ".err", ".lock", ".svg", ".xml", ".map", ".snap", ".plist", ".pbxproj", ".trace", ".phase", ".screen", NULL}; const char *t = tail_of(p); return in(DATA_, t) ? 2 : in(TEXTS, t) ? 1 : 0; }
static bool foreign(const char *p) { const bool w = wide; wide = false; const bool f = !taken(p); wide = w; return f; }
static bool front(const char *p) { return !strchr(p, '/') && (!strncasecmp(p, "readme", 6) || !strcmp(p, "CLAUDE.md") || !strcmp(p, "AGENTS.md") || !strncasecmp(p, "contributing", 12)); }
static int by_kind(const void *a, const void *b) { const int x = *(const int *)a, y = *(const int *)b, k = kind_of(files[x]) + 3 * foreign(files[x]) - 9 * front(files[x]) - kind_of(files[y]) - 3 * foreign(files[y]) + 9 * front(files[y]); return k ? k : x - y; }
static int by_place(const void *a, const void *b) { const char *x = files[*(const int *)a], *y = files[*(const int *)b]; const int d = (strchr(x, '/') != NULL) - (strchr(y, '/') != NULL); return d ? d : strcmp(x, y); }
static void in_order(int (*how)(const void *, const void *)) { static int o[FILES]; char (*t)[256] = malloc((size_t)nfiles * 256 + 1); long *z = malloc((size_t)nfiles * 2 * sizeof *z + 1); if (t && z) { for (int i = 0; i < nfiles; i++) o[i] = i; qsort(o, (size_t)nfiles, sizeof *o, how); for (int i = 0; i < nfiles; i++) { memcpy(t[i], files[o[i]], 256); z[2 * i] = sizes[o[i]]; z[2 * i + 1] = whens[o[i]]; } memcpy(files, t, (size_t)nfiles * 256); for (int i = 0; i < nfiles; i++) sizes[i] = z[2 * i], whens[i] = z[2 * i + 1]; } free(t); free(z); }
static void project(char **places, int nplace, const char *words, const char *how) {
    static char ask_[1 << 16], got_[4096]; int k = 0; by_git = false; if (!git_knows()) { if (nplace) for (int i = 0; i < nplace; i++) walk(places[i], 0); else walk(".", 0); if (words) in_order(by_kind); return; }
    if (words) { k += snprintf(ask_ + k, sizeof ask_ - (size_t)k, "git grep -lIz %s %s -e '", *how == '!' ? "" : "--untracked", *how == '!' ? how + 1 : how); for (const char *p = words; *p && k < 60000; p++) k += snprintf(ask_ + k, 8, *p == '\'' ? "'\\''" : "%c", *p); k += snprintf(ask_ + k, 4, "'"); }
    else k += snprintf(ask_, sizeof ask_, "git ls-files -z -co --exclude-standard");
    k += snprintf(ask_ + k, 8, " --"); for (int i = 0; i < nplace && k < 60000; i++) { k += snprintf(ask_ + k, 8, " '"); for (const char *p = places[i]; *p && k < 60000; p++) k += snprintf(ask_ + k, 8, *p == '\'' ? "'\\''" : "%c", *p); k += snprintf(ask_ + k, 4, "'"); } snprintf(ask_ + k, 16, " 2>/dev/null");
    FILE *g = popen(ask_, "r"); int n = 0, c; struct stat st; while (g && (c = getc(g)) != EOF) { if (c) { if (n < 4095) got_[n++] = (char)c; continue; } got_[n] = 0; n = 0; if (nfiles < FILES && taken(got_) && !stat(got_, &st) && S_ISREG(st.st_mode) && st.st_size < BIG) { sizes[nfiles] = (long)st.st_size; whens[nfiles] = st.st_mtimespec.tv_sec; strcpy(files[nfiles++], got_); } }
    const int rc = g ? pclose(g) : -1; if (rc == 0 || (words && WIFEXITED(rc) && WEXITSTATUS(rc) == 1)) { by_git = true; in_order(words ? by_kind : by_place); return; }
    nfiles = 0; if (!words || rc) { if (nplace) for (int i = 0; i < nplace; i++) walk(places[i], 0); else walk(".", 0); if (words) in_order(by_kind); }
}
static int later(const void *a, const void *b) { const long x = whens[*(const int *)a], y = whens[*(const int *)b]; return x < y ? 1 : x > y ? -1 : *(const int *)a - *(const int *)b; }
static const char *tail_of(const char *f) { const char *s = strrchr(f, '/'), *d = strrchr(s ? s : f, '.'); return d ? d : ""; }

static bool holds(const char *file, const char *text, char *say, size_t room) {
    const char *t = tail_of(file); say[0] = 0;
    if (!strcmp(t, ".py")) snprintf(cmd, sizeof cmd, "exec python3 -I '%s/names.py' '%s' 2>&1", getenv("HANDS_LIB") ? getenv("HANDS_LIB") : ".", text);
    else if (!strcmp(t, ".ts") || !strcmp(t, ".js") || !strcmp(t, ".mjs") || !strcmp(t, ".tsx") || !strcmp(t, ".jsx") || !strcmp(t, ".mts")) snprintf(cmd, sizeof cmd, "command -v deno >/dev/null || exit 0; NO_COLOR=1 deno lint --quiet --compact --rules-tags= --rules-include=no-undef '%s' 2>&1", text);
    else if (!strcmp(t, ".json")) snprintf(cmd, sizeof cmd, "exec python3 -I -c 'import json,sys; json.load(open(sys.argv[1]))' '%s' 2>&1 | tail -1", text);
    else if (!strcmp(t, ".sh") || !strcmp(t, ".bash")) snprintf(cmd, sizeof cmd, "exec bash -n '%s' 2>&1", text);
    else if (!strcmp(t, ".swift")) snprintf(cmd, sizeof cmd, "command -v swiftc >/dev/null || exit 0; exec swiftc -frontend -parse '%s' 2>&1", text);
    else if (!strcmp(t, ".go")) snprintf(cmd, sizeof cmd, "command -v gofmt >/dev/null || exit 0; gofmt -e '%s' 2>&1 >/dev/null", text);
    else return true;
    FILE *f = popen(cmd, "r"); if (!f) return true; size_t n = 0, k; while (n + 1 < room && (k = fread(say + n, 1, room - 1 - n, f)) > 0) n += k; say[n] = 0; while (fread(line, 1, sizeof line, f) > 0) {}
    const int rc = pclose(f); return !(n && (rc || !strcmp(t, ".json")));
}
enum { OUTLINE = 12000 };
static struct { int l, e, n; bool in_; } defs[40000]; static int ndefs;
static int larger(const void *a, const void *b) { const int x = *(const int *)a, y = *(const int *)b, k = (defs[y].e - defs[y].l) - (defs[x].e - defs[x].l); return k ? k : x - y; }
static void outline(const char *f, bool head) {
    static int o[40000]; long sum = 0; ndefs = 0; for (int l = 1; l <= now.lines && ndefs < 40000; l++) if (defines(&now, l) && indent(&now, l) <= 4) { const int n = width(&now, l); defs[ndefs].l = l; defs[ndefs].e = closes(&now, l); defs[ndefs].n = n > 120 ? 120 : n; defs[ndefs].in_ = true; sum += defs[ndefs].n + 12; o[ndefs] = ndefs; ndefs++; }
    int shown = ndefs, wide = 120; if (sum > OUTLINE) { wide = 64; qsort(o, (size_t)ndefs, sizeof *o, larger); sum = 0; shown = 0; for (int k = 0; k < ndefs; k++) { const int n = defs[o[k]].n > wide ? wide : defs[o[k]].n; defs[o[k]].in_ = sum + n + 12 <= OUTLINE; if (defs[o[k]].in_) { sum += n + 12; shown++; } else sum = OUTLINE; } }
    if (head) printf(shown < ndefs ? "%s has %d lines. The %d largest of the %d things it defines (read FILE NAME or read FILE 120-180 shows a part; search finds the rest):\n" : "%s has %d lines. What it defines (read FILE NAME or read FILE 120-180 shows a part):\n", f, now.lines, shown, ndefs); else if (shown < ndefs) printf("(the %d largest of %d)\n", shown, ndefs);
    for (int k = 0; k < ndefs; k++) if (defs[k].in_) printf("%d-%d %.*s\n", defs[k].l, defs[k].e, defs[k].n > wide ? wide : defs[k].n, now.b + now.at[defs[k].l]);
}

static void contents(const char *f) {
    static int h[1 << 17]; static unsigned char deep[1 << 17]; int n = 0, by[8] = {0}, upto = 0, sum = 0; bool code = false;
    for (int l = 1; l <= now.lines && n < 1 << 17; l++) {
        const char *p = now.b + now.at[l]; if (!strncmp(p, "```", 3)) code = !code; if (code) continue; int k = (int)strspn(p, *p == '*' ? "*" : "#"); if (k > 6 || p[k] != ' ' || (*p == '*' && strcmp(tail_of(f), ".org"))) k = 0;
        if (!k && *p == '\\') k = !strncmp(p + 1, "chapter", 7) ? 1 : !strncmp(p + 1, "section", 7) ? 2 : !strncmp(p + 1, "subsection", 10) ? 3 : 0; if (k) { by[k]++; deep[n] = (unsigned char)k; h[n++] = l; }
    }
    while (upto < 6 && (sum < 3 || sum + by[upto + 1] <= 80)) sum += by[++upto];
    for (int left = 41; upto < 6 && left > 40;) { left = 0; for (int i = n - 1; i >= 0 && deep[i] > upto; i--) left++; if (left > 40) sum += by[++upto]; }
    int from = now.lines; while (from > 2 && now.n - now.at[from - 1] < 5000) from--; int part = from - 1; while (part > 1 && now.at[from] - now.at[part - 1] < 8000) part--;
    printf("%s has %d lines, %.1f %s. ", f, now.lines, now.n > 999999 ? now.n / 1e6 : now.n / 1e3, now.n > 999999 ? "MB" : "KB"); int skip = sum > 80 ? sum - 60 : 0; if (skip) printf("The last 60 of its %d headings (what stands in front of its end: read %s %d-%d; search finds words):\n", sum, f, part, from - 1); else printf(sum ? "Its headings (read %s FROM-TO shows those lines, search finds words):\n" : "It has no headings (read %s FROM-TO shows those lines, search finds words). It begins:\n", f);
    for (int i = 0; i < n; i++) if (deep[i] <= upto && skip-- <= 0) { const int w = width(&now, h[i]); int z = w > 160 ? 160 : w; while (z < w && z > 0 && (now.b[now.at[h[i]] + z] & 0xc0) == 0x80) z--; printf("%d %.*s%s\n", h[i], z, now.b + now.at[h[i]], z < w ? " ..." : ""); }
    int a = 1; if (!sum) { while (a < now.lines && now.at[a + 1] < 1500) a++; show(&now, 1, a); } if (from <= a) from = a + 1; if (from <= now.lines && from > a) { printf("Its end:\n"); show(&now, from, now.lines); }
}

static bool section(const char *words) {
    bool code = false; for (int l = 1; l <= now.lines; l++) {
        const char *p = now.b + now.at[l]; if (!strncmp(p, "```", 3)) code = !code; const int k = (int)strspn(p, "#"), w = width(&now, l); if (code || !k || k > 6 || p[k] != ' ') continue; static char head[1024]; snprintf(head, sizeof head, "%.*s", w > 1000 ? 1000 : w, p); if (!strcasestr(head, words)) continue;
        first = l; last = now.lines; for (int m = l + 1; m <= now.lines; m++) { const char *q = now.b + now.at[m]; if (!strncmp(q, "```", 3)) code = !code; const int d = (int)strspn(q, "#"); if (!code && d && d <= k && q[d] == ' ') { last = m - 1; break; } } return true;
    }
    return false;
}
static bool prose(const char *f, const struct text *t) { static const char *const E[] = {".md", ".txt", ".rst", NULL}; return in(E, tail_of(f)) && t->lines <= 80 && t->n <= 6000; }
static uint64_t form(const char *s) { uint64_t h = 14695981039346656037ull; char was = 0; for (; *s && *s != ' ' && *s != '\n'; s++) { const char c = isdigit((unsigned char)*s) ? '9' : isalpha((unsigned char)*s) || *s < 0 ? 'a' : *s; if (c != was || (c != '9' && c != 'a')) h = (h ^ (unsigned char)c) * 1099511628211ull; was = c; } return h; }
static bool counted(const char *f, bool yes) { if (!state) return true; snprintf(path, sizeof path, "%s/v/%snum", state, kept(f, -1)); if (yes) { const int fd = open(path, O_WRONLY | O_CREAT, 0600); if (fd >= 0) close(fd); } return !access(path, F_OK); }
static bool as_is(const char *f, const struct text *t) { if (!prose(f, t)) return false; printf("%s: the whole file as it stands, %d lines\n%.*s%s", f, t->lines, t->n, t->b, t->n && t->b[t->n - 1] != '\n' ? "\n" : ""); return true; }

static void full(const char *p, char *at) { static char up[4400]; const char *b = strrchr(p, '/'); if (b) snprintf(up, sizeof up, "%.*s", b == p ? 1 : (int)(b - p), p); else strcpy(up, "."); if (!realpath(up, at)) at[0] = 0; const size_t n = strlen(at); snprintf(at + n, 4400 - n, "%s%s", n && at[n - 1] == '/' ? "" : "/", b ? b + 1 : p); }
static bool trashed(const char *p) {
    static char at[4400], to[4400], tmp[4400]; struct stat d; const char *home = getenv("HOME"), *b = strrchr(p, '/'); b = b ? b + 1 : p; full(p, at); if (!home || !*b || !strcmp(b, ".") || !strcmp(b, "..")) return false; if (!getenv("TMPDIR") || !realpath(getenv("TMPDIR"), tmp)) strcpy(tmp, "/private/tmp"); strcat(tmp, "/");
    snprintf(to, sizeof to, "/%s/", b); if (!strncmp(at, "/private/tmp/", 13) || !strncmp(at, "/private/var/folders/", 21) || !strncmp(at, tmp, strlen(tmp)) || strstr("/node_modules/__pycache__/.pytest_cache/.mypy_cache/.tox/.next/.build/DerivedData/.venv/venv/", to)) return false;
    snprintf(to, sizeof to, "%s/.Trash", home); mkdir(to, 0700); snprintf(to, sizeof to, "%s/.Trash/%s", home, b); for (int q = 2; !lstat(to, &d); q++) snprintf(to, sizeof to, "%s/.Trash/%s %d", home, b, q); if (rename(p, to)) return false; return true;
}

static bool its_own(void) {
    static char a[1 << 16], b[1 << 16]; struct proc_bsdinfo i; const pid_t top = getpgrp(); size_t na = sizeof a, nb; int m[3] = {CTL_KERN, KERN_PROCARGS2, top}; if (top == getpid() || sysctl(m, 3, a, &na, NULL, 0)) return true;
    for (pid_t p = getppid(); p > 1 && p != top; p = (pid_t)i.pbi_ppid) { if (proc_pidinfo(p, PROC_PIDTBSDINFO, 0, &i, sizeof i) <= 0) return true; if (!strcmp(i.pbi_comm, "xargs") || !strcmp(i.pbi_comm, "find")) continue; m[2] = p; nb = sizeof b; if (sysctl(m, 3, b, &nb, NULL, 0) || nb != na || memcmp(a, b, na)) return false; }
    return true;
}
static int put_away(bool moves, int argc, char **argv) {
    if (!its_own()) { argv[0] = moves ? "/bin/mv" : "/bin/rm"; execv(argv[0], argv); return 127; }
    bool f = false, r = false; struct stat s, d; int rc = 0, k = 1, n = 1, w = 0; static char to[4400]; char **rest = calloc((size_t)argc + 3, sizeof *rest); for (; k < argc && argv[k][0] == '-' && argv[k][1]; k++) { if (!strcmp(argv[k], "--")) { k++; break; } f |= strpbrk(argv[k], moves ? "fn" : "f") != NULL; r |= strpbrk(argv[k], "rR") != NULL; if (!moves) rest[n++] = argv[k]; }
    if (moves) {
        const char *t = argv[argc - 1]; const bool in_ = !stat(t, &d) && S_ISDIR(d.st_mode), n_ = k > 1 && strchr(argv[1], 'n') != NULL;
        for (int i = k; i < argc - 1; i++) { size_t l = strlen(argv[i]); while (l > 1 && argv[i][l - 1] == '/') argv[i][--l] = 0; const char *b = strrchr(argv[i], '/'); if (in_) snprintf(to, sizeof to, "%s/%s", t, b ? b + 1 : argv[i]); else snprintf(to, sizeof to, "%s", t);
            if (!lstat(to, &d) && !S_ISDIR(d.st_mode) && !lstat(argv[i], &s) && (s.st_ino != d.st_ino || s.st_dev != d.st_dev)) { if (!f) { fprintf(stderr, "mv: %s is there already and was not replaced; %s stays where it is (mv -f replaces it)\n", to, argv[i]); return 1; } if (!n_) trashed(to); } }
        argv[0] = "/bin/mv"; execv(argv[0], argv); return 127;
    }
    rest[0] = "/bin/rm"; rest[n++] = "--"; const int none = n; for (; k < argc; k++) { char *p = argv[k]; size_t l = strlen(p); if (lstat(p, &s)) { if (!f) { fprintf(stderr, "rm: %s: %s\n", p, strerror(errno)); rc = 1; } continue; } while (l > 1 && p[l - 1] == '/') p[--l] = 0; if ((S_ISDIR(s.st_mode) && !r) || !trashed(p)) rest[n++] = p; }
    if (n > none) { const pid_t c = fork(); if (!c) { execv(rest[0], rest); _exit(127); } waitpid(c, &w, 0); if (!WIFEXITED(w) || WEXITSTATUS(w)) rc = 1; } return rc;
}

static char root[4200];
static bool alike_(const struct stat *a, const struct stat *b) { return a->st_size == b->st_size && a->st_mtimespec.tv_sec == b->st_mtimespec.tv_sec && a->st_mtimespec.tv_nsec == b->st_mtimespec.tv_nsec; }
static bool older830(struct timespec a,struct timespec b) { return a.tv_sec<b.tv_sec || (a.tv_sec==b.tv_sec && a.tv_nsec<b.tv_nsec); }

static bool twin830(const char *p, const struct stat *s, const char *q, const struct stat *c) {
    if (s->st_size!=c->st_size || s->st_mode!=c->st_mode) return false;
    static unsigned char u[64*1024], v[64*1024];
    if (S_ISLNK(s->st_mode)) {
        const ssize_t a=readlink(p,(char *)u,sizeof u), b=readlink(q,(char *)v,sizeof v);
        return a>=0 && a==b && (size_t)a<sizeof u && !memcmp(u,v,(size_t)a);
    }
    if (!S_ISREG(s->st_mode)) return false;
    const int a=open(p,O_RDONLY|O_NOFOLLOW), b=open(q,O_RDONLY|O_NOFOLLOW);
    bool fine=a>=0 && b>=0;
    while (fine) {
        ssize_t k=read(a,u,sizeof u);
        fine=k>=0 && k==read(b,v,sizeof v) && !memcmp(u,v,(size_t)k);
        if(k<=0)break;
    }
    if(a>=0)close(a); if(b>=0)close(b); return fine;
}
static bool same830(const char *p,const struct stat *s,const char *q,const struct stat *c) {
    return alike_(s,c) && (older830(s->st_ctimespec,c->st_ctimespec) || twin830(p,s,q,c));
}
static const char *of_(const char *f, char c) { static char w[4][4200], at[8400]; static int k; k = (k + 1) & 3; snprintf(at, sizeof at, "%s/%s", root, f); const int n = snprintf(w[k], sizeof w[k], c == 's' ? "%s/s/%016llx" : "%s/v/%016llx.%c", state, (unsigned long long)hash_of(at), c); if (strchr("abn", c)) snprintf(w[k] + n, sizeof w[k] - (size_t)n, "%d", his); return w[k]; }
static void dirs(const char *f) { static char d[4400]; snprintf(d, sizeof d, "%s", f); for (char *p = d + 1; (p = strchr(p, '/')); p++) { *p = 0; mkdir(d, 0755); *p = '/'; } }
static bool many(void) { snprintf(path, sizeof path, "%s/v/many", state ? state : "."); if (state && nfiles > HELD) { const int fd = open(path, O_WRONLY | O_CREAT, 0600); if (fd >= 0) close(fd); } return !state || !access(path, F_OK); }
static void hold(void) {
    struct stat s, c; char tmp[4200]; if (many() || !getcwd(root, sizeof root)) return; nfiles = 0; project(NULL, 0, NULL, ""); if (many()) return; snprintf(tmp, sizeof tmp, "%s/s", state); mkdir(tmp, 0700); snprintf(tmp, sizeof tmp, "%s/v/held", state); unlink(tmp); FILE *f = fopen(tmp, "w"); if (!f) return; fprintf(f, "%s\n", root);
    for (int i = 0; i < nfiles; i++) { const char *w = of_(files[i], 's'); if (lstat(files[i], &s) || (s.st_flags & SF_DATALESS)) continue; if (lstat(w, &c) || !same830(files[i],&s,w,&c)) { unlink(w); if (clonefile(files[i], w, CLONE_NOFOLLOW) && (errno == EXDEV || errno == ENOTSUP)) { fclose(f); unlink(tmp); return; } } fprintf(f, "%llu %s\n", (unsigned long long)s.st_ino, files[i]); }
    fclose(f); snprintf(path, sizeof path, "%s/v/held.%d", state, his); rename(tmp, path);
}
static void was_left(const char *f, bool there, bool before, int mark) {
    FILE *q; if (before) { if (access(of_(f, 'b'), F_OK)) rename(of_(f, 's'), of_(f, 'b')); else unlink(of_(f, 's')); unlink(of_(f, 'n')); } else { unlink(of_(f, 'b')); if (access(of_(f, 'n'), F_OK) && (q = fopen(of_(f, 'n'), "w"))) { if (mark == 1) fputc('1', q); if (mark == 2) fchmod(fileno(q), 0700); fclose(q); } }
    unlink(of_(f, 'a')); if (there) { clonefile(f, of_(f, 'a'), CLONE_NOFOLLOW); unlink(of_(f, 's')); clonefile(f, of_(f, 's'), CLONE_NOFOLLOW); } if ((q = fopen(of_(f, 'p'), "w"))) { fprintf(q, "%s\n", f); fclose(q); }
}
static void left(void) {
    static struct { char *f; unsigned long long ino; } h[HELD + 1]; static short by[2][8192]; struct stat s, c, t; int n = 0; if (!state) return; snprintf(path, sizeof path, "%s/v/held.%d", state, his); FILE *f = fopen(path, "r"); if (!f) return; if (fstat(fileno(f), &t) || !fgets(root, sizeof root, f)) { fclose(f); return; } root[strcspn(root, "\n")] = 0; if (chdir(root)) { fclose(f); return; }
    while (n < HELD && fgets(line, sizeof line, f)) { char *p; h[n].ino = strtoull(line, &p, 10); p[strcspn(p, "\n")] = 0; h[n++].f = strdup(p + 1); } fclose(f);
    memset(by, 0, sizeof by); for (int k = 0; k < n; k++) for (int j = 0; j < 2; j++) { unsigned a = (unsigned)((j ? h[k].ino * 0x9e3779b97f4a7c15ull : hash_of(h[k].f)) >> 40); while (by[j][a &= 8191]) a++; by[j][a] = (short)(k + 1); }
    for (int i = 0; i < n; i++) { const bool there = !lstat(h[i].f, &s); if (lstat(of_(h[i].f, 's'), &c) || (there && same830(h[i].f,&s,of_(h[i].f,'s'),&c))) continue; was_left(h[i].f, there, true, false); }
    nfiles = 0; project(NULL, 0, NULL, ""); for (int i = 0; i < nfiles; i++) { if (lstat(files[i], &s)) continue; int held = -1, moved = -1; for (unsigned a = (unsigned)(hash_of(files[i]) >> 40); held < 0 && by[0][a &= 8191]; a++) if (!strcmp(h[by[0][a] - 1].f, files[i])) held = by[0][a] - 1; for (unsigned a = (unsigned)((unsigned long long)s.st_ino * 0x9e3779b97f4a7c15ull >> 40); moved < 0 && by[1][a &= 8191]; a++) if (h[by[1][a] - 1].ino == (unsigned long long)s.st_ino) moved = by[1][a] - 1; if (held >= 0 || (moved < 0 && (s.st_ctimespec.tv_sec < t.st_birthtimespec.tv_sec || (s.st_ctimespec.tv_sec == t.st_birthtimespec.tv_sec && s.st_ctimespec.tv_nsec < t.st_birthtimespec.tv_nsec))) || (!lstat(of_(files[i], 's'), &c) && same830(files[i],&s,of_(files[i],'s'),&c))) continue;     if (moved >= 0 && !strcasecmp(h[moved].f, files[i])) was_left(h[moved].f, false, true, false); int mark = moved < 0; char *e = mark ? NULL : strrchr(h[moved].f, '/'); if (e) { *e = 0; if (stat(h[moved].f, &c)) mark = 2; *e = '/'; } was_left(files[i], true, false, mark); }
}

static bool replaced(const char *f) {
    int all_ = 0, same_ = 0; if (load(&old, of_(f, 's')) && load(&two, f)) { for (int i = 1; i <= old.lines; i += 1 + old.lines / 100) if (!blank(&old, i)) { all_++; same_ += memmem(two.b, (size_t)two.n, old.b + old.at[i], (size_t)width(&old, i)) != NULL; } }
    else { FILE *a = fopen(of_(f, 's'), "r"), *b = fopen(f, "r"); while (a && b && all_ < 1 << 16) { const int x = getc(a), y = getc(b); if (x == EOF) break; all_++; same_ += x == y; } if (a) fclose(a); if (b) fclose(b); } return all_ && 3 * same_ < all_;
}

static bool named(const char *script, const char *b) {
    static const char *const LOOK[] = {"cat", "head", "tail", "ls", "wc", "diff", "cmp", "file", "stat", "rg", "grep", "less", "md5", "shasum", "read", "search", "echo", "printf", "finish", NULL};
    for (const char *p = script; (p = strstr(p, b)); p++) { const char *s = p; bool into = false; while (s > script && !strchr("\n;|&(", s[-1])) { s--; into = into || *s == '>'; } s += strspn(s, " \t"); char w[16]; snprintf(w, sizeof w, "%.*s", (int)strcspn(s, " \t"), s); if (into || !in(LOOK, w)) return true; } return false;
}

static int parses(const char *ext, int through) {
    const char *k = ext[0] == '.' && (!strcmp(ext, ".ts") || !strcmp(ext, ".tsx") || !strcmp(ext, ".jsx") || !strcmp(ext, ".js") || !strcmp(ext, ".mjs")) ? ext[1] == 'm' ? "js" : ext + 1 : NULL; if (!k || system("command -v deno >/dev/null 2>&1")) return -1;
    char q[180]; snprintf(q, sizeof q, "(deno fmt --no-config --ext=%s - >/dev/null 2>&1 || { cat >/dev/null; exit 1; })", k); FILE *p = popen(q, "w"); if (!p) return -1; fwrite(now.b, 1, (size_t)now.at[first], p); fwrite(body.b, 1, (size_t)body.n, p); if (body.n && body.b[body.n - 1] != '\n') fputc('\n', p);
    const int from = now.at[through + 1]; fwrite(now.b + from, 1, (size_t)(now.n - from), p); return pclose(p) ? 0 : 1;
}

static const char *list_failed(void) {
    static const char *const ASKS_[] = {"grep", "egrep", "fgrep", "rg", "diff", "cmp", "test", "[", "[[", "((", "search", "ls", "which", "command", "!", NULL}; static char s_[4096]; char w[24], *last_ = s_; const char *t = getenv("HANDS_SCRIPT"), *rc = getenv("HANDS_RC"), *e = NULL, *b, *z; if (!t || !rc || !atoi(rc) || atoi(rc) == 141) return "";
    for (const char *p = t; (p = strstr(p, "finish")); p += 6) if ((p == t || strchr(" \t\n;&", p[-1])) && (p[6] == ' ' || p[6] == '\n' || !p[6])) e = p;
    if (!e) return ""; while (e > t && strchr(" \t\n;", e[-1])) e--;
    for (b = e;; b = z) { while (b > t && b[-1] != '\n') b--; z = b; while (z > t && strchr(" \t\n", z[-1])) z--; if (z == t || (z[-1] != '\\' && !(z - t > 1 && z[-1] == '&' && z[-2] == '&'))) break; }
    snprintf(s_, sizeof s_, "%.*s", (int)(e - b), b); for (char *k; (k = strstr(last_, "; "));) last_ = k + 2; if (!strstr(last_, "&&") || strstr(last_, "||")) return "";
    for (char *p = last_; p; p = strpbrk(p, "&|")) { while (*p && strchr("&| \t\n\\({", *p)) p++; snprintf(w, sizeof w, "%.*s", (int)strcspn(p, " \t\n"), p); if (in(ASKS_, w)) return ""; } return last_;
}
static int over(void) {
    struct stat s, c; int n = 0; const char *script = getenv("HANDS_SCRIPT"); if (!state || !script) return 0; snprintf(path, sizeof path, "%s/v/held.%d", state, his); FILE *f = fopen(path, "r"); if (!f) return 0; const int here = open(".", O_RDONLY); if (!fgets(root, sizeof root, f)) root[0] = 0; root[strcspn(root, "\n")] = 0;
    if (!chdir(root)) while (fgets(line, sizeof line, f)) { char *p; strtoull(line, &p, 10); p[strcspn(p, "\n")] = 0; p++; const char *b = strrchr(p, '/'); if (lstat(p, &s) || lstat(of_(p, 's'), &c) || alike_(&s, &c)) continue; char m[4200]; snprintf(m, sizeof m, "%s", of_(p, 'a')); strrchr(m, '.')[1] = 'm';     if (named(script, b ? b + 1 : p)) { const int k = open(m, O_WRONLY | O_CREAT, 0600); if (k >= 0) close(k); continue; } if (!access(m, F_OK) || !access(of_(p, 'w'), F_OK) || !replaced(p)) continue; const int fd = open(of_(p, 'w'), O_WRONLY | O_CREAT, 0600); if (fd >= 0) close(fd); if (n++ < 5) printf("%s was here before and holds something else now: this script has written over it without naming it.\n", p); }
    fclose(f); if (here >= 0) { if (fchdir(here)) {} close(here); } if (n > 5) printf("... and %d more\n", n - 5); if (n) printf("(undo brings back what stood there. If both are wanted, give the new one another name; he has to be told of it either way.)\n"); return n;
}

static bool paper(const char *f, bool pictures) {
    static const char *const P[] = {".docx", ".doc", ".rtf", ".odt", ".xlsx", ".pdf", NULL}, *const Q[] = {".png", ".jpg", ".jpeg", ".heic", ".gif", ".tif", ".tiff", ".webp", ".bmp", NULL}; char e[16]; snprintf(e, sizeof e, "%s", tail_of(f)); for (char *p = e; *p; p++) *p = (char)tolower((unsigned char)*p); return in(P, e) || (pictures && in(Q, e)) || !strncmp(f, "http://", 7) || !strncmp(f, "https://", 8);
}
static bool says(const char *f) {
    char q[9000]; int k = 0; if (!state || !paper(f, true) || (access(f, R_OK) && strncmp(f, "http", 4))) return false; setenv("DOC", f, 1); snprintf(q, sizeof q, "/bin/sh '%s/says.sh' > '%s/doc' 2>/dev/null", getenv("HANDS_LIB") ? getenv("HANDS_LIB") : ".", state); snprintf(path, sizeof path, "%s/doc", state);
    if (system(q) || !load(&now, path)) return false; while (k < now.n && !isalnum((unsigned char)now.b[k])) k++; return k < now.n;
}
static bool no_text(const char *f) { if (paper(f, true) || away(f)) return true; char b[1024]; const int fd = open(f, O_RDONLY | O_CLOEXEC); const ssize_t n = fd < 0 ? 0 : read(fd, b, sizeof b); if (fd >= 0) close(fd); return n > 0 && memchr(b, 0, (size_t)n) != NULL; }

static const char *const COMMON[] = {"the", "and", "for", "that", "with", "when", "what", "does", "have", "has", "had", "from", "this", "they", "them", "then", "than", "there", "here", "where", "which", "while", "would", "could", "should", "want", "wants", "need", "needs", "please", "make", "made", "give", "gives", "also", "only", "just", "like", "some", "any", "all", "more", "most", "less", "very", "much", "many", "into", "onto", "over", "under", "about", "above", "below", "after", "before", "again", "back", "out", "off", "but", "not", "nor", "yet", "still", "even", "ever", "never", "always", "sometimes", "our", "your", "you", "his", "her", "its", "their", "mine", "yours", "who", "whom", "whose", "why", "how", "can", "cannot", "cant", "dont", "don", "doesn", "doesnt", "isn", "isnt", "aren", "wasn", "didn", "didnt", "won", "wont", "will", "shall", "may", "might", "must", "been", "being", "are", "was", "were", "did", "done", "doing", "get", "gets", "got", "getting", "put", "puts", "use", "used", "uses", "using", "way", "ways", "thing", "things", "something", "anything", "nothing", "everything", "one", "two", "first", "last", "new", "old", "same", "other", "others", "another", "each", "every", "both", "between", "because", "since", "until", "though", "although", "however", "instead", "without", "within", "along", "around", "through", "during", "against", "upon", "per", "via", "etc", "right", "wrong", "good", "bad", "fine", "works", "work", "working", "time", "times", "look", "looks", "take", "takes", "taking", "say", "says", "said", "see", "sees", "show", "shows", "seem", "seems", "let", "think", "know", "come", "comes", "bitte", "kannst", "wenn", "dann", "oder", "und", "der", "die", "das", "ein", "eine", "ist", "nicht", "mit", "auf", "von", "den", "dem", "des", "wie", "was", NULL};
static const char *const BARE[] = {".lock", ".map", ".svg", ".csv", ".tsv", ".snap", ".jsonl", ".trace", ".log", ".npy", ".patch", ".diff", NULL}, *const SIDE[] = {"test", "spec", "bench", "example", "changelog", "changes", "history", "news", NULL};
static struct { int file, a, b, size; unsigned char n[24]; } part[1 << 18]; static char want_[24][32]; static int wants_, want_n[24], held_[24];
static bool letter(int c) { return isalnum(c) || (c & 128); }
static int hit(const char *c, const char *from) { if (!letter((unsigned char)*c) || (c > from && (isalpha((unsigned char)c[-1]) || (c[-1] & 128)))) return -1; for (int k = 0; k < wants_; k++) if (tolower((unsigned char)*c) == (unsigned char)want_[k][0] && !strncasecmp(c, want_[k], (size_t)want_n[k])) return k; return -1; }
static void his_words(const char *his_) {
    static const char *const ends[] = {"ing", "ies", "ed", "es", "s"}; wants_ = 0;
    for (const char *p = his_; *p && wants_ < 24;) {
        while (*p && !letter((unsigned char)*p)) p++; const char *q = p; if (isdigit((unsigned char)*p)) while (isdigit((unsigned char)*p)) p++; else while (letter((unsigned char)*p) || *p == '_') p++; int n = (int)(p - q);     if (n < 3 || n > 30) continue; char x[32]; for (int i = 0; i < n; i++) x[i] = (char)tolower((unsigned char)q[i]); x[n] = 0; if (in(COMMON, x)) continue;
        for (int i = 0; i < 5; i++) { const int e = (int)strlen(ends[i]); if (n - e >= 4 && !strcmp(x + n - e, ends[i])) { x[n -= e] = 0; break; } } bool twice = false; for (int i = 0; i < wants_; i++) twice |= !strcmp(want_[i], x); if (!twice) { strcpy(want_[wants_], x); want_n[wants_++] = n; }
    }
}

static bool parts_first(const char *f, int a, int b, long left) {
    static struct { short f; int a, b, size; unsigned name; unsigned char n[24]; double v; bool in, old; } bit[8192]; long all_ = 0; static double rare[24]; static const char *with_[64]; const char *said = getenv("HANDS_HIS"); int n = 0, nf = 0, taken = 0, k_ = 0; if (!said || wordy || b - a < 40) return false; his_words(said); if (!wants_) return false; memset(held_, 0, sizeof held_); asked_for();
    for (int q = -1; q < nasks_ && nf < 64; q++) {
        const char *g = q < 0 ? f : asks_[q].f; int from = a, to = b; bool there = q >= 0 && asks_[q].a < 0; for (int i = 0; i < nf; i++) there |= !strcmp(with_[i], g); if (there) continue;
        if (q >= 0) { if (!load(&now, g) || wordy || now.lines <= 40 || now.n + 8L * now.lines <= left || now.n + now.n / 8 <= whole_to) continue; from = 1; to = now.lines; if (asks_[q].a && 10L * ((asks_[q].b < to ? asks_[q].b : to) - asks_[q].a + 1) < 9L * to) continue; }
        had(g);
        for (int l = from; l <= to && n < 8192;) {
            int e = l; const int d = indent(&now, l) <= 8 && defines(&now, l) ? closes(&now, l) : 0; if (d > l && d - l < 80) e = d; else if (d <= l) while (e < to && e - l < 11 && !(indent(&now, e + 1) <= 8 && defines(&now, e + 1))) e++; if (e > to) e = to;
            bit[n].f = (short)nf; bit[n].a = l; bit[n].b = e; bit[n].size = 0; bit[n].in = false; bit[n].old = had_it(l, e); bit[n].v = 0; memset(bit[n].n, 0, sizeof bit[n].n);
            for (int p = l; p <= e; p++) { const int w = width(&now, p); bit[n].size += (w > widest ? widest + 24 : w) + 8; const char *t = now.b + now.at[p], *z = t + w; for (const char *c = t; c < z; c++) { const int k = hit(c, now.b); if (k >= 0) { if (bit[n].n[k] < 255) bit[n].n[k]++; c += want_n[k] - 1; } } }
            for (int k = 0; k < wants_; k++) held_[k] += bit[n].n[k] > 0; bit[n].name = 0; if (indent(&now, l) <= 8 && defines(&now, l)) for (const char *c = name_; *c; c++) { const int k = hit(c, name_); if (k >= 0) bit[n].name |= 1u << k; } all_ += bit[n].size; n++; l = e + 1; }
        with_[nf++] = g; }
    if (nf > 1 || wordy || nasks_ > 0) { load(&now, f); } left *= nf; const long room = left; double best = 0; if (left < 900) return false;
    for (int k = 0; k < wants_; k++) rare[k] = log(1 + (n - held_[k] + .5) / (held_[k] + .5));
    for (int i = 0; i < n; i++) { for (int k = 0; k < wants_; k++) if (bit[i].n[k]) bit[i].v += rare[k] * (bit[i].n[k] * 2.2 / (bit[i].n[k] + 1.2 * (.25 + .75 * bit[i].size * n / all_)) + (bit[i].name >> k & 1 ? 2 : 0)); if (bit[i].old) bit[i].v = 0; if (bit[i].v > best) best = bit[i].v; } if (!(best > 0)) return false;
    for (;;) { int t = -1; for (int i = 0; i < n; i++) if (!bit[i].in && bit[i].v >= .35 * best && bit[i].size <= left && (t < 0 || bit[i].v > bit[t].v)) t = i; if (t < 0 || (room < 2500 && taken == 3)) break; bit[t].in = true; taken++; left -= bit[t].size; }
    if (!taken) return false; bool gap = false, any = false; bool old_ = false; for (int i = 0; i < n && !bit[i].f; i++) any |= bit[i].in, old_ |= bit[i].old; printf(any ? "%s: of lines %d-%d of %d the parts that hold words of his%s\n" : "", f, a, b, now.lines, old_ ? "; what stands above already is left out" : "");
    for (int i = 0, on = 0; i < n && !bit[i].f; i++) if (bit[i].in) { if (gap && on) printf("...\n"); show(&now, bit[i].a, bit[i].b); on = 1; gap = false; } else gap = true;
    static char was_[256]; was_[0] = 0; if (any) printf("(%s, not shown", f); else printf("(%s, %d lines, not shown", f, now.lines); for (int i = 0; i < n && !bit[i].f; i++) if (!bit[i].in && !bit[i].old && indent(&now, bit[i].a) <= 4 && defines(&now, bit[i].a) && strcmp(name_, "from") && strcmp(name_, was_)) { snprintf(was_, sizeof was_, "%s", name_); if (k_ > (nf > 3 ? 300 : 700)) { printf(" ..."); break; } k_ += printf("%s%s %d", k_ ? ", " : ": ", name_, bit[i].a); } printf(")\n"); return true;
}
static bool nearest(const char *his_) {
    struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0); int parts = 0; his_words(his_);
    if (wants_ < 2) return false; nfiles = 0; project(NULL, 0, NULL, ""); memset(held_, 0, sizeof held_); long all = 0;
    for (int f = 0; f < nfiles && f < 6000 && parts < (1 << 18) - 1; f++) {
        struct stat s; if (!(f & 15)) { clock_gettime(CLOCK_MONOTONIC, &t1); if (t1.tv_sec - t0.tv_sec + (t1.tv_nsec - t0.tv_nsec) / 1e9 > 2) break; }
        if (in(BARE, tail_of(files[f])) || strstr(files[f], ".min.js") || strstr(files[f], "package-lock") || lstat(files[f], &s) || !S_ISREG(s.st_mode) || s.st_size > 1500000 || away(files[f]) || !load(&now, files[f])) continue;
        const bool doc = wordy; unsigned char name[24] = {0}; for (const char *c = files[f]; *c; c++) { const int k = hit(c, files[f]); if (k >= 0) name[k]++; }
        for (int l = 1, a = 0; l <= now.lines; l++) {
            const char *t = now.b + now.at[l], *e = t + width(&now, l);
            if (!a || (doc ? !blank(&now, l) && (blank(&now, l - 1) || (e - t > 2 && t[1] == ' ' && strchr("-*#", *t)) || (isdigit((unsigned char)*t) && (t[1] == '.' || t[2] == '.'))) : l - a >= 60 || (l - a >= 3 && defines(&now, l)))) { a = l; part[parts].file = f; part[parts].a = l; part[parts].size = 0; memcpy(part[parts].n, name, sizeof name); if (++parts == 1 << 18) break; }
            part[parts - 1].b = l; part[parts - 1].size += (int)(e - t); for (const char *c = t; c < e; c++) { const int k = hit(c, now.b); if (k >= 0) { if (part[parts - 1].n[k] < 255) part[parts - 1].n[k]++; c += want_n[k] - 1; } }
        }
    }
    if (!parts) return false; for (int i = 0; i < parts; i++) { all += part[i].size; for (int k = 0; k < wants_; k++) held_[k] += part[i].n[k] > 0; }
    static double rare[24]; for (int k = 0; k < wants_; k++) rare[k] = log(1 + (parts - held_[k] + .5) / (held_[k] + .5)); struct { double v; int i; } top[2] = {{0, 0}}; const double mean = (double)all / parts + 1;
    for (int i = 0; i < parts; i++) {
        double v = 0; for (int k = 0; k < wants_; k++) if (part[i].n[k]) v += rare[k] * part[i].n[k] * 2.2 / (part[i].n[k] + 1.2 * (.4 + .6 * part[i].size / mean)); if (v <= top[1].v) continue;
        for (int k = 0; SIDE[k]; k++) if (strcasestr(files[part[i].file], SIDE[k])) { v *= .65; break; } if (v <= top[1].v) continue; const int j = v <= top[0].v; if (!j) top[1] = top[0]; top[j].v = v; top[j].i = i;
    }
    const typeof(part[0]) *q = &part[top[0].i]; if (top[0].v < 9 || top[0].v < 1.25 * top[1].v || q->size > 3500 || !load(&now, files[q->file])) return false;
    int own_ = 0; for (int k = 0; k < wants_; k++) { bool in_ = q->n[k] > 0; for (int j = 0; in_ && j < wants_; j++) in_ = j == k || !q->n[j] || strncmp(want_[j], want_[k], (size_t)want_n[k]); own_ += in_; } if (own_ < 4 && 2 * own_ < wants_) return false;
    const int b_ = q->b > q->a + 44 ? q->a + 44 : q->b; printf("(Nearest to his words here:)\n%s: lines %d-%d of %d\n", files[q->file], q->a, b_, now.lines); show(&now, q->a, b_); seen(&now, files[q->file]); return true;
}

enum { PLACES = 30 }; static struct { char kind, file[256], before[1200], after[1200]; int l; } place_[PLACES + 1]; static int places_, first_;
static void place(char kind, const char *file, int l, const char *b, int nb, const char *a, int na) {
    if (places_ > PLACES) return; if (nb >= 1200 || na >= 1200 || strlen(file) > 255 || memchr(b, 31, (size_t)nb)) { places_ = PLACES + 1; return; }
    place_[places_].kind = kind; place_[places_].l = l; strcpy(place_[places_].file, file); snprintf(place_[places_].before, 1200, "%.*s", nb, b); snprintf(place_[places_++].after, 1200, "%.*s", na, a);
}
static int listed(const char *file, const bool *fresh, int lines) {
    int n = 0; snprintf(path, sizeof path, "%s/swapped", state ? state : "."); FILE *z = fopen(path, "r"); static char l_[8192]; if (!z) return 0;
    while (fgets(l_, sizeof l_, z)) { char *q = l_; strsep(&q, "\x1f"); const char *kind = strsep(&q, "\x1f"); strsep(&q, "\x1f"); strsep(&q, "\x1f"); const char *f = strsep(&q, "\x1f"), *no = strsep(&q, "\x1f"); strsep(&q, "\x1f"); if (!q || *kind != 'r' || strcmp(f, file)) continue; q[strcspn(q, "\n")] = 0; const int l = atoi(no); n += l > 0 && l <= lines && fresh[l] && (size_t)width(&now, l) == strlen(q) && !memcmp(now.b + now.at[l], q, strlen(q)); } fclose(z); return n;
}

static bool nearly(int i, int j) {
    const char *x = body.b + body.at[i], *y = now.b + now.at[j]; int n = width(&body, i), m = width(&now, j), p = 0, s = 0; while (n && isspace((unsigned char)*x)) x++, n--; while (m && isspace((unsigned char)*y)) y++, m--;
    const int w = n < m ? n : m, l = n > m ? n : m; if (w < 8) return false; while (p < w && x[p] == y[p]) p++; while (s < w - p && x[n - 1 - s] == y[m - 1 - s]) s++; return 5 * (p + s) >= 4 * l;
}

static bool keeps(int a, int b) { if (b - a > 3) return false; for (int l = a; l <= b; l++) { bool in_ = false; for (int k = 1; k <= body.lines && !in_; k++) in_ = blank(&now, l) ? blank(&body, k) : same(&body, k, &now, l); if (!in_) return false; } return true; }

static bool form_of(int i, int j) { return same(&body, i, &now, j) || nearly(i, j) || (!blank(&now, j) && meets(j, i)); }
static bool placed(void) {
    int l = 1, e = body.lines, i0 = 0, i1 = 0, gone = 0, fresh = 0; while (l < e && blank(&body, l)) l++; while (e > l && blank(&body, e)) e--; first = last = 0;
    for (int i = l; i <= e; i++) {
        if (letters(&body, i) < 5) continue; int at = 0, many = 0; for (int j = 1; j <= now.lines && many < 2; j++) if (same(&body, i, &now, j)) at = j, many++; if (many != 1) continue;
        if (i1 && (at <= last || at - last > 2 * (i - i1) + 12)) return false; if (!i0) i0 = i, first = at; i1 = i; last = at; }
    if (!i0) return false; const int a_ = first, b_ = last, over_ = i0 - l, under = e - i1; bool all = a_ > over_; int x, y;
    for (int k = 1; k <= over_ && all; k++) all = form_of(i0 - k, a_ - k);
    if (all) first = a_ - over_; else { for (x = i0 - 1; x > l && blank(&body, x); x--) {} for (y = a_ - 1; y > 1 && blank(&now, y); y--) {} if (y > 0 && form_of(x, y)) return false; }
    all = b_ + under <= now.lines; for (int k = 1; k <= under && all; k++) all = form_of(i1 + k, b_ + k);
    if (all) last = b_ + under;
    else if (defines(&body, l)) { if (i0 != l || !defines(&now, a_)) return false; int z = closes(&now, a_); while (z > a_ && blank(&now, z)) z--; if (z <= b_ || !same(&body, e, &now, z)) return false; last = z; }
    else { for (x = i1 + 1; x < e && blank(&body, x); x++) {} for (y = b_ + 1; y < now.lines && blank(&now, y); y++) {} if (y <= now.lines && form_of(x, y)) return false; }
    for (int j = first; j <= last; j++) { bool in_ = blank(&now, j); for (int i = l; i <= e && !in_; i++) in_ = same(&body, i, &now, j); gone += !in_; }
    for (int i = l; i <= e; i++) { bool in_ = blank(&body, i); for (int j = first; j <= last && !in_; j++) in_ = same(&body, i, &now, j); fresh += !in_; }
    return gone <= fresh;
}
int main(int argc, char **argv) {
    setrlimit(RLIMIT_CPU, &(struct rlimit){120, 120});
    const char *me = strrchr(argv[0], '/'); me = me ? me + 1 : argv[0]; if (getenv("HANDS_AT") && (!strcmp(me, "changed") || !strcmp(me, "finish") || !strcmp(me, "undo")) && chdir(getenv("HANDS_AT"))) {}
    if (!strcmp(me, "hands") && argc > 1) { me = argv[1]; argv++; argc--; }
    state = getenv("HANDS"); run = getenv("HANDS_RUN") ? atoi(getenv("HANDS_RUN")) : 1 << 20; his = getenv("HANDS_ASK") ? atoi(getenv("HANDS_ASK")) : run; if (!strcmp(me, "rm") || !strcmp(me, "mv")) return put_away(*me == 'm', argc, argv); setvbuf(stdout, NULL, _IOFBF, 1 << 16);
    int a = 0, b = 0; struct stat st; const char *own = getenv("HANDS_OUT"); if (own && !fstat(1, &st) && st.st_ino == strtoull(own, NULL, 10)) { ours = true; atexit(shut); const char *w = NULL; for (const char *z = getenv("HANDS_SCRIPT"); !strcmp(me, "read") && z && (z = strstr(z, "finish")); z += 6) w = z; if (strcmp(me, "old") && !(w && strcasestr(w, "above"))) putchar(1); }
    widest = !strcmp(me, "read") ? 10 * WIDE : !strcmp(me, "changed") || !strcmp(me, "edit") || !strcmp(me, "insert") ? 4 * WIDE : WIDE;
    if (!strcmp(me, "read")) {
        if (argc < 2) die("read: which file? read FILE [NAME | 12-40] ..."); if (ours && twice_(argc, argv)) return 0;
        for (int i = 1; i < argc;) {
            const char *f = argv[i++]; bool any = false;
            if (!stat(f, &st) && S_ISDIR(st.st_mode)) { fflush(stdout); execl("/bin/ls", "ls", "-lap", f, (char *)0); }
            const bool doc = paper(f, true) || !load(&now, f); if (doc && !says(f)) die("%s: %s", f, !strncmp(f, "http", 4) ? "not reached, or no text in it (a page that a program builds in the browser)" : access(f, F_OK) ? "there is no such file" : "it is no text");
            if (doc) {
                const bool part = i < argc && numbers(argv[i], &a, &b); if (part) i++; else a = b = 1; if (a > now.lines) die("%s has only %d lines", f, now.lines); if (b > now.lines) b = now.lines; const bool piped = !ours && getenv("HANDS_OUT"); while (!part && b < now.lines && (piped || now.at[b + 2] < WHOLE_BYTES / 2)) b++;
                if (!piped) printf(b < now.lines ? "%s, its text: lines %d-%d of %d (read FILE %d-%d goes on, read FILE | rg -M400 --max-columns-preview WORD looks through all of it)\n" : "%s, its text: lines %d-%d (end of file)\n", f, a, b, now.lines, b + 1, 2 * b - a + 1); fwrite(now.b + now.at[a], 1, (size_t)(now.at[b + 1] - now.at[a]), stdout); if (now.b[now.at[b + 1] - 1] != '\n') putchar('\n'); continue;
            }
            while (i < argc && (numbers(argv[i], &a, &b) || access(argv[i], F_OK))) {
                any = true;
                if (numbers(argv[i], &a, &b)) { if (a > now.lines) die("%s has only %d lines", f, now.lines); if (b > now.lines) b = now.lines; }
                else if (wordy ? section(argv[i]) : span(&now, argv[i])) { a = first; b = last; }
                else { printf(wordy ? "%s has no heading with %s. " : "%s defines no %s. What it defines:\n", f, argv[i]); any = false; i++; goto outline; }
                show_room(f, a, b); i++;
            }
            if (any) { counted(f, true); seen(&now, f); continue; }
            if (as_is(f, &now)) { if (now.lines && nprinted < 8192) printed[nprinted][0] = 1, printed[nprinted++][1] = now.lines; seen(&now, f); continue; }
            if (now.lines <= WHOLE_LINES && now.n <= WHOLE_BYTES) { show_room(f, 1, now.lines); seen(&now, f); continue; }
            if (wordy) contents(f); else if (ours && getenv("HANDS_ROOM") && level(atol(getenv("HANDS_ROOM")) - 300) < 2500) show_room(f, 1, now.lines); else outline(f, true); seen(&now, f); continue;
        outline:;
            if (wordy) contents(f); else outline(f, false);
            seen(&now, f);
        }
        return 0;
    }
    const bool others = !strcmp(me, "others");
    if (!strcmp(me, "changed") || others) {
        static char done[512][256]; static unsigned short tab[2050][2050]; static bool fresh[MOST_LINES + 2]; static int gone[MOST_LINES + 2], stood[MOST_LINES + 2], went[MOST_LINES + 2]; int nd = 0; FILE *f = NULL;
        if (others) { run++; snprintf(path, sizeof path, "%s/v", state ? state : "."); DIR *dir = opendir(path); for (struct dirent *e; dir && nd < 512 && (e = readdir(dir));) { const size_t n = strlen(e->d_name); if (n < 4 || strcmp(e->d_name + n - 3, ".at")) continue; snprintf(path, sizeof path, "%s/v/%s", state, e->d_name); if ((f = fopen(path, "r"))) { if (!fgets(done[nd], 256, f)) done[nd][0] = 0; done[nd][strcspn(done[nd], "\n")] = 0; fclose(f); if (done[nd][0]) nd++; } } if (dir) closedir(dir); f = NULL; }
        else { over(); snprintf(path, sizeof path, "%s/log", state ? state : "."); f = fopen(path, "r"); if (!f) return 0; }
        if (f) fseek(f, getenv("HANDS_FROM") ? atol(getenv("HANDS_FROM")) : 0, SEEK_SET);
        while (f && fgets(line, sizeof line, f)) if (line[0] == '@') { char *p = line + 2; strtol(p, &p, 10); strtol(p, &p, 10); while (*p == ' ') p++; p[strcspn(p, "\n")] = 0; bool twice = false; for (int i = 0; i < nd; i++) twice = twice || !strcmp(done[i], p); if (!twice && nd < 512 && strlen(p) < 256) strcpy(done[nd++], p); }
        if (f) fclose(f); if (others) run--;
        for (int d = 0; d < nd; d++) {
            if (others) run++; versions(done[d], 0); if (others) run--;
            if (!load(&now, done[d])) { printf("%s is gone.\n", done[d]); if (others) { char z[4096]; snprintf(z, sizeof z, "%s/v/%sat", state, kept(done[d], -1)); unlink(z); } continue; } if (others && nruns && load(&old, kept(done[d], runs[0])) && old.n == now.n && !memcmp(old.b, now.b, (size_t)now.n)) continue; if (!nruns || !load(&old, kept(done[d], runs[0]))) { printf("%s: %d lines, new.\n", done[d], now.lines); seen(&now, done[d]); continue; }
            int lo = 0, x = old.lines, y = now.lines; while (lo < x && lo < y && same(&old, lo + 1, &now, lo + 1)) lo++; while (x > lo && y > lo && same(&old, x, &now, y)) x--, y--; memset(fresh, 0, sizeof fresh); memset(gone, 0, sizeof gone); memset(stood, 0, sizeof stood); for (int k = 1; y + k <= now.lines; k++) stood[y + k] = x + k;
            const int m = x - lo, n = y - lo; if (m > 2048 || n > 2048) { for (int j = lo + 1; j <= y; j++) fresh[j] = true; gone[lo] = m; went[lo] = lo + 1; }
            else { for (int i = m; i >= 0; i--) for (int j = n; j >= 0; j--) tab[i][j] = i == m || j == n ? 0 : same(&old, lo + 1 + i, &now, lo + 1 + j) ? tab[i + 1][j + 1] + 1 : tab[i + 1][j] > tab[i][j + 1] ? tab[i + 1][j] : tab[i][j + 1];
                for (int i = 0, j = 0; i < m || j < n;) if (i < m && j < n && same(&old, lo + 1 + i, &now, lo + 1 + j)) stood[lo + 1 + j] = lo + 1 + i, i++, j++; else if (j < n && (i == m || tab[i][j + 1] >= tab[i + 1][j])) fresh[lo + 1 + j++] = true; else { if (!gone[lo + j]++) went[lo + j] = lo + 1 + i; i++; } }
            int new_ = 0; for (int l = 1; l <= now.lines; l++) new_ += fresh[l]; const bool bare = (!others && new_ && listed(done[d], fresh, now.lines) == new_) || (!others && argc > 1 && !strcmp(argv[1], "0") && getenv("HANDS_TRIED")); int till = 0;
            if (!bare) printf("%s reads now, where it has changed:\n", done[d]);
            for (int l = 0; !bare && l <= now.lines; l++) if (fresh[l] || gone[l]) {
                int e = l; for (int q = l + 1, still = 0; q <= now.lines && still < 5; q++) if (fresh[q] || gone[q]) e = q, still = 0; else still++;
                a = l - 2 > till ? l - 2 : till + 1; b = e + 2; if (till && a > till + 1) printf("...\n"); if (b - a > 44) { show(&now, a, a + 9); printf("... (%d lines)\n", b - a - 19); show(&now, b - 9, b); } else show(&now, a, b); till = b;
                int many_ = 0; for (int q = l; !others && q <= e; q++) for (int g = 0; g < gone[q]; g++) { const int at_ = old.at[went[q] + g]; int len = old.at[went[q] + g + 1] - at_; while (len && isspace((unsigned char)old.b[at_ + len - 1])) len--; if (len && many_++ < 8) printf("gone from here: %.*s%s\n", len > 200 ? 200 : len, old.b + at_, len > 200 ? " ..." : ""); } if (many_ > 8) printf("gone from here: %d more lines\n", many_ - 8);
                l = e; }

            bool any = false; for (int l = 1; l <= now.lines; l++) if (stood[l] && stood[l] != l) { int e = l; while (e < now.lines && stood[e + 1] == stood[e] + 1) e++; if (e - l > 3) { if (!any && bare) printf("%s ", done[d]); printf(any ? ", %d-%d at %d-%d" : "(what stood at %d-%d stands at %d-%d", stood[l], stood[e], l, e); any = true; if (nprinted < 8192) printed[nprinted][0] = l, printed[nprinted++][1] = e; } l = e; } if (any) printf(" now)\n");
            seen(&now, done[d]);
        }
        if (others) hold(); return 0;
    }
    if (!strcmp(me, "left")) { left(); return 0; }
    if (!strcmp(me, "old")) {
        if (argc < 3 || !load(&now, argv[1])) return 1; run++; if (numbers(argv[2], &a, &b)) meant(argv[1], a, b, false); else if (!span(&now, argv[2])) return 1; fwrite(now.b + now.at[first], 1, (size_t)(now.at[last + 1] - now.at[first]), stdout); return 0;
    }
    if (!strcmp(me, "search")) { looks = true;
        const char *q = NULL, *globs[8]; int ng = 0, nplace = 0, before = 0, after = 0, hits = 0, held = 0, files_hit = 0, flags = REG_EXTENDED | REG_NEWLINE; bool whole = false, fixed = false; static char *places[64]; regex_t re;
        for (int i = 1; i < argc; i++) {
            const char *v = argv[i];
            if (v[0] == '-' && v[1] && (!q || access(v, F_OK))) {
                if (!strcmp(v, "--")) continue;
                if (!strncmp(v, "--include=", 10) || !strncmp(v, "--glob=", 7)) { if (ng < 8) globs[ng++] = strchr(v, '=') + 1; continue; }
                if (v[1] == '-') continue;
                if (strchr("ABC", v[1])) { const int n = v[2] ? atoi(v + 2) : i + 1 < argc ? atoi(argv[++i]) : 0; if (v[1] != 'A') before = n; if (v[1] != 'B') after = n; continue; }
                if ((v[1] == 'g' || v[1] == 't') && !v[2] && i + 1 < argc) { static char g[8][64]; if (ng < 8) { snprintf(g[ng], sizeof g[ng], v[1] == 'g' ? "%s" : "*.%s", argv[i + 1]); globs[ng] = g[ng]; ng++; } i++; continue; }
                if (strchr(v, 'i')) flags |= REG_ICASE; if (strchr(v, 'w')) whole = true; if (strchr(v, 'F')) fixed = true; if (v[strlen(v) - 1] == 'e' && i + 1 < argc) q = argv[++i]; continue;
            }
            if (!q) q = v; else if (nplace < 64) places[nplace++] = argv[i];
        }
        if (!q) die("search: for what? search TEXT [PATH]");
        bool alone = false, none = false; { int k = 0; for (int i = 0; i < nplace; i++) if (stat(places[i], &st)) fprintf(stderr, "search: %s is not there\n", places[i]); else { alone = alone || S_ISREG(st.st_mode); places[k++] = places[i]; } none = nplace && !k; nplace = k; }
        { const bool bre = strstr(q, "\\(") && strstr(q, "\\)") && strstr(q, "\\|"); int k = 0;
            for (const char *p = q; *p && k < (int)sizeof cmd - 24; p++) { if (*p != '\\' || !p[1]) { if (bre && strchr("()+?{}|", *p)) cmd[k++] = '\\'; cmd[k++] = *p; continue; } const char c = *++p; if (c == '|' || (bre && strchr("()+?{}", c))) cmd[k++] = c; else if (strchr("bdsw", c)) k += sprintf(cmd + k, "%s", c == 'b' ? p == q + 1 ? "[[:<:]]" : "[[:>:]]" : c == 'd' ? "[0-9]" : c == 's' ? "[[:space:]]" : "[A-Za-z0-9_]"); else { cmd[k++] = '\\'; cmd[k++] = c; } } cmd[k] = 0; }
        if (fixed || regcomp(&re, cmd, flags)) fixed = true;
        const bool plain_ = fixed; for (int turn = 0; turn < 4 && !hits && !none; turn++) {
            if (turn % 2 ? plain_ : false) continue; if (turn > 1 && (!nplace || !by_git)) break; fixed = plain_ || turn % 2; nfiles = 0;
            if (alone || turn > 1) { for (int i = 0; i < nplace; i++) walk(places[i], 0); if (turn > 1) by_git = nplace > 0; } else { char how[16]; snprintf(how, sizeof how, "%s%s%s", fixed ? "-F" : "-E", flags & REG_ICASE ? " -i" : "", whole ? " -w" : ""); wide = true; project(places, nplace, fixed ? q : cmd, how); }
            for (int f = 0; f < nfiles; f++) { if (begun && time(NULL) - begun > 12) { tired = true; break; }
                bool ok = !ng; for (int g = 0; g < ng; g++) { const char *base = strrchr(files[f], '/'); if (globs[g][0] == '!') { ok = !fnmatch(globs[g] + 1, base ? base + 1 : files[f], 0) ? false : true; continue; } ok = ok || !fnmatch(globs[g], files[f], 0) || !fnmatch(globs[g], base ? base + 1 : files[f], 0); } if (!ok || away(files[f]) || !load(&now, files[f])) continue;
                int block_ = -1, till = 0, here = 0; regmatch_t m; static int spot[1 << 18][3];
                for (int p = 0; p < now.n;) {
                    int at; if (fixed) { const char *z = flags & REG_ICASE ? strcasestr(now.b + p, q) : strstr(now.b + p, q); if (!z) break; at = (int)(z - now.b); } else { m.rm_so = p; m.rm_eo = now.n; if (regexec(&re, now.b, 1, &m, REG_STARTEND | (p && now.b[p - 1] != '\n' ? REG_NOTBOL : 0)) || m.rm_so >= now.n) break; at = (int)m.rm_so; }
                    const int len = fixed ? (int)strlen(q) : (int)(m.rm_eo - m.rm_so);
                    if (whole && ((at && ident((unsigned char)now.b[at - 1])) || ident((unsigned char)now.b[at + len]))) { p = at + 1; continue; }
                    int lo = 1, hi = now.lines; while (lo < hi) { const int mid = (lo + hi + 1) / 2; if (now.at[mid] <= at) lo = mid; else hi = mid - 1; }
                    p = now.at[lo + 1]; if (p <= at) p = at + 1; hits++; if (here < 1 << 18) { spot[here][0] = lo; spot[here][1] = at; spot[here++][2] = len; }
                }
                static const char *const papers[] = {".md", ".txt", ".rst", ".adoc", ".org", ".tex", NULL}; says_ = in(papers, tail_of(files[f])); whole_ = here <= 8; beside = says_ && nfiles <= 4 && here <= 4 ? 700 : 200;
                for (int k = 0; k < here && held < HITS; k++) {
                    if (here > 25 && k == 9) { printf("... %d more between, in %s\n", here - 21, files[f]); k = here - 12; block_ = -1; }
                    const int lo = spot[k][0], at = spot[k][1], len = spot[k][2]; if (!files_hit++ || !k) block_ = -1; held++;
                    const int d = around(&now, lo); if (d != block_) { if (d) { const int e = closes(&now, d); defines(&now, d); printf("%s, in %s (lines %d-%d):\n", files[f], name_, d, e); } else printf("%s:\n", files[f]); block_ = d; till = 0; }
                    wordy = false; if (!before && !after && width(&now, lo) > WIDE) { if (lo > till) glimpse(lo, at, len); till = lo > till ? lo : till; continue; } a = lo - before > till ? lo - before : till + 1; b = lo + after; show(&now, a, b); till = b > till ? b : till;
                }
                if (here) seen(&now, files[f]);
            }
        }
        if (hits > held) printf("(%d lines in all, %d shown)\n", hits, held); if (hits && tired) printf("(Not every file was looked at, there are too many: name a directory.)\n"); if (!hits) { if (by_git && !alone && !none) { nfiles = 0; project(places, nplace, NULL, ""); } printf("No matches for %s in %d files.%s\n", q, nfiles, nfiles >= FILES || tired ? " There are more files than were looked at: name a directory." : by_git ? " What git ignores and repositories inside this one were not looked at: name their directory to search it." : ""); }
        fflush(stdout); return hits ? 0 : 1; }
    if (!strcmp(me, "write")) {
        if (argc < 2) die("write: nothing was written, no file is named: write FILE <<'EOF'"); const char *f = argv[1]; load(&body, NULL); if (!load(&now, f)) now.n = now.lines = 0;
        dirs(f);
        memcpy(out, body.b, (size_t)body.n); outn = body.n; versions(f, 0); if (!nruns && now.n) keep(&now, f, run - 1); record(f, now.b, now.n, body.b, body.n, 1); put(f); load(&two, f); seen(&two, f); printf("%s: %d lines written\n", f, two.lines); return 0;
    }
    if (!strcmp(me, "edit") || !strcmp(me, "insert")) {
        const bool bare_ = argc < 3, put_in = me[0] == 'i' && !bare_; if (argc < 2) die("%s: nothing was changed. It takes the file and the lines: edit FILE 12-14 <<'EOF', insert FILE 12 <<'EOF'", me); const char *f = argv[1], *w = bare_ ? "" : argv[2];
        if (!load(&now, f)) die("%s: %s", f, access(f, F_OK) ? "there is no such file; write FILE makes one" : "it is no text, or larger than 134 MB: take a program for it"); load(&body, NULL); if (argc > 3 && numbers(w, &a, &b) && isdigit((unsigned char)argv[3][0])) b = atoi(argv[3]);
        if (put_in && !body.n) die("insert: there is no text to put in; nothing was changed");
        if (put_in) {
            int l = 1, e = body.lines, sum = 0; while (l < e && blank(&body, l)) l++; while (e > l && blank(&body, e)) e--; for (int i = l; i <= e; i++) sum += letters(&body, i);
            if (e - l >= 3 && sum >= 80) for (int i = 1; i + e - l <= now.lines; i++) if (same(&body, l, &now, i)) { int k = 1; while (k <= e - l && same(&body, l + k, &now, i + k)) k++; if (k > e - l) { printf("%s: these %d lines stand there already, at %d-%d: not put in a second time\n", f, e - l + 1, i, i + e - l); return 0; } } }
        if (bare_) {
            bool ok = body.n && placed(); for (int i = first; ok && *me == 'i' && i <= last; i++) { bool in_ = blank(&now, i); for (int k = 1; k <= body.lines && !in_; k++) in_ = same(&body, k, &now, i); ok = in_; }
            if (!ok) { printf("Nothing is changed yet in %s: which lines does the text take the place of? These are its lines:\n", f); show_room(f, 1, now.lines); seen(&now, f); counted(f, true); fflush(stdout); die("give it again with their numbers: edit %s 12-14 <<'EOF' for the lines it replaces, insert %s 12 <<'EOF' for new lines behind line 12", f, f); }
            printf(first == last ? "%s: no lines were named; the text belongs to line %d\n" : "%s: no lines were named; the text belongs to lines %d-%d\n", f, first, last); }
        bool named = false; if (bare_) { a = first; b = last; } else if (put_in && !strcmp(w, "end")) { first = now.lines + 1; last = now.lines; named = true; } else if (put_in && !strcmp(w, "0")) { first = 1; last = 0; }
        else if (a || numbers(w, &a, &b)) { if (a < 1) die("lines are counted from 1");
            if (state && !put_in && body.n && retry_edit(f, a, b)) { printf("%s: that edit is already in the file, nothing has changed\n", f); return 0; }
            if (prose(f, &now) && !(a == 1 && (b == 1 || b >= now.lines)) && !(put_in && a >= now.lines) && !counted(f, false) && !(!put_in && body.lines && b <= now.lines && ((meets(a, 1) && meets(b, body.lines)) || keeps(a, b)))) { printf("Nothing is changed yet: %s had been shown without its line numbers. These are they:\n", f); show(&now, 1, now.lines); seen(&now, f); counted(f, true); fflush(stdout); die("give the edit again, with these numbers"); } meant(f, a, b, !put_in && body.n > 0); if (put_in) { first = last + 1; last = first - 1; } }
        else {
            if (!span(&now, w)) { printf("%s defines no %s; nothing was changed. What it defines:\n", f, w); outline(f, false); fflush(stdout); die("edit: the lines are needed, such as 4-7, or a name of the file"); }
            named = true; int l = 1; while (l < body.lines && blank(&body, l)) l++; int head = first; while (now.b[now.at[head] + strspn(now.b + now.at[head], " \t")] == '@' && head < last) head++;
            const int by = body.lines ? indent(&now, head) - indent(&body, l) : 0;
            if (by > 0) { outn = 0; for (int i = 1; i <= body.lines; i++) { if (!blank(&body, i)) { memset(out + outn, ' ', (size_t)by); outn += by; } memcpy(out + outn, body.b + body.at[i], (size_t)(body.at[i + 1] - body.at[i])); outn += body.at[i + 1] - body.at[i]; } memcpy(body.b, out, (size_t)outn); body.n = outn; body.b[outn] = 0; }
            if (put_in) { first = last + 1; last = first - 1; }
        }
        if (put_in && !named && a > 0 && first > 1 && first <= now.lines && kind_of(f) != 1) {
            const int head = first - 1; int n1 = first, l = 1, e = body.lines, k = head - 1, gap = 0, w_ = width(&now, head); const char *o_ = now.b + now.at[head]; while (n1 <= now.lines && blank(&now, n1)) n1++; while (l < body.lines && blank(&body, l)) l++; while (e > 1 && blank(&body, e)) e--; while (w_ && isspace((unsigned char)o_[w_ - 1])) w_--;
            if (w_ && strchr(":{([", o_[w_ - 1]) && n1 <= now.lines && indent(&now, n1) > indent(&now, head) && !blank(&body, l) && indent(&body, l) <= indent(&now, head) && !strchr("})]", body.b[body.at[l] + (int)strspn(body.b + body.at[l], " \t")])) {
                for (; k >= 1 && !blank(&now, k) && indent(&now, k) == indent(&now, head); k--) { const char *s_ = now.b + now.at[k] + strspn(now.b + now.at[k], " \t"); if (*s_ != '@' && *s_ != '#' && *s_ != '*' && strncmp(s_, "//", 2) && strncmp(s_, "/*", 2)) break; }
                while (k - gap >= 1 && blank(&now, k - gap)) gap++; if (e == body.lines && defines(&body, l)) { for (int i = 0; i < (gap > 2 ? 2 : gap ? gap : 1); i++) body.b[body.n++] = '\n'; body.b[body.n] = 0; index_(&body); }
                first = k + 1; last = k; printf("%s: line %d and what stands in it stay together, so the new lines go in front of it\n", f, head); }
        }
        if (put_in && !named && a > 0 && first > 1 && first <= now.lines && defines(&now, first)) {
            int l = 1, e = body.lines, k = first - 1, gap = 0; while (l < body.lines && blank(&body, l)) l++; while (e > 1 && blank(&body, e)) e--; const char *s;
            #define MARK(p) (s = (p) + strspn(p, " \t"), (*s == '@' && isalpha((unsigned char)s[1])) || !strncmp(s, "#[", 2))
            while (k >= 1 && MARK(now.b + now.at[k])) k--;
            if (k < first - 1 && !MARK(body.b + body.at[e]) && defines(&body, l) && indent(&body, l) == indent(&now, k + 1)) {
                while (k - gap >= 1 && blank(&now, k - gap)) gap++; if (e == body.lines) for (int i = 0; i < (gap > 2 ? 2 : gap ? gap : 1); i++) body.b[body.n++] = '\n'; body.b[body.n] = 0; index_(&body);
                printf("%s: line %d belongs to line %d behind it: the text stands in front of line %d\n", f, k + 1, first, k + 1); first = k + 1; last = k; }
        }
        bool alike = false; if (!put_in && a > 1 && !named && first <= now.lines) { const char *o = now.b + now.at[first]; char *e; const size_t w = strcspn(o, " \n"); alike = isdigit((unsigned char)*body.b) && strtol(body.b, &e, 10) == a && *e == ' ' && !isdigit((unsigned char)*o) && w && !strncmp(e + 1, o, w) && strchr(" \n", e[1 + w]); }
        if (!put_in && a > 0 && !named && body.lines && (!prose(f, &now) || counted(f, false) || alike)) {
            char *e; int l = 1; outn = 0; for (; l <= body.lines; l++) { const char *s = body.b + body.at[l]; if (!isdigit((unsigned char)*s) || strtol(s, &e, 10) != a + l - 1 || (*e != ' ' && *e != '\n')) break; s = e + (*e == ' '); const int k = (int)(body.b + body.at[l + 1] - s); memcpy(out + outn, s, (size_t)k); outn += k; }
            const char *s = now.b + now.at[first]; const bool numbered = first <= now.lines && isdigit((unsigned char)*s) && strtol(s, &e, 10) == a && *e == ' ';
            if (l > body.lines && !numbered) { printf("(The numbers in front of the lines are those of read and do not stand in %s: they were left out. A command such as awk puts real ones in.)\n", f); memcpy(body.b, out, (size_t)outn); body.b[outn] = 0; body.n = outn; index_(&body); } }
        if (put_in && body.lines && first > 1 && first - 1 <= now.lines) {
            char *e; int l = 1, up = first - 1; outn = 0; for (; l <= body.lines; l++) { const char *s = body.b + body.at[l]; if (!isdigit((unsigned char)*s) || strtol(s, &e, 10) != first + l - 1 || *e != ' ') break; s = e + 1; const int k = (int)(body.b + body.at[l + 1] - s); memcpy(out + outn, s, (size_t)k); outn += k; }
            out[outn] = 0; while (up > 1 && blank(&now, up)) up--; const char *o = now.b + now.at[up]; const bool numbered = isdigit((unsigned char)*o) && strtol(o, &e, 10) == up && *e == ' ';
            if (l > body.lines && !numbered && (body.lines > 1 || (!prose(f, &now) && form(out) == form(o) && form(body.b) != form(o)))) { printf("(The numbers in front of the lines are those of read and do not stand in %s: they were left out. A command such as awk puts real ones in.)\n", f); memcpy(body.b, out, (size_t)outn); body.b[outn] = 0; body.n = outn; index_(&body); } }
        if (!put_in && !named && body.lines && last - first >= 9 && 3 * body.lines <= last - first + 1) {
            int l = 1, e = body.lines, k = 0, z = 0, many = 0; while (l < e && blank(&body, l)) l++; while (e > l && blank(&body, e)) e--; for (int i = first; i <= last; i++) if (same(&body, l, &now, i) && letters(&now, i) >= 6) { k = i; many++; } if (!many) for (int i = first; i <= last; i++) if (nearly(l, i)) { k = i; many++; }
            if (many == 1 && k > first) { z = k; for (int i = k; i <= last; i++) if (e > l && same(&body, e, &now, i) && letters(&now, i) >= 6) z = i; if (z == k) printf("%s: the new text is nearly line %d alone and not the %d lines %d-%d: only line %d was replaced\n", f, k, last - first + 1, first, last, k); else printf("%s: the new text is nearly the lines %d-%d and not the %d lines %d-%d: only those were replaced\n", f, k, z, last - first + 1, first, last); first = k; last = z; } }
        if (!put_in && !named && body.lines > 2 && first < last && defines(&now, first)) {
            int l = 1, e = body.lines; while (l < e && blank(&body, l)) l++; while (e > l && blank(&body, e)) e--; int z = closes(&now, first); while (z > first && blank(&now, z)) z--;
            if (z > last && e - l > 1 && same(&body, l, &now, first) && same(&body, e, &now, z) && defines(&now, first)) { printf("%s: the new text is the whole of %s, which stands at %d-%d now: all of it was replaced\n", f, name_, first, z); last = z; } }
        if (!put_in && body.lines && kind_of(f) != 1) {
            const int kept_ = body.lines > 1 && same(&body, body.lines, &now, last) ? letters(&now, last) : -1, led_ = body.lines > 1 && same(&body, 1, &now, first) ? letters(&now, first) : -1;
            int k = body.lines; for (; k > 0; k--) { bool all = last + k <= now.lines, says = false; int sum = 0; for (int i = 0; i < k && all; i++) { all = same(&body, body.lines - k + 1 + i, &now, last + 1 + i); const int c = letters(&now, last + 1 + i); says = says || c >= 6; sum += c; } if (all && (says || (led_ >= 0 && (led_ + sum >= 6 || body.lines > k + 1)))) break; } last += k;
            k = body.lines - (k ? k : 0); for (; k > 0; k--) { bool all = first - k >= 1, says = false; int sum = 0; for (int i = 0; i < k && all; i++) { all = same(&body, 1 + i, &now, first - k + i); const int c = letters(&now, first - k + i); says = says || c >= 6; sum += c; } if (all && (says || (kept_ >= 0 && (kept_ + sum >= 6 || body.lines > k + 1)))) break; } first -= k;
        }
        if (!put_in && body.n && first < last && !named)
            for (int j = last; j > first; j--) { const char *s = now.b + now.at[j]; const int n = width(&now, j); if (!n || (int)strspn(s, " \t})];,") < n || (int)strcspn(s, "})]") >= n || (j == last && parses(tail_of(f), last) != 0)) break;
                if (parses(tail_of(f), j - 1) == 1) { if (j < last) printf("%s: lines %d-%d only close what stands above them, and the new text does not: they stay\n", f, j, last); else printf("%s: line %d only closes what stands above it, and the new text does not: it stays\n", f, j); last = j - 1; break; } }
        int beside_ = 0; if (!put_in && !named && !bare_ && first == last && first <= now.lines && body.lines && kind_of(f) != 1) {
            int l = 1, e = body.lines; while (l < e && blank(&body, l)) l++; bool there = false, brings = true;
            for (int i = l; i <= e; i++) { there = there || same(&body, i, &now, first); brings = brings && (blank(&body, i) || brings_in(&body, i)); }
            if (closing(&now, first) && !left_open() && !blank(&body, l)) { beside_ = first; if (indent(&body, l) > indent(&now, first)) last = first - 1; else { first++; last = first - 1; } printf("%s: line %d only closes what stands above it, and the new text does not: it stays\n", f, beside_); }
            else if (!there && brings && brings_in(&now, first) && !blank(&body, l) && wanted_still(first)) { beside_ = first; last = first - 1; printf("%s: line %d brings in what the file still needs: it stays, behind the new text\n", f, beside_); }
        }
        bool apart = strcmp(w, "end") != 0 || (!strcmp(tail_of(f), ".md") && !strchr("-*+|>0123456789", body.b[0])); for (int l = 1, k = 0; !apart && l <= body.lines && k < 4; l++) if (!blank(&body, l)) { apart = defines(&body, l); k++; }     if (put_in && named && apart && first > 1 && !blank(&now, first - 1) && body.b[0] != '\n') { const int k = !strcmp(tail_of(f), ".py") && body.b[0] != ' ' ? 2 : 1; memmove(body.b + k, body.b, (size_t)body.n + 1); memset(body.b, '\n', (size_t)k); body.n += k; }
        if (!put_in && !beside_ && body.n == now.at[last + 1] - now.at[first] && !memcmp(body.b, now.b + now.at[first], (size_t)body.n)) { printf("%s: lines %d-%d stand like this already, nothing has changed\n", f, first, last); return 0; }
        if (put_in || beside_) snprintf(line, sizeof line, beside_ == first ? "put in in front of line %d" : "put in behind line %d", beside_ == first ? first : first - 1); else if (first == last) snprintf(line, sizeof line, body.n ? "line %d replaced" : "line %d deleted", first); else snprintf(line, sizeof line, body.n ? "lines %d-%d replaced" : "lines %d-%d deleted", first, last);
        splice(f, first, last, body.b, body.n, line);
        if (state && !bare_ && !put_in && !named && !beside_ && body.n && retry_text(&two, first)) {
            const int e[] = {a, b, first, body.lines, run};
            FILE *p = fopen(side(f, 'e'), "wb"); if (p) { fwrite(e, sizeof e, 1, p); fclose(p); }
        }
        return 0;
    }
    if (!strcmp(me, "replace")) {
        if (argc < 3) die("replace: nothing was changed. It takes the old words, the new ones and the files: replace OLD NEW FILE..."); const char *was = argv[1], *is = argv[2]; const size_t nw = strlen(was), ni = strlen(is); int hits = 0, shown = 0; if (!nw) die("replace: OLD is empty"); const bool named_ = argc > 3 && strchr(argv[3], ':'); places_ = first_ = 0;
        if (state) { snprintf(path, sizeof path, "%s/swapped", state); FILE *z = fopen(path, "r"); if (z) { while (fgets(line, sizeof line, z)) first_ += strchr(line, '\n') != NULL; fclose(z); } }
        for (int i = 3; i < argc || (argc == 3 && i == 3); i++) {
            char f[4096]; snprintf(f, sizeof f, "%s", argc == 3 ? "." : argv[i]); char *only = NULL; if (access(f, F_OK) && (only = strrchr(f, ':')) && isdigit((unsigned char)only[1])) *only++ = 0; else only = NULL;
            const int from = nfiles; if (access(f, F_OK)) { fprintf(stderr, "replace: %s is not there\n", f); continue; } { static char a_[4200], p_[4200]; struct stat d_; const size_t m = realpath(".", p_) ? strlen(p_) : 0; if (!stat(f, &d_) && S_ISDIR(d_.st_mode) && (!m || !realpath(f, a_) || strncmp(a_, p_, m) || (a_[m] && a_[m] != '/' && m > 1) || m <= 1)) die("replace: %s lies outside this directory; a whole directory is changed only inside the project. Name the files", f); }     if (!strcmp(f, ".")) project(NULL, 0, was, "-F"); else walk(f, 0);
            for (int k = from; k < nfiles; k++) {
                if (!load(&now, files[k]) || !memmem(now.b, (size_t)now.n, was, nw)) continue; int here = 0; outn = 0;
                for (int l = 1; l <= now.lines; l++) {
                    bool ok = !only; for (const char *p = only; p && *p && !ok;) { char *e; const long x = strtol(p, &e, 10), y = *e == '-' ? strtol(e + 1, &e, 10) : x; ok = l >= x && l <= y; p = *e == ',' ? e + 1 : ""; }
                    const char *s = now.b + now.at[l]; const int n = now.at[l + 1] - now.at[l], start = outn; int c = 0;
                    for (int j = 0; j < n;) if (ok && j + (int)nw <= n && !memcmp(s + j, was, nw) && (!ident((unsigned char)*was) || !(now.at[l] + j) || !ident((unsigned char)s[j - 1])) && (!ident((unsigned char)was[nw - 1]) || !ident((unsigned char)s[j + (int)nw]))) { memcpy(out + outn, is, ni); outn += (int)ni; j += (int)nw; c++; } else out[outn++] = s[j++];
                    if (c) { here += c; record(files[k], s, n, out + start, outn - start, l);
const int nb_ = n - (n && s[n - 1] == '\n'), na_ = outn - start - (out[outn - 1] == '\n'); if (state && !named_) place('r', files[k], l, s, nb_, out + start, na_);
                        if (shown++ < 40 && (named_ || !state)) printf("%s:%d: %.*s\n", files[k], l, na_ > WIDE ? WIDE : na_, out + start); }
                }
                if (here) { hits += here; versions(files[k], 0); if (!nruns) keep(&now, files[k], run - 1); put(files[k]); load(&two, files[k]); seen(&two, files[k]); }
            }
            if (argc == 3) break;
        }
        if (!hits && argc > 3 && strchr(argv[3], ':')) {
            bool there = ni > 0; for (int i = 3; i < argc; i++) { char f[4096]; snprintf(f, sizeof f, "%s", argv[i]); char *c = strrchr(f, ':'); const int l = c ? atoi(c + 1) : 0; if (c) *c = 0; if (l < 1 || !load(&now, f) || l > now.lines) { there = false; continue; } const char *t = now.b + now.at[l]; const int w = width(&now, l); there = there && memmem(t, (size_t)w, is, ni); printf("%s:%d: %.*s\n", f, l, w > WIDE ? WIDE : w, t); }
            if (there) printf("%s stands there already, nothing had to be changed\n", is); else printf("%s does not stand there\n", was); return !there; }
if (!hits) die("replace: %s stands as a whole word in none of these files", was); if (named_) { printf("%d places replaced\n", hits); return 0; }
        const int touched_ = places_; int there = 0;
        if (argc > 3 && nw > 2) { nfiles = 0; project(NULL, 0, was, "-wF"); if (!by_git && nfiles > 400) nfiles = 0; for (int k = 0; k < nfiles && there < 9; k++) if (load(&now, files[k])) for (int l = 1; l <= now.lines && there < 9; l++) { const char *t = now.b + now.at[l], *h = memmem(t, (size_t)width(&now, l), was, nw); if (!h || (ident((unsigned char)*was) && h > now.b && ident((unsigned char)h[-1])) || (ident((unsigned char)was[nw - 1]) && ident((unsigned char)h[nw]))) continue; if (++there < 9) place('l', files[k], l, t, width(&now, l), t, width(&now, l)); } }
        const bool ask_ = state && places_ > 1 && places_ <= PLACES && !strchr(was, 31) && !strchr(is, 31) && !strpbrk(was, "\n") && !strpbrk(is, "\n");
        for (int i = 0; i < places_ && i < PLACES; i++) { if (i == touched_) printf("%d places replaced\n%s still stands in\n", hits, was); if (ask_) printf("(%d) ", first_ + i + 1); printf("%s:%d: %.*s\n", place_[i].file, place_[i].l, WIDE, place_[i].after); }
        if (places_ > PLACES) printf("... and more lines\n"); if (places_ <= touched_ || places_ > PLACES) printf("%d places replaced\n", hits); if (there > 8) printf("... and more\n");
        if (ask_) { snprintf(path, sizeof path, "%s/swapped", state); FILE *z = fopen(path, "a"); if (z) { for (int i = 0; i < places_; i++) fprintf(z, "%d\x1f%c\x1f%s\x1f%s\x1f%s\x1f%d\x1f%s\x1f%s\n", first_ + i + 1, place_[i].kind, was, is, place_[i].file, place_[i].l, place_[i].before, place_[i].after); fclose(z); } }
        else if (places_ > PLACES) { snprintf(say_, sizeof say_, "go through the lines in which %.200s has been replaced. Where it meant something else, put it back", was); owe(run, "", say_); }
        if (argc > 3 && nw > 2 && ident((unsigned char)*was)) {
            nfiles = 0; project(NULL, 0, was, "-iF"); int there = 0; for (int k = 0; k < nfiles && k < 400 && there < 7; k++) if (load(&now, files[k])) { int l = 1; for (const char *x = now.b, *e; there < 7 && (x = strcasestr(x, was)); x = e) { while (l < now.lines && now.b + now.at[l + 1] <= x) l++; const char *t = now.b + now.at[l]; e = x + nw; const bool whole = !strncmp(x, was, nw) && !(x > now.b && ident((unsigned char)x[-1])) && !ident((unsigned char)x[nw]); const char *in_new = strcasestr(is, was); if (whole || (in_new && x - (in_new - is) >= now.b && !strncasecmp(x - (in_new - is), is, ni))) continue; e = t + width(&now, l); if (e < x + nw) e = x + nw; if (!there++) printf("%s stands in another form in\n", was); if (there < 7) printf("  %s:%d: %.*s\n", files[k], l, (int)(e - t) > 120 ? 120 : (int)(e - t), t); else printf("  ...\n"); } }
            if (there) { snprintf(say_, sizeof say_, "%.200s also stands in another form, in the lines named above. Change those that mean the same", was); owe(run, "", say_); } }
        return 0;
    }
    if (!strcmp(me, "turn")) {
        static char l_[8192], one_[2600]; snprintf(path, sizeof path, "%s/swapped", state ? state : "."); FILE *z = fopen(path, "r"); if (!z) return 1; static char all_[PLACES * 4][8192]; int n = 0; while (n < PLACES * 4 && fgets(all_[n], sizeof *all_, z)) n++; fclose(z);
        for (int i = 1; i < argc; i++) for (int k = 0; k < n; k++) {
            strcpy(l_, all_[k]); l_[strcspn(l_, "\n")] = 0; char *q = l_; if (atoi(strsep(&q, "\x1f")) != atoi(argv[i])) continue; const char *kind = strsep(&q, "\x1f"), *was = strsep(&q, "\x1f"), *is = strsep(&q, "\x1f"), *f = strsep(&q, "\x1f"), *no = strsep(&q, "\x1f"), *before = strsep(&q, "\x1f"), *after = q; int l = atoi(no); if (!after || !load(&now, f)) break;
            const size_t w = strlen(after); int at = 0; for (int d = 0; d <= now.lines && !at; d++) for (int s = -1; s < 2 && !at; s += 2) { const int y = l + s * d; if (y > 0 && y <= now.lines && (size_t)width(&now, y) == w && !memcmp(now.b + now.at[y], after, w)) at = y; } if (!at) break;
            if (*kind == 'r') snprintf(one_, sizeof one_, "%s", before);
            else { int o = 0; const size_t nw = strlen(was), ni = strlen(is); for (const char *p = before; *p;) if (!strncmp(p, was, nw) && (!ident((unsigned char)*was) || p == before || !ident((unsigned char)p[-1])) && (!ident((unsigned char)was[nw - 1]) || !ident((unsigned char)p[nw])) && o + ni + 2 < sizeof one_) { memcpy(one_ + o, is, ni); o += (int)ni; p += nw; } else if (o + 2 < (int)sizeof one_) one_[o++] = *p++; else break; one_[o] = 0; }
            snprintf(line, sizeof line, "line %d reads now: %.300s", at, one_); strcat(one_, "\n"); splice(f, at, at, one_, (int)strlen(one_), line); break; }
        hold(); return 0;
    }
    if (!strcmp(me, "undo")) {
        static char took[HELD][64]; struct stat s, c, t; int n = 0, which = -1, told = 0; bool stays = false; char dir[4096]; snprintf(dir, sizeof dir, "%s/v", state ? state : "."); left(); DIR *d = opendir(dir);
        for (struct dirent *e; d && (e = readdir(d));) { const char *p = strchr(e->d_name, '.'); if (!p || (p[1] != 'b' && p[1] != 'n') || !isdigit((unsigned char)p[2])) continue; const int k = atoi(p + 2); if (k > which) which = k, n = 0; if (k == which && n < HELD) snprintf(took[n++], sizeof *took, "%s", e->d_name); }
        if (d) closedir(d); if (which < 0) die("undo: nothing has been changed here that could go back");
        snprintf(path, sizeof path, "%s/held.%d", dir, which); if (stat(path, &t)) t.st_birthtimespec.tv_sec = 1L << 60;
        for (int j = 0; j < 2 * n; j++) { const int i = j % n;
            const int hash = (int)strcspn(took[i], "."); const bool new_ = took[i][hash + 1] == 'n'; if (new_ != (j < n)) continue; char f[4096] = "", was[4200], left[4200];
            snprintf(was, sizeof was, "%s/%s", dir, took[i]); snprintf(left, sizeof left, "%s/%.*s.a%d", dir, hash, took[i], which); snprintf(path, sizeof path, "%s/%.*s.p", dir, hash, took[i]);
            FILE *q = fopen(path, "r"); if (!q) { snprintf(path, sizeof path, "%s/%.*s.at", dir, hash, took[i]); q = fopen(path, "r"); } if (q) { if (!fgets(f, sizeof f, q)) f[0] = 0; fclose(q); } f[strcspn(f, "\n")] = 0; if (!*f) continue;
            const bool there = !lstat(f,&s), saved = !lstat(left,&c);
            if (!there && saved && !new_) { printf("%s was removed since that change: it stays absent\n", f); stays=true; continue; }
            const bool as_left = there && saved && twin830(f,&s,left,&c), text=!there || load(&now,f);
            if (!there) { now.n = now.lines = 0; now.at[1] = 0; }
            if (new_) { if (!there) continue; if (!as_left) { printf("%s was new and has been changed since by somebody else: it stays\n", f); stays = true; continue; } if (text) record(f, now.b, now.n, "", 0, 1); const bool with_it = !stat(was, &c) && (c.st_mode & S_IXUSR); if (stat(was, &c) || !c.st_size || !trashed(f)) unlink(f); unlink(of_(f, 's')); unlink(path); if (told++ < 20) printf("%s: gone again, it was new\n", f); for (char *p; (p = strrchr(f, '/'));) { *p = 0; if (stat(f, &s) || !(with_it || older830(t.st_birthtimespec,s.st_birthtimespec)) || rmdir(f)) break; if (told <= 20) printf("%s/: gone too, it came with it\n", f); } continue; }
            if (!there || !text || !load(&body, was)) {
                if (there && !as_left) { printf("%s has been changed since by somebody else: it stays as it is\n", f); stays = true; continue; } dirs(f); unlink(f); if (clonefile(was, f, 0) && copyfile(was, f, NULL, COPYFILE_ALL)) { printf("%s does not come back: %s\n", f, strerror(errno)); stays = true; continue; } snprintf(path, sizeof path, "%s/%.*s.at", dir, hash, took[i]); if (!access(path, F_OK) && load(&two, f)) seen(&two, f); if (told++ < 20) printf("%s: %s\n", f, there ? "as it was before" : "back in its place"); continue;
            }
            if (there && !as_left) {
                snprintf(cmd, sizeof cmd, "git merge-file -p -q '%s' '%s' '%s' 2>/dev/null", f, left, was); q = popen(cmd, "r"); body.n = q ? (int)fread(body.b, 1, BIG, q) : 0; if (!q || pclose(q)) { printf("%s has been changed since in the same place by somebody else: it stays as it is\n", f); stays = true; continue; }
                snprintf(cmd, sizeof cmd, "%s/merged", state); const int fd = open(cmd, O_WRONLY | O_CREAT | O_TRUNC, 0600); if (fd < 0 || write(fd, body.b, (size_t)body.n) < 0) die("undo: %s", strerror(errno)); close(fd); snprintf(was, sizeof was, "%s", cmd);
            }
            if (!load(&body, was)) continue; int lo = 0, x = now.lines, y = body.lines; while (lo < x && lo < y && same(&now, lo + 1, &body, lo + 1)) lo++; while (x > lo && y > lo && same(&now, x, &body, y)) x--, y--;
            record(f, now.b + now.at[lo + 1], now.at[x + 1] - now.at[lo + 1], body.b + body.at[lo + 1], body.at[y + 1] - body.at[lo + 1], lo + 1); memcpy(out, body.b, (size_t)body.n); outn = body.n; put(f); load(&two, f); seen(&two, f); if (told++ < 20 || !as_left) printf("%s: %s\n", f, !as_left ? "as it was before, but for what somebody else has changed since" : "as it was before");
        }
        if ((d = opendir(dir))) { for (struct dirent *e; (e = readdir(d));) { const char *p = strchr(e->d_name, '.'); if (p && p[1] && strchr("abn", p[1]) && isdigit((unsigned char)p[2]) && (atoi(p + 2) == which || atoi(p + 2) == his)) { snprintf(path, sizeof path, "%s/%s", dir, e->d_name); unlink(path); } } closedir(d); }
        if (told > 20) printf("... and %d more\n", told - 20); hold(); fflush(stdout); return stays;
    }
    if (!strcmp(me, "finish")) {
        const char *failed = argc > 1 ? argv[1] : ""; outn = 0; for (int i = 2; i < argc; i++) outn += snprintf(out + outn, BIG - (size_t)outn, "%s%s", i > 2 ? " " : "", argv[i]); if (argc < 3) { load(&body, NULL); memcpy(out, body.b, (size_t)body.n); outn = body.n; } while (outn && isspace((unsigned char)out[outn - 1])) outn--; out[outn] = 0;
        snprintf(path, sizeof path, "%s/held%d", state ? state : ".", his); FILE *h_ = state ? fopen(path, outn ? "w" : "r") : NULL; if (h_) { if (outn) fwrite(out, 1, (size_t)outn, h_); else out[outn = (int)fread(out, 1, 1 << 16, h_)] = 0; fclose(h_); }
        if (!outn || !strncasecmp(out, "not yet", 7)) return 0;
        if (!*failed) failed = list_failed(); if (*failed) { const int k_ = (int)strcspn(failed, "\n"); printf("(finish is not taken: %.*s%s failed. Look at what stands above first; finish alone then repeats your sentence.)\n", k_, failed, failed[k_] ? " ..." : ""); fflush(stdout); return 1; }
        if (over()) { printf("(finish waits for that.)\n"); fflush(stdout); return 1; }
        bool waits = false; snprintf(path, sizeof path, "%s/owed", state ? state : "."); FILE *z = fopen(path, "r"); while (z && fgets(line, sizeof line, z)) { char *f_, *t_; const int when = (int)strtol(line, &f_, 10); if (*f_++ != '\t' || !(t_ = strchr(f_, '\t'))) continue; *t_++ = 0; t_[strcspn(t_, "\r\n")] = 0; const char *u = t_ + strspn(t_, " \t");
            if (*f_ ? when != his || !load(&now, f_) || memmem(now.b, (size_t)now.n, u, strlen(u)) || (u > t_ && getenv("HANDS_TRIED") && !prose(f_, &now)) : when != run) continue; if (*f_) printf("%s: this line has gone with an edit and is in the file no more, put it back where it is his: %s\n", f_, t_); else printf("%s.\n", t_); waits = true; }
        if (z) { fclose(z); unlink(path); }

        snprintf(path, sizeof path, "%s/log", state ? state : "."); static char done[4096][256]; int nd = 0; bool bad = false; static char say[6000], was[6000]; const char *since = getenv("HANDS_SINCE") ? getenv("HANDS_SINCE") : getenv("HANDS_FROM"); const long from = since ? atol(since) : 0;
        FILE *f = fopen(path, "r"); if (f) { fseek(f, from, SEEK_SET); while (fgets(line, sizeof line, f)) if (line[0] == '@') { char *p = line + 2; strtol(p, &p, 10); strtol(p, &p, 10); while (*p == ' ') p++; p[strcspn(p, "\n")] = 0; bool twice = false; for (int i = 0; i < nd; i++) twice = twice || !strcmp(done[i], p); if (!twice && nd < 4096 && strlen(p) < 256) strcpy(done[nd++], p); } fclose(f); }
        for (int i = 0; i < nd; i++) {
            if (access(done[i], F_OK) || holds(done[i], done[i], say, sizeof say)) continue;
            versions(done[i], 0); static char cur[6000]; char copy[4200]; snprintf(copy, sizeof copy, "%s/before%s", state, tail_of(done[i])); const char *from_ = state && *root && !access(of_(done[i], 's'), F_OK) ? of_(done[i], 's') : nruns ? kept(done[i], runs[nruns - 1]) : NULL;
            if (from_ && !copyfile(from_, copy, NULL, COPYFILE_DATA) && !holds(done[i], copy, was, sizeof was) && !copyfile(done[i], copy, NULL, COPYFILE_DATA) && !holds(done[i], copy, cur, sizeof cur)) { char *x = was, *y = cur; do { while (isdigit((unsigned char)*x)) x++; while (isdigit((unsigned char)*y)) y++; } while (*x && *x == *y && (x++, y++, true)); if (*x == *y) continue; }
            printf("%s does not hold together:\n%s\n", done[i], say); bad = true;
        }
        if (bad) printf("(finish is not taken: mend this first.)\n"); else if (waits) printf("(finish waits for that; then finish alone repeats your sentence.)\n"); if (bad || waits) { fflush(stdout); return 1; }
        snprintf(path, sizeof path, "%s/said", state ? state : "."); f = fopen(path, "w"); if (f) { fwrite(out, 1, (size_t)outn, f); fclose(f); } return 0;
    }
    if (!strcmp(me, "view")) {
        long sum = 0; int n = 0; project(NULL, 0, NULL, ""); many(); if (!nfiles) return 0; if (nfiles > 2000) goto large;
        for (int i = 0; i < nfiles; i++) { if (no_text(files[i])) { sizes[i] = -1; continue; } if (sizes[i] > VIEW_BYTES) { sum += sizes[i]; continue; } if (!load(&now, files[i])) { sizes[i] = -1; continue; } sum += now.n + 4L * now.lines; n++; }
        if (sum <= VIEW_BYTES) { int docs = 0, room = VIEW_BYTES / 2, bare_ = 0; if (n) printf("The files of the project as they are now, whole:\n"); else printf("The files of the project:\n");
            for (int i = 0; i < nfiles; i++) if (sizes[i] >= 0 && load(&now, files[i])) { if (!as_is(files[i], &now)) { printf("%s: lines 1-%d (end of file)\n", files[i], now.lines); show(&now, 1, now.lines); } seen(&now, files[i]); } else if (docs < 4 && paper(files[i], false) && !away(files[i]) && says(files[i]) && ++docs && now.n <= room) { room -= now.n; printf("%s, all of its text%s:\n%.*s\n", files[i], strcasecmp(tail_of(files[i]), ".xlsx") ? "" : " (read FILE | ... hands it to a program)", now.n - (now.b[now.n - 1] == '\n'), now.b); }
                else if (!stat(files[i], &st) && ++bare_ <= 60) { char day[16]; strftime(day, sizeof day, "%Y-%m-%d", localtime(&st.st_mtime)); printf("%s (no text, %lld bytes, %s)\n", files[i], (long long)st.st_size, day); }
            if (bare_ > 60) printf("... and %d more that are no text\n", bare_ - 60); return 0; }
    large:;
        static struct { char name[256]; int n; } dirs[400]; static int order[FILES]; int nd = 0, shown = 0; const char *t; static const char *const DATA[] = {".json", ".jsonl", ".log", ".csv", ".tsv", ".out", ".err", ".lock", ".svg", ".txt", ".xml", ".html", ".map", ".snap", ".plist", ".pbxproj", ".trace", ".phase", ".screen", NULL};
        for (int i = 0; i < nfiles; i++) { order[i] = i; const char *e = strchr(files[i], '/'); if (!e) continue; const int k = (int)(e - files[i]); int d = 0; while (d < nd && (strncmp(dirs[d].name, files[i], (size_t)k) || dirs[d].name[k])) d++; if (d == nd) { if (nd == 400) continue; snprintf(dirs[nd++].name, 256, "%.*s", k, files[i]); } dirs[d].n++; }
        printf("The project is too large to be shown: %d files%s. Its directories, with the number of their files:\n", nfiles, nfiles >= FILES ? " and more" : ""); for (int k = 0; k < nd && k < 60; k++) { int m = k; for (int d = k; d < nd; d++) if (dirs[d].n > dirs[m].n) m = d; const typeof(dirs[0]) x = dirs[m]; dirs[m] = dirs[k]; dirs[k] = x; printf("%s%s/ %d", k ? ", " : "", x.name, x.n); } printf("\nThe files at the top, with their lines:\n");
        for (int i = 0; i < nfiles && shown < 40; i++) if (!strchr(files[i], '/') && !in(DATA, tail_of(files[i]))) { if (no_text(files[i])) printf("%s (no text)\n", files[i]); else if (load(&now, files[i])) printf("%s %d\n", files[i], now.lines); else continue; shown++; }
        qsort(order, (size_t)nfiles, sizeof *order, later); printf("The sources changed last, with their lines:\n"); shown = 0; for (int i = 0; i < nfiles && shown < 60; i++) { const char *p = files[order[i]]; t = tail_of(p); if (!strchr(p, '/') || !*t || in(DATA, t) || !load(&now, p)) continue; printf("%s %d\n", p, now.lines); shown++; }
        if (argc < 2) for (int i = 0; i < nfiles; i++) if (!strchr(files[i], '/') && !strncasecmp(files[i], "readme", 6) && !no_text(files[i]) && load(&now, files[i]) && now.lines) {
            int b = now.lines; if (now.n > 9000) for (b = 1; b < now.lines && now.at[b + 1] < 5000; b++) {} if (now.at[b] > 9000) break;
            printf(b == now.lines ? "%s: lines 1-%d (end of file)\n" : "%s: lines 1-%d of %d\n", files[i], b, now.lines); show(&now, 1, b); if (b == now.lines) seen(&now, files[i]); break; }
        return 0;
    }
    if (!strcmp(me, "place")) { const struct rlimit most = {10, 10}; setrlimit(RLIMIT_CPU, &most);
        int left = argc > 2 ? atoi(argv[2]) : SHOWN, shown = 0;
        for (const char *p = argc > 1 ? argv[1] : ""; *p && asked < ASKED;) {
            while (*p && !ident((unsigned char)*p) && *p != '/') p++; const char *w = p; while (ident((unsigned char)*p) || (*p && strchr("/.:-", *p) && (ident((unsigned char)p[1]) || p[1] == ':'))) p++; int n = (int)(p - w); if (!n && *p) p++; if (n < 3 || n > 46) continue;
            bool nm = memchr(w, '_', (size_t)n) || (*w == '/' && n > 3) || w[n] == '('; for (int i = 1; i < n; i++) nm = nm || (isupper((unsigned char)w[i]) && islower((unsigned char)w[i - 1])) || (w[i] == '.' && islower((unsigned char)w[i - 1]) && i + 1 < n && !memchr(w, '/', (size_t)n)); if (!nm) continue;
            bool twice = false; for (int i = 0; i < asked; i++) twice = twice || (strlen(ask[i]) == (size_t)n && !strncmp(ask[i], w, (size_t)n)); if (!twice) { memcpy(ask[asked], w, (size_t)n); ask[asked++][n] = 0; }
        }
        for (int k = 0; k < asked && left > 4; k++) {
            const char *dot = strrchr(ask[k], '.'), *name = dot && dot[1] && ask[k][0] != '/' ? dot + 1 : ask[k]; const size_t n = strlen(name); static struct { int file, line; } at[4]; int hits = 0, from = -1; if (!access(ask[k], F_OK)) continue; nfiles = 0; project(NULL, 0, name, "!-F"); if (!nfiles) project(NULL, 0, name, "-F"); if (nfiles > 400) continue;
            for (int f = 0; f < nfiles && from < 0; f++) {
                const char *t = tail_of(files[f]); if (!*t || !strcmp(t, ".md") || !strcmp(t, ".txt") || !strcmp(t, ".json") || strcasestr(files[f], "test") || !load(&now, files[f]) || !memmem(now.b, (size_t)now.n, name, n)) continue;
                if (*name != '/' && span(&now, name)) { from = f; break; }
                for (const char *q = now.b; (q = strstr(q, name)); q += n) { if (ident((unsigned char)q[n]) || (q > now.b && ident((unsigned char)q[-1]))) continue; int lo = 1, hi = now.lines; while (lo < hi) { const int mid = (lo + hi + 1) / 2; if (now.b + now.at[mid] <= q) lo = mid; else hi = mid - 1; } if (hits < 4) at[hits].file = f, at[hits].line = lo; hits++; }
            }
            if (from >= 0) { left -= part_of(files[from], ask[k], first, last, left); seen(&now, files[from]); shown++; continue; }
            if (!hits || hits > 3) continue;
            for (int i = 0; i < hits && left > 4; i++) { load(&now, files[at[i].file]); a = b = at[i].line; const int e = closes(&now, a); if (e > a) b = e; else { int l = a - 1; const int in_ = indent(&now, a); while (l > 1 && (blank(&now, l) || indent(&now, l) >= in_)) l--; if (l >= 1 && closes(&now, l) >= a && closes(&now, l) - l < 40) { a = l; b = closes(&now, l); } } if (b - a >= left) b = a + left - 1; printf("%s: lines %d-%d of %d\n", files[at[i].file], a, b, now.lines); show(&now, a, b); seen(&now, files[at[i].file]); left -= b - a + 1; shown++; }
        }
        if (!shown && argc > 1) return !nearest(argv[1]);
        return shown ? 0 : 1;
    }
    die("%s is no command", me);
}
