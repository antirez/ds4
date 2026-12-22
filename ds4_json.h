/* Shared JSON reader for inference requests and generated tool arguments.
 * Both frontends supply xmalloc and xrealloc. */
#ifndef DS4_JSON_H
#define DS4_JSON_H

#include <ctype.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char *data;
    size_t len, cap;
} json_bytes;

static void json_byte(json_bytes *b, char c) {
    if (b->len == b->cap) {
        b->cap = b->cap ? b->cap * 2 : 64;
        b->data = xrealloc(b->data, b->cap);
    }
    b->data[b->len++] = c;
}

static void json_ws(const char **p) {
    while (**p == ' ' || **p == '\t' || **p == '\r' || **p == '\n') (*p)++;
}

static bool json_lit(const char **p, const char *lit) {
    size_t n = strlen(lit);
    if (strncmp(*p, lit, n) != 0) return false;
    *p += n;
    return true;
}

static int json_hex(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + c - 'a';
    if (c >= 'A' && c <= 'F') return 10 + c - 'A';
    return -1;
}

static void json_utf8_put(json_bytes *b, uint32_t cp) {
    if (cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) cp = 0xfffd;
    if (cp <= 0x7f) {
        json_byte(b, (char)cp);
    } else if (cp <= 0x7ff) {
        json_byte(b, (char)(0xc0 | (cp >> 6)));
        json_byte(b, (char)(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
        json_byte(b, (char)(0xe0 | (cp >> 12)));
        json_byte(b, (char)(0x80 | ((cp >> 6) & 0x3f)));
        json_byte(b, (char)(0x80 | (cp & 0x3f)));
    } else {
        json_byte(b, (char)(0xf0 | (cp >> 18)));
        json_byte(b, (char)(0x80 | ((cp >> 12) & 0x3f)));
        json_byte(b, (char)(0x80 | ((cp >> 6) & 0x3f)));
        json_byte(b, (char)(0x80 | (cp & 0x3f)));
    }
}

static bool json_u16(const char **p, uint32_t *out) {
    if ((*p)[0] != '\\' || (*p)[1] != 'u') return false;
    uint32_t cp = 0;
    for (int i = 0; i < 4; i++) {
        int h = json_hex((*p)[2 + i]);
        if (h < 0) return false;
        cp = (cp << 4) | (uint32_t)h;
    }
    *p += 6;
    *out = cp;
    return true;
}

/* Decode one escape, starting at its backslash. A streaming reader can
 * retry from the same byte when the rest of a surrogate pair arrives. */
static bool json_string_escape(const char **p, json_bytes *b) {
    if (!(*p)[1]) return false;
    char c = (*p)[1];
    if (c == 'u') {
        uint32_t cp = 0, lo = 0;
        /* Neither tool APIs nor request strings can represent embedded NUL. */
        if (!json_u16(p, &cp) || !cp) return false;
        if (cp >= 0xd800 && cp <= 0xdbff) {
            const char *low = *p;
            if (!*low || (*low == '\\' && !low[1])) return false;
            if (*low == '\\' && low[1] == 'u') {
                if (!json_u16(p, &lo)) return false;
                if (lo >= 0xdc00 && lo <= 0xdfff)
                    cp = 0x10000u + ((cp - 0xd800u) << 10) + (lo - 0xdc00u);
                else
                    *p = low;
            }
        }
        json_utf8_put(b, cp);
        return true;
    }
    switch (c) {
    case '"': case '\\': case '/': break;
    case 'b': c = '\b'; break;
    case 'f': c = '\f'; break;
    case 'n': c = '\n'; break;
    case 'r': c = '\r'; break;
    case 't': c = '\t'; break;
    default: return false;
    }
    json_byte(b, c);
    *p += 2;
    return true;
}

static bool json_string(const char **p, char **out) {
    /* Always define *out. Every failure path below returns false without
     * producing a string, and several callers reparse in place with
     * `free(x); json_string(&p, &x)` (e.g. duplicate JSON keys, the "model"
     * field). Without this, a non-string or malformed value leaves *out
     * holding the just-freed pointer, which a later cleanup frees again --
     * a double-free. Nulling on entry closes that whole class at the root. */
    *out = NULL;
    json_ws(p);
    if (**p != '"') return false;
    (*p)++;
    json_bytes b = {0};
    while (**p && **p != '"') {
        if ((unsigned char)**p < 0x20) goto fail;
        if (**p != '\\') json_byte(&b, *(*p)++);
        else if (!json_string_escape(p, &b)) goto fail;
    }
    if (**p != '"') goto fail;
    (*p)++;
    json_byte(&b, 0);
    *out = b.data;
    return true;
fail:
    free(b.data);
    return false;
}

/* Raw values go back on the wire. strtod also accepts non-JSON spellings. */
static bool json_skip_number(const char **p) {
    const char *s = *p;
    if (*s == '-') s++;
    if (!isdigit((unsigned char)*s)) return false;
    if (*s == '0') s++;
    else while (isdigit((unsigned char)*s)) s++;
    if (*s == '.') {
        s++;
        if (!isdigit((unsigned char)*s)) return false;
        while (isdigit((unsigned char)*s)) s++;
    }
    if (*s == 'e' || *s == 'E') {
        s++;
        if (*s == '+' || *s == '-') s++;
        if (!isdigit((unsigned char)*s)) return false;
        while (isdigit((unsigned char)*s)) s++;
    }
    *p = s;
    return true;
}

/* The request parser only understands the API fields we use and skips the
 * rest.  Skipping is recursive because JSON values nest, so keep an explicit
 * ceiling: without it, a useless ignored field like {"x":[[[...]]]} can spend
 * the whole C stack before the request is rejected. */
#define JSON_MAX_NESTING 256

static bool json_skip_value_depth(const char **p, int depth);

static bool json_skip_array_depth(const char **p, int depth) {
    if (depth >= JSON_MAX_NESTING) return false;
    json_ws(p);
    if (**p != '[') return false;
    (*p)++;
    json_ws(p);
    if (**p == ']') {
        (*p)++;
        return true;
    }
    for (;;) {
        if (!json_skip_value_depth(p, depth + 1)) return false;
        json_ws(p);
        if (**p == ']') {
            (*p)++;
            return true;
        }
        if (**p != ',') return false;
        (*p)++;
    }
}

static bool json_skip_object_depth(const char **p, int depth) {
    if (depth >= JSON_MAX_NESTING) return false;
    json_ws(p);
    if (**p != '{') return false;
    (*p)++;
    json_ws(p);
    if (**p == '}') {
        (*p)++;
        return true;
    }
    for (;;) {
        char *key = NULL;
        if (!json_string(p, &key)) return false;
        free(key);
        json_ws(p);
        if (**p != ':') return false;
        (*p)++;
        if (!json_skip_value_depth(p, depth + 1)) return false;
        json_ws(p);
        if (**p == '}') {
            (*p)++;
            return true;
        }
        if (**p != ',') return false;
        (*p)++;
    }
}

static bool json_skip_value_depth(const char **p, int depth) {
    json_ws(p);
    if (**p == '"') {
        char *s = NULL;
        bool ok = json_string(p, &s);
        free(s);
        return ok;
    }
    if (**p == '{') return json_skip_object_depth(p, depth);
    if (**p == '[') return json_skip_array_depth(p, depth);
    if (json_lit(p, "true") || json_lit(p, "false") || json_lit(p, "null")) return true;
    return json_skip_number(p);
}

static bool json_skip_value(const char **p) {
    return json_skip_value_depth(p, 0);
}

static bool json_raw_value(const char **p, char **out) {
    json_ws(p);
    const char *start = *p;
    if (!json_skip_value(p)) return false;
    size_t n = (size_t)(*p - start);
    char *s = xmalloc(n + 1);
    memcpy(s, start, n);
    s[n] = '\0';
    *out = s;
    return true;
}

/* Byte offsets survive reallocations of the generated text buffer. */
typedef struct {
    size_t *v;
    size_t len, cap;
} mistral_offsets;

static void mistral_mark(mistral_offsets *marks, size_t pos) {
    if (marks->len == marks->cap) {
        marks->cap = marks->cap ? marks->cap * 2 : 8;
        marks->v = xrealloc(marks->v, marks->cap * sizeof(*marks->v));
    }
    marks->v[marks->len++] = pos;
}

/* Tekken v15 emits one or more adjacent calls, terminated by EOS.
 * Consuming a complete JSON value keeps delimiters in string arguments
 * (including source code containing another [TOOL_CALLS]) literal. */
static bool json_mistral_header(const char **p, const char **name, size_t *len,
                                const char *base, const size_t *marks) {
    json_ws(p);
    if (marks[0] != (size_t)(*p - base)) return false;
    if (!json_lit(p, "[TOOL_CALLS]")) return false;
    json_ws(p);
    const char *start = *p;
    while (**p && **p != '[' && !isspace((unsigned char)**p)) (*p)++;
    size_t n = (size_t)(*p - start);
    json_ws(p);
    if (marks[1] != (size_t)(*p - base)) return false;
    if (!n || !json_lit(p, "[ARGS]")) return false;
    json_ws(p);
    *name = start;
    *len = n;
    return **p == '{';
}

static bool json_mistral_call(const char **p, char **name, char **args,
                              const char *base, const mistral_offsets *controls, size_t *next) {
    const char *start;
    size_t n;
    if (*next + 1 >= controls->len ||
        !json_mistral_header(p, &start, &n, base, controls->v + *next) ||
        !json_raw_value(p, args)) return false;
    /* A missing quote can fold a second control-token header into a valid string. */
    *next += 2;
    const size_t end = (size_t)(*p - base);
    while (*next < controls->len && controls->v[*next] < end) {
        const char *inner = base + controls->v[*next];
        const char *inner_name;
        size_t inner_len;
        if (*next + 1 < controls->len && controls->v[*next + 1] < end &&
            json_mistral_header(&inner, &inner_name, &inner_len, base, controls->v + *next)) {
            free(*args);
            *args = NULL;
            return false;
        }
        (*next)++;
    }
    *name = xmalloc(n + 1);
    memcpy(*name, start, n);
    (*name)[n] = 0;
    json_ws(p);
    return true;
}

#endif
