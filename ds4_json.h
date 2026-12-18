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
    while (**p && isspace((unsigned char)**p)) (*p)++;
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
        unsigned char c = (unsigned char)*(*p)++;
        if (c < 0x20) goto fail;
        if (c != '\\') {
            json_byte(&b, (char)c);
            continue;
        }
        c = (unsigned char)*(*p)++;
        switch (c) {
        case '"': json_byte(&b, '"'); break;
        case '\\': json_byte(&b, '\\'); break;
        case '/': json_byte(&b, '/'); break;
        case 'b': json_byte(&b, '\b'); break;
        case 'f': json_byte(&b, '\f'); break;
        case 'n': json_byte(&b, '\n'); break;
        case 'r': json_byte(&b, '\r'); break;
        case 't': json_byte(&b, '\t'); break;
        case 'u': {
            *p -= 2;
            uint32_t cp = 0, lo = 0;
            /* Neither tool APIs nor request strings can represent embedded NUL. */
            if (!json_u16(p, &cp) || !cp) goto fail;
            if (cp >= 0xd800 && cp <= 0xdbff) {
                const char *low_start = *p;
                if (json_u16(p, &lo) && lo >= 0xdc00 && lo <= 0xdfff) {
                    cp = 0x10000u + ((cp - 0xd800u) << 10) + (lo - 0xdc00u);
                } else {
                    *p = low_start;
                    cp = 0xfffd;
                }
            }
            json_utf8_put(&b, cp);
            break;
        }
        default:
            goto fail;
        }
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

static bool json_number(const char **p, double *out) {
    json_ws(p);
    char *end = NULL;
    double v = strtod(*p, &end);
    if (end == *p) return false;
    *p = end;
    *out = v;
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
    double v = 0.0;
    return json_number(p, &v);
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

/* Tekken v15 emits one or more adjacent calls, terminated by EOS.
 * Consuming a complete JSON value keeps delimiters in string arguments
 * (including source code containing another [TOOL_CALLS]) literal. */
static bool json_mistral_call(const char **p, char **name, char **args) {
    json_ws(p);
    if (!json_lit(p, "[TOOL_CALLS]")) return false;
    json_ws(p);
    const char *start = *p;
    while (**p && **p != '[' && !isspace((unsigned char)**p)) (*p)++;
    size_t n = (size_t)(*p - start);
    json_ws(p);
    if (!n || !json_lit(p, "[ARGS]")) return false;
    json_ws(p);
    if (**p != '{' || !json_raw_value(p, args)) return false;
    *name = xmalloc(n + 1);
    memcpy(*name, start, n);
    (*name)[n] = 0;
    json_ws(p);
    return true;
}

#endif
