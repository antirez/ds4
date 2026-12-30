#include "ds4_transcript.h"

#include <ctype.h>
#include <errno.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void ds4_transcript_init(ds4_transcript *t) {
    if (t) memset(t, 0, sizeof(*t));
}

void ds4_transcript_free(ds4_transcript *t) {
    if (!t) return;
    free(t->system);
    for (size_t i = 0; i < t->count; i++)
        free(t->turns[i].content);
    free(t->turns);
    memset(t, 0, sizeof(*t));
}

static char *transcript_strdup(const char *s) {
    if (!s) s = "";
    size_t n = strlen(s);
    char *copy = malloc(n + 1);
    if (!copy) return NULL;
    memcpy(copy, s, n + 1);
    return copy;
}

int ds4_transcript_set_system(ds4_transcript *t, const char *system) {
    if (!t) {
        errno = EINVAL;
        return -1;
    }
    if (!system || !system[0]) {
        free(t->system);
        t->system = NULL;
        return 0;
    }
    char *copy = transcript_strdup(system);
    if (!copy) return -1;
    free(t->system);
    t->system = copy;
    return 0;
}

int ds4_transcript_add(ds4_transcript *t, ds4_transcript_role role,
                       const char *content) {
    if (!t) {
        errno = EINVAL;
        return -1;
    }
    if (t->count == SIZE_MAX / sizeof(t->turns[0])) {
        errno = ENOMEM;
        return -1;
    }
    char *copy = transcript_strdup(content);
    if (!copy) return -1;
    ds4_transcript_turn *turns =
        realloc(t->turns, (t->count + 1) * sizeof(t->turns[0]));
    if (!turns) {
        free(copy);
        return -1;
    }
    t->turns = turns;
    t->turns[t->count++] = (ds4_transcript_turn) {
        .role = role,
        .content = copy,
    };
    return 0;
}

size_t ds4_transcript_message_count(const ds4_transcript *t) {
    if (!t) return 0;
    size_t n = t->count;
    if (t->system && t->system[0]) n++;
    return n;
}

int ds4_transcript_text_append(ds4_transcript_text *buf, const char *s, size_t n) {
    if (!buf) {
        errno = EINVAL;
        return -1;
    }
    if (!s || n == 0) return 0;
    if (buf->len > SIZE_MAX - n - 1) {
        errno = ENOMEM;
        return -1;
    }
    size_t need = buf->len + n + 1;
    if (need > buf->cap) {
        size_t cap = buf->cap ? buf->cap : 64;
        while (cap < need) {
            if (cap > SIZE_MAX / 2) {
                cap = need;
                break;
            }
            cap *= 2;
        }
        char *next = realloc(buf->ptr, cap);
        if (!next) return -1;
        buf->ptr = next;
        buf->cap = cap;
    }
    memcpy(buf->ptr + buf->len, s, n);
    buf->len += n;
    buf->ptr[buf->len] = '\0';
    return 0;
}

void ds4_transcript_text_reset(ds4_transcript_text *buf) {
    if (!buf) return;
    buf->len = 0;
    if (buf->ptr) buf->ptr[0] = '\0';
}

void ds4_transcript_text_free(ds4_transcript_text *buf) {
    if (!buf) return;
    free(buf->ptr);
    memset(buf, 0, sizeof(*buf));
}

static int write_block(FILE *fp, const char *tag, const char *content) {
    if (fputs(tag, fp) == EOF) return -1;
    if (content && content[0]) {
        if (fputc(' ', fp) == EOF) return -1;
        if (fputs(content, fp) == EOF) return -1;
        size_t n = strlen(content);
        if (content[n - 1] != '\n' && fputc('\n', fp) == EOF) return -1;
    } else if (fputc('\n', fp) == EOF) {
        return -1;
    }
    return 0;
}

int ds4_transcript_write(const ds4_transcript *t, FILE *fp) {
    if (!t || !fp) {
        errno = EINVAL;
        return -1;
    }
    if (t->system && t->system[0] &&
        write_block(fp, "SYSTEM:", t->system) != 0) return -1;
    for (size_t i = 0; i < t->count; i++) {
        const char *tag = t->turns[i].role == DS4_TRANSCRIPT_ASSISTANT
            ? "ASSISTANT:" : "USER:";
        if (write_block(fp, tag, t->turns[i].content) != 0) return -1;
    }
    return 0;
}

static void save_error(char *error, size_t error_cap, const char *fmt, ...) {
    if (!error || error_cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, error_cap, fmt, ap);
    va_end(ap);
}

int ds4_transcript_save(const ds4_transcript *t, const char *path,
                        char *error, size_t error_cap) {
    if (!t || !path || !path[0]) {
        errno = EINVAL;
        save_error(error, error_cap, "invalid transcript path");
        return -1;
    }
    FILE *fp = fopen(path, "w");
    if (!fp) {
        save_error(error, error_cap, "cannot write %s: %s", path, strerror(errno));
        return -1;
    }
    if (ds4_transcript_write(t, fp) != 0) {
        int saved = errno;
        fclose(fp);
        errno = saved ? saved : EIO;
        save_error(error, error_cap, "cannot write %s: %s", path, strerror(errno));
        return -1;
    }
    if (fclose(fp) != 0) {
        save_error(error, error_cap, "cannot write %s: %s", path, strerror(errno));
        return -1;
    }
    return 0;
}

char *ds4_transcript_trim(char *s) {
    if (!s) return s;
    while (*s && isspace((unsigned char)*s)) s++;
    char *end = s + strlen(s);
    while (end > s && isspace((unsigned char)end[-1])) end--;
    *end = '\0';
    return s;
}
