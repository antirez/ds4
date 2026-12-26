#ifndef DS4_TRANSCRIPT_H
#define DS4_TRANSCRIPT_H

#include <stddef.h>
#include <stdio.h>

/* Text history for the interactive CLI `/save FILE` command.  Independent of
 * the engine so the formatter can be tested without model weights. */

typedef enum {
    DS4_TRANSCRIPT_USER = 0,
    DS4_TRANSCRIPT_ASSISTANT = 1,
} ds4_transcript_role;

typedef struct {
    ds4_transcript_role role;
    char *content;
} ds4_transcript_turn;

typedef struct {
    char *system;
    ds4_transcript_turn *turns;
    size_t count;
} ds4_transcript;

typedef struct {
    char *ptr;
    size_t len;
    size_t cap;
} ds4_transcript_text;

void ds4_transcript_init(ds4_transcript *t);
void ds4_transcript_free(ds4_transcript *t);
int ds4_transcript_set_system(ds4_transcript *t, const char *system);
int ds4_transcript_add(ds4_transcript *t, ds4_transcript_role role,
                       const char *content);
size_t ds4_transcript_message_count(const ds4_transcript *t);

int ds4_transcript_text_append(ds4_transcript_text *buf, const char *s, size_t n);
void ds4_transcript_text_reset(ds4_transcript_text *buf);
void ds4_transcript_text_free(ds4_transcript_text *buf);

/* Write SYSTEM:/USER:/ASSISTANT: blocks. --prefix-file loads the USER:/ASSISTANT:
 * turns and skips an optional leading SYSTEM: section. */
int ds4_transcript_write(const ds4_transcript *t, FILE *fp);
int ds4_transcript_save(const ds4_transcript *t, const char *path,
                        char *error, size_t error_cap);

/* Same mutating trim the REPL uses for `/read FILE`. */
char *ds4_transcript_trim(char *s);

#endif
