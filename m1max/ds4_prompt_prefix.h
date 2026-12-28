#ifndef DS4_PROMPT_PREFIX_H
#define DS4_PROMPT_PREFIX_H

#include "ds4.h"

#include <stddef.h>

typedef enum {
    DS4_PROMPT_PREFIX_USER,
    DS4_PROMPT_PREFIX_ASSISTANT,
} ds4_prompt_prefix_role;

typedef struct {
    ds4_prompt_prefix_role role;
    char *content;
} ds4_prompt_prefix_turn;

typedef struct {
    ds4_prompt_prefix_turn *turns;
    size_t count;
} ds4_prompt_prefix;
void ds4_prompt_prefix_free(ds4_prompt_prefix *prefix);

#endif
