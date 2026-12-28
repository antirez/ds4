#include "cut.h"
#include "ds4_prompt_prefix.h"

#include <errno.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void ds4_prompt_prefix_free(ds4_prompt_prefix *prefix) {
    if (!prefix) return;
    for (size_t i = 0; i < prefix->count; i++)
        free(prefix->turns[i].content);
    free(prefix->turns);
    memset(prefix, 0, sizeof(*prefix));
}
