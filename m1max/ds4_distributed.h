#ifndef DS4_DISTRIBUTED_H
#define DS4_DISTRIBUTED_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "ds4.h"

typedef struct ds4_dist_session ds4_dist_session;
void ds4_dist_session_free(ds4_dist_session *d);

#endif
