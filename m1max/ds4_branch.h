#ifndef DS4_BRANCH_H
#define DS4_BRANCH_H
#include "ds4.h"

#define DS4_FANOUT 16
typedef struct ds4_path ds4_path;
typedef struct {
    int visits, saved, exact, forks;
    uint64_t misses;
    double first, elapsed;
} ds4_sweep_stats;
void ds4_gpu_active_layer(int layer,int remaining,int count);
uint64_t ds4_gpu_llms_stream_misses(void);
#endif

