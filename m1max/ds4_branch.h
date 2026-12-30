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

bool ds4_siblings(ds4_session *root, const ds4_tokens *const *input, int n,
                  ds4_session **out, ds4_sweep_stats *stats);
int ds4_session_llms_clone(ds4_session *dst, ds4_session *src);

ds4_path *ds4_path_open(ds4_session *root);
ds4_session *ds4_path_close(ds4_path *, bool keep);
bool ds4_path_copy(ds4_path *, ds4_path *, int layer, int offset, int length);
bool ds4_path_step(ds4_path *, const ds4_tokens *, int start, int end, int layer);
bool ds4_path_seed(ds4_path *, ds4_session *, const ds4_tokens *, int size);
int ds4_path_limit(ds4_session *root);
void ds4_gpu_active_layer(int layer,int remaining,int count);
uint64_t ds4_gpu_llms_stream_misses(void);
int ds4_evidence_pick(ds4_session *observed, ds4_session *without,
                      int a, int b, double *change);
#endif

