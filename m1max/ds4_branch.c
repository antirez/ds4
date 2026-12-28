
#include "cut.h"
#include "ds4_branch.h"
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    const ds4_tokens *ids;
    ds4_path *path;
    int start, end, parent, output, until;
} segment;

typedef struct {
    segment nodes[2*DS4_FANOUT];
    int count, cap;
    ds4_sweep_stats *stats;
} forest;

typedef struct { const ds4_tokens *ids; int output; } leaf;

static double seconds(void) { CUT(23); }

static int common(const ds4_tokens *a,const ds4_tokens *b,int at) { CUT(29); }

static bool split(forest *f,const leaf *v,int n,int parent) { CUT(42); }

