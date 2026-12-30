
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

static double seconds(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec + t.tv_nsec*1e-9;
}

static int common(const ds4_tokens *a,const ds4_tokens *b,int at) {
    while (at<a->len && at<b->len && a->v[at]==b->v[at]) ++at;
    return at;
}

static int by_tokens(const void *a,const void *b) {
    const ds4_tokens *x=((const leaf *)a)->ids, *y=((const leaf *)b)->ids;
    int i=common(x,y,0);
    return i==x->len || i==y->len ? x->len-y->len : x->v[i]-y->v[i];
}

static bool split(forest *f,const leaf *v,int n,int parent) {
    int left=parent<0 ? 0 : f->nodes[parent].end;
    for (int i=0;i<n;) {
        const ds4_tokens *t=v[i].ids;
        int k=i+1, right=t->len-6;
        while (k<n && right>=left+6 && v[k].ids->len>=left+12 &&
               !memcmp(t->v+left,v[k].ids->v+left,6*sizeof(int))) {
            int end=common(t,v[k].ids,left+6);
            if (end<right) right=end;
            if (v[k].ids->len-6<right) right=v[k].ids->len-6;
            ++k;
        }
        bool fork=k>i+1;
        if (!fork) right=t->len;
        if (right-left<6) return false;
        int z=f->count++;
        f->nodes[z]=(segment){t,NULL,left,right,parent,fork?-1:v[i].output,0};
        if (fork) {
            f->stats->forks++;
            f->stats->saved+=(k-i-1)*(right-left);
            if (!split(f,v+i,k-i,z)) return false;
        }
        i=k;
    }
    return true;
}

bool ds4_siblings(ds4_session *root,const ds4_tokens *const *input,int n,
                  ds4_session **out,ds4_sweep_stats *stats) {
    if (!input || !out || !stats || n<2 || n>DS4_FANOUT) return false;
    memset(out,0,(size_t)n*sizeof(*out));
    memset(stats,0,sizeof *stats);
    forest f={.cap=ds4_path_limit(root),.stats=stats};
    if (f.cap<11) return false;
    double began=seconds();
    uint64_t base=ds4_gpu_llms_stream_misses();
    leaf order[DS4_FANOUT];
    int dup[DS4_FANOUT], unique=0;
    for (int i=0;i<n;i++) {
        if (!input[i] || !input[i]->v || input[i]->len<6 ||
            input[i]->len>=ds4_session_ctx(root)) return false;
        order[i]=(leaf){input[i],i};
        dup[i]=-1;
    }
    qsort(order,(size_t)n,sizeof(leaf),by_tokens);
    for (int i=0;i<n;i++) {
        if (unique && !by_tokens(&order[unique-1],&order[i])) {
            dup[order[i].output]=order[unique-1].output;
            stats->saved+=order[i].ids->len;
            stats->exact++;
        } else order[unique++]=order[i];
    }
    if (!split(&f,order,unique,-1)) return false;
    bool ok=false;
    for (int i=0;i<f.count;i++) {
        segment *p=f.nodes+i;
        p->path=ds4_path_open(root);
        if (!p->path) goto done;

        if (!p->start && p->output<0 && p->end>f.cap) {
            if (!ds4_path_seed(p->path,root,p->ids,p->end)) goto done;
            p->start=p->until=p->end;
        }
    }
    for (;;) {
        bool pending=false;
        for (int i=0;i<f.count;i++) {
            segment *p=f.nodes+i;
            if (p->start==p->end) continue;
            p->until=p->start;
            if (p->parent>=0 && f.nodes[p->parent].until<p->start) continue;
            pending=true;
            p->until=p->end;
            if (p->end-p->start>f.cap) {
                p->until=p->start+f.cap;
                if (p->end-p->until<6) p->until=p->end-6;
            }
        }
        if (!pending) break;
        int count=0;
        for (int i=0;i<f.count;i++) count+=f.nodes[i].until>f.nodes[i].start;
        for (int layer=0;layer<20;layer++) {
            int remaining=count;
            for (int i=0;i<f.count;i++) {
                segment *p=f.nodes+i;
                if (p->until<=p->start) continue;
                ds4_gpu_active_layer(layer,--remaining,count);
                if (p->parent>=0) {
                    segment *src=f.nodes+p->parent;
                    if (!ds4_path_copy(p->path,src->path,layer,
                                      src->start==src->end ? 0 : src->start,src->end)) goto done;
                }
                if (!ds4_path_step(p->path,p->ids,p->start,p->until,layer)) goto done;
                stats->visits++;
                if (layer==19 && p->output>=0 && p->until==p->end && !stats->first)
                    stats->first=seconds()-began;
            }
        }
        for (int i=0;i<f.count;i++) {
            segment *p=f.nodes+i;
            if (p->until>p->start) {
                p->start=p->until;
                p->parent=-1;
            }
        }
    }
    ok=true;
done:
    ds4_gpu_active_layer(-1,0,0);
    for (int i=0;i<f.count;i++) {
        segment *p=f.nodes+i;
        ds4_session *s=ds4_path_close(p->path,ok && p->output>=0);
        if (s) out[p->output]=s;
    }
    for (int i=0;ok && i<n;i++) if (dup[i]>=0) {
        out[i]=ds4_path_close(ds4_path_open(root),true);
        ok=out[i] && !ds4_session_llms_clone(out[i],out[dup[i]]);
    }
    if (!ok) for (int i=0;i<n;i++) {
        if (out[i]) ds4_session_free(out[i]);
        out[i]=NULL;
    }
    stats->misses=ds4_gpu_llms_stream_misses()-base;
    stats->elapsed=seconds()-began;
    return ok;
}

