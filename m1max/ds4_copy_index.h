
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef struct { uint32_t at, slot; float high; uint8_t many; } ci_change;
typedef struct {
    ci_change *changes; uint32_t used, *round_at;
    uint32_t capacity,length,mask,through,source,noted;
    uint32_t *tokens,*head,*prev,*occ,*last;
} ci_index;
typedef struct { const uint32_t *tokens; uint32_t count,source_end,level; } ci_proposal;
static ci_index *ci_new(uint32_t cap) {
    uint32_t buckets=1;
    while(buckets<cap)buckets*=2;
    ci_index *x=calloc(1,sizeof *x+(size_t)cap*sizeof(ci_change)+((size_t)cap*4+buckets+DS4_N_VOCAB)*sizeof(uint32_t));
    if(!x)return NULL;
    x->capacity=cap; x->mask=buckets-1;
    x->tokens=(uint32_t*)(x+1); x->prev=x->tokens+cap; x->occ=x->prev+cap;
    x->head=x->occ+cap; x->last=x->head+buckets;
    x->round_at=x->last+DS4_N_VOCAB;
    x->changes=(ci_change*)(x->round_at+cap);
    return x;
}
static inline uint32_t ci_key(const ci_index *x,uint32_t end) {
    uint32_t h=0;
    for(uint32_t i=end-16;i<end;i++)h=h*65599u+x->tokens[i]+1u;
    h^=h>>16; h*=0x9e3779b1u; h^=h>>16;
    return h&x->mask;
}

#define ONCE_COST .05
#define ONCE_SURE .02
static uint32_t *once_src;
enum { ONCE_BAD=1, ONCE_ONE=2, ONCE_TWO=4, ONCE_GONE=8, ONCE_ASKED=16, ONCE_ERASED=32, ONCE_ROUND=64 };
static float *once_sure, once_read; static double *once_total; static uint8_t *once_flag; static uint32_t once_ctx, once_laps_now, *once_from, once_lag, once_told; static float *once_held; static uint32_t *once_root; static uint8_t *once_many; uint32_t *once_one, *once_two, once_ones, once_twos, once_lap, once_at;
static inline uint32_t once_before(const ci_index *x,uint32_t i,uint32_t e) {
    while(e>=16 && memcmp(x->tokens+e-16,x->tokens+i-16,16*sizeof(uint32_t)))e=x->prev[e]; return e>=16 ? e : 0;
}
static inline uint32_t once_source(const ci_index *x,uint32_t i,uint32_t e){ const uint32_t s=i>16 ? once_src[i-1] : 0; return s && x->tokens[s]==x->tokens[i-1] ? s+1 : i>16 ? once_before(x,i,e) : 0; }
static double once_out(double nats){const double u=1.-exp(-nats); return u>.9 ? .9 : u;}

static inline void once_link(ci_index *x,uint32_t at,uint32_t j,uint32_t lag) {
    if(once_root[j] || j<lag)return; const uint32_t a=j-lag, r=once_root[a] ? once_root[a]-1u : a;
    x->changes[x->used++]=(ci_change){at,j,once_held[r],once_many[r]};
    once_root[j]=r+1u; const double u=once_out((double)once_sure[j]); if(u>once_held[r])once_held[r]=(float)u; if(once_many[r]<255)once_many[r]++;
}

static inline void once_undo(ci_index *x,uint32_t i) {
    for(uint32_t j=i+1;j && x->round_at[j-1]==i+1;j--) {
        x->round_at[j-1]=0;
        once_flag[j-1]&=(uint8_t)~ONCE_ROUND;
    }
    while(x->used && x->changes[x->used-1].at>=i) {
        ci_change z=x->changes[--x->used]; const uint32_t r=once_root[z.slot]-1u;
        once_held[r]=z.high; once_many[r]=z.many; once_root[z.slot]=0;
    }
}
static inline void once_unmark(uint32_t i) {
    if(once_flag[i]&ONCE_TWO)once_twos--; if(once_flag[i]&ONCE_ONE)once_flag[once_one[--once_ones]]&=(uint8_t)~ONCE_GONE; once_flag[i]=0;
}
static inline void once_mark(ci_index *x,uint32_t i) {
    uint8_t *f=once_flag; const uint32_t e=once_src[i]=once_source(x,i,x->prev[i]), p=e-1, lag=i-e, first=lag>16u ? lag : 16u;
    f[i]=0; once_total[i]=i ? once_total[i-1]+once_sure[i-1] : 0; once_from[i]=i; if(!e)return;
    const bool on=e>16 && x->tokens[e-17]==x->tokens[i-17]; const uint32_t from=once_from[i]=on ? once_from[i-1] : i-16; if(on)once_link(x,i,i-1,lag); else for(uint32_t j=i-16;j<i;j++)once_link(x,i,j,lag);
    if((f[e]&ONCE_ASKED) || (on && (f[i-1]&ONCE_ASKED))){f[i]=ONCE_ASKED;return;}
    if(i-from==2*first && once_total[i]-once_total[from+lag]<ONCE_SURE){

        for(uint32_t j=i;j>from;j--){
            if((f[j]&ONCE_ERASED) && once_from[j]<once_from[i])once_from[i]=once_from[j];
            once_unmark(j);
        }
        f[i]=ONCE_ASKED|ONCE_ERASED;
        return;
    }
    if(!(i-from==2*first || once_total[i]-once_total[i-16]>ONCE_COST || (f[e]&ONCE_BAD) || (on && (f[i-1]&ONCE_BAD))))return;
    f[i]=ONCE_BAD; if(f[p]&ONCE_GONE)return;
    f[p]|=ONCE_GONE; f[i]|=ONCE_ONE; once_one[once_ones++]=p; if(f[p^1u]&ONCE_GONE){f[i]|=ONCE_TWO;once_two[once_twos++]=p>>1;}
}

static double once_leave(uint32_t pos) {
    if(!once_lag || pos<=once_lag || pos>once_ctx)return 0; const uint32_t a=pos-once_lag, r=once_root[a] ? once_root[a]-1u : a, k=once_many[r]; const double u=once_held[r];
    if(!k || !(u>0))return 0; const double h=1.-pow(1.-u,k>8u ? 8. : (double)k); return h>.9 ? .9 : h;
}

#define NEAR_WORDS 128u
static double near_hold; static uint32_t near_go, near_told; static const unsigned char *line_ends;
static void near_settle(const ci_index *x,uint32_t q) {
    const uint32_t n=x->length, *t=x->tokens; near_hold=0; if(!line_ends || n<NEAR_WORDS+64u || once_total[n-1]-once_total[n-1-NEAR_WORDS]>=.1)return;
    static uint32_t at_[512]; uint32_t b=n, k=0; while(b>1 && n-b<=64 && !line_ends[t[b-1]])b--; if(n-b>64)return;
    for(uint32_t e=b;k<512;){ uint32_t a=e-1; while(a>1 && e-a<=64 && !line_ends[t[a-1]])a--; if(a<2 || e-a>64)break; at_[k++]=a; e=a;
        if(k>1){ const uint32_t z=at_[k-2], m=z-a, m2=(k>2 ? at_[k-3] : b)-z, w=m<m2 ? m : m2, l=m<m2 ? m2 : m; uint32_t p=0, s=0; while(p<w && t[a+p]==t[z+p])p++; while(s<w-p && t[z-1-s]==t[z+m2-1-s])s++; if(!p || 2*(p+s)<l){k--;break;} } }
    if(k<6 || (n>b && t[b]!=t[at_[0]]) || (q && q<=at_[k-1]))return; double most=0, mean=0; uint32_t c=0;
    for(uint32_t i=0;i+1<k;i++){ const double u=once_out((double)once_sure[at_[i]]); if(u>most)most=u; if(i+9>=k){mean+=u;c++;} } mean/=c; if(mean<.02)return;
    near_hold=1.-pow(1.-mean,k>=48u ? 8. : (double)(k/6u)); if(near_hold>.9)near_hold=.9; near_go=t[at_[0]]; if(near_told!=at_[k-1]){near_told=at_[k-1]; fprintf(stderr,"1214: a list of %u lines alike since %u, its last %u words cost %.3f nats: at its first lines its end had %.3f, at most %.3f, now %.3f a line\n",k,at_[k-1],NEAR_WORDS,once_total[n-1]-once_total[n-1-NEAR_WORDS],mean,most,near_hold);}
}
static void once_settle(const ci_index *x,uint32_t P) {
    const uint32_t n=x->length, q=once_source(x,n,x->head[ci_key(x,n)]), lag=n-q, run=lag>16u ? lag : 16u, was=once_lap; once_lap=0; once_at=P; once_live=1; once_lag=0; near_settle(x,q);
    if(q && !(once_flag[n-1]&ONCE_ASKED)){
        const uint32_t from=once_from[n-1];
        if(once_flag[q-1]&ONCE_ROUND)once_lag=lag;
        else if((once_flag[n-1]&ONCE_BAD) && n-1-from>=2*run && n>2*lag){
            once_lag=lag; fprintf(stderr,"1214: an unasked repetition of %u tokens a round since %u: its first repeat cost %.3f nats, its second %.3f\n",lag,from,once_total[from+run]-once_total[from],once_total[from+2*run]-once_total[from+run]); }
        if(once_lag)for(uint32_t i=n-1;i>n-1-lag && i>0 && !(once_flag[i]&ONCE_ROUND);i--){once_flag[i]|=ONCE_ROUND;x->round_at[i]=n;} }
    if(!q || lag>127u || n<run+lag || !(once_flag[n-1]&ONCE_BAD))return;
    if(memcmp(x->tokens+n-run,x->tokens+n-run-lag,run*sizeof(uint32_t))){uint32_t bad=0; for(uint32_t i=n>64u ? n-64u : 0;i<n;i++)bad+=once_flag[i]&ONCE_BAD; if(bad<56u)return;}
    once_lap=lag; once_laps_now++; if(!was)fprintf(stderr,"1214: an unasked circle of %u tokens at %u, one lap is read\n",lag,n);
}
static inline void ci_push(ci_index *x,uint32_t t) {
    uint32_t i=x->length++;
    if(i>=16){uint32_t b=ci_key(x,i);x->prev[i]=x->head[b];x->head[b]=i;}
    x->occ[i]=x->last[t];x->last[t]=i;x->tokens[i]=t;
}
static inline void ci_pop(ci_index *x) {
    uint32_t i=--x->length;
    if(i>=16)x->head[ci_key(x,i)]=x->prev[i];
    x->last[x->tokens[i]]=x->occ[i];
}

static inline void ci_commit(ci_index *x,uint32_t t) {
    ci_push(x,t);
    if(once_flag)once_mark(x,x->length-1);
}
static inline void ci_rewind(ci_index *x,uint32_t to) {
    while(x->noted>to)once_sure[--x->noted]=once_read;
    uint32_t redo=to;
    while(x->length>to) {
        ci_pop(x);
        if(!once_flag)continue;
        const uint32_t i=x->length; once_undo(x,i);
        if((once_flag[i]&ONCE_ERASED) && once_from[i]<redo)redo=once_from[i]+1;
        once_unmark(i);
    }
    for(uint32_t i=redo;i<to;i++){once_mark(x,i);if(x->round_at[i])once_flag[i]|=ONCE_ROUND;}
}

static ci_proposal ci_find(const ci_index *x,uint32_t limit) {
    uint32_t p=x->length;
    ci_proposal o={0};
    if(p<=16)return o;
    for(uint32_t e=x->head[ci_key(x,p)];e>=16;e=x->prev[e]){
        uint32_t n=p-e<limit?p-e:limit;
        for(uint32_t k=256;k>=16 && (k>o.level || (k==o.level && o.count<limit));k/=2){
            if(e<k || memcmp(x->tokens+e-k,x->tokens+p-k,k*sizeof(uint32_t)))continue;
            o=(ci_proposal){x->tokens+e,n,e,k};
            if(n==limit && (e==k || k==256))return o;
            break;
        }
        if(e<=o.level)break;
    }
    return o;
}
