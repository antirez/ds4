
enum { MARK_CHUNK=512 };
typedef struct { int refs; uint32_t from, to; uint8_t rows[]; } mark_piece;
typedef struct ds41_mark {
    ds41_gpu_graph *of; uint64_t pair; uint32_t pos, upper; bool broken; mark_piece **saved;
    int *tokens; float *logits; uint8_t *tail; uint64_t tail_bytes; uint8_t *full; uint64_t full_bytes;
} ds41_mark;
static ds41_mark *marks[96]; static int marks_n; static uint32_t marks_top;
static uint64_t marks_copied, marks_back, marks_checked, marks_unequal;
static int marks_on(void) { static int on=-1; if (on<0) { const char *e=getenv("LLMS_DS4_MARKS"); on=!(e && *e=='0'); } return on; }
static uint64_t mark_width(const ds41_gpu_graph *g, int index) { (void)g; return index ? (index_half_on() ? 256u : 512u) : kv_fp4_on() ? 288u : kv_half_on() ? 1024u : 2048u; }
static uint32_t mark_row(int owner, uint32_t token) { return owner<3 ? token/2u : token; }
static uint64_t mark_bytes(const ds41_gpu_graph *g, uint32_t from, uint32_t to) { uint64_t n=0; for (int i=0;i<4;i++) n+=(uint64_t)(mark_row(i,to)-mark_row(i,from))*(mark_width(g,0)+mark_width(g,1)); return n; }
static uint32_t mark_chunks(uint32_t pos) { return (pos+MARK_CHUNK-1u)/MARK_CHUNK; }
static void marks_measure(void) { marks_top=0; for (int i=0;i<marks_n;i++) if (!marks[i]->broken && marks[i]->pos>marks_top) marks_top=marks[i]->pos; }
static void mark_drop(mark_piece **p) { if (*p && !--(*p)->refs) free(*p); *p=NULL; }
static void mark_let_go(ds41_mark *m) { for (uint32_t c=0;c<mark_chunks(m->pos);c++) mark_drop(&m->saved[c]); }
static bool mark_needs(const ds41_mark *m, const ds41_gpu_graph *g, uint32_t c, uint32_t first) { return m->of==g && !m->broken && m->pos>first && !m->saved[c]; }

static bool mark_move(ds41_gpu_graph *g, mark_piece *p, uint32_t to, bool out) {
    uint64_t at=0;
    for (int i=0;i<4;i++) for (int index=0;index<2;index++) {
        const uint64_t w=mark_width(g,index), first=mark_row(i,p->from), all=mark_row(i,p->to)-first, n=mark_row(i,to)-first; ds4_gpu_tensor *t=index ? g->index_cache[i] : g->compressed[i];
        if (n && !(out ? ds4_gpu_tensor_read(t,first*w,p->rows+at,n*w) : ds4_gpu_tensor_write(t,first*w,p->rows+at,n*w))) return false;
        at+=all*w; marks_copied+=n*w;
    }
    return true;
}

static void ds41_marks_before(ds41_gpu_graph *g, uint32_t q, uint32_t n, const ds41_mark *except) {
    if (q>=marks_top || !n) return; const uint32_t end=n>marks_top-q ? marks_top : q+n; bool still=false;
    for (uint32_t c=q/MARK_CHUNK;c*MARK_CHUNK<end;c++) {
        const uint32_t from=c*MARK_CHUNK, first=q>from ? q : from; uint32_t top=0; for (int i=0;i<marks_n;i++) if (marks[i]!=except && mark_needs(marks[i],g,c,first) && marks[i]->pos>top) top=marks[i]->pos;
        if (!top) continue; if (top>from+MARK_CHUNK) top=from+MARK_CHUNK;
        mark_piece *p=malloc(sizeof *p+mark_bytes(g,from,top)+1); if (p) { p->refs=0; p->from=from; p->to=top; } const bool ok=p && (still || (still=ds41_settled(g))) && mark_move(g,p,top,true);
        for (int i=0;i<marks_n;i++) { ds41_mark *m=marks[i]; if (m==except || !mark_needs(m,g,c,first)) continue; if (ok) { m->saved[c]=p; p->refs++; } else { m->broken=true; mark_let_go(m); } }
        if (p && !p->refs) free(p);
    }
}

static void ds41_marks_touch(const ds41_gpu_graph *g, uint32_t owner, uint32_t row) {
    const uint32_t token=owner<3u ? row*2u : row; if (!marks_n || token>=marks_top) return; bool any=false;
    for (int i=0;i<marks_n;i++) if (mark_needs(marks[i],g,token/MARK_CHUNK,token) && row<mark_row((int)owner,marks[i]->pos)) { static int told; if (told++<4) fprintf(stderr,"1214: a kept state of %u tokens lost row %u of owner %u, it will not be used\n",marks[i]->pos,row,owner); marks[i]->broken=any=true; mark_let_go(marks[i]); }
    if (any) marks_measure();
}
static void ds41_marks_end(const ds41_gpu_graph *g) { for (int i=0;i<marks_n;i++) if (marks[i]->of==g) { marks[i]->broken=true; marks[i]->of=NULL; mark_let_go(marks[i]); } marks_measure(); }
static ds41_mark *mark_of(const ds4_session_snapshot *snap) { for (int i=0;snap->ptr && i<marks_n;i++) if ((const uint8_t *)marks[i]==snap->ptr) return marks[i]; return NULL; }
static bool mark_free(ds4_session_snapshot *snap) {
    ds41_mark *m=mark_of(snap); if (!m) return false; mark_let_go(m); free(m->saved); free(m->tokens); free(m->logits); free(m->tail); free(m->full);
    for (int i=0;i<marks_n;i++) if (marks[i]==m) { marks[i]=marks[--marks_n]; break; } free(m); memset(snap,0,sizeof *snap); marks_measure(); return true;
}
static uint8_t *mark_full(ds4_session *s, uint64_t *n) {
    char e[160]=""; const uint64_t bytes=ds4_session_payload_bytes(s); uint8_t *p=bytes ? malloc(bytes+1) : NULL; FILE *f=p ? fmemopen(p,bytes+1,"wb") : NULL; *n=bytes; if (!f) { free(p); return NULL; }
    const int rc=ds4_session_save_payload(s,f,e,sizeof e); fclose(f); if (rc) { free(p); return NULL; } return p;
}
static uint64_t mark_tail(ds41_gpu_graph *g, uint32_t pos, uint8_t *b, int way) {
    ds41_state_span spans[54]; const uint32_t n=ds41_state_spans(g,pos,spans); uint64_t at=0;
    for (uint32_t i=0;i<n;i++) { if (span_is_compressed(g,spans[i].tensor) || span_is_index(g,spans[i].tensor)) continue; if (spans[i].bytes && way && !(way==1 ? ds4_gpu_tensor_read(spans[i].tensor,0,b+at,spans[i].bytes) : ds4_gpu_tensor_write(spans[i].tensor,0,b+at,spans[i].bytes))) return 0; at+=spans[i].bytes; }
    return at;
}
static int ds41_mark_save(ds4_session *s, ds4_session_snapshot *snap, char *err, size_t errlen) {
    ds41_gpu_graph *g=&s->ds41_graph;
    if (!s->ds41_graph_ready || !g->valid || g->pos!=(uint32_t)s->checkpoint.len || !g->pos || !ds41_settled(g)) { payload_set_err(err,errlen,"V4.1 graph has no complete frontier to save"); return 1; }
    ds4_session_snapshot_free(snap); if (marks_n==(int)(sizeof marks/sizeof *marks)) { payload_set_err(err,errlen,"too many kept states"); return 1; }
    ds41_mark *m=xcalloc(1,sizeof *m); m->of=g; m->pos=g->pos; m->upper=g->upper_from; m->saved=xcalloc(mark_chunks(m->pos)+1u,sizeof *m->saved); m->tail_bytes=mark_tail(g,m->pos,NULL,0); m->tail=xmalloc(m->tail_bytes+1);
    m->tokens=xmalloc((size_t)m->pos*sizeof(int)); memcpy(m->tokens,s->checkpoint.v,(size_t)m->pos*sizeof(int)); m->logits=xmalloc((size_t)DS4_N_VOCAB*sizeof(float)); memcpy(m->logits,s->logits,(size_t)DS4_N_VOCAB*sizeof(float));
    if (!mark_tail(g,m->pos,m->tail,1)) { free(m->saved); free(m->tokens); free(m->logits); free(m->tail); free(m); payload_set_err(err,errlen,"failed to read the session's window"); return 1; }
    if (getenv("LLMS_DS4_MARK_CHECK")) m->full=mark_full(s,&m->full_bytes);
    marks[marks_n++]=m; if (m->pos>marks_top) marks_top=m->pos; snap->ptr=(uint8_t *)m; snap->len=snap->cap=sizeof *m+m->tail_bytes; return 0;
}

static ds41_mark trail_view;
static uint64_t served_pair;
static const ds41_mark *trail_lo;
static bool trail_window(ds41_gpu_graph *g,const ds41_mark *hi) {
    static uint8_t layer[head_win];
    const uint32_t first=trail_lo->pos%128u, count=hi->pos-trail_lo->pos;
    const uint32_t n=count<128u-first?count:128u-first;
    const size_t w=head_win/128u;
    for(unsigned l=0;l<40;l++){
        const size_t a=(size_t)l*head_win;
        memcpy(layer,trail_lo->tail+a,head_win);
        memcpy(layer+first*w,hi->tail+a+first*w,n*w);
        if(count>n)memcpy(layer,hi->tail+a,(count-n)*w);
        if(!ds4_gpu_tensor_write(g->window[l],0,layer,head_win))return false;
    }
    return true;
}
static int ds41_mark_load(ds4_session *s, ds41_mark *m, char *err, size_t errlen) {
    ds41_gpu_graph *g=&s->ds41_graph; if (m->of!=g || m->broken || !s->ds41_graph_ready || m->pos>=g->ctx || !ds4_gpu_synchronize()) { payload_set_err(err,errlen,m->broken ? "the kept state was overwritten" : "the kept state belongs to another session"); return 1; }
    s->checkpoint_valid=false; g->valid=false; bool ok=true;
    for (uint32_t c=0;ok && c<mark_chunks(m->pos);c++) if (m->saved[c]) { ds41_marks_before(g,c*MARK_CHUNK,MARK_CHUNK,m); ok=mark_move(g,m->saved[c],m->pos<m->saved[c]->to ? m->pos : m->saved[c]->to,false); if (ok && m!=&trail_view) mark_drop(&m->saved[c]); }
    if (m->logits) memcpy(s->logits,m->logits,(size_t)DS4_N_VOCAB*sizeof(float)); ok=ok && (!m->logits || ds4_gpu_tensor_write(g->logits,0,s->logits,(uint64_t)DS4_N_VOCAB*4u)) && (m==&trail_view ? trail_window(g,m) : mark_tail(g,m->pos,m->tail,2)!=0);
    if (!ok) { payload_set_err(err,errlen,"failed to restore the kept state"); return 1; }
    served_pair=m->pair;
    marks_back++;
    ds41_graph_reset(g); for (uint32_t i=0;i<3 && i<m->pos;i++) g->history.tail[i]=(int32_t)g->token_map[m->tokens[m->pos-1u-i]];
    g->pos=m->pos; g->upper_from=m->upper; s->checkpoint.len=0; for (uint32_t i=0;i<m->pos;i++) token_vec_push(&s->checkpoint,m->tokens[i]); s->checkpoint_valid=true;
    if (m->full) { uint64_t n=0; uint8_t *now=mark_full(s,&n); marks_checked++; const bool same=now && n==m->full_bytes && !memcmp(now,m->full,n); uint64_t k=0; if (!same && now) while (k<n && k<m->full_bytes && now[k]==m->full[k]) k++; marks_unequal+=!same; fprintf(stderr,"1214: mark check %llu, %u tokens: %s%s, %llu unequal so far, %.1f MB moved\n",(unsigned long long)marks_checked,m->pos,same ? "equal" : "DIFFERS",same ? "" : now ? " inside" : " (no copy)",(unsigned long long)marks_unequal,(double)marks_copied/1e6); if (!same && now) fprintf(stderr,"1214: first at byte %llu of %llu\n",(unsigned long long)k,(unsigned long long)n); free(now); }
    return 0;
}

int ds4_session_keep_inside(ds4_session *s, int at, int end) {
    static int on=-1; if (on<0) { const char *e=getenv("LLMS_DS4_JOIN_READ"); on=!(e && *e=='0'); } inside.at=inside.got=0;
    if (!on || !marks_on() || !s || !ds4_session_is_ds41(s) || !s->ds41_graph_ready || s->distributed || s->engine->tp.active || s->sync_image_count || s->checkpoint_image_count || encoder_decoder_split_mode()!=2) return 0;
    const int place=at&~1; if (place<128 || end<=at || (!fresh_rows && (uint32_t)(end-place)+32u>replay_length) || ds4_gpu_llms_alt_off("joinread")) return 0;
    if (!inside.rows && !(inside.rows=ds4_gpu_tensor_alloc(40ull*head_win))) return 0;
    inside.layers=0; inside.at=(uint32_t)place; return place;
}

static int inside_mark(ds4_session *s, ds4_session_snapshot *snap, uint32_t at) {
    ds41_gpu_graph *g=&s->ds41_graph; const uint64_t bytes=40ull*head_win;
    if (!at || !g->valid || g->pos!=(uint32_t)s->checkpoint.len || at>=g->pos || !ds4_gpu_synchronize()) return 1;
    ds4_session_snapshot_free(snap); if (marks_n==(int)(sizeof marks/sizeof *marks)) return 1;
    ds41_mark *m=xcalloc(1,sizeof *m); m->tail=xmalloc(bytes+1); if (!ds4_gpu_tensor_read(inside.rows,0,m->tail,bytes)) { free(m->tail); free(m); return 1; }
    m->of=g; m->pos=at; m->upper=fresh_rows ? at : 0u; m->tail_bytes=bytes; m->saved=xcalloc(mark_chunks(at)+1u,sizeof *m->saved); m->tokens=xmalloc((size_t)at*sizeof(int)); memcpy(m->tokens,s->checkpoint.v,(size_t)at*sizeof(int));
    marks[marks_n++]=m; if (at>marks_top) marks_top=at; snap->ptr=(uint8_t *)m; snap->len=snap->cap=sizeof *m+bytes; return 0;
}
static uint64_t inside_kept, inside_lost;
int ds4_session_take_inside(ds4_session *s, ds4_session_snapshot *snap) {
    const uint32_t at=inside.got; inside.got=0;
    if (!inside_kept && !inside_lost) atexit_b(^{ fprintf(stderr,"1214: states kept inside a read %llu, not kept %llu\n",(unsigned long long)inside_kept,(unsigned long long)inside_lost); });
    inside_lost++; if (inside_mark(s,snap,at)) return 1; inside_lost--; inside_kept++;
    if (getenv("LLMS_DS4_MARK_CHECK")) {
        const ds41_gpu_graph *g=&s->ds41_graph; const ds41_mark *m=mark_of(snap); uint8_t *now=xmalloc(head_win); unsigned rows=0, bad=0; const uint64_t w=head_win/128;
        for (uint32_t il=0;il<40u;il++) if (ds4_gpu_tensor_read(g->window[il],0,now,head_win)) for (uint32_t r=g->pos-128u;r<at;r++) { rows++; bad+=memcmp(now+r%128u*w,m->tail+il*(uint64_t)head_win+r%128u*w,w)!=0; }
        free(now); fprintf(stderr,"1214: inside check, %u of %u tokens: %u rows in both windows, %u DIFFER\n",at,g->pos,rows,bad);
    }
    return 0;
}

static ds41_mark *ds41_mark_nearest(const ds41_gpu_graph *g, const ds4_tokens *prompt) {
    ds41_mark *best=NULL;
    if(!marks_on() || !prompt->len)return NULL;
    for(int i=0;i<marks_n;i++) {
        ds41_mark *m=marks[i];
        if(m->of!=g || m->broken || m->pos>(uint32_t)prompt->len ||
           (!m->logits && m->pos==(uint32_t)prompt->len))continue;
        const bool span=m->pair && !m->logits;
        if(!span && best && best->pos>=m->pos)continue;
        if(memcmp(m->tokens,prompt->v,(size_t)m->pos*sizeof(int)))continue;
        if(!best || best->pos<m->pos)best=m;
        if(!span)continue;
        for(int j=0;j<marks_n;j++) {
            const ds41_mark *hi=marks[j];
            if(hi->pair!=m->pair || !hi->logits || hi->broken || hi->of!=g)continue;
            if(hi->pos<=best->pos)break;
            uint32_t common=m->pos;
            const uint32_t end=hi->pos<(uint32_t)prompt->len?hi->pos:(uint32_t)prompt->len-1;
            while(common<end && hi->tokens[common]==prompt->v[common])++common;
            common&=~1u;
            if(common>best->pos && common<hi->pos){

                trail_lo=m;
                trail_view=*hi; trail_view.pos=common; trail_view.upper=m->upper;
                trail_view.logits=NULL; trail_view.full=NULL;
                best=&trail_view;
            }
            break;
        }
    }
    return best;
}

static bool trail_near(const ds4_session *s, uint32_t len) {
    for (int i=0;i<marks_n;i++) { const ds41_mark *m=marks[i]; if ((m->logits || m->pos<len) && m->of==&s->ds41_graph && !m->broken && m->pos<=len && len-m->pos<64u && !memcmp(m->tokens,s->checkpoint.v,(size_t)m->pos*sizeof(int))) return true; }
    return false;
}
static void ds41_trail(ds4_session *s, uint32_t place) {
    static ds4_session_snapshot trail[3]; static int at, on=-1; if (on<0) { const char *e=getenv("LLMS_DS4_TRAIL"); on=!(e && *e=='0'); }
    if (!on || !marks_on() || !s || !ds4_session_is_ds41(s) || s->distributed || s->sync_image_count || s->checkpoint_image_count || !s->checkpoint_valid || s->checkpoint.len<256) return; const uint32_t len=(uint32_t)s->checkpoint.len;
    static uint64_t serial;
    ds41_mark *lo=NULL;
    if (place>=256u) {
        if (!trail_near(s,place) && !inside_mark(s,&trail[at],place)) {
            lo=mark_of(&trail[at]); at=(at+1)%3;
        }
    } else if (trail_near(s,len)) return;

    if (!lo && served_pair) {
        unsigned slots=0;
        for(unsigned i=0;i<3;i++){
            const ds41_mark *v=mark_of(&trail[i]);
            if(v && !v->broken && v->of==&s->ds41_graph && v->pair==served_pair)
                slots|=1u<<i;
        }
        if(slots==3 || slots==5 || slots==6)at=__builtin_ctz(7u^slots);
    }
    char e[160]="";
    if (!ds4_session_save_snapshot(s,&trail[at],e,sizeof e)) {
        ds41_mark *hi=mark_of(&trail[at]); at=(at+1)%3;
        if(lo && hi && !lo->broken && lo->pos<hi->pos && hi->pos-lo->pos<=128 &&
           hi->tail_bytes>=lo->tail_bytes && !fresh_rows) lo->pair=hi->pair=++serial;
    }
}
