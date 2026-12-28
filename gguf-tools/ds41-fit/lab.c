/* Feed one causal token stream through the shipping layer-major prefill.
 * Compare its last position with the regular generation head. */
#define _POSIX_C_SOURCE 200809L
#include "../../ds4.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <string.h>

#ifdef __APPLE__
unsigned ds41_fit_layers_encoded(void);
#endif

static void fail(const char *msg) {
    fprintf(stderr,"lab: %s\n",msg);
    exit(1);
}
int main(int argc, char **argv) {
    if (argc != 4) fail("usage: ds41-fit MODEL TOKENS OUTPUT");
    FILE *in=fopen(argv[2],"r");
    if (!in) fail("open tokens");
    int n;
    if (fscanf(in,"%d",&n)!=1 || n<256 || n>32768 || n%2048)
        fail("use a multiple of 2048 tokens");
    ds4_tokens p={0};
    for (int i=0; i<n; i++) {
        int id;
        if (fscanf(in,"%d",&id)!=1 || id<0 || id>=129280) fail("bad token id");
        ds4_tokens_push(&p,id);
    }
    fclose(in);
    setenv("DS4_METAL_DISABLE_V41_DECODER_SUFFIX","1",1);
    setenv("DS4_METAL_DISABLE_V41_ENCODER_RESIDENCY","1",1);
    setenv("DS4_METAL_V41_SSD_LOOKAHEAD","0",1);
    if (getenv("LAB_ONLY_ACT")) {
        unsetenv("LAB_OUT");
        setenv("LAB_ACT",argv[3],1);
    } else {
        setenv("LAB_OUT",argv[3],1);
    }
#ifndef __APPLE__
    if (getenv("LAB_SCALES")) fail("experimental scale adjustments require Metal");
#endif
    if (getenv("LAB_NATIVE")) {
#ifdef __APPLE__
        const char *table = getenv("LAB_TABLE");
        char source[1024];
        if (!table || snprintf(source,sizeof(source),"%s/moe.metal",table) >= (int)sizeof(source))
            fail("LAB_NATIVE requires a prepared LAB_TABLE directory");
        setenv("DS4_METAL_MOE_SOURCE",source,1);
        setenv("DS4_METAL_DISABLE_ROUTED_MPP_PACKED","1",1);
#else
        fail("experimental encoding requires Metal");
#endif
    }
    const int ctx=32768;
    ds4_engine_options opt={
#ifdef __APPLE__
        .backend=DS4_BACKEND_METAL,
#else
        .backend=DS4_BACKEND_CUDA,
#endif
        .model_path=argv[1], .context_size=ctx,.placement_ctx_hint=ctx,
        .placement_session_count_hint=1,.ssd_streaming=true,
        .ssd_streaming_cache_bytes=(uint64_t)32<<30};
    ds4_engine *e=NULL;
    ds4_session *s=NULL;
    if (ds4_engine_open(&e,&opt) || !ds4_engine_is_deepseek41(e) ||
        ds4_engine_vocab_size(e)!=129280 || ds4_session_create(&s,e,ctx)) fail("engine");
    char err[512]={0};
    if (ds4_session_sync(s,&p,err,sizeof(err))) fail(err);
#ifdef __APPLE__
    if ((getenv("LAB_NATIVE") || getenv("LAB_SCALES")) && ds41_fit_layers_encoded()!=40)
        fail("the stream bypassed the experimental encoder");
#endif
    int V=ds4_engine_vocab_size(e);
    if (getenv("LAB_OUT")) {
        float *a=malloc(2*V*sizeof(float)), *b=a+V;
        char path[1024];
        snprintf(path,sizeof(path),"%s/39.logits",argv[3]);
        FILE *f=fopen(path,"rb");
        if (!f || fseeko(f, getenv("LAB_COMPACT") ? 0 : (off_t)(n-1)*V*4, SEEK_SET) || fread(b,4,V,f)!=(size_t)V ||
            fgetc(f)!=EOF || ds4_session_copy_logits(s,a,V)!=V) fail("last logits");
        fclose(f);
        double d=0,u=0;
        for(int i=0;i<V;i++) {
            double diff=(double)a[i]-b[i];
            d+=diff*diff;u+=(double)a[i]*a[i];
        }
        free(a);
        fprintf(stderr,"last logits relative error %.9g\n",sqrt(d/u));
        if (!(u>0 && d/u < .0001)) fail("bad final logits");
    }
    ds4_tokens_free(&p);
    ds4_session_free(s);
    ds4_engine_close(e);
    fprintf(stderr,"finished %d\n",n);
    return 0;
}
