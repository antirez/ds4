
#ifndef LLMS_DS4_PRODUCT603_H
#define LLMS_DS4_PRODUCT603_H
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef struct {
    uint64_t mask[32768][2];
    uint16_t id[32768],value[128][8];
    uint8_t code[128][1024];
    unsigned lo,hi,size,used;
} product603;
static product603 *product603_new(int index) {
    static const float e[8]={0,.5f,1,1.5f,2,3,4,6};
    product603 *p=calloc(1,sizeof(*p));if(!p)return NULL;
    p->lo=1;p->hi=index?43:126;p->size=index?32:16;
    for (unsigned s=p->lo;s<=p->hi;++s) {
        unsigned exp=s>>3,m=s&7u;
        float scale=index ? ldexpf(1,(int)s-28) : exp ? ldexpf(1.f+m*.125f,(int)exp-7) : (float)m/512.f;
        for (unsigned k=0;k<8;++k) {
            _Float16 v=(_Float16)(e[k]*scale);
            uint16_t a;memcpy(&a,&v,2);
            p->value[s][k]=a;
            if(a>=0x7c00u)continue;
            if(!p->id[a])p->id[a]=(uint16_t)++p->used;
            p->mask[a][s>>6]|=UINT64_C(1)<<(s&63u);

            if(a && !p->code[s][p->id[a]])p->code[s][p->id[a]]=(uint8_t)k;
        }
    }
    return p;
}
static int product603_encode(const product603 *p,const uint16_t *in,uint8_t *out,unsigned width) {
    const unsigned step=p->size;
    for(unsigned i=0;i<width;i+=step){
        uint64_t low=~UINT64_C(0),high=low;
        for(unsigned j=0;j<step;++j){
            const uint64_t *u=p->mask[in[i+j]&32767u];
            low&=u[0];high&=u[1];
        }
        if(!(low|high))return 0;
        const unsigned s=low?(unsigned)__builtin_ctzll(low):64u+(unsigned)__builtin_ctzll(high);
        out[width/2+i/step]=(uint8_t)s;
        const uint8_t *map=p->code[s];
        for(unsigned j=i;j<i+step;j+=2){
            const uint16_t a=in[j],b=in[j+1];
            out[j/2]=(uint8_t)(map[p->id[a&32767u]] | ((a>>12)&8u)
                       | (map[p->id[b&32767u]]<<4) | ((b>>8)&128u));
        }
    }
    return 1;
}
static int product603_decode(const product603 *p,const uint8_t *in,uint16_t *out,unsigned width) {
    const unsigned step=p->size;
    for(unsigned i=0;i<width;i+=step) {
        const unsigned s=in[width/2+i/step];
        if(s<p->lo||s>p->hi)return 0;
        const uint16_t *row=p->value[s];
        for(unsigned j=i;j<i+step;j+=2){
            const unsigned pair=in[j/2];
            const uint16_t a=row[pair&7u],b=row[(pair>>4)&7u];
            if(a>=0x7c00u||b>=0x7c00u)return 0;
            out[j]=a|((pair&8u)<<12);
            out[j+1]=b|((pair&128u)<<8);
        }
    }
    return 1;
}
#endif
