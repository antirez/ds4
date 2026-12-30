
#ifndef LLMS_DS4_TABLE615_H
#define LLMS_DS4_TABLE615_H
#include "product.h"
#if defined(__aarch64__) && defined(__ARM_NEON) && __BYTE_ORDER__==__ORDER_LITTLE_ENDIAN__
#include <arm_neon.h>
#define LLMS_DS4_TABLE615_AVAILABLE 1
typedef struct { uint8x16_t lo[128],hi[128]; } table615;
static void prepare615(table615 *t,const product603 *p) {
    for(unsigned i=p->lo;i<=p->hi;i++){
        const uint16x8_t a=vld1q_u16(p->value[i]);
        const uint8x8_t l=vmovn_u16(a),h=vshrn_n_u16(a,8);
        t->lo[i]=vcombine_u8(l,l);
        t->hi[i]=vcombine_u8(h,vorr_u8(h,vdup_n_u8(128)));
    }
}
static inline uint8x16_t unpack615(const table615 *t,unsigned s,const uint8_t *src,uint16_t *out) {
    const uint8x8_t u=vld1_u8(src);
    const uint8x8x2_t a=vzip_u8(vand_u8(u,vdup_n_u8(15)),vshr_n_u8(u,4));
    const uint8x16_t k=vcombine_u8(a.val[0],a.val[1]);
    const uint8x16_t lo=vqtbl1q_u8(t->lo[s],k),hi=vqtbl1q_u8(t->hi[s],k);
    vst1q_u16(out,vreinterpretq_u16_u8(vzip1q_u8(lo,hi)));
    vst1q_u16(out+8,vreinterpretq_u16_u8(vzip2q_u8(lo,hi)));
    return hi;
}
static int decode615(const table615 *t,const product603 *p,const uint8_t *src,uint16_t *out,unsigned width) {
    const unsigned step=p->size;
    if(width%step)return 0;
    for(unsigned i=0;i<width;i+=step) {
        const unsigned s=src[width/2+i/step];
        if(s<p->lo||s>p->hi)return 0;
        uint8x16_t h=unpack615(t,s,src+i/2,out+i);
        if(step==32) {
            h=vmaxq_u8(vandq_u8(h,vdupq_n_u8(127)),
                       vandq_u8(unpack615(t,s,src+i/2+8,out+i+16),vdupq_n_u8(127)));
            if(vmaxvq_u8(h)>=124)return 0;
        }

    }
    return 1;
}
#else
typedef struct { int unused; } table615;
static void prepare615(table615 *t,const product603 *p){(void)t;(void)p;}
static int decode615(const table615 *t,const product603 *p,const uint8_t *src,uint16_t *out,unsigned width){
    (void)t;return product603_decode(p,src,out,width);
}
#endif
#endif
