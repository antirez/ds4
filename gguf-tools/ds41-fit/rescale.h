/* Test rounded half scales in private staging buffers. The source GGUF
 * is never modified. The second value is another gain for a trellis
 * block, or the offset scale of a retained Q2_K block. */
#ifndef DS41_RESCALE_H
#define DS41_RESCALE_H
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    uint64_t base, stride;
    uint32_t experts, rows, blocks, count;
    float *gain;
    int8_t *step;
} fit_scales;

static fit_scales fit_load_scales(const char *dir, int layer, uint64_t base,
                                  uint32_t ne, uint32_t rows, uint32_t cols) {
    char path[1024];
    if (snprintf(path,sizeof(path),"%s/%02d.scale",dir,layer) >= (int)sizeof(path)) abort();
    FILE *f = fopen(path,"rb");
    if (!f) { perror(path); abort(); }
    const size_t max = (size_t)ne*rows;
    const size_t steps = max*(cols/128);
    if (cols % 256 || fseek(f,0,SEEK_END)) abort();
    long len = ftell(f);
    if (len <= 0 || fseek(f,0,SEEK_SET)) abort();
    /* One float per layer, expert or row. The block experiment stores
     * a single step size followed by directions for each 128 weights. */
    const int block = (size_t)len == sizeof(float)+steps;
    size_t n = block ? 1 : (size_t)len/sizeof(float);
    if (n != 1 && n != ne && n != max) abort();
    float *v = malloc(n*sizeof(*v));
    if (!v || fread(v,sizeof(*v),n,f)!=n) abort();
    int8_t *step = NULL;
    if (block) {
        step = malloc(steps);
        if (!step || fread(step,1,steps,f)!=steps || !(v[0]>=0 && v[0]<1)) abort();
    } else {
        for (size_t i=0; i<n; i++) if (!(v[i]>0 && v[i]<4)) abort();
    }
    if (fgetc(f)!=EOF || ferror(f)) abort();
    fclose(f);
    return (fit_scales){base,(uint64_t)rows*(cols/256)*84,ne,rows,cols/256,(uint32_t)n,v,step};
}

static void fit_apply(const fit_scales *s, uint32_t e, void *data) {
    if (e >= s->experts) abort();
    unsigned char *p = data;
    const int8_t *step = s->step ? s->step+(size_t)e*s->rows*s->blocks*2 : NULL;
    for (uint32_t row=0; row<s->rows; row++) {
        const float k = s->gain[s->count==1 ? 0 : s->count==s->experts ? e : e*s->rows+row];
        for (uint32_t b=0; b<s->blocks; b++,p+=84) {
            __fp16 d[2];
            memcpy(d,p+80,sizeof(d));
            const int trellis = d[0]<0;
            if (step) {
                if (abs(step[0])>1 || abs(step[1])>1 || (!trellis && step[0]!=step[1])) abort();
                d[0] *= 1.f+k*step[0];
                d[1] *= 1.f+k*step[1];
                step+=2;
            } else {
                d[0] *= k;
                d[1] *= k;
            }
            if ((d[0]<0) != trellis || (trellis && !(d[1]<0))) abort();
            uint16_t bits[2];
            memcpy(bits,d,sizeof(bits));
            if ((bits[0]&0x7c00)==0x7c00 || (bits[1]&0x7c00)==0x7c00) abort();
            memcpy(p+80,d,sizeof(d));
        }
    }
}
#endif
