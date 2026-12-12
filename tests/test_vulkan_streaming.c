#define _POSIX_C_SOURCE 200809L
#include "ds4_vulkan.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Same IQ2 gate/up and padded Q2 down layout as the 64 GB Qwen model.
 * Exercise eviction while commands are pending, hits, cold mode, and I/O
 * failure recovery. No model download is needed for this test. */
int main(void) {
    enum { E=256, FF=640, NE=4, NS=2, MAXT=9, DFF=768 };
    const uint64_t gb=(E/256)*66*FF, db=(DFF/256)*84*E;
    const uint64_t go=256, uo=go+NE*gb, dw=uo+NE*gb, size=dw+NE*db;
    const uint64_t slot=((gb+255)&~255ull)*2+((db+255)&~255ull);
    unsigned char *model=calloc(1,size); assert(model);
    for (uint64_t o=go;o<dw;o+=66) {
        uint16_t h=0x1800; memcpy(model+o,&h,2);
        for (int j=2;j<66;j++) model[o+j]=(unsigned char)(j*13+o/66);
    }
    for (uint64_t o=dw;o<size;o+=84) {
        memset(model+o,0x23,16); memset(model+o+16,0x59,64);
        uint16_t h=0x2000; memcpy(model+o+80,&h,2); memcpy(model+o+82,&h,2);
    }
    FILE *file=tmpfile(); assert(file); int fd=fileno(file);
    assert(fwrite(model,1,size,file)==size && fflush(file)==0);
    for (uint32_t T=1;T<=MAXT;T+=8) {
        assert(ds4_gpu_init() && ds4_vulkan_set_power(90)==0);
        assert(ds4_gpu_set_model_fd(fd) && ds4_gpu_set_model_map(model,size));
        ds4_gpu_tensor *x=ds4_gpu_tensor_alloc(T*E*4),*sel=ds4_gpu_tensor_alloc(T*NS*4);
        ds4_gpu_tensor *lists=ds4_gpu_tensor_alloc(NE*T*4),*counts=ds4_gpu_tensor_alloc(NE*4);
        ds4_gpu_tensor *mid=ds4_gpu_tensor_alloc(T*NS*FF*4),*part=ds4_gpu_tensor_alloc(T*NS*E*4);
        float *input=malloc(T*E*4),*want=malloc(T*NS*E*4),*got=malloc(T*NS*E*4);
        int32_t ids[MAXT*NS];
        for (uint32_t i=0;i<T*E;i++) input[i]=sinf((float)i*.13f)*.2f;
        for (uint32_t i=0;i<T*NS;i++) ids[i]=(i+i/NS)%NE;
        assert(ds4_gpu_tensor_write(x,0,input,T*E*4) && ds4_gpu_tensor_write(sel,0,ids,T*NS*4));
        assert(ds4_gpu_qwen4_moe_build_lists_tensor(lists,counts,sel,T,NS,NE,T));
        if (T==1) {
            assert(ds4_gpu_qwen4_moe_mid_tensor(mid,x,sel,model,size,go,uo,16,NE,T,NS,E,FF,0,0,UINT32_MAX));
            assert(ds4_gpu_qwen4_moe_down_tensor(part,mid,sel,model,size,dw,10,NE,T,NS,FF,E,0,UINT32_MAX));
        } else {
            assert(ds4_gpu_qwen4_moe_mm_mid_tensor(mid,x,lists,counts,model,size,go,uo,16,NE,T,NS,NS,E,FF,T));
            assert(ds4_gpu_qwen4_moe_mm_down_tensor(part,mid,lists,counts,model,size,dw,10,NE,T,NS,NS,FF,E,T));
        }
        assert(ds4_gpu_tensor_read(part,0,want,T*NS*E*4));
        ds4_gpu_model_map_free(model);
        uint64_t off=0,bytes=256;
        assert(ds4_gpu_set_model_map_spans(model,size,&off,&bytes,1,bytes));
        for (uint32_t capacity=1;capacity<=NE;capacity*=2) for (int cold=0;cold<=1;cold++) {
            assert(ds4_vulkan_streaming_configure(fd,capacity*slot,slot,NE,cold));
            for (int repeat=0;repeat<2;repeat++) {
                assert(ds4_gpu_begin_commands());
                assert(ds4_vulkan_qwen4_stream_moe(mid,part,x,lists,counts,model,size,go,uo,dw,16,10,NE,T,NS,E,FF,T));
                assert(ds4_gpu_end_commands() && ds4_gpu_tensor_read(part,0,got,T*NS*E*4));
                for (uint32_t i=0;i<T*NS*E;i++) {
                    if (!isfinite(got[i]) || fabsf(got[i]-want[i])>1e-6f) {
                        fprintf(stderr,"T=%u capacity=%u cold=%d i=%u got=%g want=%g\n",T,capacity,cold,i,got[i],want[i]); abort();
                    }
                }
            }
        }
        if (T==1) {
            assert(ds4_vulkan_streaming_configure(fd,2*slot,slot,NE,0));
            assert(ds4_vulkan_qwen4_stream_moe(mid,part,x,lists,counts,model,size,go,uo,dw,16,10,NE,T,NS,E,FF,T));
            int32_t other[]={2,3};
            assert(ds4_gpu_tensor_write(sel,0,other,sizeof(other)));
            assert(ds4_gpu_qwen4_moe_build_lists_tensor(lists,counts,sel,T,NS,NE,T));
            assert(ftruncate(fd,256)==0);
            assert(!ds4_vulkan_qwen4_stream_moe(mid,part,x,lists,counts,model,size,go,uo,dw,16,10,NE,T,NS,E,FF,T));
            /* Expert 1 survives eviction and must remain usable even while
             * the file is still truncated: failed jobs cannot poison hits. */
            int32_t one_count[]={0,1,0,0},one_list[]={0,0,0,0};
            assert(ds4_gpu_tensor_write(counts,0,one_count,sizeof(one_count)));
            assert(ds4_gpu_tensor_write(lists,0,one_list,sizeof(one_list)));
            assert(ds4_vulkan_qwen4_stream_moe(mid,part,x,lists,counts,model,size,go,uo,dw,16,10,NE,T,NS,E,FF,T));
            assert(pwrite(fd,model,size,0)==(ssize_t)size);
            assert(ds4_gpu_tensor_write(sel,0,ids,T*NS*4));
            assert(ds4_gpu_qwen4_moe_build_lists_tensor(lists,counts,sel,T,NS,NE,T));
        }
        assert(ds4_vulkan_streaming_configure(fd,slot,slot,NE,0));
        assert(ftruncate(fd,256)==0);
        assert(!ds4_vulkan_qwen4_stream_moe(mid,part,x,lists,counts,model,size,go,uo,dw,16,10,NE,T,NS,E,FF,T));
        assert(pwrite(fd,model,size,0)==(ssize_t)size);
        assert(ds4_vulkan_qwen4_stream_moe(mid,part,x,lists,counts,model,size,go,uo,dw,16,10,NE,T,NS,E,FF,T));
        ds4_gpu_tensor_free(part); ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(counts);
        ds4_gpu_tensor_free(lists); ds4_gpu_tensor_free(sel); ds4_gpu_tensor_free(x);
        free(input); free(want); free(got); ds4_gpu_cleanup();
    }
    fclose(file); free(model);
    /* Qwen4-35B formats: Q4_K (12/12) and BF16 (30/30) routed experts. */
    const uint32_t fmt_types[2] = { 12u, 30u };
    for (int fi = 0; fi < 2; fi++) {
        const uint32_t wt = fmt_types[fi];
        enum { E35 = 256, F35 = 256, NE35 = 4, NS35 = 2, T35 = 9 };
        const uint64_t rb_g = wt == 12u ? (uint64_t)(E35 / 256) * 144u : (uint64_t)E35 * 2u;
        const uint64_t rb_d = wt == 12u ? (uint64_t)(F35 / 256) * 144u : (uint64_t)F35 * 2u;
        const uint64_t gb35 = rb_g * F35, db35 = rb_d * E35;
        const uint64_t go35 = 256, uo35 = go35 + NE35 * gb35, dw35 = uo35 + NE35 * gb35, sz35 = dw35 + NE35 * db35;
        const uint64_t slot35 = ((gb35 + 255) & ~255ull) * 2 + ((db35 + 255) & ~255ull);
        unsigned char *m35 = calloc(1, sz35); assert(m35);
        if (wt == 12u) {
            for (uint64_t o = go35; o < sz35; o += 144) {
                uint16_t d = 0x1400, dm = 0x1400;
                memcpy(m35 + o, &d, 2); memcpy(m35 + o + 2, &dm, 2);
                memset(m35 + o + 4, 0x15, 12);
                for (int j = 0; j < 128; j++) m35[o + 16 + j] = (unsigned char)((j * 7 + o / 144) & 0xff);
            }
        } else {
            uint16_t *bf = (uint16_t *)(m35 + go35);
            for (uint64_t i = 0; i < (sz35 - go35) / 2; i++) {
                float v = sinf((float)i * 0.07f) * 0.05f;
                uint32_t u; memcpy(&u, &v, 4); bf[i] = (uint16_t)(u >> 16);
            }
        }
        FILE *f35 = tmpfile(); assert(f35); int fd35 = fileno(f35);
        assert(fwrite(m35, 1, sz35, f35) == sz35 && fflush(f35) == 0);
        for (uint32_t T = 1; T <= T35; T += 8) {
            assert(ds4_gpu_init() && ds4_vulkan_set_power(90) == 0);
            assert(ds4_gpu_set_model_fd(fd35) && ds4_gpu_set_model_map(m35, sz35));
            ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(T * E35 * 4), *sel = ds4_gpu_tensor_alloc(T * NS35 * 4);
            ds4_gpu_tensor *lists = ds4_gpu_tensor_alloc(NE35 * T * 4), *counts = ds4_gpu_tensor_alloc(NE35 * 4);
            ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc(T * NS35 * F35 * 4), *part = ds4_gpu_tensor_alloc(T * NS35 * E35 * 4);
            float *in35 = malloc(T * E35 * 4), *want35 = malloc(T * NS35 * E35 * 4), *got35 = malloc(T * NS35 * E35 * 4);
            int32_t ids35[T35 * NS35];
            for (uint32_t i = 0; i < T * E35; i++) in35[i] = cosf((float)i * 0.11f) * 0.25f;
            for (uint32_t i = 0; i < T * NS35; i++) ids35[i] = (int32_t)((i + i / NS35) % NE35);
            assert(ds4_gpu_tensor_write(x, 0, in35, T * E35 * 4) && ds4_gpu_tensor_write(sel, 0, ids35, T * NS35 * 4));
            assert(ds4_gpu_qwen4_moe_build_lists_tensor(lists, counts, sel, T, NS35, NE35, T));
            if (T == 1) {
                assert(ds4_gpu_qwen4_moe_mid_tensor(mid, x, sel, m35, sz35, go35, uo35, wt, NE35, T, NS35, E35, F35, 0, 0, UINT32_MAX));
                assert(ds4_gpu_qwen4_moe_down_tensor(part, mid, sel, m35, sz35, dw35, wt, NE35, T, NS35, F35, E35, 0, UINT32_MAX));
            } else {
                assert(ds4_gpu_qwen4_moe_mm_mid_tensor(mid, x, lists, counts, m35, sz35, go35, uo35, wt, NE35, T, NS35, NS35, E35, F35, T));
                assert(ds4_gpu_qwen4_moe_mm_down_tensor(part, mid, lists, counts, m35, sz35, dw35, wt, NE35, T, NS35, NS35, F35, E35, T));
            }
            assert(ds4_gpu_tensor_read(part, 0, want35, T * NS35 * E35 * 4));
            ds4_gpu_model_map_free(m35);
            uint64_t off35 = 0, b35 = 256;
            assert(ds4_gpu_set_model_map_spans(m35, sz35, &off35, &b35, 1, b35));
            assert(ds4_vulkan_streaming_configure(fd35, 2 * slot35, slot35, NE35, 0));
            assert(ds4_gpu_begin_commands());
            assert(ds4_vulkan_qwen4_stream_moe(mid, part, x, lists, counts, m35, sz35, go35, uo35, dw35, wt, wt, NE35, T, NS35, E35, F35, T));
            assert(ds4_gpu_end_commands() && ds4_gpu_tensor_read(part, 0, got35, T * NS35 * E35 * 4));
            for (uint32_t i = 0; i < T * NS35 * E35; i++) {
                float tol = 1e-5f * fmaxf(1.0f, fabsf(want35[i]));
                if (!isfinite(got35[i]) || fabsf(got35[i] - want35[i]) > tol) {
                    fprintf(stderr, "wt=%u T=%u i=%u got=%g want=%g\n", wt, T, i, got35[i], want35[i]); abort();
                }
            }
            ds4_gpu_tensor_free(part); ds4_gpu_tensor_free(mid); ds4_gpu_tensor_free(counts);
            ds4_gpu_tensor_free(lists); ds4_gpu_tensor_free(sel); ds4_gpu_tensor_free(x);
            free(in35); free(want35); free(got35); ds4_gpu_cleanup();
        }
        fclose(f35); free(m35);
    }
    puts("Vulkan SSD streaming parity, eviction and read recovery passed");
    return 0;
}
