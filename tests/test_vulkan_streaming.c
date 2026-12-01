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
    puts("Vulkan SSD streaming parity, eviction and read recovery passed");
    return 0;
}
