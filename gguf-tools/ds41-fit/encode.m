/* Offline encoder for one GGUF. The parent supplies a validated schedule of
 * (input offset, output offset, shape, type, importance) rows on stdin.
 * A short read or a failed command buffer always leaves an unpublished file. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <string.h>
#include <unistd.h>
#include <stdio.h>
#include <stdlib.h>

static void check(bool ok, const char *why) {
    if (!ok) {
        fprintf(stderr, "encode: %s\n", why);
        exit(1);
    }
}

static void transfer(int fd, void *p, size_t n, off_t start, bool write) {
    const size_t chunk = 1u << 20;
    dispatch_apply((n+chunk-1)/chunk, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),
                   ^(size_t i) {
        size_t pos = chunk*i, left = MIN(chunk,n-pos);
        while (left) {
            ssize_t k = write ? pwrite(fd,(char *)p+pos,left,start+pos)
                              : pread(fd,(char *)p+pos,left,start+pos);
            if (k < 0 && errno == EINTR) continue;
            check(k > 0, write ? "write failed" : "short input");
            pos += k;
            left -= k;
        }
    });
}

int main(int argc, char **argv) {
    @autoreleasepool {
        check(argc==4, "usage: encode native.gguf partial.gguf encode.metal");
        int in = open(argv[1],O_RDONLY), out = open(argv[2],O_RDWR);
        check(in>=0 && out>=0, "cannot open files");
        fcntl(in,F_NOCACHE,1);
        fcntl(out,F_NOCACHE,1);
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError *err = nil;
        NSString *code = [NSString stringWithContentsOfFile:@(argv[3])
                             encoding:NSUTF8StringEncoding error:&err];
        id<MTLLibrary> lib = code ? [dev newLibraryWithSource:code options:nil error:&err] : nil;
        if (!lib) { NSLog(@"%@",err); return 1; }
        id<MTLComputePipelineState> kernels[3];
        for (int i=0;i<3;++i) {
            id<MTLFunction> f = [lib newFunctionWithName:i==2 ? @"refine_m5" : i ? @"lab_down" : @"lab_encode"];
            kernels[i] = f ? [dev newComputePipelineStateWithFunction:f error:&err] : nil;
            if (!kernels[i]) { NSLog(@"%@",err); return 1; }
        }
        check(kernels[0].threadExecutionWidth==32 && kernels[1].threadExecutionWidth==32,
              "encoder needs SIMD groups of 32 threads");
        id<MTLBuffer> mx = [dev newBufferWithLength:768ul<<20 options:MTLResourceStorageModeShared];
        id<MTLBuffer> dst = [dev newBufferWithLength:512ul<<20 options:MTLResourceStorageModeShared];
        id<MTLBuffer> imp = [dev newBufferWithLength:32ul<<20 options:MTLResourceStorageModeShared];
        check(mx && dst && imp,"cannot allocate staging buffers");
        id<MTLBuffer> pc=nil, original=nil;
        long long a,b;
        unsigned cols,rows,experts,down;
        char path[4096];
        unsigned count=0;
        while (scanf("%lld %lld %u %u %u %u %4095[^\n]",&a,&b,&cols,&rows,&experts,&down,path)==7) {
            check(cols && rows && cols%256==0 && experts && down<2,"invalid shape");
            const size_t weights = (size_t)cols*rows;
            size_t raw = weights/32*17, packed = weights/256*(down ? 84 : 66);
            unsigned batch = (unsigned)MIN(mx.length/raw, dst.length/packed);
            const size_t channels = (size_t)cols*experts;
            check(batch && channels<=imp.length/sizeof(float),"unsupported matrix size");
            float *ip = imp.contents;
            bool refine=strncmp(path,"pc:",3)==0;
            if (refine) {
                size_t bytes=cols*4*sizeof(float);
                check(!down && kernels[2].threadExecutionWidth==32,"unsupported calibration");
                if (!original) original=[dev newBufferWithLength:dst.length options:MTLResourceStorageModeShared];
                if (!pc) pc=[dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
                check(original && pc && pc.length==bytes,"PC buffers");
                FILE *fp=fopen(path+3,"rb");
                check(fp && fread(pc.contents,1,bytes,fp)==bytes && fgetc(fp)==EOF,"bad Mistral calibration");
                fclose(fp);
            }
            if (refine || strcmp(path,"-")==0) {
                for (size_t k=0;k<channels;k++) ip[k]=1;
            } else {
                FILE *fp=fopen(path,"rb");
                const size_t unit=down ? 2 : 4;
                check(fp && fread(ip,unit,channels,fp)==channels && fgetc(fp)==EOF,"bad importance file");
                fclose(fp);
                if (down) for (size_t k=channels;k--;) {
                    __fp16 val;
                    memcpy(&val,(char *)ip+2*k,2);
                    ip[k]=val;
                }
                for (size_t k=0;k<channels;k++) check(isfinite(ip[k]) && ip[k]>=0,"invalid importance");
            }
            for (unsigned first=0;first<experts;first+=batch) @autoreleasepool {
                unsigned n=MIN(batch,experts-first);
                transfer(in,mx.contents,n*raw,a+first*raw,false);
                transfer(out,dst.contents,n*packed,b+first*packed,false);
                id<MTLCommandBuffer> cb=[queue commandBuffer];
                if (refine) {
                    id<MTLBlitCommandEncoder> blit=[cb blitCommandEncoder];
                    [blit copyFromBuffer:dst sourceOffset:0 toBuffer:original destinationOffset:0 size:n*packed];
                    [blit endEncoding];
                }
                id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
                [enc setComputePipelineState:kernels[down]];
                [enc setBuffer:dst offset:0 atIndex:0];
                [enc setBuffer:mx offset:0 atIndex:1];
                [enc setBuffer:imp offset:(size_t)first*cols*sizeof(float) atIndex:2];
                float gain=1;
                [enc setBytes:&gain length:sizeof(gain) atIndex:3];
                [enc dispatchThreads:MTLSizeMake(n*weights/16,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                [enc endEncoding];
                if (refine) {
                    enc=[cb computeCommandEncoder];
                    [enc setComputePipelineState:kernels[2]];
                    [enc setBuffer:dst offset:0 atIndex:0];
                    [enc setBuffer:mx offset:0 atIndex:1];
                    [enc setBuffer:original offset:0 atIndex:2];
                    [enc setBuffer:pc offset:0 atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(n*rows*32,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                    [enc endEncoding];
                }
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status!=MTLCommandBufferStatusCompleted) { NSLog(@"%@",cb.error); return 1; }
                transfer(out,dst.contents,n*packed,b+first*packed,true);
            }
            fprintf(stderr,"encoded %u @%lld\n",++count,b);
        }
        check(feof(stdin) && count>0 && fsync(out)==0,"incomplete schedule or failed sync");
        printf("%u\n",count);
        close(in);
        close(out);
    }
    return 0;
}
