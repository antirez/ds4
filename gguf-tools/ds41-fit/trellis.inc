/* Offline evaluation. Compress the original native projections in the
 * layer staging buffers, discarding them after the layer has run. This lets us
 * try new encodings without writing another full model to disk. */
#include "rescale.h"
static unsigned lab_layers;
unsigned ds41_fit_layers_encoded(void) {
    return lab_layers;
}

static void lab_encode_layer(ds4_gpu_stream_layers *s, uint32_t layer) {
    const char *scales = getenv("LAB_SCALES");
    if (scales) {
        if (layer >= 40 || layer != lab_layers || getenv("LAB_NATIVE")) abort();
        fit_scales s2 = fit_load_scales(scales,layer,0,384,5120,2304);
        uint8_t *base = ds4_gpu_tensor_contents(s->slot[layer%2][2]);
        if (!base || s2.stride*s2.experts != s->bytes[2]) abort();
        dispatch_apply(s2.experts,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),
            ^(size_t e) { fit_apply(&s2,(uint32_t)e,base+e*s2.stride); });
        free(s2.gain);
        free(s2.step);
        lab_layers++;
        return;
    }
    const char *path = getenv("LAB_NATIVE");
    if (!path) return;
    if (layer >= 40 || layer != lab_layers) abort();
    const char *dir = getenv("LAB_TABLE");
    if (!dir || !getenv("DS4_METAL_MOE_SOURCE") ||
        !getenv("DS4_METAL_DISABLE_ROUTED_MPP_PACKED")) abort();
    static id<MTLComputePipelineState> kernel, down;
    static id<MTLBuffer> mx, weights;
    static int fd;
    static uint64_t offsets[40][3];
    static unsigned parts;
    const uint64_t per = 5120 * 2304;
    const unsigned batch = 96;
    const uint64_t sz = batch*per/32*17;
    const uint64_t imp_size = 5120*384*sizeof(float);
    char file[1024];
    if (!kernel) {
        fd = open(path, O_RDONLY);
        if (fd < 0) { perror(path); abort(); }
        fcntl(fd, F_NOCACHE, 1);
        snprintf(file,sizeof(file),"%s/offsets",dir);
        FILE *f=fopen(file,"rb");
        if (!f) abort();
        fseek(f,0,SEEK_END);
        parts = ftell(f)==40*3*8 ? 3 : 2;
        rewind(f);
        for (int i=0;i<40;i++)
            if (fread(offsets[i],sizeof(uint64_t),parts,f)!=parts) abort();
        if (fgetc(f)!=EOF) abort();
        fclose(f);
        snprintf(file,sizeof(file),"%s/encode.metal",dir);
        NSError *err = nil;
        NSString *code = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:file]
            encoding:NSUTF8StringEncoding error:&err];
        id<MTLLibrary> lib = code ? [g_device newLibraryWithSource:code options:nil error:&err] : nil;
        if (lib) kernel = [g_device newComputePipelineStateWithFunction:
            [lib newFunctionWithName:@"lab_encode"] error:&err];
        if (!kernel) { NSLog(@"lab: %@",err); abort(); }
        if (parts==3) {
            down = [g_device newComputePipelineStateWithFunction:
                [lib newFunctionWithName:@"lab_down"] error:&err];
            if (!down) { NSLog(@"lab: %@", err); abort(); }
        }
        mx = [g_device newBufferWithLength:sz options:MTLResourceStorageModeShared];
        weights = [g_device newBufferWithLength:imp_size options:MTLResourceStorageModeShared];
        if (!mx || !weights) abort();
    }
    snprintf(file,sizeof(file),"%s/%02u.imp",dir,layer);
    FILE *f=fopen(file,"rb");
    if (!f || fread(weights.contents,1,imp_size,f)!=imp_size) abort();
    fclose(f);
    if (getenv("LAB_FLAT"))
        for (unsigned i=0; i<imp_size/sizeof(float); i++) ((float *)weights.contents)[i]=1;
    const unsigned lo = getenv("LAB_FIRST") ? atoi(getenv("LAB_FIRST")) : 0;
    const unsigned hi = getenv("LAB_END") ? atoi(getenv("LAB_END")) : 40;
    const float gain = getenv("LAB_RMS") ? atof(getenv("LAB_RMS")) : 1;
    if (layer >= lo && layer < hi) for (unsigned j=0; j<parts; j++) {
        unsigned stride = j==2 ? 84 : 66;
        unsigned cols = j==2 ? 2304 : 5120;
        if (s->bytes[j] != 384*per/256*stride) abort();
        if (j==2) {
            snprintf(file,sizeof(file),"%s/%02u.down",dir,layer);
            FILE *df=fopen(file,"rb");
            if (!df || fread(weights.contents,sizeof(__fp16),384*cols,df)!=384*cols) abort();
            fclose(df);
            for (int k=384*cols-1; k>=0; k--) {
                __fp16 val;
                memcpy(&val,(uint8_t *)weights.contents+k*2,2);
                ((float *)weights.contents)[k]=val;
            }
        }
        id<MTLBuffer> dst = ds4_gpu_tensor_buffer(s->slot[layer%2][j]);
        for (unsigned first=0; first<384; first+=batch) @autoreleasepool {
            const uint64_t base = offsets[layer][j]+first*per/32*17;
            const size_t blk=1<<20;
            dispatch_apply((sz+blk-1)/blk,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t k){
                size_t off=k*blk, bytes=sz-off<blk ? sz-off : blk;
                if (!ds4_gpu_pread_full(fd,(uint8_t *)mx.contents+off,bytes,base+off)) abort();
            });
            id<MTLCommandBuffer> cb=[g_queue commandBuffer];
            id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
            [enc setComputePipelineState:j==2 ? down : kernel];
            [enc setBuffer:dst offset:first*per/256*stride atIndex:0];
            [enc setBuffer:mx offset:0 atIndex:1];
            [enc setBuffer:weights offset:first*cols*sizeof(float) atIndex:2];
            [enc setBytes:&gain length:sizeof(float) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(batch*per/16,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"lab: %@", cb.error); abort(); }
        }
    }
    lab_layers++;
    fprintf(stderr,"fit layer %u\n",layer);
}
