/* Include after the backend's tensor definitions and ggml codebooks. */
#include "ds4_ergo_gpu.h"
#ifndef __OBJC__
#include "metal/ergo.metal"
#endif

#ifndef __OBJC__
template <unsigned TYPE>
static int ergo_project_tiled(float *out, const unsigned char *weight, const float *input, unsigned width,
                              unsigned rows, unsigned batch) {
    unsigned tile = batch <= 16 ? 16 : 32;
    dim3 grid(rows / 32, (batch + tile - 1) / tile);
    if (tile == 16)
        ergo_tiled_projection<TYPE, 16><<<grid, 128>>>(out, weight, input, width, rows, batch);
    else
        ergo_tiled_projection<TYPE, 32><<<grid, 128>>>(out, weight, input, width, rows, batch);
    return cuda_ok(cudaGetLastError(), "Ergo tiled expert projection");
}
#endif

int ds4_gpu_ergo_bind_device(int device) {
#ifdef __OBJC__
    return device == 0;
#else
    return cuda_ok(cudaSetDevice(device), "select Ergo GPU");
#endif
}

int ds4_gpu_ergo_project(ds4_gpu_tensor *out, const ds4_gpu_tensor *weight, const ds4_gpu_tensor *input,
                         uint32_t type, uint32_t width, uint32_t rows, uint32_t batch) {
    if (!width || !rows || !batch || width > UINT32_MAX / 2 || (type != 30 && type != 16 && type != 10) ||
        (type != 30 && width % 256))
        return 0;
    uint32_t stride = type == 30 ? width * 2 : width / 256 * (type == 16 ? 66 : 84);
    if (ds4_gpu_tensor_bytes(weight) < (uint64_t)stride * rows ||
        ds4_gpu_tensor_bytes(input) / sizeof(float) < (uint64_t)width * batch ||
        ds4_gpu_tensor_bytes(out) / sizeof(float) < (uint64_t)rows * batch)
        return 0;
#ifdef __OBJC__
    @autoreleasepool {
        bool use_matrix =
            batch >= 16 && rows % 64 == 0 && width % 32 == 0 && ds4_gpu_mpp_available();
        const char *name = "kernel_ergo_project";
        if (use_matrix)
            name = type == 30 ? "kernel_ergo_bf16_mm" : "kernel_ergo_quant_mm";
        id<MTLComputePipelineState> pipeline = ds4_gpu_get_pipeline(name);
        if (!pipeline || pipeline.threadExecutionWidth != 32)
            return 0;
        int owned = 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb)
            return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:ds4_gpu_tensor_buffer(out) offset:ds4_gpu_tensor_offset(out) atIndex:0];
        [enc setBuffer:ds4_gpu_tensor_buffer(weight) offset:ds4_gpu_tensor_offset(weight) atIndex:1];
        [enc setBuffer:ds4_gpu_tensor_buffer(input) offset:ds4_gpu_tensor_offset(input) atIndex:2];
        uint32_t p[] = {type, width, rows, stride, batch};
        [enc setBytes:p length:sizeof(p) atIndex:3];
        MTLSize groups = use_matrix ? MTLSizeMake(rows / 64, (batch + 31) / 32, 1)
                                    : MTLSizeMake(((uint64_t)rows + 3) / 4, batch, 1);
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Ergo projection");
    }
#else
    if (type != 30 && batch >= 8 && rows % 32 == 0) {
        float *y = (float *)out->ptr;
        const unsigned char *w = (const unsigned char *)weight->ptr;
        const float *x = (const float *)input->ptr;
        return type == 16 ? ergo_project_tiled<16>(y, w, x, width, rows, batch)
                          : ergo_project_tiled<10>(y, w, x, width, rows, batch);
    }
    if (type == 30 && g_cublas_ready)
        return ds4_bf16_matmul_buffer(out, weight->ptr, input, width, rows, batch, rows >= 256 ? 3 : 8);
#ifndef __HIPCC__
    if (type != 30 && batch >= 4) {
        unsigned quads = batch / 4;
        kernel_ergo_project4<<<dim3(((uint64_t)rows + 3) / 4, batch - 3 * quads), 128>>>(
            (float *)out->ptr, (const unsigned char *)weight->ptr, (const float *)input->ptr, type, width,
            rows, stride, quads);
        return cudaGetLastError() == cudaSuccess;
    }
#endif
    kernel_ergo_project<<<dim3(((uint64_t)rows + 3) / 4, batch), 128>>>(
        (float *)out->ptr, (const unsigned char *)weight->ptr, (const float *)input->ptr, type, width, rows,
        stride);
#ifdef __HIPCC__
    return hipGetLastError() == hipSuccess;
#else
    return cudaGetLastError() == cudaSuccess;
#endif
#endif
}

int ds4_gpu_ergo_rows(const ds4_ergo_args *p, ds4_gpu_tensor *out, ds4_gpu_tensor *aux,
                      const ds4_gpu_tensor *x, const ds4_gpu_tensor *w, const ds4_gpu_tensor *v,
                      const ds4_gpu_tensor *map) {
    if (!p || p->op > ERGO_DSPARK_PREP || !out || !x || !p->rows || !p->dim ||
        ((p->op == ERGO_PREP || p->op == ERGO_ATTN || p->op == ERGO_DSPARK_PREP) &&
         (!p->cap || !p->head_dim || p->head_dim > 128 || !p->kv_heads || !p->heads ||
          p->heads % p->kv_heads)) ||
        (p->op == ERGO_CAPTURE && (!p->used || p->expert >= p->used)))
        return 0;
    /* Bind every argument even on validation-enabled Metal devices. Kernels
     * only dereference the buffers their operation uses. */
    if (!aux)
        aux = out;
    if (!w)
        w = x;
    if (!v)
        v = x;
    if (!map)
        map = x;
#ifdef __OBJC__
    @autoreleasepool {
        id<MTLComputePipelineState> pipe = ds4_gpu_get_pipeline("kernel_ergo_rows");
        int owned = 0;
        if (!pipe || pipe.threadExecutionWidth != 32)
            return 0;
        id<MTLCommandBuffer> cb = ds4_gpu_command_buffer(&owned);
        if (!cb)
            return 0;
        id<MTLComputeCommandEncoder> enc = ds4_gpu_compute_encoder(cb);
        [enc setComputePipelineState:pipe];
        [enc setBytes:p length:sizeof(*p) atIndex:0];
        const ds4_gpu_tensor *buffers[] = {out, aux, x, w, v, map};
        for (NSUInteger i = 0; i < 6; i++) {
            [enc setBuffer:ds4_gpu_tensor_buffer(buffers[i])
                    offset:ds4_gpu_tensor_offset(buffers[i])
                   atIndex:i + 1];
        }
        [enc dispatchThreadgroups:MTLSizeMake(((uint64_t)p->rows + 3) / 4, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        ds4_gpu_end_compute_encoder(cb, enc);
        return ds4_gpu_finish_command_buffer(cb, owned, "Ergo layer rows");
    }
#else
    kernel_ergo_rows<<<((uint64_t)p->rows + 3) / 4, 128>>>(*p, (float *)out->ptr, (float *)aux->ptr,
                                                           (const float *)x->ptr, (const float *)w->ptr,
                                                           (const float *)v->ptr, (const int *)map->ptr);
#ifdef __HIPCC__
    return hipGetLastError() == hipSuccess;
#else
    return cudaGetLastError() == cudaSuccess;
#endif
#endif
}
