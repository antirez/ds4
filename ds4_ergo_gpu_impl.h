/* Include after the backend's tensor definitions and ggml codebooks. */
#include "ds4_ergo_gpu.h"
#ifndef __OBJC__
#include "metal/ergo.metal"
#endif

#ifdef __HIPCC__
/* Expand one selected matrix into reusable stream-ordered scratch. Each work
 * group decodes a ggml block to contiguous F32, also the SGEMM input type. */
static __global__ void ergo_expand_iq2(float *out, const unsigned char *packed) {
    unsigned lane = threadIdx.x;
    const unsigned char *block = packed + (size_t)blockIdx.x * 66;
    float *dst = out + (size_t)blockIdx.x * 256;
    unsigned entry = lane & 3, sub = lane / 4;
    const unsigned short *q = (const unsigned short *)(block + 2 + 8 * sub);
    unsigned fields = q[2] | ((unsigned)q[3] << 16);
    uint64_t grid = cuda_iq2xxs_grid[block[2 + 8 * sub + entry]];
    unsigned signs = cuda_ksigns_iq2xs[(fields >> (7 * entry)) & 127];
    float d =
        __half2float(__ushort_as_half(*(const unsigned short *)block)) * ((fields >> 28) + 0.5f) * 0.25f;
    for (unsigned j = 0; j < 8; j++) {
        float v = d * ((grid >> (8 * j)) & 255);
        dst[8 * lane + j] = signs & (1u << j) ? -v : v;
    }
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
#ifdef __HIPCC__
    if (type == 16 && batch >= 32 && g_cublas_ready && (uint64_t)rows * width / 256 <= UINT_MAX) {
        const uint64_t elements = (uint64_t)rows * width;
        float *expanded = (float *)cuda_tmp_alloc(elements * sizeof(float), "Ergo F32 expert");
        if (!expanded)
            return 0;
        ergo_expand_iq2<<<(unsigned)(elements / 256), 32>>>(expanded, (const unsigned char *)weight->ptr);
        if (!cuda_ok(cudaGetLastError(), "Ergo expert expansion"))
            return 0;
        const float alpha = 1.f, beta = 0.f;
        return cublas_ok(cublasGemmEx(g_cublas, CUBLAS_OP_T, CUBLAS_OP_N, rows, batch, width, &alpha,
                                      expanded, CUDA_R_32F, width, input->ptr, CUDA_R_32F, width, &beta,
                                      out->ptr, CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                         "Ergo expert SGEMM");
    }
#endif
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
    if (!p || p->op > ERGO_ATTN || !out || !x || !p->rows || !p->dim ||
        (p->op >= ERGO_PREP && (!p->cap || !p->head_dim || p->head_dim > 128 || !p->kv_heads || !p->heads ||
                                p->heads % p->kv_heads)))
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
