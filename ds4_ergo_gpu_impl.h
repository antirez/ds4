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

#if !defined(__OBJC__) && !defined(__HIPCC__)
static int ergo_bf16_matmul_cuda(ds4_gpu_tensor *out, const void *weights, const ds4_gpu_tensor *x,
                                 uint32_t in_dim, uint32_t out_dim, uint32_t n_rows,
                                 uint32_t matvec_limit) {
    if (n_rows <= matvec_limit)
        return ds4_bf16_matmul_buffer(out, weights, x, in_dim, out_dim, n_rows, matvec_limit);
    const uint64_t input_elements = (uint64_t)n_rows * in_dim;
    const int logical_tier = ds4_tensor_device_idx(out);
    __nv_bfloat16 *xb = (__nv_bfloat16 *)cuda_tmp_alloc_on(
        logical_tier, input_elements * sizeof(__nv_bfloat16), "Ergo BF16 matmul activations");
    if (!xb)
        return 0;
    glm53_f32_to_bf16_kernel<<<(unsigned)((input_elements + 255u) / 256u), 256, 0,
                               cuda_decode_stream()>>>(xb, (const float *)x->ptr, input_elements);
    if (!cuda_ok(cudaGetLastError(), "Ergo BF16 activation conversion launch"))
        return 0;
    const float alpha = 1.0f;
    const float beta = 0.0f;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
    const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F_PEDANTIC;
#else
    const cudaDataType_t compute_type = CUDA_R_32F;
#endif
    const cublasStatus_t status = cublasGemmEx(
        cuda_cublas_for_tier(logical_tier), CUBLAS_OP_T, CUBLAS_OP_N, (int)out_dim, (int)n_rows, (int)in_dim,
        &alpha, weights, CUDA_R_16BF, (int)in_dim, xb, CUDA_R_16BF, (int)in_dim, &beta, out->ptr,
        CUDA_R_32F, (int)out_dim, compute_type, CUBLAS_GEMM_DEFAULT);
    return cublas_ok(status, "Ergo BF16 matmul");
}
#endif

int ds4_gpu_ergo_bind_device(int device) {
#ifdef __OBJC__
    return device == 0;
#else
    return cuda_ok(cudaSetDevice(device), "select Ergo GPU");
#endif
}

static inline int ergo_type_has_b1_cuda(uint32_t type) {
    return type == 8 || type == 10 || type == 11 || type == 12 || type == 16 || type == 17 ||
           type == 19 || type == 29;
}

#ifndef __OBJC__
static inline uint32_t ergo_b1_4r_min_rows(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *e = getenv("DS4_ERGO_NO_4R_4096");
        cached = (e && atoi(e) != 0) ? 1 : 0;
    }
    return cached ? 8192u : 4096u;
}
#endif

static inline int ergo_project_validate(const ds4_gpu_tensor *out, const ds4_gpu_tensor *weight,
                                        const ds4_gpu_tensor *input, uint32_t type, uint32_t width,
                                        uint32_t rows, uint32_t batch, uint32_t *stride_out) {
    if (!width || !rows || !batch || width > UINT32_MAX / 2 ||
        (type != 30 && !ergo_type_has_b1_cuda(type)) ||
        (type == 8 && width % 32) || (type != 30 && type != 8 && width % 256))
        return 0;
    uint32_t stride = type == 30 ? width * 2
                    : type == 8  ? (width / 32) * 34
                    : type == 10 ? (width / 256) * 84
                    : type == 11 ? (width / 256) * 110
                    : type == 12 ? (width / 256) * 144
                    : type == 16 ? (width / 256) * 66
                    : type == 17 ? (width / 256) * 74
                    : type == 19 ? (width / 256) * 50
                                 : (width / 256) * 56;
    if (ds4_gpu_tensor_bytes(weight) < (uint64_t)stride * rows ||
        ds4_gpu_tensor_bytes(input) / sizeof(float) < (uint64_t)width * batch ||
        ds4_gpu_tensor_bytes(out) / sizeof(float) < (uint64_t)rows * batch)
        return 0;
    *stride_out = stride;
    return 1;
}

#ifndef __OBJC__
template <bool RELU2>
static inline int ergo_launch_b1_4r(ds4_gpu_tensor *out, const ds4_gpu_tensor *weight,
                                    const ds4_gpu_tensor *input, uint32_t type, uint32_t width,
                                    uint32_t rows, uint32_t stride) {
    unsigned grid = (unsigned)(((uint64_t)rows + 31u) / 32u);
    float *y = (float *)out->ptr;
    const unsigned char *w = (const unsigned char *)weight->ptr;
    const float *x = (const float *)input->ptr;
    if (type == 8)
        kernel_ergo_project_b1_4r<8, RELU2><<<grid, 256>>>(y, w, x, width, rows, stride);
    else if (type == 10)
        kernel_ergo_project_b1_4r<10, RELU2><<<grid, 256>>>(y, w, x, width, rows, stride);
    else if (type == 11)
        kernel_ergo_project_b1_4r<11, RELU2><<<grid, 256>>>(y, w, x, width, rows, stride);
    else if (type == 12)
        kernel_ergo_project_b1_4r<12, RELU2><<<grid, 256>>>(y, w, x, width, rows, stride);
    else if (type == 16)
        kernel_ergo_project_b1_4r<16, RELU2><<<grid, 256>>>(y, w, x, width, rows, stride);
    else if (type == 17)
        kernel_ergo_project_b1_4r<17, RELU2><<<grid, 256>>>(y, w, x, width, rows, stride);
    else if (type == 19)
        kernel_ergo_project_b1_4r<19, RELU2><<<grid, 256>>>(y, w, x, width, rows, stride);
    else
        kernel_ergo_project_b1_4r<29, RELU2><<<grid, 256>>>(y, w, x, width, rows, stride);
#ifdef __HIPCC__
    return hipGetLastError() == hipSuccess;
#else
    return cudaGetLastError() == cudaSuccess;
#endif
}
#endif

int ds4_gpu_ergo_project(ds4_gpu_tensor *out, const ds4_gpu_tensor *weight, const ds4_gpu_tensor *input,
                         uint32_t type, uint32_t width, uint32_t rows, uint32_t batch) {
    uint32_t stride = 0;
    if (!ergo_project_validate(out, weight, input, type, width, rows, batch, &stride))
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
    if (batch == 1 && rows >= ergo_b1_4r_min_rows() && (rows & 3u) == 0 && ergo_type_has_b1_cuda(type))
        return ergo_launch_b1_4r<false>(out, weight, input, type, width, rows, stride);
    if ((type == 8 || type == 10 || type == 12 || type == 16) && batch >= 8 && rows % 32 == 0) {
        float *y = (float *)out->ptr;
        const unsigned char *w = (const unsigned char *)weight->ptr;
        const float *x = (const float *)input->ptr;
        return type == 8  ? ergo_project_tiled<8>(y, w, x, width, rows, batch)
             : type == 12 ? ergo_project_tiled<12>(y, w, x, width, rows, batch)
             : type == 16 ? ergo_project_tiled<16>(y, w, x, width, rows, batch)
                          : ergo_project_tiled<10>(y, w, x, width, rows, batch);
    }
    if (type == 30 && g_cublas_ready)
#ifdef __HIPCC__
        return ds4_bf16_matmul_buffer(out, weight->ptr, input, width, rows, batch, rows >= 256 ? 3 : 8);
#else
        return ergo_bf16_matmul_cuda(out, weight->ptr, input, width, rows, batch, rows >= 256 ? 3 : 8);
#endif
#ifndef __HIPCC__
    if (type != 30 && batch >= 4) {
        unsigned quads = batch / 4;
        dim3 grid(((uint64_t)rows + 3) / 4, batch - 3 * quads);
        float *y = (float *)out->ptr;
        const unsigned char *w = (const unsigned char *)weight->ptr;
        const float *x = (const float *)input->ptr;
        if (type == 8)
            kernel_ergo_project4_t<8><<<grid, 128>>>(y, w, x, width, rows, stride, quads);
        else if (type == 10)
            kernel_ergo_project4_t<10><<<grid, 128>>>(y, w, x, width, rows, stride, quads);
        else if (type == 11)
            kernel_ergo_project4_t<11><<<grid, 128>>>(y, w, x, width, rows, stride, quads);
        else if (type == 12)
            kernel_ergo_project4_t<12><<<grid, 128>>>(y, w, x, width, rows, stride, quads);
        else if (type == 16)
            kernel_ergo_project4_t<16><<<grid, 128>>>(y, w, x, width, rows, stride, quads);
        else if (type == 17)
            kernel_ergo_project4_t<17><<<grid, 128>>>(y, w, x, width, rows, stride, quads);
        else if (type == 19)
            kernel_ergo_project4_t<19><<<grid, 128>>>(y, w, x, width, rows, stride, quads);
        else
            kernel_ergo_project4_t<29><<<grid, 128>>>(y, w, x, width, rows, stride, quads);
        return cudaGetLastError() == cudaSuccess;
    }
#endif
    {
        dim3 grid(((uint64_t)rows + 7) / 8, batch);
        float *y = (float *)out->ptr;
        const unsigned char *w = (const unsigned char *)weight->ptr;
        const float *x = (const float *)input->ptr;
        if (type == 8)
            kernel_ergo_project_t<8><<<grid, 256>>>(y, w, x, width, rows, stride);
        else if (type == 10)
            kernel_ergo_project_t<10><<<grid, 256>>>(y, w, x, width, rows, stride);
        else if (type == 11)
            kernel_ergo_project_t<11><<<grid, 256>>>(y, w, x, width, rows, stride);
        else if (type == 12)
            kernel_ergo_project_t<12><<<grid, 256>>>(y, w, x, width, rows, stride);
        else if (type == 16)
            kernel_ergo_project_t<16><<<grid, 256>>>(y, w, x, width, rows, stride);
        else if (type == 17)
            kernel_ergo_project_t<17><<<grid, 256>>>(y, w, x, width, rows, stride);
        else if (type == 19)
            kernel_ergo_project_t<19><<<grid, 256>>>(y, w, x, width, rows, stride);
        else if (type == 29)
            kernel_ergo_project_t<29><<<grid, 256>>>(y, w, x, width, rows, stride);
        else
            kernel_ergo_project_t<30><<<grid, 256>>>(y, w, x, width, rows, stride);
    }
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
#ifndef __HIPCC__
    if (p->op == ERGO_ATTN && p->rows == p->heads && p->head_dim <= 128) {
        uint32_t first = p->window && p->pos + 1u > p->window ? p->pos + 1u - p->window : 0u;
        uint32_t len = p->pos + 1u - first;
        if (len >= 64u) {
            unsigned splits = (len + 31u) / 32u;
            if (splits > 32u)
                splits = 32u;
            float *scratch = (float *)cuda_tmp_alloc_on(
                ds4_tensor_device_idx(out), (uint64_t)p->heads * splits * 132u * sizeof(float),
                "Ergo attn split scratch");
            if (!scratch)
                return 0;
            uint32_t group = p->heads / p->kv_heads;
            if (group >= 2u && group <= 16u) {
                kernel_ergo_attn_split_gqa<<<dim3(p->kv_heads, splits), group * 32u>>>(
                    *p, scratch, (const float *)aux->ptr, (const float *)x->ptr, splits);
            } else {
                kernel_ergo_attn_split<<<dim3(p->heads, splits), 32>>>(
                    *p, scratch, (const float *)aux->ptr, (const float *)x->ptr, splits);
            }
            kernel_ergo_attn_reduce<<<p->heads, 32>>>(*p, (float *)out->ptr, scratch, splits);
            return cudaGetLastError() == cudaSuccess;
        }
    }
#endif
    if ((p->op == ERGO_NORM || p->op == ERGO_MIX || p->op == ERGO_ROUTE) && p->rows <= 8u &&
        (p->dim & 3u) == 0u) {
        kernel_ergo_rows_reduce_fast<<<p->rows, 512>>>(*p, (float *)out->ptr, (float *)aux->ptr,
                                                       (const float *)x->ptr, (const float *)w->ptr,
                                                       (const float *)v->ptr, (const int *)map->ptr);
    } else if ((p->op == ERGO_RELU2 || p->op == ERGO_GATHER || p->op == ERGO_SUM) && p->rows <= 8u &&
               (p->dim & 3u) == 0u) {
        kernel_ergo_rows_elem_fast<<<dim3((p->dim / 4u + 255u) / 256u, p->rows), 256>>>(
            *p, (float *)out->ptr, (float *)aux->ptr, (const float *)x->ptr, (const float *)w->ptr,
            (const float *)v->ptr, (const int *)map->ptr);
    } else if (p->op == ERGO_PREP && p->rows == p->heads + 2u * p->kv_heads &&
               (p->head_dim & 3u) == 0u) {
        kernel_ergo_prep_b1_fast<<<p->rows, 32>>>(*p, (float *)out->ptr, (float *)aux->ptr,
                                                  (const float *)x->ptr, (const float *)w->ptr,
                                                  (const float *)v->ptr, (const float *)map->ptr);
    } else {
        kernel_ergo_rows<<<((uint64_t)p->rows + 3) / 4, 128>>>(*p, (float *)out->ptr, (float *)aux->ptr,
                                                               (const float *)x->ptr, (const float *)w->ptr,
                                                               (const float *)v->ptr, (const int *)map->ptr);
    }
#ifdef __HIPCC__
    return hipGetLastError() == hipSuccess;
#else
    return cudaGetLastError() == cudaSuccess;
#endif
#endif
}

int ds4_gpu_ergo_project_relu2(ds4_gpu_tensor *out, const ds4_gpu_tensor *weight,
                               const ds4_gpu_tensor *input, uint32_t type, uint32_t width,
                               uint32_t rows, uint32_t batch) {
#ifndef __OBJC__
    if (batch == 1 && ergo_type_has_b1_cuda(type)) {
        uint32_t stride = 0;
        if (!ergo_project_validate(out, weight, input, type, width, rows, batch, &stride))
            return 0;
        if (rows >= ergo_b1_4r_min_rows() && (rows & 3u) == 0)
            return ergo_launch_b1_4r<true>(out, weight, input, type, width, rows, stride);
        dim3 grid(((uint64_t)rows + 7) / 8, 1);
        float *y = (float *)out->ptr;
        const unsigned char *w = (const unsigned char *)weight->ptr;
        const float *x = (const float *)input->ptr;
        if (type == 8)
            kernel_ergo_project_t_act<8, true><<<grid, 256>>>(y, w, x, width, rows, stride);
        else if (type == 10)
            kernel_ergo_project_t_act<10, true><<<grid, 256>>>(y, w, x, width, rows, stride);
        else if (type == 11)
            kernel_ergo_project_t_act<11, true><<<grid, 256>>>(y, w, x, width, rows, stride);
        else if (type == 12)
            kernel_ergo_project_t_act<12, true><<<grid, 256>>>(y, w, x, width, rows, stride);
        else if (type == 16)
            kernel_ergo_project_t_act<16, true><<<grid, 256>>>(y, w, x, width, rows, stride);
        else if (type == 17)
            kernel_ergo_project_t_act<17, true><<<grid, 256>>>(y, w, x, width, rows, stride);
        else if (type == 19)
            kernel_ergo_project_t_act<19, true><<<grid, 256>>>(y, w, x, width, rows, stride);
        else
            kernel_ergo_project_t_act<29, true><<<grid, 256>>>(y, w, x, width, rows, stride);
#ifdef __HIPCC__
        return hipGetLastError() == hipSuccess;
#else
        return cudaGetLastError() == cudaSuccess;
#endif
    }
#endif
    if (!ds4_gpu_ergo_project(out, weight, input, type, width, rows, batch))
        return 0;
    ds4_ergo_args args = {};
    args.op = ERGO_RELU2;
    args.dim = rows;
    args.rows = batch;
    return ds4_gpu_ergo_rows(&args, out, NULL, out, NULL, NULL, NULL);
}

#ifndef __OBJC__
template <bool RELU2>
static inline int ergo_launch_multi_b1(ergo_multi_b1_ptrs ptrs, uint32_t count, uint32_t type,
                                       uint32_t width, uint32_t rows, uint32_t stride) {
    if (rows >= ergo_b1_4r_min_rows() && (rows & 3u) == 0) {
        dim3 grid((unsigned)(((uint64_t)rows + 31u) / 32u), count);
        if (type == 8)
            kernel_ergo_project_multi_b1_4r<8, RELU2><<<grid, 256>>>(ptrs, width, rows, stride);
        else if (type == 10)
            kernel_ergo_project_multi_b1_4r<10, RELU2><<<grid, 256>>>(ptrs, width, rows, stride);
        else if (type == 11)
            kernel_ergo_project_multi_b1_4r<11, RELU2><<<grid, 256>>>(ptrs, width, rows, stride);
        else if (type == 12)
            kernel_ergo_project_multi_b1_4r<12, RELU2><<<grid, 256>>>(ptrs, width, rows, stride);
        else if (type == 16)
            kernel_ergo_project_multi_b1_4r<16, RELU2><<<grid, 256>>>(ptrs, width, rows, stride);
        else if (type == 17)
            kernel_ergo_project_multi_b1_4r<17, RELU2><<<grid, 256>>>(ptrs, width, rows, stride);
        else if (type == 19)
            kernel_ergo_project_multi_b1_4r<19, RELU2><<<grid, 256>>>(ptrs, width, rows, stride);
        else
            kernel_ergo_project_multi_b1_4r<29, RELU2><<<grid, 256>>>(ptrs, width, rows, stride);
    } else {
        dim3 grid((unsigned)(((uint64_t)rows + 7u) / 8u), count);
        if (type == 8)
            kernel_ergo_project_multi_b1_1r<8, RELU2><<<grid, 256>>>(ptrs, width, rows, stride);
        else if (type == 10)
            kernel_ergo_project_multi_b1_1r<10, RELU2><<<grid, 256>>>(ptrs, width, rows, stride);
        else if (type == 11)
            kernel_ergo_project_multi_b1_1r<11, RELU2><<<grid, 256>>>(ptrs, width, rows, stride);
        else if (type == 12)
            kernel_ergo_project_multi_b1_1r<12, RELU2><<<grid, 256>>>(ptrs, width, rows, stride);
        else if (type == 16)
            kernel_ergo_project_multi_b1_1r<16, RELU2><<<grid, 256>>>(ptrs, width, rows, stride);
        else if (type == 17)
            kernel_ergo_project_multi_b1_1r<17, RELU2><<<grid, 256>>>(ptrs, width, rows, stride);
        else if (type == 19)
            kernel_ergo_project_multi_b1_1r<19, RELU2><<<grid, 256>>>(ptrs, width, rows, stride);
        else
            kernel_ergo_project_multi_b1_1r<29, RELU2><<<grid, 256>>>(ptrs, width, rows, stride);
    }
#ifdef __HIPCC__
    return hipGetLastError() == hipSuccess;
#else
    return cudaGetLastError() == cudaSuccess;
#endif
}
#endif

int ds4_gpu_ergo_project_multi_b1(ds4_gpu_tensor *const *outs, const ds4_gpu_tensor *const *weights,
                                  const ds4_gpu_tensor *const *inputs, uint32_t count,
                                  uint32_t type, uint32_t width, uint32_t rows, int relu2,
                                  int shared_input) {
    if (!outs || !weights || !inputs || !count)
        return 0;
#ifndef __OBJC__
    if (count <= DS4_ERGO_MULTI_MAX && ergo_type_has_b1_cuda(type)) {
        ergo_multi_b1_ptrs ptrs = {};
        uint32_t stride = 0;
        for (uint32_t i = 0; i < count; i++) {
            const ds4_gpu_tensor *inp = inputs[shared_input ? 0 : i];
            if (!outs[i] || !weights[i] || !inp ||
                !ergo_project_validate(outs[i], weights[i], inp, type, width, rows, 1, &stride))
                return 0;
            ptrs.out[i] = (float *)outs[i]->ptr;
            ptrs.w[i] = (const unsigned char *)weights[i]->ptr;
            ptrs.x[i] = (const float *)inp->ptr;
        }
        return relu2 ? ergo_launch_multi_b1<true>(ptrs, count, type, width, rows, stride)
                     : ergo_launch_multi_b1<false>(ptrs, count, type, width, rows, stride);
    }
#endif
    for (uint32_t i = 0; i < count; i++) {
        const ds4_gpu_tensor *inp = inputs[shared_input ? 0 : i];
        int ok = relu2 ? ds4_gpu_ergo_project_relu2(outs[i], weights[i], inp, type, width, rows, 1)
                       : ds4_gpu_ergo_project(outs[i], weights[i], inp, type, width, rows, 1);
        if (!ok)
            return 0;
    }
    return 1;
}

int ds4_gpu_ergo_mix_norm(ds4_gpu_tensor *state, ds4_gpu_tensor *norm_out, const ds4_gpu_tensor *branch,
                          const ds4_gpu_tensor *w_post, const ds4_gpu_tensor *w_res,
                          const ds4_gpu_tensor *w_next_norm, uint32_t dim, uint32_t rows, float eps) {
    if (!state || !norm_out || !branch || !w_post || !w_res || !w_next_norm || !dim || !rows)
        return 0;
#ifndef __OBJC__
    if (rows <= 8u && (dim & 3u) == 0u && dim <= 8192u) {
        kernel_ergo_mix_norm_fast<<<rows, 512>>>(
            (float *)state->ptr, (float *)norm_out->ptr, (const float *)branch->ptr,
            (const float *)w_post->ptr, (const float *)w_res->ptr,
            (const float *)w_next_norm->ptr, dim, eps);
#ifdef __HIPCC__
        return hipGetLastError() == hipSuccess;
#else
        return cudaGetLastError() == cudaSuccess;
#endif
    }
#endif
    ds4_ergo_args mix = {};
    mix.op = ERGO_MIX;
    mix.dim = dim;
    mix.rows = rows;
    mix.eps = eps;
    if (!ds4_gpu_ergo_rows(&mix, state, state, branch, w_post, w_res, NULL))
        return 0;
    ds4_ergo_args norm = {};
    norm.op = ERGO_NORM;
    norm.dim = dim;
    norm.rows = rows;
    norm.eps = eps;
    return ds4_gpu_ergo_rows(&norm, norm_out, NULL, state, w_next_norm, NULL, NULL);
}

int ds4_gpu_ergo_route_batch_b1(ds4_gpu_tensor *routes, const ds4_gpu_tensor *w_expn,
                                const ds4_gpu_tensor *prob, const ds4_gpu_tensor *route_exps,
                                uint32_t dim, uint32_t used, float eps) {
    if (!routes || !w_expn || !prob || !route_exps || !dim || !used || (dim & 3u) != 0u)
        return 0;
#ifdef __OBJC__
    (void)eps;
    return 0;
#else
    kernel_ergo_route_batch_b1<<<used, 512>>>(
        (float *)routes->ptr, (const float *)w_expn->ptr, (const float *)prob->ptr,
        (const uint32_t *)route_exps->ptr, dim, used, eps);
#ifdef __HIPCC__
    return hipGetLastError() == hipSuccess;
#else
    return cudaGetLastError() == cudaSuccess;
#endif
#endif
}

int ds4_gpu_ergo_sum_mix_norm_b1(ds4_gpu_tensor *state, ds4_gpu_tensor *norm_out,
                                 const ds4_gpu_tensor *routes, const ds4_gpu_tensor *shared,
                                 const ds4_gpu_tensor *w_post, const ds4_gpu_tensor *w_res,
                                 const ds4_gpu_tensor *w_next_norm, uint32_t dim, uint32_t used,
                                 float eps) {
    if (!state || !norm_out || !routes || !shared || !w_post || !w_res || !w_next_norm || !dim)
        return 0;
#ifndef __OBJC__
    if ((dim & 3u) == 0u && dim <= 8192u && used >= 1u && used <= 16u) {
        kernel_ergo_sum_mix_norm_b1<<<1, 512>>>(
            (float *)state->ptr, (float *)norm_out->ptr, (const float *)routes->ptr,
            (const float *)shared->ptr, (const float *)w_post->ptr, (const float *)w_res->ptr,
            (const float *)w_next_norm->ptr, dim, used, eps);
#ifdef __HIPCC__
        return hipGetLastError() == hipSuccess;
#else
        return cudaGetLastError() == cudaSuccess;
#endif
    }
#endif
    (void)used;
    (void)eps;
    return 0;
}

#if !defined(__OBJC__) && !defined(__HIPCC__)
#include "ds4_ergo_router_cuda.cuh"
struct ds4_ergo_uploader {
    int device;
    cudaStream_t stream;
    void *buf[2];
    uint64_t cap;
    int pinned[2];
};

ds4_ergo_uploader *ds4_gpu_ergo_uploader_create(int device, uint64_t staging_bytes) {
    if (!staging_bytes)
        return NULL;
    if (!cuda_ok(cudaSetDevice(device), "Ergo uploader set device"))
        return NULL;
    ds4_ergo_uploader *u = (ds4_ergo_uploader *)calloc(1, sizeof(*u));
    if (!u)
        return NULL;
    u->device = device;
    u->cap = staging_bytes;
    if (!cuda_ok(cudaStreamCreateWithFlags(&u->stream, cudaStreamNonBlocking), "Ergo uploader stream")) {
        free(u);
        return NULL;
    }
    for (unsigned i = 0; i < 2; i++) {
        if (cudaMallocHost(&u->buf[i], (size_t)staging_bytes) == cudaSuccess) {
            u->pinned[i] = 1;
        } else {
            (void)cudaGetLastError();
            u->buf[i] = NULL;
            if (posix_memalign(&u->buf[i], 4096, (size_t)staging_bytes) != 0)
                u->buf[i] = malloc((size_t)staging_bytes);
            if (!u->buf[i]) {
                ds4_gpu_ergo_uploader_free(u);
                return NULL;
            }
            u->pinned[i] = 0;
        }
    }
    return u;
}

void ds4_gpu_ergo_uploader_free(ds4_ergo_uploader *u) {
    if (!u)
        return;
    (void)cudaSetDevice(u->device);
    (void)cudaStreamDestroy(u->stream);
    for (unsigned i = 0; i < 2; i++) {
        if (u->buf[i]) {
            if (u->pinned[i])
                (void)cudaFreeHost(u->buf[i]);
            else
                free(u->buf[i]);
        }
    }
    free(u);
}

void *ds4_gpu_ergo_uploader_buf(ds4_ergo_uploader *u) {
    return u ? u->buf[0] : NULL;
}

void *ds4_gpu_ergo_uploader_buf_slot(ds4_ergo_uploader *u, unsigned slot) {
    return (u && slot < 2) ? u->buf[slot] : NULL;
}

uint64_t ds4_gpu_ergo_uploader_cap(const ds4_ergo_uploader *u) {
    return u ? u->cap : 0;
}

int ds4_gpu_ergo_uploader_queue(ds4_ergo_uploader *u, unsigned slot, ds4_gpu_tensor *dst,
                                uint64_t dst_offset, uint64_t bytes) {
    if (!u || slot >= 2 || !dst || !u->buf[slot] || !dst->ptr || dst_offset > dst->bytes ||
        bytes > dst->bytes - dst_offset || bytes > u->cap)
        return 0;
    if (bytes == 0)
        return 1;
    if (!cuda_ok(cudaSetDevice(u->device), "Ergo uploader queue set device"))
        return 0;
    return cuda_ok(cudaMemcpyAsync((char *)dst->ptr + dst_offset, u->buf[slot], (size_t)bytes,
                                   cudaMemcpyHostToDevice, u->stream),
                   "Ergo uploader H2D copy");
}

int ds4_gpu_ergo_uploader_sync(ds4_ergo_uploader *u) {
    if (!u)
        return 0;
    if (!cuda_ok(cudaSetDevice(u->device), "Ergo uploader sync set device"))
        return 0;
    return cuda_ok(cudaStreamSynchronize(u->stream), "Ergo uploader stream sync");
}

int ds4_gpu_ergo_uploader_copy(ds4_ergo_uploader *u, ds4_gpu_tensor *dst, uint64_t dst_offset,
                               uint64_t bytes) {
    return ds4_gpu_ergo_uploader_queue(u, 0, dst, dst_offset, bytes) &&
           ds4_gpu_ergo_uploader_sync(u);
}

int ds4_gpu_ergo_uploader_copy_from(ds4_ergo_uploader *u, ds4_gpu_tensor *dst, uint64_t dst_offset,
                                    const void *pinned_src, uint64_t bytes) {
    if (!u || !dst || !pinned_src || !dst->ptr || dst_offset > dst->bytes ||
        bytes > dst->bytes - dst_offset)
        return 0;
    if (bytes == 0)
        return 1;
    if (!cuda_ok(cudaSetDevice(u->device), "Ergo uploader copy_from set device"))
        return 0;
    return cuda_ok(cudaMemcpyAsync((char *)dst->ptr + dst_offset, pinned_src, (size_t)bytes,
                                   cudaMemcpyHostToDevice, u->stream),
                   "Ergo uploader copy_from H2D") &&
           cuda_ok(cudaStreamSynchronize(u->stream), "Ergo uploader copy_from sync");
}

struct ds4_ergo_dma {
    int device;
    cudaStream_t stream;
    cudaEvent_t events[DS4_ERGO_DMA_EVENTS];
    cudaEvent_t guard_events[2];
};

ds4_ergo_dma *ds4_gpu_ergo_dma_create(int device) {
    if (!cuda_ok(cudaSetDevice(device), "Ergo DMA set device"))
        return NULL;
    ds4_ergo_dma *d = (ds4_ergo_dma *)calloc(1, sizeof(*d));
    if (!d)
        return NULL;
    d->device = device;
    if (!cuda_ok(cudaStreamCreateWithFlags(&d->stream, cudaStreamNonBlocking), "Ergo DMA stream")) {
        free(d);
        return NULL;
    }
    for (unsigned i = 0; i < DS4_ERGO_DMA_EVENTS; i++) {
        if (!cuda_ok(cudaEventCreateWithFlags(&d->events[i], cudaEventDisableTiming),
                     "Ergo DMA event")) {
            for (unsigned j = 0; j < i; j++)
                (void)cudaEventDestroy(d->events[j]);
            (void)cudaStreamDestroy(d->stream);
            free(d);
            return NULL;
        }
    }
    for (unsigned i = 0; i < 2; i++) {
        if (!cuda_ok(cudaEventCreateWithFlags(&d->guard_events[i], cudaEventDisableTiming),
                     "Ergo DMA guard event")) {
            for (unsigned j = 0; j < i; j++)
                (void)cudaEventDestroy(d->guard_events[j]);
            for (unsigned j = 0; j < DS4_ERGO_DMA_EVENTS; j++)
                (void)cudaEventDestroy(d->events[j]);
            (void)cudaStreamDestroy(d->stream);
            free(d);
            return NULL;
        }
    }
    return d;
}

void ds4_gpu_ergo_dma_free(ds4_ergo_dma *dma) {
    if (!dma)
        return;
    (void)cudaSetDevice(dma->device);
    for (unsigned i = 0; i < 2; i++) {
        if (dma->guard_events[i])
            (void)cudaEventDestroy(dma->guard_events[i]);
    }
    for (unsigned i = 0; i < DS4_ERGO_DMA_EVENTS; i++) {
        if (dma->events[i])
            (void)cudaEventDestroy(dma->events[i]);
    }
    if (dma->stream)
        (void)cudaStreamDestroy(dma->stream);
    free(dma);
}

int ds4_gpu_ergo_dma_enqueue_pair(ds4_ergo_dma *dma, uint32_t event_idx,
                                  ds4_gpu_tensor *up_dst, const void *up_src, uint64_t up_bytes,
                                  ds4_gpu_tensor *down_dst, const void *down_src, uint64_t down_bytes) {
    if (!dma || event_idx >= DS4_ERGO_DMA_EVENTS)
        return 0;
    if (up_bytes > 0 && (!up_dst || !up_dst->ptr || !up_src || up_bytes > up_dst->bytes))
        return 0;
    if (down_bytes > 0 && (!down_dst || !down_dst->ptr || !down_src || down_bytes > down_dst->bytes))
        return 0;
    if (!cuda_ok(cudaSetDevice(dma->device), "Ergo DMA enqueue set device"))
        return 0;
    if (up_bytes > 0 &&
        !cuda_ok(cudaMemcpyAsync(up_dst->ptr, up_src, (size_t)up_bytes, cudaMemcpyHostToDevice,
                                 dma->stream),
                 "Ergo DMA H2D up"))
        return 0;
    if (down_bytes > 0 &&
        !cuda_ok(cudaMemcpyAsync(down_dst->ptr, down_src, (size_t)down_bytes, cudaMemcpyHostToDevice,
                                 dma->stream),
                 "Ergo DMA H2D down"))
        return 0;
    return cuda_ok(cudaEventRecord(dma->events[event_idx], dma->stream), "Ergo DMA event record");
}

int ds4_gpu_ergo_dma_enqueue_one(ds4_ergo_dma *dma, uint32_t event_idx,
                                 ds4_gpu_tensor *dst, const void *src, uint64_t bytes) {
    if (!dma || (event_idx != UINT32_MAX && event_idx >= DS4_ERGO_DMA_EVENTS))
        return 0;
    if (bytes > 0 && (!dst || !dst->ptr || !src || bytes > dst->bytes))
        return 0;
    if (!cuda_ok(cudaSetDevice(dma->device), "Ergo DMA enqueue_one set device"))
        return 0;
    if (bytes > 0 &&
        !cuda_ok(cudaMemcpyAsync(dst->ptr, src, (size_t)bytes, cudaMemcpyHostToDevice, dma->stream),
                 "Ergo DMA H2D one"))
        return 0;
    if (event_idx != UINT32_MAX &&
        !cuda_ok(cudaEventRecord(dma->events[event_idx], dma->stream), "Ergo DMA one event record"))
        return 0;
    return 1;
}

int ds4_gpu_ergo_dma_record_compute_guard(ds4_ergo_dma *dma, uint32_t buf_idx) {
    if (!dma || buf_idx >= 2u)
        return 0;
    if (!cuda_ok(cudaSetDevice(dma->device), "Ergo DMA guard record set device"))
        return 0;
    return cuda_ok(cudaEventRecord(dma->guard_events[buf_idx], 0), "Ergo DMA guard record");
}

int ds4_gpu_ergo_dma_wait_compute_guard(ds4_ergo_dma *dma, uint32_t buf_idx) {
    if (!dma || buf_idx >= 2u)
        return 0;
    if (!cuda_ok(cudaSetDevice(dma->device), "Ergo DMA guard wait set device"))
        return 0;
    return cuda_ok(cudaStreamWaitEvent(dma->stream, dma->guard_events[buf_idx], 0),
                   "Ergo DMA guard wait");
}

int ds4_gpu_ergo_dma_wait_event(ds4_ergo_dma *dma, uint32_t event_idx) {
    if (!dma || event_idx >= DS4_ERGO_DMA_EVENTS)
        return 0;
    if (!cuda_ok(cudaSetDevice(dma->device), "Ergo DMA wait set device"))
        return 0;
    return cuda_ok(cudaStreamWaitEvent(0, dma->events[event_idx], 0), "Ergo DMA stream wait event");
}

int ds4_gpu_ergo_dma_sync(ds4_ergo_dma *dma) {
    if (!dma)
        return 0;
    if (!cuda_ok(cudaSetDevice(dma->device), "Ergo DMA sync set device"))
        return 0;
    return cuda_ok(cudaStreamSynchronize(dma->stream), "Ergo DMA stream sync");
}

int ds4_gpu_ergo_dma_copy_d2d_pair(ds4_gpu_tensor *up_dst, const ds4_gpu_tensor *up_src, uint64_t up_bytes,
                                   ds4_gpu_tensor *down_dst, const ds4_gpu_tensor *down_src, uint64_t down_bytes) {
    if (up_bytes > 0 && (!up_dst || !up_dst->ptr || !up_src || !up_src->ptr ||
                         up_bytes > up_dst->bytes || up_bytes > up_src->bytes))
        return 0;
    if (down_bytes > 0 && (!down_dst || !down_dst->ptr || !down_src || !down_src->ptr ||
                           down_bytes > down_dst->bytes || down_bytes > down_src->bytes))
        return 0;
    if (up_bytes == 0 && down_bytes == 0)
        return 1;
    int d = up_bytes > 0 ? ds4_tensor_device_idx(up_dst) : ds4_tensor_device_idx(down_dst);
    if (d < 0 || d >= DS4_MAX_GPUS)
        return 0;
    if (up_bytes > 0 && (ds4_tensor_device_idx(up_dst) != d || ds4_tensor_device_idx(up_src) != d))
        return 0;
    if (down_bytes > 0 && (ds4_tensor_device_idx(down_dst) != d || ds4_tensor_device_idx(down_src) != d))
        return 0;
    int ok = 1;
    WITH_DEVICE(g_gpu[d].device_id) {
        if (up_bytes > 0 &&
            !cuda_ok(cudaMemcpyAsync(up_dst->ptr, up_src->ptr, (size_t)up_bytes,
                                     cudaMemcpyDeviceToDevice, 0),
                     "Ergo DMA D2D up"))
            ok = 0;
        if (ok && down_bytes > 0 &&
            !cuda_ok(cudaMemcpyAsync(down_dst->ptr, down_src->ptr, (size_t)down_bytes,
                                     cudaMemcpyDeviceToDevice, 0),
                     "Ergo DMA D2D down"))
            ok = 0;
    }
    return ok;
}

void *ds4_gpu_ergo_host_alloc(uint64_t bytes) {
    void *p = NULL;
    size_t sz = bytes ? (size_t)bytes : 1u;
    if (cudaHostAlloc(&p, sz, cudaHostAllocDefault) == cudaSuccess) {
        memset(p, 0, sz);
        return p;
    }
    (void)cudaGetLastError();
    return NULL;
}

void *ds4_gpu_ergo_host_alloc_raw(uint64_t bytes) {
    void *p = NULL;
    size_t sz = bytes ? (size_t)bytes : 1u;
    if (cudaMallocHost(&p, sz) == cudaSuccess)
        return p;
    (void)cudaGetLastError();
    return NULL;
}

void ds4_gpu_ergo_host_free(void *ptr) {
    if (ptr)
        (void)cudaFreeHost(ptr);
}

int ds4_gpu_ergo_tensor_write_async(ds4_gpu_tensor *dst, uint64_t offset,
                                    const void *src, uint64_t bytes) {
    if (!dst || !src || offset > dst->bytes || bytes > dst->bytes - offset)
        return 0;
    if (bytes == 0)
        return 1;
    int d = ds4_tensor_device_idx(dst);
    int ok = 0;
    WITH_DEVICE(g_gpu[d].device_id) {
        ok = cuda_ok(cudaMemcpyAsync((char *)dst->ptr + offset, src, (size_t)bytes,
                                   cudaMemcpyHostToDevice, 0),
                     "Ergo async tensor write");
    }
    return ok;
}

static cudaStream_t g_ergo_d2h_stream[DS4_MAX_GPUS];
static cudaEvent_t  g_ergo_d2h_event[DS4_MAX_GPUS];
static int          g_ergo_d2h_ready[DS4_MAX_GPUS];
static int          g_ergo_d2h_last_tier = -1;

static int ergo_ensure_d2h_ready(int d) {
    if (!g_ergo_d2h_ready[d]) {
        if (cuda_ok(cudaStreamCreateWithFlags(&g_ergo_d2h_stream[d], cudaStreamNonBlocking),
                    "Ergo D2H stream")) {
            if (cuda_ok(cudaEventCreateWithFlags(&g_ergo_d2h_event[d], cudaEventDisableTiming),
                        "Ergo D2H event")) {
                g_ergo_d2h_ready[d] = 1;
            } else {
                (void)cudaStreamDestroy(g_ergo_d2h_stream[d]);
                g_ergo_d2h_stream[d] = NULL;
            }
        }
    }
    return g_ergo_d2h_ready[d];
}

int ds4_gpu_ergo_read_async(const ds4_gpu_tensor *src, uint64_t offset, void *dst, uint64_t bytes) {
    if (!src || (!dst && bytes != 0) || offset > src->bytes || bytes > src->bytes - offset)
        return 0;
    if (bytes == 0)
        return 1;
    int d = ds4_tensor_device_idx(src);
    if (d < 0 || d >= DS4_MAX_GPUS)
        return 0;
    int ok = 0;
    WITH_DEVICE(g_gpu[d].device_id) {
        if (ergo_ensure_d2h_ready(d) &&
            cuda_ok(cudaEventRecord(g_ergo_d2h_event[d], 0), "Ergo D2H event record") &&
            cuda_ok(cudaStreamWaitEvent(g_ergo_d2h_stream[d], g_ergo_d2h_event[d], 0),
                    "Ergo D2H stream wait") &&
            cuda_ok(cudaMemcpyAsync(dst, (const char *)src->ptr + offset, (size_t)bytes,
                                    cudaMemcpyDeviceToHost, g_ergo_d2h_stream[d]),
                    "Ergo D2H async read")) {
            g_ergo_d2h_last_tier = d;
            ok = 1;
        }
    }
    return ok;
}

int ds4_gpu_ergo_read_async2(const ds4_gpu_tensor *src1, uint64_t off1, void *dst1, uint64_t bytes1,
                             const ds4_gpu_tensor *src2, uint64_t off2, void *dst2, uint64_t bytes2) {
    if (!src1 || (!dst1 && bytes1 != 0) || off1 > src1->bytes || bytes1 > src1->bytes - off1)
        return 0;
    if (bytes2 > 0 && (!src2 || !dst2 || off2 > src2->bytes || bytes2 > src2->bytes - off2))
        return 0;
    if (bytes1 == 0 && bytes2 == 0)
        return 1;
    int d = ds4_tensor_device_idx(bytes1 > 0 ? src1 : src2);
    if (d < 0 || d >= DS4_MAX_GPUS)
        return 0;
    if (bytes1 > 0 && bytes2 > 0 && ds4_tensor_device_idx(src2) != d)
        return 0;
    int ok = 0;
    WITH_DEVICE(g_gpu[d].device_id) {
        if (ergo_ensure_d2h_ready(d) &&
            cuda_ok(cudaEventRecord(g_ergo_d2h_event[d], 0), "Ergo D2H event record") &&
            cuda_ok(cudaStreamWaitEvent(g_ergo_d2h_stream[d], g_ergo_d2h_event[d], 0),
                    "Ergo D2H stream wait") &&
            (bytes1 == 0 ||
             cuda_ok(cudaMemcpyAsync(dst1, (const char *)src1->ptr + off1, (size_t)bytes1,
                                     cudaMemcpyDeviceToHost, g_ergo_d2h_stream[d]),
                     "Ergo D2H async read 1")) &&
            (!(src2 && dst2 && bytes2 > 0) ||
             cuda_ok(cudaMemcpyAsync(dst2, (const char *)src2->ptr + off2, (size_t)bytes2,
                                     cudaMemcpyDeviceToHost, g_ergo_d2h_stream[d]),
                     "Ergo D2H async read 2"))) {
            g_ergo_d2h_last_tier = d;
            ok = 1;
        }
    }
    return ok;
}

int ds4_gpu_ergo_read_sync(void) {
    int d = g_ergo_d2h_last_tier;
    if (d < 0 || d >= DS4_MAX_GPUS || !g_ergo_d2h_ready[d])
        return 1;
    int ok = 0;
    WITH_DEVICE(g_gpu[d].device_id) {
        ok = cuda_ok(cudaStreamSynchronize(g_ergo_d2h_stream[d]), "Ergo D2H stream sync");
    }
    return ok;
}

enum { DS4_ERGO_PROF_MAX_EVENTS = 4096, DS4_ERGO_PROF_MAX_SPANS = 4096 };
typedef struct {
    int bucket;
    int start;
    int end;
} ds4_ergo_prof_span_t;

struct ds4_ergo_prof {
    int device;
    cudaEvent_t events[DS4_ERGO_PROF_MAX_EVENTS];
    int n_events;
    ds4_ergo_prof_span_t spans[DS4_ERGO_PROF_MAX_SPANS];
    int n_spans;
};

ds4_ergo_prof *ds4_gpu_ergo_prof_create(int device) {
    if (!cuda_ok(cudaSetDevice(device), "Ergo prof set device"))
        return NULL;
    ds4_ergo_prof *p = (ds4_ergo_prof *)calloc(1, sizeof(*p));
    if (!p)
        return NULL;
    p->device = device;
    for (int i = 0; i < DS4_ERGO_PROF_MAX_EVENTS; i++) {
        if (!cuda_ok(cudaEventCreate(&p->events[i]), "Ergo prof event")) {
            for (int j = 0; j < i; j++)
                (void)cudaEventDestroy(p->events[j]);
            free(p);
            return NULL;
        }
    }
    return p;
}

void ds4_gpu_ergo_prof_free(ds4_ergo_prof *p) {
    if (!p)
        return;
    (void)cudaSetDevice(p->device);
    for (int i = 0; i < DS4_ERGO_PROF_MAX_EVENTS; i++) {
        if (p->events[i])
            (void)cudaEventDestroy(p->events[i]);
    }
    free(p);
}

void ds4_gpu_ergo_prof_begin_token(ds4_ergo_prof *p) {
    if (!p)
        return;
    p->n_events = 0;
    p->n_spans = 0;
}

int ds4_gpu_ergo_prof_mark(ds4_ergo_prof *p) {
    if (!p || p->n_events >= DS4_ERGO_PROF_MAX_EVENTS)
        return -1;
    int idx = p->n_events++;
    if (cudaEventRecord(p->events[idx], 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    return idx;
}

int ds4_gpu_ergo_prof_span(ds4_ergo_prof *p, int bucket, int start_mark) {
    if (!p || start_mark < 0 || bucket < 0 || bucket >= DS4_ERGO_PROF_NUM_BUCKETS ||
        p->n_events >= DS4_ERGO_PROF_MAX_EVENTS || p->n_spans >= DS4_ERGO_PROF_MAX_SPANS)
        return -1;
    int end_mark = p->n_events++;
    if (cudaEventRecord(p->events[end_mark], 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    p->spans[p->n_spans].bucket = bucket;
    p->spans[p->n_spans].start = start_mark;
    p->spans[p->n_spans].end = end_mark;
    p->n_spans++;
    return end_mark;
}

void ds4_gpu_ergo_prof_end_token(ds4_ergo_prof *p, double *buckets_ms, int num_buckets) {
    if (!p || !buckets_ms)
        return;
    for (int i = 0; i < p->n_spans; i++) {
        const ds4_ergo_prof_span_t *sp = &p->spans[i];
        float ms = 0.0f;
        if (cudaEventElapsedTime(&ms, p->events[sp->start], p->events[sp->end]) == cudaSuccess) {
            if (sp->bucket >= 0 && sp->bucket < num_buckets)
                buckets_ms[sp->bucket] += (double)ms;
        } else {
            (void)cudaGetLastError();
        }
    }
}

struct ds4_ergo_router_ctx {
    int device;
    uint32_t total_pinned;
    ds4_ergo_router_signal *sig_host;
    ds4_ergo_router_signal *sig_dev;
    uint64_t seq;
    const unsigned char **d_pinned_up;
    const unsigned char **d_pinned_down;
    float **d_mid_ptrs;
    float **d_route_ptrs;
    const float *norm_ptr;
    ergo_multi_b1_ptrs *d_up_ptrs;
    ergo_multi_b1_ptrs *d_dn_ptrs;
};

ds4_ergo_router_ctx *ds4_gpu_ergo_router_create(int device, uint32_t total_pinned,
                                                ds4_gpu_tensor *const *pinned_up,
                                                ds4_gpu_tensor *const *pinned_down,
                                                ds4_gpu_tensor *const *mid_views,
                                                ds4_gpu_tensor *const *route_views,
                                                const ds4_gpu_tensor *norm_tensor) {
    if (!cuda_ok(cudaSetDevice(device), "Ergo router set device"))
        return NULL;
    ds4_ergo_router_ctx *ctx = (ds4_ergo_router_ctx *)calloc(1, sizeof(*ctx));
    if (!ctx)
        return NULL;
    ctx->device = device;
    ctx->total_pinned = total_pinned;
    ctx->norm_ptr = norm_tensor ? (const float *)norm_tensor->ptr : NULL;
    if (!cuda_ok(cudaHostAlloc((void **)&ctx->sig_host, sizeof(ds4_ergo_router_signal),
                               cudaHostAllocMapped),
                 "Ergo router mapped alloc") ||
        !cuda_ok(cudaHostGetDevicePointer((void **)&ctx->sig_dev, ctx->sig_host, 0),
                 "Ergo router mapped dev ptr")) {
        ds4_gpu_ergo_router_free(ctx);
        return NULL;
    }
    memset(ctx->sig_host, 0, sizeof(*ctx->sig_host));
    if (!cuda_ok(cudaMalloc((void **)&ctx->d_up_ptrs, sizeof(ergo_multi_b1_ptrs)), "Ergo router up ptrs") ||
        !cuda_ok(cudaMalloc((void **)&ctx->d_dn_ptrs, sizeof(ergo_multi_b1_ptrs)), "Ergo router dn ptrs")) {
        ds4_gpu_ergo_router_free(ctx);
        return NULL;
    }
    if (mid_views && route_views) {
        float *h_mid[DS4_ERGO_MULTI_MAX] = {};
        float *h_route[DS4_ERGO_MULTI_MAX] = {};
        for (unsigned i = 0; i < DS4_ERGO_MULTI_MAX; i++) {
            h_mid[i] = mid_views[i] ? (float *)mid_views[i]->ptr : NULL;
            h_route[i] = route_views[i] ? (float *)route_views[i]->ptr : NULL;
        }
        if (!cuda_ok(cudaMalloc((void **)&ctx->d_mid_ptrs, sizeof(h_mid)), "Ergo router mid ptrs") ||
            !cuda_ok(cudaMalloc((void **)&ctx->d_route_ptrs, sizeof(h_route)), "Ergo router route ptrs") ||
            !cuda_ok(cudaMemcpy(ctx->d_mid_ptrs, h_mid, sizeof(h_mid), cudaMemcpyHostToDevice),
                     "Ergo router mid copy") ||
            !cuda_ok(cudaMemcpy(ctx->d_route_ptrs, h_route, sizeof(h_route), cudaMemcpyHostToDevice),
                     "Ergo router route copy")) {
            ds4_gpu_ergo_router_free(ctx);
            return NULL;
        }
    }
    if (total_pinned > 0 && pinned_up && pinned_down) {
        const unsigned char **h_up = (const unsigned char **)malloc(total_pinned * sizeof(*h_up));
        const unsigned char **h_dn = (const unsigned char **)malloc(total_pinned * sizeof(*h_dn));
        if (!h_up || !h_dn) {
            free(h_up);
            free(h_dn);
            ds4_gpu_ergo_router_free(ctx);
            return NULL;
        }
        for (uint32_t i = 0; i < total_pinned; i++) {
            h_up[i] = pinned_up[i] ? (const unsigned char *)pinned_up[i]->ptr : NULL;
            h_dn[i] = pinned_down[i] ? (const unsigned char *)pinned_down[i]->ptr : NULL;
        }
        int ok = cuda_ok(cudaMalloc((void **)&ctx->d_pinned_up, total_pinned * sizeof(*h_up)),
                         "Ergo router pinned up") &&
                 cuda_ok(cudaMalloc((void **)&ctx->d_pinned_down, total_pinned * sizeof(*h_dn)),
                         "Ergo router pinned dn") &&
                 cuda_ok(cudaMemcpy(ctx->d_pinned_up, h_up, total_pinned * sizeof(*h_up),
                                    cudaMemcpyHostToDevice),
                         "Ergo router pinned up copy") &&
                 cuda_ok(cudaMemcpy(ctx->d_pinned_down, h_dn, total_pinned * sizeof(*h_dn),
                                    cudaMemcpyHostToDevice),
                         "Ergo router pinned dn copy");
        free(h_up);
        free(h_dn);
        if (!ok) {
            ds4_gpu_ergo_router_free(ctx);
            return NULL;
        }
    }
    return ctx;
}

void ds4_gpu_ergo_router_free(ds4_ergo_router_ctx *ctx) {
    if (!ctx)
        return;
    (void)cudaSetDevice(ctx->device);
    if (ctx->d_pinned_up)
        (void)cudaFree((void *)ctx->d_pinned_up);
    if (ctx->d_pinned_down)
        (void)cudaFree((void *)ctx->d_pinned_down);
    if (ctx->d_mid_ptrs)
        (void)cudaFree(ctx->d_mid_ptrs);
    if (ctx->d_route_ptrs)
        (void)cudaFree(ctx->d_route_ptrs);
    if (ctx->d_up_ptrs)
        (void)cudaFree(ctx->d_up_ptrs);
    if (ctx->d_dn_ptrs)
        (void)cudaFree(ctx->d_dn_ptrs);
    if (ctx->sig_host)
        (void)cudaFreeHost(ctx->sig_host);
    free(ctx);
}

int ds4_gpu_ergo_router_topk_b1(ds4_ergo_router_ctx *ctx,
                                const ds4_gpu_tensor *scores, const ds4_gpu_tensor *bias,
                                ds4_gpu_tensor *prob_out, ds4_gpu_tensor *route_exps_out,
                                uint32_t n_experts, uint32_t used, float weight_scale,
                                const ds4_gpu_tensor *spec_scores, const ds4_gpu_tensor *spec_bias,
                                uint32_t spec_n_experts, uint32_t spec_k,
                                int signal_host, uint64_t *seq_out) {
    if (!ctx || !scores || !bias || !prob_out || !route_exps_out ||
        !n_experts || n_experts > 256u || !used || used > 8u ||
        (spec_scores && (!spec_bias || !spec_n_experts || spec_n_experts > 256u || spec_k > 8u)))
        return 0;
    if (!cuda_ok(cudaSetDevice(ctx->device), "Ergo router topk set device"))
        return 0;
    uint64_t seq = signal_host ? ++ctx->seq : 0;
    if (seq_out)
        *seq_out = seq;
    kernel_ergo_router_topk_b1<<<1, 256>>>(
        (const float *)scores->ptr, (const float *)bias->ptr,
        (float *)prob_out->ptr, (uint32_t *)route_exps_out->ptr,
        n_experts, used, weight_scale,
        spec_scores ? (const float *)spec_scores->ptr : NULL,
        spec_bias ? (const float *)spec_bias->ptr : NULL,
        spec_n_experts, spec_k,
        signal_host ? ctx->sig_dev : NULL, seq);
    return cuda_ok(cudaGetLastError(), "Ergo router topk launch");
}

int ds4_gpu_ergo_router_wait_mapped(ds4_ergo_router_ctx *ctx, uint64_t seq,
                                    uint32_t *top8_out, uint32_t *spec_top8_out, uint32_t spec_k) {
    if (!ctx || !ctx->sig_host)
        return 0;
    if (seq > 0) {
        if (!cuda_ok(cudaSetDevice(ctx->device), "Ergo router wait set device"))
            return 0;
        uint64_t spins = 0;
        while (ctx->sig_host->done_seq < seq) {
            ergo_router_cpu_pause();
            if ((++spins & ((1u << 20) - 1u)) == 0u) {
                cudaError_t q = cudaStreamQuery(0);
                if (q == cudaSuccess) {
                    __sync_synchronize();
                    if (ctx->sig_host->done_seq < seq) {
                        if (!cuda_ok(cudaStreamSynchronize(0), "Ergo router fallback sync"))
                            return 0;
                    }
                    break;
                } else if (q != cudaErrorNotReady) {
                    return cuda_ok(q, "Ergo router stream query");
                }
            }
        }
        __sync_synchronize();
    }
    if (top8_out) {
        for (unsigned i = 0; i < 8u; i++)
            top8_out[i] = ctx->sig_host->top8[i];
    }
    if (spec_top8_out && spec_k > 0) {
        uint32_t n = spec_k > 8u ? 8u : spec_k;
        for (uint32_t i = 0; i < n; i++)
            spec_top8_out[i] = ctx->sig_host->spec_top8[i];
    }
    return 1;
}

int ds4_gpu_ergo_pinned_multi_b1(ds4_ergo_router_ctx *ctx, uint32_t expert_base,
                                 const ds4_gpu_tensor *route_exps,
                                 uint32_t up_type, uint32_t down_type,
                                 uint32_t dim, uint32_t ff_dim, uint32_t count) {
    if (!ctx || !route_exps || !count || count > DS4_ERGO_MULTI_MAX ||
        !ctx->d_pinned_up || !ctx->d_pinned_down || !ctx->d_mid_ptrs ||
        !ctx->d_route_ptrs || !ctx->norm_ptr ||
        (up_type != 8 && up_type != 10 && up_type != 12 && up_type != 16) ||
        (down_type != 8 && down_type != 10 && down_type != 12 && down_type != 16))
        return 0;
    if (!cuda_ok(cudaSetDevice(ctx->device), "Ergo pinned multi set device"))
        return 0;
    uint32_t up_stride = up_type == 8  ? (dim / 32) * 34
                       : up_type == 10 ? (dim / 256) * 84
                       : up_type == 12 ? (dim / 256) * 144
                                       : (dim / 256) * 66;
    uint32_t dn_stride = down_type == 8  ? (ff_dim / 32) * 34
                       : down_type == 10 ? (ff_dim / 256) * 84
                       : down_type == 12 ? (ff_dim / 256) * 144
                                         : (ff_dim / 256) * 66;
    kernel_ergo_fill_pinned_ptrs<<<1, 8>>>(
        ctx->d_up_ptrs, ctx->d_dn_ptrs,
        ctx->d_pinned_up + expert_base, ctx->d_pinned_down + expert_base,
        (const uint32_t *)route_exps->ptr, ctx->d_mid_ptrs, ctx->d_route_ptrs,
        ctx->norm_ptr, count);
    if (!cuda_ok(cudaGetLastError(), "Ergo fill pinned ptrs"))
        return 0;
    if (!ergo_launch_multi_b1_indirect<true>(ctx->d_up_ptrs, count, up_type, dim, ff_dim, up_stride))
        return 0;
    return ergo_launch_multi_b1_indirect<false>(ctx->d_dn_ptrs, count, down_type, ff_dim, dim, dn_stride);
}
#elif defined(__HIPCC__)
struct ds4_ergo_uploader {
    int device;
    hipStream_t stream;
    void *buf[2];
    uint64_t cap;
    int pinned[2];
};

ds4_ergo_uploader *ds4_gpu_ergo_uploader_create(int device, uint64_t staging_bytes) {
    if (!staging_bytes)
        return NULL;
    if (hipSetDevice(device) != hipSuccess)
        return NULL;
    ds4_ergo_uploader *u = (ds4_ergo_uploader *)calloc(1, sizeof(*u));
    if (!u)
        return NULL;
    u->device = device;
    u->cap = staging_bytes;
    if (hipStreamCreateWithFlags(&u->stream, hipStreamNonBlocking) != hipSuccess) {
        free(u);
        return NULL;
    }
    for (unsigned i = 0; i < 2; i++) {
        if (hipHostMalloc(&u->buf[i], (size_t)staging_bytes, 0) == hipSuccess) {
            u->pinned[i] = 1;
        } else {
            (void)hipGetLastError();
            u->buf[i] = malloc((size_t)staging_bytes);
            if (!u->buf[i]) {
                ds4_gpu_ergo_uploader_free(u);
                return NULL;
            }
            u->pinned[i] = 0;
        }
    }
    return u;
}

void ds4_gpu_ergo_uploader_free(ds4_ergo_uploader *u) {
    if (!u)
        return;
    (void)hipSetDevice(u->device);
    (void)hipStreamDestroy(u->stream);
    for (unsigned i = 0; i < 2; i++) {
        if (u->buf[i]) {
            if (u->pinned[i])
                (void)hipFreeHost(u->buf[i]);
            else
                free(u->buf[i]);
        }
    }
    free(u);
}

void *ds4_gpu_ergo_uploader_buf(ds4_ergo_uploader *u) {
    return u ? u->buf[0] : NULL;
}

void *ds4_gpu_ergo_uploader_buf_slot(ds4_ergo_uploader *u, unsigned slot) {
    return (u && slot < 2) ? u->buf[slot] : NULL;
}

uint64_t ds4_gpu_ergo_uploader_cap(const ds4_ergo_uploader *u) {
    return u ? u->cap : 0;
}

int ds4_gpu_ergo_uploader_queue(ds4_ergo_uploader *u, unsigned slot, ds4_gpu_tensor *dst,
                                uint64_t dst_offset, uint64_t bytes) {
    if (!u || slot >= 2 || !dst || !u->buf[slot] || !dst->ptr || dst_offset > dst->bytes ||
        bytes > dst->bytes - dst_offset || bytes > u->cap)
        return 0;
    if (bytes == 0)
        return 1;
    if (hipSetDevice(u->device) != hipSuccess)
        return 0;
    return hipMemcpyAsync((char *)dst->ptr + dst_offset, u->buf[slot], (size_t)bytes,
                          hipMemcpyHostToDevice, u->stream) == hipSuccess;
}

int ds4_gpu_ergo_uploader_sync(ds4_ergo_uploader *u) {
    if (!u)
        return 0;
    if (hipSetDevice(u->device) != hipSuccess)
        return 0;
    return hipStreamSynchronize(u->stream) == hipSuccess;
}

int ds4_gpu_ergo_uploader_copy(ds4_ergo_uploader *u, ds4_gpu_tensor *dst, uint64_t dst_offset,
                               uint64_t bytes) {
    return ds4_gpu_ergo_uploader_queue(u, 0, dst, dst_offset, bytes) &&
           ds4_gpu_ergo_uploader_sync(u);
}

int ds4_gpu_ergo_uploader_copy_from(ds4_ergo_uploader *u, ds4_gpu_tensor *dst, uint64_t dst_offset,
                                    const void *pinned_src, uint64_t bytes) {
    if (!u || !dst || !pinned_src || !dst->ptr || dst_offset > dst->bytes ||
        bytes > dst->bytes - dst_offset)
        return 0;
    if (bytes == 0)
        return 1;
    if (hipSetDevice(u->device) != hipSuccess)
        return 0;
    if (hipMemcpyAsync((char *)dst->ptr + dst_offset, pinned_src, (size_t)bytes,
                       hipMemcpyHostToDevice, u->stream) != hipSuccess)
        return 0;
    return hipStreamSynchronize(u->stream) == hipSuccess;
}

struct ds4_ergo_dma {
    int device;
    hipStream_t stream;
    hipEvent_t events[DS4_ERGO_DMA_EVENTS];
};

ds4_ergo_dma *ds4_gpu_ergo_dma_create(int device) {
    if (hipSetDevice(device) != hipSuccess)
        return NULL;
    ds4_ergo_dma *d = (ds4_ergo_dma *)calloc(1, sizeof(*d));
    if (!d)
        return NULL;
    d->device = device;
    if (hipStreamCreateWithFlags(&d->stream, hipStreamNonBlocking) != hipSuccess) {
        free(d);
        return NULL;
    }
    for (unsigned i = 0; i < DS4_ERGO_DMA_EVENTS; i++) {
        if (hipEventCreateWithFlags(&d->events[i], hipEventDisableTiming) != hipSuccess) {
            for (unsigned j = 0; j < i; j++)
                (void)hipEventDestroy(d->events[j]);
            (void)hipStreamDestroy(d->stream);
            free(d);
            return NULL;
        }
    }
    return d;
}

void ds4_gpu_ergo_dma_free(ds4_ergo_dma *dma) {
    if (!dma)
        return;
    (void)hipSetDevice(dma->device);
    for (unsigned i = 0; i < DS4_ERGO_DMA_EVENTS; i++) {
        if (dma->events[i])
            (void)hipEventDestroy(dma->events[i]);
    }
    if (dma->stream)
        (void)hipStreamDestroy(dma->stream);
    free(dma);
}

int ds4_gpu_ergo_dma_enqueue_pair(ds4_ergo_dma *dma, uint32_t event_idx,
                                  ds4_gpu_tensor *up_dst, const void *up_src, uint64_t up_bytes,
                                  ds4_gpu_tensor *down_dst, const void *down_src, uint64_t down_bytes) {
    if (!dma || event_idx >= DS4_ERGO_DMA_EVENTS)
        return 0;
    if (up_bytes > 0 && (!up_dst || !up_dst->ptr || !up_src || up_bytes > up_dst->bytes))
        return 0;
    if (down_bytes > 0 && (!down_dst || !down_dst->ptr || !down_src || down_bytes > down_dst->bytes))
        return 0;
    if (hipSetDevice(dma->device) != hipSuccess)
        return 0;
    if (up_bytes > 0 &&
        hipMemcpyAsync(up_dst->ptr, up_src, (size_t)up_bytes, hipMemcpyHostToDevice,
                       dma->stream) != hipSuccess)
        return 0;
    if (down_bytes > 0 &&
        hipMemcpyAsync(down_dst->ptr, down_src, (size_t)down_bytes, hipMemcpyHostToDevice,
                       dma->stream) != hipSuccess)
        return 0;
    return hipEventRecord(dma->events[event_idx], dma->stream) == hipSuccess;
}

int ds4_gpu_ergo_dma_wait_event(ds4_ergo_dma *dma, uint32_t event_idx) {
    if (!dma || event_idx >= DS4_ERGO_DMA_EVENTS)
        return 0;
    if (hipSetDevice(dma->device) != hipSuccess)
        return 0;
    return hipStreamWaitEvent(0, dma->events[event_idx], 0) == hipSuccess;
}

int ds4_gpu_ergo_dma_sync(ds4_ergo_dma *dma) {
    if (!dma)
        return 0;
    if (hipSetDevice(dma->device) != hipSuccess)
        return 0;
    return hipStreamSynchronize(dma->stream) == hipSuccess;
}

int ds4_gpu_ergo_dma_copy_d2d_pair(ds4_gpu_tensor *up_dst, const ds4_gpu_tensor *up_src, uint64_t up_bytes,
                                   ds4_gpu_tensor *down_dst, const ds4_gpu_tensor *down_src, uint64_t down_bytes) {
    if (up_bytes > 0 && (!up_dst || !up_dst->ptr || !up_src || !up_src->ptr ||
                         up_bytes > up_dst->bytes || up_bytes > up_src->bytes))
        return 0;
    if (down_bytes > 0 && (!down_dst || !down_dst->ptr || !down_src || !down_src->ptr ||
                           down_bytes > down_dst->bytes || down_bytes > down_src->bytes))
        return 0;
    if (up_bytes == 0 && down_bytes == 0)
        return 1;
    if (up_bytes > 0 &&
        hipMemcpyAsync(up_dst->ptr, up_src->ptr, (size_t)up_bytes, hipMemcpyDeviceToDevice, 0) != hipSuccess)
        return 0;
    if (down_bytes > 0 &&
        hipMemcpyAsync(down_dst->ptr, down_src->ptr, (size_t)down_bytes, hipMemcpyDeviceToDevice, 0) != hipSuccess)
        return 0;
    return 1;
}

void *ds4_gpu_ergo_host_alloc(uint64_t bytes) {
    void *p = NULL;
    size_t sz = bytes ? (size_t)bytes : 1u;
    if (hipHostMalloc(&p, sz, 0) == hipSuccess) {
        memset(p, 0, sz);
        return p;
    }
    (void)hipGetLastError();
    return NULL;
}

void *ds4_gpu_ergo_host_alloc_raw(uint64_t bytes) {
    void *p = NULL;
    size_t sz = bytes ? (size_t)bytes : 1u;
    if (hipHostMalloc(&p, sz, 0) == hipSuccess)
        return p;
    (void)hipGetLastError();
    return NULL;
}

void ds4_gpu_ergo_host_free(void *ptr) {
    if (ptr)
        (void)hipFreeHost(ptr);
}

int ds4_gpu_ergo_tensor_write_async(ds4_gpu_tensor *dst, uint64_t offset,
                                    const void *src, uint64_t bytes) {
    return ds4_gpu_tensor_write(dst, offset, src, bytes);
}

int ds4_gpu_ergo_read_async(const ds4_gpu_tensor *src, uint64_t offset, void *dst, uint64_t bytes) {
    return ds4_gpu_tensor_read(src, offset, dst, bytes);
}

int ds4_gpu_ergo_read_async2(const ds4_gpu_tensor *src1, uint64_t off1, void *dst1, uint64_t bytes1,
                             const ds4_gpu_tensor *src2, uint64_t off2, void *dst2, uint64_t bytes2) {
    if (bytes2 > 0 && (!src2 || !dst2))
        return 0;
    if (!ds4_gpu_tensor_read(src1, off1, dst1, bytes1))
        return 0;
    if (src2 && dst2 && bytes2 > 0)
        return ds4_gpu_tensor_read(src2, off2, dst2, bytes2);
    return 1;
}

int ds4_gpu_ergo_read_sync(void) {
    return 1;
}

ds4_ergo_prof *ds4_gpu_ergo_prof_create(int device) {
    (void)device;
    return NULL;
}
void ds4_gpu_ergo_prof_free(ds4_ergo_prof *p) { (void)p; }
void ds4_gpu_ergo_prof_begin_token(ds4_ergo_prof *p) { (void)p; }
int ds4_gpu_ergo_prof_mark(ds4_ergo_prof *p) { (void)p; return -1; }
int ds4_gpu_ergo_prof_span(ds4_ergo_prof *p, int bucket, int start_mark) {
    (void)p; (void)bucket; (void)start_mark; return -1;
}
void ds4_gpu_ergo_prof_end_token(ds4_ergo_prof *p, double *buckets_ms, int num_buckets) {
    (void)p; (void)buckets_ms; (void)num_buckets;
}

int ds4_gpu_ergo_dma_enqueue_one(ds4_ergo_dma *dma, uint32_t event_idx,
                                 ds4_gpu_tensor *dst, const void *src, uint64_t bytes) {
    (void)dma; (void)event_idx; (void)dst; (void)src; (void)bytes;
    return 0;
}
int ds4_gpu_ergo_dma_record_compute_guard(ds4_ergo_dma *dma, uint32_t buf_idx) {
    (void)dma; (void)buf_idx;
    return 0;
}
int ds4_gpu_ergo_dma_wait_compute_guard(ds4_ergo_dma *dma, uint32_t buf_idx) {
    (void)dma; (void)buf_idx;
    return 0;
}
ds4_ergo_router_ctx *ds4_gpu_ergo_router_create(int device, uint32_t total_pinned,
                                                ds4_gpu_tensor *const *pinned_up,
                                                ds4_gpu_tensor *const *pinned_down,
                                                ds4_gpu_tensor *const *mid_views,
                                                ds4_gpu_tensor *const *route_views,
                                                const ds4_gpu_tensor *norm_tensor) {
    (void)device; (void)total_pinned; (void)pinned_up; (void)pinned_down;
    (void)mid_views; (void)route_views; (void)norm_tensor;
    return NULL;
}
void ds4_gpu_ergo_router_free(ds4_ergo_router_ctx *ctx) { (void)ctx; }
int ds4_gpu_ergo_router_topk_b1(ds4_ergo_router_ctx *ctx,
                                const ds4_gpu_tensor *scores, const ds4_gpu_tensor *bias,
                                ds4_gpu_tensor *prob_out, ds4_gpu_tensor *route_exps_out,
                                uint32_t n_experts, uint32_t used, float weight_scale,
                                const ds4_gpu_tensor *spec_scores, const ds4_gpu_tensor *spec_bias,
                                uint32_t spec_n_experts, uint32_t spec_k,
                                int signal_host, uint64_t *seq_out) {
    (void)ctx; (void)scores; (void)bias; (void)prob_out; (void)route_exps_out;
    (void)n_experts; (void)used; (void)weight_scale; (void)spec_scores; (void)spec_bias;
    (void)spec_n_experts; (void)spec_k; (void)signal_host; (void)seq_out;
    return 0;
}
int ds4_gpu_ergo_router_wait_mapped(ds4_ergo_router_ctx *ctx, uint64_t seq,
                                    uint32_t *top8_out, uint32_t *spec_top8_out, uint32_t spec_k) {
    (void)ctx; (void)seq; (void)top8_out; (void)spec_top8_out; (void)spec_k;
    return 0;
}
int ds4_gpu_ergo_pinned_multi_b1(ds4_ergo_router_ctx *ctx, uint32_t expert_base,
                                 const ds4_gpu_tensor *route_exps,
                                 uint32_t up_type, uint32_t down_type,
                                 uint32_t dim, uint32_t ff_dim, uint32_t count) {
    (void)ctx; (void)expert_base; (void)route_exps; (void)up_type; (void)down_type;
    (void)dim; (void)ff_dim; (void)count;
    return 0;
}
#else
struct ds4_ergo_uploader {
    void *buf[2];
    uint64_t cap;
};

ds4_ergo_uploader *ds4_gpu_ergo_uploader_create(int device, uint64_t staging_bytes) {
    (void)device;
    if (!staging_bytes)
        return NULL;
    ds4_ergo_uploader *u = (ds4_ergo_uploader *)calloc(1, sizeof(*u));
    if (!u)
        return NULL;
    for (unsigned i = 0; i < 2; i++) {
        u->buf[i] = malloc((size_t)staging_bytes);
        if (!u->buf[i]) {
            ds4_gpu_ergo_uploader_free(u);
            return NULL;
        }
    }
    u->cap = staging_bytes;
    return u;
}

void ds4_gpu_ergo_uploader_free(ds4_ergo_uploader *u) {
    if (!u)
        return;
    free(u->buf[0]);
    free(u->buf[1]);
    free(u);
}

void *ds4_gpu_ergo_uploader_buf(ds4_ergo_uploader *u) {
    return u ? u->buf[0] : NULL;
}

void *ds4_gpu_ergo_uploader_buf_slot(ds4_ergo_uploader *u, unsigned slot) {
    return (u && slot < 2) ? u->buf[slot] : NULL;
}

uint64_t ds4_gpu_ergo_uploader_cap(const ds4_ergo_uploader *u) {
    return u ? u->cap : 0;
}

int ds4_gpu_ergo_uploader_queue(ds4_ergo_uploader *u, unsigned slot, ds4_gpu_tensor *dst,
                                uint64_t dst_offset, uint64_t bytes) {
    if (!u || slot >= 2 || !dst || !u->buf[slot] || dst_offset > ds4_gpu_tensor_bytes(dst) ||
        bytes > ds4_gpu_tensor_bytes(dst) - dst_offset || bytes > u->cap)
        return 0;
    if (bytes == 0)
        return 1;
    return ds4_gpu_tensor_write(dst, dst_offset, u->buf[slot], bytes);
}

int ds4_gpu_ergo_uploader_sync(ds4_ergo_uploader *u) {
    return u != NULL;
}

int ds4_gpu_ergo_uploader_copy(ds4_ergo_uploader *u, ds4_gpu_tensor *dst, uint64_t dst_offset,
                               uint64_t bytes) {
    return ds4_gpu_ergo_uploader_queue(u, 0, dst, dst_offset, bytes) &&
           ds4_gpu_ergo_uploader_sync(u);
}

int ds4_gpu_ergo_uploader_copy_from(ds4_ergo_uploader *u, ds4_gpu_tensor *dst, uint64_t dst_offset,
                                    const void *pinned_src, uint64_t bytes) {
    (void)u;
    (void)dst;
    (void)dst_offset;
    (void)pinned_src;
    (void)bytes;
    return 0;
}

ds4_ergo_dma *ds4_gpu_ergo_dma_create(int device) {
    (void)device;
    return NULL;
}

void ds4_gpu_ergo_dma_free(ds4_ergo_dma *dma) {
    (void)dma;
}

int ds4_gpu_ergo_dma_enqueue_pair(ds4_ergo_dma *dma, uint32_t event_idx,
                                  ds4_gpu_tensor *up_dst, const void *up_src, uint64_t up_bytes,
                                  ds4_gpu_tensor *down_dst, const void *down_src, uint64_t down_bytes) {
    (void)dma;
    (void)event_idx;
    (void)up_dst;
    (void)up_src;
    (void)up_bytes;
    (void)down_dst;
    (void)down_src;
    (void)down_bytes;
    return 0;
}

int ds4_gpu_ergo_dma_wait_event(ds4_ergo_dma *dma, uint32_t event_idx) {
    (void)dma;
    (void)event_idx;
    return 0;
}

int ds4_gpu_ergo_dma_sync(ds4_ergo_dma *dma) {
    (void)dma;
    return 0;
}

void *ds4_gpu_ergo_host_alloc(uint64_t bytes) {
    return calloc(1, bytes ? (size_t)bytes : 1u);
}

void *ds4_gpu_ergo_host_alloc_raw(uint64_t bytes) {
    (void)bytes;
    return NULL;
}

void ds4_gpu_ergo_host_free(void *ptr) {
    free(ptr);
}

int ds4_gpu_ergo_tensor_write_async(ds4_gpu_tensor *dst, uint64_t offset,
                                    const void *src, uint64_t bytes) {
    return ds4_gpu_tensor_write(dst, offset, src, bytes);
}

int ds4_gpu_ergo_read_async(const ds4_gpu_tensor *src, uint64_t offset, void *dst, uint64_t bytes) {
    return ds4_gpu_tensor_read(src, offset, dst, bytes);
}

int ds4_gpu_ergo_read_async2(const ds4_gpu_tensor *src1, uint64_t off1, void *dst1, uint64_t bytes1,
                             const ds4_gpu_tensor *src2, uint64_t off2, void *dst2, uint64_t bytes2) {
    if (bytes2 > 0 && (!src2 || !dst2))
        return 0;
    if (!ds4_gpu_tensor_read(src1, off1, dst1, bytes1))
        return 0;
    if (src2 && dst2 && bytes2 > 0)
        return ds4_gpu_tensor_read(src2, off2, dst2, bytes2);
    return 1;
}

int ds4_gpu_ergo_dma_copy_d2d_pair(ds4_gpu_tensor *up_dst, const ds4_gpu_tensor *up_src, uint64_t up_bytes,
                                   ds4_gpu_tensor *down_dst, const ds4_gpu_tensor *down_src, uint64_t down_bytes) {
    (void)up_dst;
    (void)up_src;
    (void)up_bytes;
    (void)down_dst;
    (void)down_src;
    (void)down_bytes;
    return 0;
}

int ds4_gpu_ergo_read_sync(void) {
    return 1;
}

ds4_ergo_prof *ds4_gpu_ergo_prof_create(int device) {
    (void)device;
    return NULL;
}
void ds4_gpu_ergo_prof_free(ds4_ergo_prof *p) { (void)p; }
void ds4_gpu_ergo_prof_begin_token(ds4_ergo_prof *p) { (void)p; }
int ds4_gpu_ergo_prof_mark(ds4_ergo_prof *p) { (void)p; return -1; }
int ds4_gpu_ergo_prof_span(ds4_ergo_prof *p, int bucket, int start_mark) {
    (void)p; (void)bucket; (void)start_mark; return -1;
}
void ds4_gpu_ergo_prof_end_token(ds4_ergo_prof *p, double *buckets_ms, int num_buckets) {
    (void)p; (void)buckets_ms; (void)num_buckets;
}

int ds4_gpu_ergo_dma_enqueue_one(ds4_ergo_dma *dma, uint32_t event_idx,
                                 ds4_gpu_tensor *dst, const void *src, uint64_t bytes) {
    (void)dma; (void)event_idx; (void)dst; (void)src; (void)bytes;
    return 0;
}
int ds4_gpu_ergo_dma_record_compute_guard(ds4_ergo_dma *dma, uint32_t buf_idx) {
    (void)dma; (void)buf_idx;
    return 0;
}
int ds4_gpu_ergo_dma_wait_compute_guard(ds4_ergo_dma *dma, uint32_t buf_idx) {
    (void)dma; (void)buf_idx;
    return 0;
}
ds4_ergo_router_ctx *ds4_gpu_ergo_router_create(int device, uint32_t total_pinned,
                                                ds4_gpu_tensor *const *pinned_up,
                                                ds4_gpu_tensor *const *pinned_down,
                                                ds4_gpu_tensor *const *mid_views,
                                                ds4_gpu_tensor *const *route_views,
                                                const ds4_gpu_tensor *norm_tensor) {
    (void)device; (void)total_pinned; (void)pinned_up; (void)pinned_down;
    (void)mid_views; (void)route_views; (void)norm_tensor;
    return NULL;
}
void ds4_gpu_ergo_router_free(ds4_ergo_router_ctx *ctx) { (void)ctx; }
int ds4_gpu_ergo_router_topk_b1(ds4_ergo_router_ctx *ctx,
                                const ds4_gpu_tensor *scores, const ds4_gpu_tensor *bias,
                                ds4_gpu_tensor *prob_out, ds4_gpu_tensor *route_exps_out,
                                uint32_t n_experts, uint32_t used, float weight_scale,
                                const ds4_gpu_tensor *spec_scores, const ds4_gpu_tensor *spec_bias,
                                uint32_t spec_n_experts, uint32_t spec_k,
                                int signal_host, uint64_t *seq_out) {
    (void)ctx; (void)scores; (void)bias; (void)prob_out; (void)route_exps_out;
    (void)n_experts; (void)used; (void)weight_scale; (void)spec_scores; (void)spec_bias;
    (void)spec_n_experts; (void)spec_k; (void)signal_host; (void)seq_out;
    return 0;
}
int ds4_gpu_ergo_router_wait_mapped(ds4_ergo_router_ctx *ctx, uint64_t seq,
                                    uint32_t *top8_out, uint32_t *spec_top8_out, uint32_t spec_k) {
    (void)ctx; (void)seq; (void)top8_out; (void)spec_top8_out; (void)spec_k;
    return 0;
}
int ds4_gpu_ergo_pinned_multi_b1(ds4_ergo_router_ctx *ctx, uint32_t expert_base,
                                 const ds4_gpu_tensor *route_exps,
                                 uint32_t up_type, uint32_t down_type,
                                 uint32_t dim, uint32_t ff_dim, uint32_t count) {
    (void)ctx; (void)expert_base; (void)route_exps; (void)up_type; (void)down_type;
    (void)dim; (void)ff_dim; (void)count;
    return 0;
}
#endif
