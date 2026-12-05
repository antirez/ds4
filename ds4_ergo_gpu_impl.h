/* Include after the backend's tensor definitions and ggml codebooks. */
#include "ds4_ergo_gpu.h"
#ifndef __OBJC__
#include "metal/ergo.metal"
#endif

#if !defined(__OBJC__) && !defined(__HIPCC__)
#include "ds4_ergo_hadamard.h"
#define ERGO_LAUNCH_STREAM(s) , 0, (s)
static cudaStream_t g_ergo_compute_stream[DS4_MAX_GPUS];
static int          g_ergo_compute_ready[DS4_MAX_GPUS];
static cudaStream_t g_ergo_shared_stream[DS4_MAX_GPUS];
static cudaEvent_t  g_ergo_ev_shared_fork[DS4_MAX_GPUS];
static cudaEvent_t  g_ergo_ev_shared_join[DS4_MAX_GPUS];
static int          g_ergo_shared_ready[DS4_MAX_GPUS];
static int          g_ergo_shared_override[DS4_MAX_GPUS];
static int          g_ergo_shared_pending[DS4_MAX_GPUS];

static inline int ergo_resolve_cuda_dev(int cuda_dev) {
    if (cuda_dev < 0 || cuda_dev >= DS4_MAX_GPUS) {
        int cur = 0;
        if (cudaGetDevice(&cur) == cudaSuccess && cur >= 0 && cur < DS4_MAX_GPUS)
            return cur;
        return -1;
    }
    return cuda_dev;
}

static inline cudaStream_t ergo_compute_stream(int cuda_dev) {
    cuda_dev = ergo_resolve_cuda_dev(cuda_dev);
    if (cuda_dev < 0)
        return 0;
    if (!g_ergo_compute_ready[cuda_dev]) {
        if (cuda_ok(cudaStreamCreate(&g_ergo_compute_stream[cuda_dev]),
                    "Ergo compute stream")) {
            g_ergo_compute_ready[cuda_dev] = 1;
        }
    }
    return g_ergo_compute_ready[cuda_dev] ? g_ergo_compute_stream[cuda_dev] : 0;
}

static inline int ergo_ensure_shared_ready(int cuda_dev) {
    cuda_dev = ergo_resolve_cuda_dev(cuda_dev);
    if (cuda_dev < 0)
        return 0;
    if (!g_ergo_shared_ready[cuda_dev]) {
        if (cuda_ok(cudaStreamCreateWithFlags(&g_ergo_shared_stream[cuda_dev], cudaStreamNonBlocking),
                    "Ergo shared stream")) {
            if (cuda_ok(cudaEventCreateWithFlags(&g_ergo_ev_shared_fork[cuda_dev], cudaEventDisableTiming),
                        "Ergo shared fork event")) {
                if (cuda_ok(cudaEventCreateWithFlags(&g_ergo_ev_shared_join[cuda_dev], cudaEventDisableTiming),
                            "Ergo shared join event")) {
                    g_ergo_shared_ready[cuda_dev] = 1;
                } else {
                    (void)cudaEventDestroy(g_ergo_ev_shared_fork[cuda_dev]);
                    g_ergo_ev_shared_fork[cuda_dev] = NULL;
                    (void)cudaStreamDestroy(g_ergo_shared_stream[cuda_dev]);
                    g_ergo_shared_stream[cuda_dev] = NULL;
                }
            } else {
                (void)cudaStreamDestroy(g_ergo_shared_stream[cuda_dev]);
                g_ergo_shared_stream[cuda_dev] = NULL;
            }
        }
    }
    return g_ergo_shared_ready[cuda_dev];
}

static inline cudaStream_t ergo_tensor_stream(const ds4_gpu_tensor *t) {
    int d = ds4_tensor_device_idx(t);
    int cuda_dev = (d >= 0 && d < DS4_MAX_GPUS) ? g_gpu[d].device_id : -1;
    int resolved = ergo_resolve_cuda_dev(cuda_dev);
    if (resolved >= 0 && g_ergo_shared_override[resolved] && g_ergo_shared_ready[resolved])
        return g_ergo_shared_stream[resolved];
    return ergo_compute_stream(cuda_dev);
}
#else
#define ERGO_LAUNCH_STREAM(s)
#endif

#ifndef __OBJC__
template <unsigned TYPE>
static int ergo_project_tiled(float *out, const unsigned char *weight, const float *input, unsigned width,
                              unsigned rows, unsigned batch
#ifndef __HIPCC__
                              , cudaStream_t stream
#endif
                              ) {
    unsigned tile = batch <= 16 ? 16 : 32;
    dim3 grid(rows / 32, (batch + tile - 1) / tile);
    if (tile == 16)
        ergo_tiled_projection<TYPE, 16><<<grid, 128 ERGO_LAUNCH_STREAM(stream)>>>(out, weight, input, width, rows, batch);
    else
        ergo_tiled_projection<TYPE, 32><<<grid, 128 ERGO_LAUNCH_STREAM(stream)>>>(out, weight, input, width, rows, batch);
    return cuda_ok(cudaGetLastError(), "Ergo tiled expert projection");
}
#endif

#if !defined(__OBJC__) && !defined(__HIPCC__)
static int ergo_bf16_matmul_cuda(ds4_gpu_tensor *out, const void *weights, const ds4_gpu_tensor *x,
                                 uint32_t in_dim, uint32_t out_dim, uint32_t n_rows,
                                 cudaStream_t stream) {
    const uint64_t input_elements = (uint64_t)n_rows * in_dim;
    const int logical_tier = ds4_tensor_device_idx(out);
    __nv_bfloat16 *xb = (__nv_bfloat16 *)cuda_tmp_alloc_on(
        logical_tier, input_elements * sizeof(__nv_bfloat16), "Ergo BF16 matmul activations");
    if (!xb)
        return 0;
    glm53_f32_to_bf16_kernel<<<(unsigned)((input_elements + 255u) / 256u), 256, 0,
                               stream>>>(xb, (const float *)x->ptr, input_elements);
    if (!cuda_ok(cudaGetLastError(), "Ergo BF16 activation conversion launch"))
        return 0;
    const float alpha = 1.0f;
    const float beta = 0.0f;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
    const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F_PEDANTIC;
#else
    const cudaDataType_t compute_type = CUDA_R_32F;
#endif
    cublasHandle_t handle = cuda_cublas_for_tier(logical_tier);
    (void)cublasSetStream(handle, stream);
    const cublasStatus_t status = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, (int)out_dim, (int)n_rows, (int)in_dim,
        &alpha, weights, CUDA_R_16BF, (int)in_dim, xb, CUDA_R_16BF, (int)in_dim, &beta, out->ptr,
        CUDA_R_32F, (int)out_dim, compute_type, CUBLAS_GEMM_DEFAULT);
    (void)cublasSetStream(handle, cuda_decode_stream());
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

static inline uint32_t ergo_quant_row_stride(uint32_t type, uint32_t width) {
    return type == 30 ? width * 2
         : type == 8  ? (width / 32) * 34
         : type == 10 ? (width / 256) * 84
         : type == 11 ? (width / 256) * 110
         : type == 12 ? (width / 256) * 144
         : type == 16 ? (width / 256) * 66
         : type == 17 ? (width / 256) * 74
         : type == 19 ? (width / 256) * 50
                      : (width / 256) * 56;
}

static inline int ergo_project_validate(const ds4_gpu_tensor *out, const ds4_gpu_tensor *weight,
                                        const ds4_gpu_tensor *input, uint32_t type, uint32_t width,
                                        uint32_t rows, uint32_t batch, uint32_t *stride_out) {
    if (!width || !rows || !batch || width > UINT32_MAX / 2 ||
        (type != 30 && !ergo_type_has_b1_cuda(type)) ||
        (type == 8 && width % 32) || (type != 30 && type != 8 && width % 256))
        return 0;
    uint32_t stride = ergo_quant_row_stride(type, width);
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
                                    uint32_t rows, uint32_t stride
#ifndef __HIPCC__
                                    , cudaStream_t stream
#endif
                                    ) {
    unsigned grid = (unsigned)(((uint64_t)rows + 31u) / 32u);
    float *y = (float *)out->ptr;
    const unsigned char *w = (const unsigned char *)weight->ptr;
    const float *x = (const float *)input->ptr;
    if (type == 8)
        kernel_ergo_project_b1_4r<8, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
    else if (type == 10)
        kernel_ergo_project_b1_4r<10, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
    else if (type == 11)
        kernel_ergo_project_b1_4r<11, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
    else if (type == 12)
        kernel_ergo_project_b1_4r<12, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
    else if (type == 16)
        kernel_ergo_project_b1_4r<16, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
    else if (type == 17)
        kernel_ergo_project_b1_4r<17, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
    else if (type == 19)
        kernel_ergo_project_b1_4r<19, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
    else
        kernel_ergo_project_b1_4r<29, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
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
#ifndef __HIPCC__
    cudaStream_t stream = ergo_tensor_stream(out);
#endif
    if (batch == 1 && rows >= ergo_b1_4r_min_rows() && (rows & 3u) == 0 && ergo_type_has_b1_cuda(type))
        return ergo_launch_b1_4r<false>(out, weight, input, type, width, rows, stride
#ifndef __HIPCC__
                                        , stream
#endif
                                        );
    if ((type == 8 || type == 10 || type == 12 || type == 16) && batch >= 8 && rows % 32 == 0) {
        float *y = (float *)out->ptr;
        const unsigned char *w = (const unsigned char *)weight->ptr;
        const float *x = (const float *)input->ptr;
#ifdef __HIPCC__
        return type == 8  ? ergo_project_tiled<8>(y, w, x, width, rows, batch)
             : type == 12 ? ergo_project_tiled<12>(y, w, x, width, rows, batch)
             : type == 16 ? ergo_project_tiled<16>(y, w, x, width, rows, batch)
                          : ergo_project_tiled<10>(y, w, x, width, rows, batch);
#else
        return type == 8  ? ergo_project_tiled<8>(y, w, x, width, rows, batch, stream)
             : type == 12 ? ergo_project_tiled<12>(y, w, x, width, rows, batch, stream)
             : type == 16 ? ergo_project_tiled<16>(y, w, x, width, rows, batch, stream)
                          : ergo_project_tiled<10>(y, w, x, width, rows, batch, stream);
#endif
    }
    if (type == 30 && g_cublas_ready)
#ifdef __HIPCC__
        return ds4_bf16_matmul_buffer(out, weight->ptr, input, width, rows, batch, rows >= 256 ? 3 : 8);
#else
    {
        if (batch > (rows >= 256 ? 3u : 8u))
            return ergo_bf16_matmul_cuda(out, weight->ptr, input, width, rows, batch, stream);
    }
#endif
#ifndef __HIPCC__
    if (type != 30 && batch >= 4) {
        unsigned quads = batch / 4;
        dim3 grid(((uint64_t)rows + 3) / 4, batch - 3 * quads);
        float *y = (float *)out->ptr;
        const unsigned char *w = (const unsigned char *)weight->ptr;
        const float *x = (const float *)input->ptr;
        if (type == 8)
            kernel_ergo_project4_t<8><<<grid, 128, 0, stream>>>(y, w, x, width, rows, stride, quads);
        else if (type == 10)
            kernel_ergo_project4_t<10><<<grid, 128, 0, stream>>>(y, w, x, width, rows, stride, quads);
        else if (type == 11)
            kernel_ergo_project4_t<11><<<grid, 128, 0, stream>>>(y, w, x, width, rows, stride, quads);
        else if (type == 12)
            kernel_ergo_project4_t<12><<<grid, 128, 0, stream>>>(y, w, x, width, rows, stride, quads);
        else if (type == 16)
            kernel_ergo_project4_t<16><<<grid, 128, 0, stream>>>(y, w, x, width, rows, stride, quads);
        else if (type == 17)
            kernel_ergo_project4_t<17><<<grid, 128, 0, stream>>>(y, w, x, width, rows, stride, quads);
        else if (type == 19)
            kernel_ergo_project4_t<19><<<grid, 128, 0, stream>>>(y, w, x, width, rows, stride, quads);
        else
            kernel_ergo_project4_t<29><<<grid, 128, 0, stream>>>(y, w, x, width, rows, stride, quads);
        return cudaGetLastError() == cudaSuccess;
    }
#endif
    if (type == 30 && batch == 1 && (width & 7u) == 0u && (stride & 15u) == 0u &&
        (((uintptr_t)weight->ptr & 15u) == 0u) && (((uintptr_t)input->ptr & 15u) == 0u)) {
        float *y = (float *)out->ptr;
        const unsigned char *w = (const unsigned char *)weight->ptr;
        const float *x = (const float *)input->ptr;
        kernel_ergo_project_bf16_b1<<<rows, 32 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
    } else {
        dim3 grid(((uint64_t)rows + 7) / 8, batch);
        float *y = (float *)out->ptr;
        const unsigned char *w = (const unsigned char *)weight->ptr;
        const float *x = (const float *)input->ptr;
        if (type == 8)
            kernel_ergo_project_t<8><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
        else if (type == 10)
            kernel_ergo_project_t<10><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
        else if (type == 11)
            kernel_ergo_project_t<11><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
        else if (type == 12)
            kernel_ergo_project_t<12><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
        else if (type == 16)
            kernel_ergo_project_t<16><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
        else if (type == 17)
            kernel_ergo_project_t<17><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
        else if (type == 19)
            kernel_ergo_project_t<19><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
        else if (type == 29)
            kernel_ergo_project_t<29><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
        else
            kernel_ergo_project_t<30><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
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
    if (!p || p->op > ERGO_ATTN || p->kv_dtype > 2u || !out || !x || !p->rows || !p->dim ||
        (p->op >= ERGO_PREP && (!p->cap || !p->head_dim || p->head_dim > 128 || !p->kv_heads || !p->heads ||
                                p->heads % p->kv_heads)))
        return 0;
#if defined(__OBJC__) || defined(__HIPCC__)
    if (p->kv_dtype != 0u)
        return 0;
#endif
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
    cudaStream_t stream = ergo_tensor_stream(out);
    if (p->op == ERGO_ATTN && p->rows == p->heads && p->head_dim <= 128) {
        uint32_t group = p->heads / p->kv_heads;
        uint32_t first = p->window && p->pos + 1u > p->window ? p->pos + 1u - p->window : 0u;
        uint32_t len = p->pos + 1u - first;
        if (group >= 2u && group <= 16u) {
            unsigned splits = (p->window > 0u) ? 8u : 16u;
            float *scratch = (float *)cuda_tmp_alloc_on(
                ds4_tensor_device_idx(out), (uint64_t)p->heads * splits * 132u * sizeof(float),
                "Ergo attn split scratch");
            if (!scratch)
                return 0;
            kernel_ergo_attn_split_gqa<<<dim3(p->kv_heads, splits), group * 32u, 0, stream>>>(
                *p, scratch, (const float *)aux->ptr, (const float *)x->ptr, splits);
            kernel_ergo_attn_reduce<<<p->heads, 32, 0, stream>>>(*p, (float *)out->ptr, scratch, splits);
            return cudaGetLastError() == cudaSuccess;
        } else if (len >= 64u) {
            unsigned splits = (len + 31u) / 32u;
            if (splits > 32u)
                splits = 32u;
            float *scratch = (float *)cuda_tmp_alloc_on(
                ds4_tensor_device_idx(out), (uint64_t)p->heads * splits * 132u * sizeof(float),
                "Ergo attn split scratch");
            if (!scratch)
                return 0;
            kernel_ergo_attn_split<<<dim3(p->heads, splits), 32, 0, stream>>>(
                *p, scratch, (const float *)aux->ptr, (const float *)x->ptr, splits);
            kernel_ergo_attn_reduce<<<p->heads, 32, 0, stream>>>(*p, (float *)out->ptr, scratch, splits);
            return cudaGetLastError() == cudaSuccess;
        }
    }
#endif
    if ((p->op == ERGO_NORM || p->op == ERGO_MIX || p->op == ERGO_ROUTE) && p->rows <= 8u &&
        (p->dim & 3u) == 0u) {
        kernel_ergo_rows_reduce_fast<<<p->rows, 512 ERGO_LAUNCH_STREAM(stream)>>>(*p, (float *)out->ptr, (float *)aux->ptr,
                                                       (const float *)x->ptr, (const float *)w->ptr,
                                                       (const float *)v->ptr, (const int *)map->ptr);
    } else if ((p->op == ERGO_RELU2 || p->op == ERGO_GATHER || p->op == ERGO_SUM) && p->rows <= 8u &&
               (p->dim & 3u) == 0u) {
        kernel_ergo_rows_elem_fast<<<dim3((p->dim / 4u + 255u) / 256u, p->rows), 256 ERGO_LAUNCH_STREAM(stream)>>>(
            *p, (float *)out->ptr, (float *)aux->ptr, (const float *)x->ptr, (const float *)w->ptr,
            (const float *)v->ptr, (const int *)map->ptr);
    } else if (p->op == ERGO_PREP && p->rows == p->heads + 2u * p->kv_heads &&
               (p->head_dim & 3u) == 0u) {
        kernel_ergo_prep_b1_fast<<<p->rows, 32 ERGO_LAUNCH_STREAM(stream)>>>(*p, (float *)out->ptr, (float *)aux->ptr,
                                                  (const float *)x->ptr, (const float *)w->ptr,
                                                  (const float *)v->ptr, (const float *)map->ptr);
    } else {
        kernel_ergo_rows<<<((uint64_t)p->rows + 3) / 4, 128 ERGO_LAUNCH_STREAM(stream)>>>(*p, (float *)out->ptr, (float *)aux->ptr,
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
#ifndef __HIPCC__
        cudaStream_t stream = ergo_tensor_stream(out);
#endif
        if (rows >= ergo_b1_4r_min_rows() && (rows & 3u) == 0)
            return ergo_launch_b1_4r<true>(out, weight, input, type, width, rows, stride
#ifndef __HIPCC__
                                           , stream
#endif
                                           );
        dim3 grid(((uint64_t)rows + 7) / 8, 1);
        float *y = (float *)out->ptr;
        const unsigned char *w = (const unsigned char *)weight->ptr;
        const float *x = (const float *)input->ptr;
        if (type == 8)
            kernel_ergo_project_t_act<8, true><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
        else if (type == 10)
            kernel_ergo_project_t_act<10, true><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
        else if (type == 11)
            kernel_ergo_project_t_act<11, true><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
        else if (type == 12)
            kernel_ergo_project_t_act<12, true><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
        else if (type == 16)
            kernel_ergo_project_t_act<16, true><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
        else if (type == 17)
            kernel_ergo_project_t_act<17, true><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
        else if (type == 19)
            kernel_ergo_project_t_act<19, true><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
        else
            kernel_ergo_project_t_act<29, true><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(y, w, x, width, rows, stride);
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
                                       uint32_t width, uint32_t rows, uint32_t stride
#ifndef __HIPCC__
                                       , cudaStream_t stream
#endif
                                       ) {
    if (rows >= ergo_b1_4r_min_rows() && (rows & 3u) == 0) {
        dim3 grid((unsigned)(((uint64_t)rows + 31u) / 32u), count);
        if (type == 8)
            kernel_ergo_project_multi_b1_4r<8, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(ptrs, width, rows, stride);
        else if (type == 10)
            kernel_ergo_project_multi_b1_4r<10, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(ptrs, width, rows, stride);
        else if (type == 11)
            kernel_ergo_project_multi_b1_4r<11, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(ptrs, width, rows, stride);
        else if (type == 12)
            kernel_ergo_project_multi_b1_4r<12, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(ptrs, width, rows, stride);
        else if (type == 16)
            kernel_ergo_project_multi_b1_4r<16, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(ptrs, width, rows, stride);
        else if (type == 17)
            kernel_ergo_project_multi_b1_4r<17, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(ptrs, width, rows, stride);
        else if (type == 19)
            kernel_ergo_project_multi_b1_4r<19, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(ptrs, width, rows, stride);
        else
            kernel_ergo_project_multi_b1_4r<29, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(ptrs, width, rows, stride);
    } else {
        dim3 grid((unsigned)(((uint64_t)rows + 7u) / 8u), count);
        if (type == 8)
            kernel_ergo_project_multi_b1_1r<8, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(ptrs, width, rows, stride);
        else if (type == 10)
            kernel_ergo_project_multi_b1_1r<10, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(ptrs, width, rows, stride);
        else if (type == 11)
            kernel_ergo_project_multi_b1_1r<11, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(ptrs, width, rows, stride);
        else if (type == 12)
            kernel_ergo_project_multi_b1_1r<12, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(ptrs, width, rows, stride);
        else if (type == 16)
            kernel_ergo_project_multi_b1_1r<16, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(ptrs, width, rows, stride);
        else if (type == 17)
            kernel_ergo_project_multi_b1_1r<17, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(ptrs, width, rows, stride);
        else if (type == 19)
            kernel_ergo_project_multi_b1_1r<19, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(ptrs, width, rows, stride);
        else
            kernel_ergo_project_multi_b1_1r<29, RELU2><<<grid, 256 ERGO_LAUNCH_STREAM(stream)>>>(ptrs, width, rows, stride);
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
#ifndef __HIPCC__
        cudaStream_t stream = ergo_tensor_stream(outs[0]);
        return relu2 ? ergo_launch_multi_b1<true>(ptrs, count, type, width, rows, stride, stream)
                     : ergo_launch_multi_b1<false>(ptrs, count, type, width, rows, stride, stream);
#else
        return relu2 ? ergo_launch_multi_b1<true>(ptrs, count, type, width, rows, stride)
                     : ergo_launch_multi_b1<false>(ptrs, count, type, width, rows, stride);
#endif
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
#ifndef __HIPCC__
        cudaStream_t stream = ergo_tensor_stream(state);
#endif
        kernel_ergo_mix_norm_fast<<<rows, 512 ERGO_LAUNCH_STREAM(stream)>>>(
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
#ifndef __HIPCC__
    cudaStream_t stream = ergo_tensor_stream(routes);
#endif
    kernel_ergo_route_batch_b1<<<used, 512 ERGO_LAUNCH_STREAM(stream)>>>(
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
#ifndef __HIPCC__
        cudaStream_t stream = ergo_tensor_stream(state);
#endif
        kernel_ergo_sum_mix_norm_b1<<<1, 512 ERGO_LAUNCH_STREAM(stream)>>>(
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
    return cuda_ok(cudaEventRecord(dma->guard_events[buf_idx], ergo_compute_stream(dma->device)),
                   "Ergo DMA guard record");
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
    return cuda_ok(cudaStreamWaitEvent(ergo_compute_stream(dma->device), dma->events[event_idx], 0),
                   "Ergo DMA stream wait event");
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
        cudaStream_t stream = ergo_compute_stream(g_gpu[d].device_id);
        if (up_bytes > 0 &&
            !cuda_ok(cudaMemcpyAsync(up_dst->ptr, up_src->ptr, (size_t)up_bytes,
                                     cudaMemcpyDeviceToDevice, stream),
                     "Ergo DMA D2D up"))
            ok = 0;
        if (ok && down_bytes > 0 &&
            !cuda_ok(cudaMemcpyAsync(down_dst->ptr, down_src->ptr, (size_t)down_bytes,
                                     cudaMemcpyDeviceToDevice, stream),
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
                                   cudaMemcpyHostToDevice,
                                   ergo_compute_stream(g_gpu[d].device_id)),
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
            cuda_ok(cudaEventRecord(g_ergo_d2h_event[d],
                                    ergo_compute_stream(g_gpu[d].device_id)),
                    "Ergo D2H event record") &&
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
            cuda_ok(cudaEventRecord(g_ergo_d2h_event[d],
                                    ergo_compute_stream(g_gpu[d].device_id)),
                    "Ergo D2H event record") &&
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
    (void)cudaSetDevice(p->device);
    if (cudaEventRecord(p->events[idx], ergo_compute_stream(p->device)) != cudaSuccess) {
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
    (void)cudaSetDevice(p->device);
    if (cudaEventRecord(p->events[end_mark], ergo_compute_stream(p->device)) != cudaSuccess) {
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
    float *mid_base;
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
        ctx->mid_base = mid_views[0] ? (float *)mid_views[0]->ptr : NULL;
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
    kernel_ergo_router_topk_b1<<<1, 256, 0, ergo_compute_stream(ctx->device)>>>(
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
        cudaStream_t stream = ergo_compute_stream(ctx->device);
        uint64_t spins = 0;
        while (ctx->sig_host->done_seq < seq) {
            ergo_router_cpu_pause();
            if ((++spins & ((1u << 20) - 1u)) == 0u) {
                cudaError_t q = cudaStreamQuery(stream);
                if (q == cudaSuccess) {
                    __sync_synchronize();
                    if (ctx->sig_host->done_seq < seq) {
                        if (!cuda_ok(cudaStreamSynchronize(stream), "Ergo router fallback sync"))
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
                                 uint32_t dim, uint32_t ff_dim, uint32_t count,
                                 uint32_t hadamard_block_size) {
    if (!ctx || !route_exps || !count || count > DS4_ERGO_MULTI_MAX ||
        !ctx->d_pinned_up || !ctx->d_pinned_down || !ctx->d_mid_ptrs ||
        !ctx->d_route_ptrs || !ctx->norm_ptr ||
        (hadamard_block_size != 0u && hadamard_block_size != 128u) ||
        (hadamard_block_size == 128u && (!ctx->mid_base || (ff_dim % 128u) != 0u)) ||
        !ergo_type_has_b1_cuda(up_type) || !ergo_type_has_b1_cuda(down_type))
        return 0;
    if (!cuda_ok(cudaSetDevice(ctx->device), "Ergo pinned multi set device"))
        return 0;
    uint32_t up_stride = ergo_quant_row_stride(up_type, dim);
    uint32_t dn_stride = ergo_quant_row_stride(down_type, ff_dim);
    cudaStream_t stream = ergo_compute_stream(ctx->device);
    kernel_ergo_fill_pinned_ptrs<<<1, 8, 0, stream>>>(
        ctx->d_up_ptrs, ctx->d_dn_ptrs,
        ctx->d_pinned_up + expert_base, ctx->d_pinned_down + expert_base,
        (const uint32_t *)route_exps->ptr, ctx->d_mid_ptrs, ctx->d_route_ptrs,
        ctx->norm_ptr, count);
    if (!cuda_ok(cudaGetLastError(), "Ergo fill pinned ptrs"))
        return 0;
    if (!ergo_launch_multi_b1_indirect<true>(ctx->d_up_ptrs, count, up_type, dim, ff_dim, up_stride, stream))
        return 0;
    if (hadamard_block_size == 128u &&
        ergo_gpu_fwht128_f32(ctx->mid_base, ctx->mid_base, (int)(count * ff_dim), stream) != 0)
        return 0;
    return ergo_launch_multi_b1_indirect<false>(ctx->d_dn_ptrs, count, down_type, ff_dim, dim, dn_stride, stream);
}

int ds4_gpu_ergo_compute_sync(void) {
    int cur = 0;
    (void)cudaGetDevice(&cur);
    int ok = 1;
    for (int d = 0; d < DS4_MAX_GPUS; d++) {
        if (g_ergo_compute_ready[d] || g_ergo_shared_ready[d]) {
            if (!cuda_ok(cudaSetDevice(d), "Ergo compute sync set device")) {
                ok = 0;
                continue;
            }
            if (g_ergo_compute_ready[d] &&
                !cuda_ok(cudaStreamSynchronize(g_ergo_compute_stream[d]),
                         "Ergo compute stream sync")) {
                ok = 0;
            }
            if (g_ergo_shared_ready[d] &&
                !cuda_ok(cudaStreamSynchronize(g_ergo_shared_stream[d]),
                         "Ergo shared stream sync")) {
                ok = 0;
            }
        }
    }
    (void)cudaSetDevice(cur);
    return ok;
}

void ds4_gpu_ergo_shared_fork(void) {
    int cuda_dev = ergo_resolve_cuda_dev(-1);
    if (cuda_dev < 0)
        return;
    cudaStream_t comp = ergo_compute_stream(cuda_dev);
    if (!comp || !ergo_ensure_shared_ready(cuda_dev))
        return;
    if (cuda_ok(cudaEventRecord(g_ergo_ev_shared_fork[cuda_dev], comp),
                "Ergo shared fork record") &&
        cuda_ok(cudaStreamWaitEvent(g_ergo_shared_stream[cuda_dev],
                                    g_ergo_ev_shared_fork[cuda_dev], 0),
                "Ergo shared fork wait")) {
        g_ergo_shared_override[cuda_dev] = 1;
    }
}

void ds4_gpu_ergo_shared_end(void) {
    int cuda_dev = ergo_resolve_cuda_dev(-1);
    if (cuda_dev < 0)
        return;
    if (g_ergo_shared_override[cuda_dev] && g_ergo_shared_ready[cuda_dev]) {
        if (cuda_ok(cudaEventRecord(g_ergo_ev_shared_join[cuda_dev],
                                    g_ergo_shared_stream[cuda_dev]),
                    "Ergo shared join record")) {
            g_ergo_shared_pending[cuda_dev] = 1;
        }
    }
    g_ergo_shared_override[cuda_dev] = 0;
}

void ds4_gpu_ergo_shared_join(void) {
    int cuda_dev = ergo_resolve_cuda_dev(-1);
    if (cuda_dev < 0)
        return;
    if (g_ergo_shared_pending[cuda_dev] && g_ergo_shared_ready[cuda_dev]) {
        cudaStream_t comp = ergo_compute_stream(cuda_dev);
        if (comp) {
            (void)cuda_ok(cudaStreamWaitEvent(comp, g_ergo_ev_shared_join[cuda_dev], 0),
                          "Ergo shared join wait");
        }
        g_ergo_shared_pending[cuda_dev] = 0;
    }
}

void ds4_gpu_ergo_shared_cleanup(void) {
    int cur = 0;
    (void)cudaGetDevice(&cur);
    for (int d = 0; d < DS4_MAX_GPUS; d++) {
        if (g_ergo_shared_ready[d]) {
            (void)cudaSetDevice(d);
            (void)cudaStreamSynchronize(g_ergo_shared_stream[d]);
            (void)cudaEventDestroy(g_ergo_ev_shared_fork[d]);
            (void)cudaEventDestroy(g_ergo_ev_shared_join[d]);
            (void)cudaStreamDestroy(g_ergo_shared_stream[d]);
            g_ergo_ev_shared_fork[d] = NULL;
            g_ergo_ev_shared_join[d] = NULL;
            g_ergo_shared_stream[d] = NULL;
            g_ergo_shared_ready[d] = 0;
            g_ergo_shared_override[d] = 0;
            g_ergo_shared_pending[d] = 0;
        }
    }
    (void)cudaSetDevice(cur);
}

struct ds4_ergo_graph_exec {
    int device;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
};

int ds4_gpu_ergo_graph_begin_capture(int device) {
    if (!cuda_ok(cudaSetDevice(device), "Ergo graph begin set device"))
        return 0;
    cudaStream_t stream = ergo_compute_stream(device);
    if (!stream)
        return 0;
    return cuda_ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed),
                   "Ergo graph begin capture");
}

ds4_ergo_graph_exec *ds4_gpu_ergo_graph_end_capture(int device) {
    if (!cuda_ok(cudaSetDevice(device), "Ergo graph end set device"))
        return NULL;
    cudaStream_t stream = ergo_compute_stream(device);
    if (!stream)
        return NULL;
    cudaGraph_t graph = NULL;
    if (!cuda_ok(cudaStreamEndCapture(stream, &graph), "Ergo graph end capture") || !graph)
        return NULL;
    cudaGraphExec_t exec = NULL;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
    if (!cuda_ok(cudaGraphInstantiate(&exec, graph, 0), "Ergo graph instantiate")) {
#else
    if (!cuda_ok(cudaGraphInstantiate(&exec, graph, NULL, NULL, 0), "Ergo graph instantiate")) {
#endif
        (void)cudaGraphDestroy(graph);
        return NULL;
    }
    ds4_ergo_graph_exec *g = (ds4_ergo_graph_exec *)calloc(1, sizeof(*g));
    if (!g) {
        (void)cudaGraphExecDestroy(exec);
        (void)cudaGraphDestroy(graph);
        return NULL;
    }
    g->device = device;
    g->graph = graph;
    g->exec = exec;
    return g;
}

int ds4_gpu_ergo_graph_launch(ds4_ergo_graph_exec *g) {
    if (!g || !g->exec)
        return 0;
    if (!cuda_ok(cudaSetDevice(g->device), "Ergo graph launch set device"))
        return 0;
    cudaStream_t stream = ergo_compute_stream(g->device);
    return cuda_ok(cudaGraphLaunch(g->exec, stream), "Ergo graph launch");
}

void ds4_gpu_ergo_graph_free(ds4_ergo_graph_exec *g) {
    if (!g)
        return;
    (void)cudaSetDevice(g->device);
    if (g->exec)
        (void)cudaGraphExecDestroy(g->exec);
    if (g->graph)
        (void)cudaGraphDestroy(g->graph);
    free(g);
}

int ds4_gpu_ergo_write_u32_async(ds4_gpu_tensor *dst, uint32_t val) {
    if (!dst || dst->bytes < sizeof(uint32_t))
        return 0;
    int d = ds4_tensor_device_idx(dst);
    int ok = 0;
    WITH_DEVICE(g_gpu[d].device_id) {
        ok = cuda_ok(cudaMemcpyAsync(dst->ptr, &val, sizeof(uint32_t),
                                     cudaMemcpyHostToDevice,
                                     ergo_compute_stream(g_gpu[d].device_id)),
                     "Ergo async u32 write");
    }
    return ok;
}

int ds4_gpu_ergo_prep_attn_b1_dpos(const ds4_ergo_args *p_prep, ds4_gpu_tensor *q, ds4_gpu_tensor *kv,
                                   const ds4_gpu_tensor *qkv, const ds4_gpu_tensor *qn,
                                   const ds4_gpu_tensor *kn, const ds4_gpu_tensor *rope,
                                   const ds4_gpu_tensor *d_pos, ds4_gpu_tensor *attn_out,
                                   ds4_gpu_tensor *attn_scratch, uint32_t fixed_splits) {
    if (!p_prep || !q || !kv || !qkv || !qn || !kn || !rope || !d_pos || !attn_out || !attn_scratch)
        return 0;
    if (fixed_splits == 0u || fixed_splits > 32u || d_pos->bytes < sizeof(uint32_t))
        return 0;
    if (p_prep->kv_heads == 0u || (p_prep->head_dim & 3u) != 0u || p_prep->head_dim > 128u ||
        (p_prep->heads % p_prep->kv_heads) != 0u)
        return 0;
    uint32_t group = p_prep->heads / p_prep->kv_heads;
    if (group == 0u || group > 32u || p_prep->rows != p_prep->heads + 2u * p_prep->kv_heads)
        return 0;
    if (attn_scratch->bytes < (uint64_t)p_prep->heads * fixed_splits * 132u * sizeof(float))
        return 0;
    cudaStream_t stream = ergo_tensor_stream(attn_out);
    kernel_ergo_prep_b1_dpos<<<p_prep->rows, 32, 0, stream>>>(
        *p_prep, (float *)q->ptr, (float *)kv->ptr, (const float *)qkv->ptr,
        (const float *)qn->ptr, (const float *)kn->ptr, (const float *)rope->ptr,
        (const uint32_t *)d_pos->ptr);
    ds4_ergo_args p_attn = *p_prep;
    p_attn.op = ERGO_ATTN;
    p_attn.rows = p_prep->heads;
    kernel_ergo_attn_split_gqa_dpos<<<dim3(p_attn.kv_heads, fixed_splits), group * 32u, 0, stream>>>(
        p_attn, (float *)attn_scratch->ptr, (const float *)kv->ptr, (const float *)q->ptr,
        fixed_splits, (const uint32_t *)d_pos->ptr);
    kernel_ergo_attn_reduce<<<p_attn.heads, 32, 0, stream>>>(
        p_attn, (float *)attn_out->ptr, (const float *)attn_scratch->ptr, fixed_splits);
    return cudaGetLastError() == cudaSuccess;
}
int ds4_gpu_ergo_fwht128_f32(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint32_t n_elems) {
    if (!dst || !src || !dst->ptr || !src->ptr)
        return 0;
    if (n_elems == 0u)
        return 1;
    if ((n_elems % 128u) != 0u ||
        dst->bytes < (uint64_t)n_elems * sizeof(float) ||
        src->bytes < (uint64_t)n_elems * sizeof(float))
        return 0;
    cudaStream_t stream = ergo_tensor_stream(dst);
    return ergo_gpu_fwht128_f32((const float *)src->ptr, (float *)dst->ptr, (int)n_elems, stream) == 0;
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
                                 uint32_t dim, uint32_t ff_dim, uint32_t count,
                                 uint32_t hadamard_block_size) {
    (void)ctx; (void)expert_base; (void)route_exps; (void)up_type; (void)down_type;
    (void)dim; (void)ff_dim; (void)count; (void)hadamard_block_size;
    return 0;
}
int ds4_gpu_ergo_compute_sync(void) { return 1; }
void ds4_gpu_ergo_shared_fork(void) {}
void ds4_gpu_ergo_shared_end(void) {}
void ds4_gpu_ergo_shared_join(void) {}
void ds4_gpu_ergo_shared_cleanup(void) {}
struct ds4_ergo_graph_exec { int unused; };
int ds4_gpu_ergo_graph_begin_capture(int device) { (void)device; return 0; }
ds4_ergo_graph_exec *ds4_gpu_ergo_graph_end_capture(int device) { (void)device; return NULL; }
int ds4_gpu_ergo_graph_launch(ds4_ergo_graph_exec *g) { (void)g; return 0; }
void ds4_gpu_ergo_graph_free(ds4_ergo_graph_exec *g) { (void)g; }
int ds4_gpu_ergo_write_u32_async(ds4_gpu_tensor *dst, uint32_t val) { (void)dst; (void)val; return 0; }
int ds4_gpu_ergo_prep_attn_b1_dpos(const ds4_ergo_args *p_prep, ds4_gpu_tensor *q, ds4_gpu_tensor *kv,
                                   const ds4_gpu_tensor *qkv, const ds4_gpu_tensor *qn,
                                   const ds4_gpu_tensor *kn, const ds4_gpu_tensor *rope,
                                   const ds4_gpu_tensor *d_pos, ds4_gpu_tensor *attn_out,
                                   ds4_gpu_tensor *attn_scratch, uint32_t fixed_splits) {
    (void)p_prep; (void)q; (void)kv; (void)qkv; (void)qn; (void)kn; (void)rope;
    (void)d_pos; (void)attn_out; (void)attn_scratch; (void)fixed_splits;
    return 0;
}
int ds4_gpu_ergo_fwht128_f32(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint32_t n_elems) {
    (void)dst; (void)src; (void)n_elems;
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
                                 uint32_t dim, uint32_t ff_dim, uint32_t count,
                                 uint32_t hadamard_block_size) {
    (void)ctx; (void)expert_base; (void)route_exps; (void)up_type; (void)down_type;
    (void)dim; (void)ff_dim; (void)count; (void)hadamard_block_size;
    return 0;
}
int ds4_gpu_ergo_compute_sync(void) { return 1; }
void ds4_gpu_ergo_shared_fork(void) {}
void ds4_gpu_ergo_shared_end(void) {}
void ds4_gpu_ergo_shared_join(void) {}
void ds4_gpu_ergo_shared_cleanup(void) {}
struct ds4_ergo_graph_exec { int unused; };
int ds4_gpu_ergo_graph_begin_capture(int device) { (void)device; return 0; }
ds4_ergo_graph_exec *ds4_gpu_ergo_graph_end_capture(int device) { (void)device; return NULL; }
int ds4_gpu_ergo_graph_launch(ds4_ergo_graph_exec *g) { (void)g; return 0; }
void ds4_gpu_ergo_graph_free(ds4_ergo_graph_exec *g) { (void)g; }
int ds4_gpu_ergo_write_u32_async(ds4_gpu_tensor *dst, uint32_t val) { (void)dst; (void)val; return 0; }
int ds4_gpu_ergo_prep_attn_b1_dpos(const ds4_ergo_args *p_prep, ds4_gpu_tensor *q, ds4_gpu_tensor *kv,
                                   const ds4_gpu_tensor *qkv, const ds4_gpu_tensor *qn,
                                   const ds4_gpu_tensor *kn, const ds4_gpu_tensor *rope,
                                   const ds4_gpu_tensor *d_pos, ds4_gpu_tensor *attn_out,
                                   ds4_gpu_tensor *attn_scratch, uint32_t fixed_splits) {
    (void)p_prep; (void)q; (void)kv; (void)qkv; (void)qn; (void)kn; (void)rope;
    (void)d_pos; (void)attn_out; (void)attn_scratch; (void)fixed_splits;
    return 0;
}
int ds4_gpu_ergo_fwht128_f32(ds4_gpu_tensor *dst, const ds4_gpu_tensor *src, uint32_t n_elems) {
    (void)dst; (void)src; (void)n_elems;
    return 0;
}
#endif
