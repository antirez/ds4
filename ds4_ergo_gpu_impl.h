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

static inline int ergo_project_validate(const ds4_gpu_tensor *out, const ds4_gpu_tensor *weight,
                                        const ds4_gpu_tensor *input, uint32_t type, uint32_t width,
                                        uint32_t rows, uint32_t batch, uint32_t *stride_out) {
    if (!width || !rows || !batch || width > UINT32_MAX / 2 ||
        (type != 30 && type != 8 && type != 12 && type != 16 && type != 10) ||
        (type == 8 && width % 32) || ((type == 10 || type == 12 || type == 16) && width % 256))
        return 0;
    uint32_t stride = type == 30 ? width * 2
                    : type == 8  ? (width / 32) * 34
                    : type == 10 ? (width / 256) * 84
                    : type == 12 ? (width / 256) * 144
                                 : (width / 256) * 66;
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
    else if (type == 12)
        kernel_ergo_project_b1_4r<12, RELU2><<<grid, 256>>>(y, w, x, width, rows, stride);
    else
        kernel_ergo_project_b1_4r<16, RELU2><<<grid, 256>>>(y, w, x, width, rows, stride);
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
    if (batch == 1 && rows >= 8192 && (rows & 3u) == 0 && (type == 8 || type == 10 || type == 12 || type == 16))
        return ergo_launch_b1_4r<false>(out, weight, input, type, width, rows, stride);
    if (type != 30 && batch >= 8 && rows % 32 == 0) {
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
        else if (type == 12)
            kernel_ergo_project4_t<12><<<grid, 128>>>(y, w, x, width, rows, stride, quads);
        else
            kernel_ergo_project4_t<16><<<grid, 128>>>(y, w, x, width, rows, stride, quads);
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
        else if (type == 12)
            kernel_ergo_project_t<12><<<grid, 256>>>(y, w, x, width, rows, stride);
        else if (type == 16)
            kernel_ergo_project_t<16><<<grid, 256>>>(y, w, x, width, rows, stride);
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
            kernel_ergo_attn_split<<<dim3(p->heads, splits), 32>>>(*p, scratch, (const float *)aux->ptr,
                                                                   (const float *)x->ptr, splits);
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
    if (batch == 1 && (type == 8 || type == 10 || type == 12 || type == 16)) {
        uint32_t stride = 0;
        if (!ergo_project_validate(out, weight, input, type, width, rows, batch, &stride))
            return 0;
        if (rows >= 8192 && (rows & 3u) == 0)
            return ergo_launch_b1_4r<true>(out, weight, input, type, width, rows, stride);
        dim3 grid(((uint64_t)rows + 7) / 8, 1);
        float *y = (float *)out->ptr;
        const unsigned char *w = (const unsigned char *)weight->ptr;
        const float *x = (const float *)input->ptr;
        if (type == 8)
            kernel_ergo_project_t_act<8, true><<<grid, 256>>>(y, w, x, width, rows, stride);
        else if (type == 10)
            kernel_ergo_project_t_act<10, true><<<grid, 256>>>(y, w, x, width, rows, stride);
        else if (type == 12)
            kernel_ergo_project_t_act<12, true><<<grid, 256>>>(y, w, x, width, rows, stride);
        else
            kernel_ergo_project_t_act<16, true><<<grid, 256>>>(y, w, x, width, rows, stride);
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

#if !defined(__OBJC__) && !defined(__HIPCC__)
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

void *ds4_gpu_ergo_host_alloc(uint64_t bytes) {
    return calloc(1, bytes ? (size_t)bytes : 1u);
}

void ds4_gpu_ergo_host_free(void *ptr) {
    free(ptr);
}

int ds4_gpu_ergo_tensor_write_async(ds4_gpu_tensor *dst, uint64_t offset,
                                    const void *src, uint64_t bytes) {
    return ds4_gpu_tensor_write(dst, offset, src, bytes);
}
#endif
