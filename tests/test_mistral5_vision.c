/* Compare complete image embeddings without loading the language model. */
#include "../ds4.c"

static bool check_patch_rows(const ds4_model *vm, const ds4_tensor *w) {
    const uint32_t in = w->dim[0], out = w->dim[1], rows = 17;
    float *x = xmalloc((size_t)rows * in * sizeof(float));
    float *y = xmalloc((size_t)rows * out * sizeof(float));
    float *ref = xmalloc((size_t)out * sizeof(float));
    for (size_t i = 0; i < (size_t)rows * in; i++) x[i] = ((int)(i % 113) - 56) / 29.0f;
    m5_vis_mm_mt(vm, w, x, y, rows);
    bool ok = true;
    for (uint32_t i = 0; ok && i < rows; i++) {
        qwen4_ref_matvec(vm, w, x + (size_t)i * in, ref);
        for (uint32_t j = 0; j < out; j++) {
            if (!(fabsf(y[(size_t)i * out + j] - ref[j]) <= 1e-6f * (1 + fabsf(ref[j])))) {
                fprintf(stderr, "patch %u channel %u differs from reference\n", i, j);
                ok = false;
                break;
            }
        }
    }
    free(ref);
    free(y);
    free(x);
    return ok;
}

static bool check_wide_projection(const ds4_model *vm, const ds4_tensor *w) {
    const uint32_t in = w->dim[0], out = w->dim[1];
    const uint16_t *weights = tensor_data(vm, w);
    const uint32_t counts[] = {8, 9, 64, 65};
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(65ull * in * sizeof(float));
    ds4_gpu_tensor *y = ds4_gpu_tensor_alloc(65ull * out * sizeof(float));
    bool ok = x && y;
    for (unsigned i = 0; ok && i < 4; i++) {
        const uint32_t n = counts[i];
        float *input = ds4_gpu_tensor_contents(x);
        memset(input, 0, (size_t)n * in * sizeof(float));
        for (uint32_t t = 0; t < n; t++) input[(size_t)t * in + t % in] = 131072.0f;
        memset(ds4_gpu_tensor_contents(y), 0xff, (size_t)n * out * sizeof(float));
        ok = ds4_gpu_m5_vision_mm(y, x, vm->map, vm->size, w->abs_offset, n, in, out);
        const float *result = ds4_gpu_tensor_contents(y);
        for (uint32_t t = 0; ok && t < n; t++) {
            for (uint32_t j = 0; j < out; j++) {
                float expected = ds4_vision_bf16_to_f32(weights[(size_t)j * in + t % in]) * 131072.0f;
                if (result[(size_t)t * out + j] != expected) {
                    fprintf(stderr, "BF16 projection mismatch at %u rows, row %u, channel %u\n", n, t, j);
                    ok = false;
                    break;
                }
            }
        }
    }
    ds4_gpu_tensor_free(y);
    ds4_gpu_tensor_free(x);
    return ok;
}

static bool check(ds4_engine *engine, uint32_t width, uint32_t height) {
    ds4_image image = {.width = width, .height = height};
    image.rgb = xmalloc((size_t)width * height * 3);
    for (uint32_t i = 0; i < width * height * 3; ++i)
        image.rgb[i] = (uint8_t)(i * 37u + (i / width) * 11u + i / 17u);
    ds4_vision_embedding cpu = {0}, gpu = {0};
    char err[256] = {0};
    engine->backend = DS4_BACKEND_CPU;
    bool ok = ds4_engine_vision_encode_image(engine, &image, &cpu, err, sizeof(err));
    engine->backend = DS4_BACKEND_METAL;
    ok = ok && ds4_engine_vision_encode_image(engine, &image, &gpu, err, sizeof(err)) &&
         gpu.token_count && gpu.token_count == cpu.token_count &&
         gpu.grid_width == cpu.grid_width && gpu.grid_height == cpu.grid_height;
    const uint32_t dim = engine->mistral5_vision_weights.proj_dim;
    double worst = 0;
    for (uint32_t i = 0; ok && i < gpu.token_count; ++i) {
        double diff = 0, norm = 0;
        for (uint32_t d = 0; d < dim; ++d) {
            const size_t idx = (size_t)i * dim + d;
            double ref = cpu.data[idx], delta = gpu.data[idx] - ref;
            diff += delta * delta;
            norm += ref * ref;
        }
        double error = sqrt(diff / fmax(norm, 1e-30));
        if (!(error <= 0.005)) ok = false;
        worst = fmax(worst, error);
    }
    printf("%ux%u: %u rows, worst relative L2 %.7g\n", width, height, gpu.token_count, worst);
    if (!ok) fprintf(stderr, "Mistral 5 vision mismatch: %s\n", err);
    ds4_vision_embedding_free(&cpu);
    ds4_vision_embedding_free(&gpu);
    ds4_image_free(&image);
    return ok;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s VISION-BF16.gguf\n", argv[0]);
        return 2;
    }
    ds4_engine *e = xcalloc(1, sizeof(*e));
    ds4_model *vm = &e->vision_model;
    model_open(vm, argv[1], true, false);
    mistral5_vision_weights_bind(&e->mistral5_vision_weights, vm);
    e->vision_kind = DS4_VISION_MISTRAL5;
    e->vision_ready = true;
    e->vision_map_ready = ds4_gpu_init() && ds4_gpu_set_model_map_range(vm->map, vm->size,
            vm->tensor_data_pos, vm->size - vm->tensor_data_pos, vm->max_tensor_bytes);
    bool ok = e->vision_map_ready && m5_vis_bf16(&e->mistral5_vision_weights) &&
              m5_vis_metal_projector(&e->mistral5_vision_weights);
    if (!ok) fprintf(stderr, "Expected a BF16 encoder with a Metal-compatible projector\n");
    ok = ok && check_patch_rows(vm, e->mistral5_vision_weights.patch_conv);
    if (ok) {
        const ds4_mistral5_vision_weights *vw = &e->mistral5_vision_weights;
        ok = check_wide_projection(vm, vw->layer[vw->n_layers - 1].ffn_down);
    }
    ok = ok && check(e, 28, 28) && check(e, 83, 57) && check(e, 140, 112);
    if (ok && e->mistral5_vision_weights.n_layers > 7) {
        e->mistral5_vision_weights.n_layers = 7;
        ok = check(e, 83, 57);
    }
    ds4_gpu_cleanup();
    model_close(vm);
    free(e);
    return ok ? 0 : 1;
}
