/* Compare the actual engine path against CPU without opening the text model.
 * Optional image argument times uncached encodes with three resolution limits. */
#define DS4_TEST_HOOKS 1
#include "../ds4.c"

static bool encode(ds4_engine *e, const ds4_image *image, ds4_backend backend,
                   ds4_vision_embedding *emb) {
    char error[256] = {0};
    e->backend = backend;
    const unsigned before = m5_vis_metal_encodes;
    double start = now_sec();
    if (!ds4_engine_vision_encode_image(e, image, emb, error, sizeof(error))) {
        fprintf(stderr, "Mistral 5 vision: %s\n", error);
        return false;
    }
    if (m5_vis_metal_encodes != before + (backend == DS4_BACKEND_METAL)) {
        fprintf(stderr, "Unexpected vision backend for %s\n", ds4_backend_name(backend));
        return false;
    }
    printf("%s %ux%u -> %ux%u, %u tokens, %.4f s\n",
           ds4_backend_name(backend), image->width, image->height,
           emb->grid_width, emb->grid_height, emb->token_count, now_sec() - start);
    fflush(stdout);
    if (emb->token_count == 0 || emb->grid_width * emb->grid_height != emb->token_count)
        return false;
    for (size_t i = 0; i < (size_t)emb->token_count * e->mistral5_vision_weights.proj_dim; i++) {
        if (!isfinite(emb->data[i])) {
            fprintf(stderr, "Non-finite embedding at %zu\n", i);
            return false;
        }
    }
    return true;
}

static bool compare(ds4_engine *e, uint32_t width, uint32_t height) {
    ds4_image image = { .width = width, .height = height };
    image.rgb = xmalloc((size_t)width * height * 3);
    for (uint32_t i = 0; i < width * height * 3; i++)
        image.rgb[i] = (uint8_t)(i * 37u + (i / width) * 11u + i / 17u);
    ds4_vision_embedding ref = {0}, gpu = {0};
    bool ok = encode(e, &image, DS4_BACKEND_CPU, &ref) &&
              encode(e, &image, DS4_BACKEND_METAL, &gpu) &&
              ref.grid_width == gpu.grid_width && ref.grid_height == gpu.grid_height;
    const uint32_t dim = e->mistral5_vision_weights.proj_dim;
    double worst = 0;
    for (uint32_t t = 0; ok && t < ref.token_count; t++) {
        double diff = 0, norm = 0;
        for (uint32_t d = 0; d < dim; d++) {
            const size_t i = (size_t)t * dim + d;
            double delta = (double)ref.data[i] - gpu.data[i];
            diff += delta * delta;
            norm += (double)ref.data[i] * ref.data[i];
        }
        worst = fmax(worst, sqrt(diff / fmax(norm, 1e-30)));
    }
    printf("Worst per-token relative L2 error %.7g\n", worst);
    ds4_vision_embedding_free(&ref);
    ds4_vision_embedding_free(&gpu);
    ds4_image_free(&image);
    if (worst > 0.005) fprintf(stderr, "Embedding error exceeds 0.5%% of the CPU row norm\n");
    return ok && worst <= 0.005;
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 3) {
        fprintf(stderr, "usage: %s VISION.gguf [IMAGE]\n", argv[0]);
        return 2;
    }
    ds4_engine *e = calloc(1, sizeof(*e));
    if (!e) return 1;
    ds4_model *vm = &e->vision_model;
    model_open(vm, argv[1], true, false);
    mistral5_vision_weights_bind(&e->mistral5_vision_weights, vm);
    e->vision_kind = DS4_VISION_MISTRAL5;
    e->vision_ready = true;
    e->metal_ready = ds4_gpu_init();
    e->vision_map_ready = e->metal_ready && ds4_gpu_set_model_map_range(
            vm->map, vm->size, vm->tensor_data_pos, vm->size - vm->tensor_data_pos, vm->max_tensor_bytes);
    e->backend = DS4_BACKEND_METAL;
    bool ok = e->vision_map_ready && m5_vis_use_metal(e);
    if (!ok) fprintf(stderr, "Metal and the Nano BF16 vision GGUF are required\n");
    if (ok && argc == 2) {
        ok = compare(e, 28, 28) && compare(e, 83, 57) && compare(e, 140, 112);
    } else if (ok) {
        ds4_image image = {0};
        char error[256] = {0};
        ok = ds4_image_decode_file(&image, argv[2], error, sizeof(error));
        if (!ok) fprintf(stderr, "%s\n", error);
        const uint32_t limits[] = {512, 1024, e->mistral5_vision_weights.max_image_size};
        for (unsigned j = 0; ok && j < 3; j++) {
            e->mistral5_vision_weights.max_image_size = limits[j];
            for (int i = 0; ok && i < 2; i++) {
                ds4_vision_embedding emb = {0};
                ok = encode(e, &image, DS4_BACKEND_METAL, &emb);
                ds4_vision_embedding_free(&emb);
            }
        }
        ds4_image_free(&image);
    }
    ds4_gpu_cleanup();
    model_close(vm);
    free(e);
    if (!ok) fprintf(stderr, "Mistral 5 vision check failed\n");
    return ok ? 0 : 1;
}
