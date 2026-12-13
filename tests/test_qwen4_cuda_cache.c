#include "ds4_gpu.h"

#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define CHECK(ok) do { \
    if (!(ok)) { fprintf(stderr, "%s:%d: %s failed\n", __FILE__, __LINE__, #ok); exit(1); } \
} while (0)

enum { EXPERTS = 32, SELECTED = 8, WIDTH = 768, MAX_ROWS = 3, Q4_BYTES = 144 };
enum { EXPERT_BYTES = WIDTH * (WIDTH / 256) * Q4_BYTES, VALUES = MAX_ROWS * SELECTED * WIDTH };
static const struct {
    unsigned rows;
    unsigned first_expert;
    unsigned step;
    unsigned misaligned_weights;
} cases[] = {
    {1, 0, 1, 0},
    {1, 0, 1, 0},     /* Every expert is already resident. */
    {1, 8, 1, 0},     /* The cache must evict some of the first batch. */
    {3, 0, 1, 0},     /* 24 distinct experts exceed the cache capacity. */
    {3, 5, 4, 0},     /* Three rows share the same eight experts. */
    {1, 0, 1, 1},     /* An unaligned gate source. */
    {1, 0, 1, 2},     /* An unaligned up source. */
    {1, 0, 1, 4},     /* An unaligned down source. */
};

typedef struct {
    float mid[VALUES];
    float down[VALUES];
} output;

int main(void) {
    CHECK(ds4_gpu_init());
    int device = 0, integrated = 0;
    CHECK(cudaGetDevice(&device) == cudaSuccess);
    CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device) == cudaSuccess);
    if (integrated) {
        puts("Qwen4 CUDA decode cache requires a discrete GPU");
        ds4_gpu_cleanup();
        return 0;
    }

    const uint64_t matrix_bytes = (uint64_t)EXPERTS * EXPERT_BYTES;
    const uint64_t model_bytes = 4096 + 6 * (matrix_bytes + 16);
    const uint64_t resident_offset = 0, resident_bytes = 32;
    unsigned char *model = mmap(NULL, model_bytes, PROT_READ | PROT_WRITE,
                                MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(model != MAP_FAILED);
    uint64_t offsets[3][2];
    for (unsigned matrix = 0; matrix < 3; matrix++) {
        const uint64_t aligned = 4096 + 2 * matrix * (matrix_bytes + 16);
        const uint64_t unaligned = aligned + matrix_bytes + 8;
        offsets[matrix][0] = aligned;
        offsets[matrix][1] = unaligned;
        for (unsigned expert = 0; expert < EXPERTS; expert++) {
            for (unsigned block = 0; block < EXPERT_BYTES / Q4_BYTES; block++) {
                unsigned char *weight = model + aligned + expert * EXPERT_BYTES + block * Q4_BYTES;
                weight[1] = 0x20;
                weight[4] = 1u + (expert + block + matrix) % 31u;
                weight[16] = 1u + (2u * expert + block + matrix) % 15u;
            }
        }
        memcpy(model + unaligned, model + aligned, matrix_bytes);
    }
    CHECK(ds4_gpu_set_model_map(model, model_bytes));

    float input[MAX_ROWS * WIDTH];
    for (unsigned i = 0; i < MAX_ROWS * WIDTH; i++) input[i] = (1u + i % 23u) / 32.0f;
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(sizeof(input));
    ds4_gpu_tensor *ids = ds4_gpu_tensor_alloc(MAX_ROWS * SELECTED * sizeof(int32_t));
    ds4_gpu_tensor *mid = ds4_gpu_tensor_alloc(VALUES * sizeof(float));
    ds4_gpu_tensor *down = ds4_gpu_tensor_alloc(VALUES * sizeof(float));
    CHECK(x && ids && mid && down);
    CHECK(ds4_gpu_tensor_write(x, 0, input, sizeof(input)));

    const unsigned case_count = sizeof(cases) / sizeof(cases[0]);
    output *reference = calloc(case_count, sizeof(*reference));
    output *actual = calloc(1, sizeof(*actual));
    CHECK(reference && actual);
    for (unsigned cached = 0; cached < 2; cached++) {
        if (cached) {
            ds4_gpu_cache_resident_ranges(model, &resident_offset, &resident_bytes, 1, 1, 0, true, true);
            size_t free_bytes = 0, total_bytes = 0;
            CHECK(cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess);
            /* The cache credits the additional 16 MiB spent on verifier scratch.
             * Leave about 14 MiB for 14 experts, between 8 and 24. */
            const uint64_t reserve = free_bytes + (UINT64_C(2) << 20);
            const ds4_gpu_stream_expert_table table = {
                model, model_bytes, 0, EXPERTS, offsets[0][0], offsets[1][0],
                offsets[2][0], EXPERT_BYTES, EXPERT_BYTES,
            };
            CHECK(ds4_gpu_qwen4_cache_routed_experts(&table, 1, SELECTED, reserve));
        }
        for (unsigned c = 0; c < case_count; c++) {
            const unsigned rows = cases[c].rows;
            const unsigned mask = cases[c].misaligned_weights;
            const size_t bytes = rows * SELECTED * WIDTH * sizeof(float);
            int32_t routing[MAX_ROWS * SELECTED];
            for (unsigned i = 0; i < rows * SELECTED; i++)
                routing[i] = (cases[c].first_expert + i * cases[c].step) % EXPERTS;
            CHECK(ds4_gpu_tensor_write(ids, 0, routing, rows * SELECTED * sizeof(routing[0])));
            CHECK(ds4_gpu_qwen4_moe_mid_tensor(mid, x, ids, model, model_bytes, offsets[0][mask & 1],
                offsets[1][(mask >> 1) & 1], 12, EXPERTS, rows, SELECTED, WIDTH, WIDTH, 0, 0, UINT32_MAX));
            CHECK(ds4_gpu_qwen4_moe_down_tensor(down, mid, ids, model, model_bytes, offsets[2][mask >> 2],
                12, EXPERTS, rows, SELECTED, WIDTH, WIDTH, 0, UINT32_MAX));
            output *result = cached ? actual : &reference[c];
            CHECK(ds4_gpu_tensor_read(mid, 0, result->mid, bytes));
            CHECK(ds4_gpu_tensor_read(down, 0, result->down, bytes));
            CHECK(result->mid[0] > 0 && result->down[0] > 0);
            if (cached) {
                CHECK(memcmp(result->mid, reference[c].mid, bytes) == 0);
                CHECK(memcmp(result->down, reference[c].down, bytes) == 0);
            }
        }
    }

    free(actual);
    free(reference);
    ds4_gpu_tensor_free(down);
    ds4_gpu_tensor_free(mid);
    ds4_gpu_tensor_free(ids);
    ds4_gpu_tensor_free(x);
    ds4_gpu_cleanup();
    munmap(model, model_bytes);
    puts("Qwen4 CUDA decode cache matches uncached outputs");
    return 0;
}
