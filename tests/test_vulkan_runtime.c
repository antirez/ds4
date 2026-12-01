/* Command ordering, tensor lifetime and resident model upload regressions. */
#define _POSIX_C_SOURCE 200809L
#include "ds4_gpu.h"
#include "ds4_vulkan.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static double now(void) {
    struct timespec t;
    assert(clock_gettime(CLOCK_MONOTONIC, &t) == 0);
    return t.tv_sec + t.tv_nsec*1e-9;
}

static double timed_fills(ds4_gpu_tensor *buffer, int power) {
    assert(ds4_vulkan_set_power(power) == 0);
    double start = now();
    assert(ds4_gpu_begin_commands());
    for (int i = 0; i < 128; i++)
        assert(ds4_gpu_tensor_fill_f32(buffer, (float)i, (64u<<20)/4));
    assert(ds4_gpu_end_commands());
    double elapsed = now()-start;
    float value;
    assert(ds4_gpu_tensor_read(buffer, (64u<<20)-4, &value, 4) && value == 127);
    return elapsed;
}

int main(void) {
    assert(ds4_gpu_init());
    assert(ds4_vulkan_set_power(90) == 0);
    assert(ds4_vulkan_set_power(0) != 0 && ds4_vulkan_set_power(101) != 0);
    ds4_gpu_tensor *timing = ds4_gpu_tensor_alloc(64u<<20);
    assert(timing && ds4_gpu_tensor_fill_f32(timing, 0, (64u<<20)/4));
    double fast = timed_fills(timing, 90), slow = timed_fills(timing, 10);
    /* Report timings without a flaky assertion on competing desktop work. */
    printf("Vulkan paced fills: 90%% %.3f s, 10%% %.3f s\n", fast, slow);
    ds4_gpu_tensor_free(timing);
    assert(ds4_vulkan_set_power(90) == 0);
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(32);
    ds4_gpu_tensor *y = ds4_gpu_tensor_alloc(32);
    ds4_gpu_tensor *direction = ds4_gpu_tensor_alloc(16);
    float axis[] = {1, 0, 0, 0}, result[8];
    assert(x && y && direction);
    /* Submit dependent batches past the command-buffer ring size. The CPU
     * reads the last transfer after a flush with no new commands recorded. */
    assert(ds4_vulkan_set_power(100) == 0 && ds4_gpu_begin_commands());
    for (int i = 0; i < 6; i++) {
        assert(ds4_gpu_tensor_fill_f32(x, (float)i, 8));
        assert(ds4_gpu_flush_commands());
        assert(ds4_gpu_tensor_copy(y, 0, x, 0, sizeof(result)));
        assert(ds4_gpu_flush_commands());
    }
    assert(ds4_gpu_tensor_read(y, 0, result, sizeof(result)));
    for (int i = 0; i < 8; i++) assert(result[i] == 5);
    assert(ds4_gpu_end_commands() && ds4_vulkan_set_power(90) == 0);
    assert(ds4_gpu_tensor_write(direction, 0, axis, sizeof(axis)));
    assert(ds4_gpu_begin_commands());
    assert(ds4_gpu_tensor_fill_f32(x, 3, 8));
    assert(ds4_gpu_tensor_copy(y, 0, x, 0, 32));
    ds4_gpu_tensor *row = ds4_gpu_tensor_view(y, 16, 16);
    assert(row && ds4_gpu_directional_steering_project_tensor(row, direction, 0, 4, 1, 1));
    ds4_gpu_tensor_free(row); /* Recorded commands outlive a view descriptor. */
    assert(ds4_gpu_tensor_read(y, 0, result, sizeof(result)));
    for (int i = 0; i < 8; i++) assert(result[i] == (i == 4 ? 0 : 3));
    assert(ds4_gpu_tensor_fill_f32(x, 7, 8));
    assert(ds4_gpu_tensor_copy(y, 0, x, 0, 32));
    assert(ds4_gpu_tensor_write(x, 0, axis, sizeof(axis))); /* Flush before overwrite. */
    assert(ds4_gpu_tensor_read(y, 0, result, sizeof(result)));
    for (int i = 0; i < 8; i++) assert(result[i] == 7);
    assert(ds4_gpu_tensor_copy(y, 0, x, 0, 16));
    ds4_gpu_tensor_free(x); /* Flush before its slab range can be reused. */
    x = ds4_gpu_tensor_alloc(32);
    assert(x && ds4_gpu_tensor_fill_f32(x, 9, 8));
    assert(ds4_gpu_end_commands());
    assert(ds4_gpu_tensor_read(y, 0, result, 16));
    assert(!memcmp(axis, result, 16));

    /* Cross the optional timestamp profiler's query-batch boundary while
     * preserving command order. Run this test with DS4_VK_PROFILE=1 too. */
    assert(ds4_vulkan_set_power(100)==0 && ds4_gpu_begin_commands());
    for (int i=0;i<2050;i++)
        assert(ds4_gpu_directional_steering_project_tensor(y,direction,0,4,1,1));
    assert(ds4_gpu_end_commands() && ds4_gpu_tensor_read(y,0,result,16));
    for (int i=0;i<4;i++) assert(result[i]==0);
    assert(ds4_vulkan_set_power(90)==0);

    /* Consecutive tokens straddle a block boundary; each has its own tail. */
    ds4_gpu_tensor *blocks = ds4_gpu_tensor_alloc(8);
    ds4_gpu_tensor *selected = ds4_gpu_tensor_alloc(56);
    ds4_gpu_tensor *counts = ds4_gpu_tensor_alloc(8);
    int32_t block_ids[] = {0, 1}, selected_ids[14], selected_counts[2];
    assert(blocks && selected && counts);
    assert(ds4_gpu_tensor_write(blocks, 0, block_ids, sizeof(block_ids)));
    assert(ds4_gpu_qwen4_idx_expand_tensor(selected, counts, blocks, 2, 1, 4, 6, 7));
    assert(ds4_gpu_tensor_read(selected, 0, selected_ids, sizeof(selected_ids)));
    assert(ds4_gpu_tensor_read(counts, 0, selected_counts, sizeof(selected_counts)));
    assert(selected_counts[0] == 7 && selected_counts[1] == 4);
    for (int i = 0; i < 7; i++) assert(selected_ids[i] == i);
    for (int i = 0; i < 4; i++) assert(selected_ids[7+i] == 4+i);
    ds4_gpu_tensor_free(blocks);
    ds4_gpu_tensor_free(selected);
    ds4_gpu_tensor_free(counts);

    /* The grouped prefill path supplies its shared expert separately. */
    float routed[] = {2, 4, 6, 8}, mixture[] = {.25f, .75f};
    float shared[] = {10, 20}, gate = 0;
    ds4_gpu_tensor *parts = ds4_gpu_tensor_alloc(sizeof(routed));
    ds4_gpu_tensor *mix_weights = ds4_gpu_tensor_alloc(sizeof(mixture));
    ds4_gpu_tensor *shared_out = ds4_gpu_tensor_alloc(sizeof(shared));
    ds4_gpu_tensor *shared_gate = ds4_gpu_tensor_alloc(sizeof(gate));
    assert(parts && mix_weights && shared_out && shared_gate);
    assert(ds4_gpu_tensor_write(parts, 0, routed, sizeof(routed)));
    assert(ds4_gpu_tensor_write(mix_weights, 0, mixture, sizeof(mixture)));
    assert(ds4_gpu_tensor_write(shared_out, 0, shared, sizeof(shared)));
    assert(ds4_gpu_tensor_write(shared_gate, 0, &gate, sizeof(gate)));
    assert(ds4_gpu_qwen4_moe_reduce_tensor(y, parts, mix_weights, shared_gate,
                                          shared_out, NULL, NULL, 1, 2, 2, 2, 0));
    assert(ds4_gpu_tensor_read(y, 0, result, 8));
    assert(result[0] == 10 && result[1] == 17);
    ds4_gpu_tensor_free(parts);
    ds4_gpu_tensor_free(mix_weights);
    ds4_gpu_tensor_free(shared_out);
    ds4_gpu_tensor_free(shared_gate);

    /* A float-aligned view need not satisfy the fast Q8 vec4 alignment. */
    uint8_t *q8 = ds4_gpu_model_map_alloc(34);
    assert(q8);
    q8[0] = 0; q8[1] = 0x3c; /* f16 scale 1 */
    memset(q8+2, 1, 32);
    assert(ds4_gpu_set_model_map(q8, 34));
    ds4_gpu_tensor *unaligned_base = ds4_gpu_tensor_alloc(132);
    ds4_gpu_tensor *unaligned = ds4_gpu_tensor_view(unaligned_base, 4, 128);
    assert(unaligned && ds4_gpu_tensor_fill_f32(unaligned, 1, 32));
    assert(ds4_gpu_matmul_q8_0_tensor(y, q8, 34, 0, 32, 1, unaligned, 1));
    assert(ds4_gpu_tensor_read(y, 0, result, 4) && result[0] == 32);
    ds4_gpu_tensor_free(unaligned);
    ds4_gpu_tensor_free(unaligned_base);
    ds4_gpu_model_map_free(q8);

    /* File offsets must stay unchanged, and the disk-only tail must not be
     * read. A failed upload must release its dedicated model allocation. */
    FILE *file = tmpfile();
    float weights[] = {99, 99, 1, 2, 3, 4};
    char identity[sizeof(weights)] = {0};
    assert(file && fwrite(weights, 1, sizeof(weights), file) == sizeof(weights));
    assert(fflush(file) == 0 && ds4_gpu_set_model_fd(fileno(file)));
    assert(!ds4_gpu_set_model_map_range(identity, 64, 0, 64, 0));
    assert(ds4_gpu_set_model_map_range(identity, sizeof(identity), 8, 16, 0));
    assert(ds4_gpu_tensor_write(x, 0, axis, 8));
    assert(ds4_gpu_matmul_f32_tensor(y, identity, sizeof(identity), 8, 2, 2, x, 1));
    assert(ds4_gpu_tensor_read(y, 0, result, 8) && result[0] == 1 && result[1] == 3);
    ds4_gpu_model_map_free(identity);
    assert(!ds4_gpu_matmul_f32_tensor(y, identity, sizeof(identity), 8, 2, 2, x, 1));

    /* Cross worker boundaries in an unaligned span, then pack an earlier
     * tensor after it. Retry a short final read using the same map identity. */
    const uint64_t chunk = 8u << 20;
    const uint64_t offsets[] = {64, 32}, sizes[] = {2 * chunk + 20, 16};
    const uint64_t end = offsets[0] + sizes[0], model_size = end + 4096;
    const uint64_t probes[] = {32, 64, chunk - 8, 2 * chunk, end - 16};
    const size_t probe_count = sizeof(probes) / sizeof(probes[0]);
    assert(ftruncate(fileno(file), (off_t)(end - 4)) == 0);
    assert(!ds4_gpu_set_model_map_spans(identity, model_size, offsets, sizes, 2, sizes[0]));
    for (size_t i = 0; i < probe_count; i++) {
        float values[] = {1 + (float)i, 0, 10 + (float)i, 0};
        assert(pwrite(fileno(file), values, sizeof(values), (off_t)probes[i]) == sizeof(values));
    }
    assert(ds4_gpu_set_model_map_spans(identity, model_size, offsets, sizes, 2, sizes[0]));
    for (size_t i = 0; i < probe_count; i++) {
        assert(ds4_gpu_matmul_f32_tensor(y, identity, model_size, probes[i], 2, 2, x, 1));
        assert(ds4_gpu_tensor_read(y, 0, result, 8));
        assert(result[0] == 1 + (float)i && result[1] == 10 + (float)i);
    }
    ds4_gpu_model_map_free(identity);
    fclose(file);
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(y);
    ds4_gpu_tensor_free(direction);
    ds4_gpu_cleanup();
    assert(ds4_gpu_init());
    ds4_gpu_cleanup();
    puts("Vulkan runtime: command ordering, lifetimes, upload and reinit OK");
    return 0;
}
