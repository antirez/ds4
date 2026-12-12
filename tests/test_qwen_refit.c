/* Exercise both Vulkan layouts and the handoff without downloading a model. */
#include <assert.h>
#include <sys/mman.h>
#include "../ds4_qwen_refit.c"

static void observe(ds4_refit *r, int rows, int channel) {
    const bool mm = rows > 8;
    const int stride = REFIT_SLOTS + !mm;
    ds4_gpu_tensor *x = ds4_gpu_tensor_alloc(rows * REFIT_EMBD * 4);
    ds4_gpu_tensor *z = ds4_gpu_tensor_alloc(rows * stride * REFIT_FF * 4);
    ds4_gpu_tensor *selected = ds4_gpu_tensor_alloc(rows * REFIT_SLOTS * 4);
    ds4_gpu_tensor *lists = ds4_gpu_tensor_alloc(rows * REFIT_EXPERTS * 4);
    ds4_gpu_tensor *counts = ds4_gpu_tensor_alloc(REFIT_EXPERTS * 4);
    assert(x && z && selected && lists && counts);
    float *h = ds4_gpu_tensor_contents(x), *mid = ds4_gpu_tensor_contents(z);
    int *ids = ds4_gpu_tensor_contents(selected);
    memset(h, 0, ds4_gpu_tensor_bytes(x));
    memset(mid, 0, ds4_gpu_tensor_bytes(z));
    for (int t = 0; t < rows; t++) {
        for (int j = channel; j < REFIT_EMBD; j += 4) h[t * REFIT_EMBD + j] = -2;
        for (int s = 0; s < REFIT_SLOTS; s++) {
            // Only expert zero is hot, with a different slot on every row.
            int e = (s == t % REFIT_SLOTS) ? 0 : 1 + (t * REFIT_SLOTS + s) % 247;
            ids[t * REFIT_SLOTS + s] = e;
            for (int j = channel; j < REFIT_FF; j += 4)
                mid[(t * stride + s) * REFIT_FF + j] = e ? 7 : 3;
        }
        if (!mm) mid[(t * stride + REFIT_SLOTS) * REFIT_FF] = 100;
    }
    assert(ds4_gpu_begin_commands());
    if (mm) assert(ds4_gpu_qwen4_moe_build_lists_tensor(lists, counts, selected, rows,
                                                         REFIT_SLOTS, REFIT_EXPERTS, rows));
    assert(ds4_refit_observe(r, 0, rows, x, z, selected, lists, counts, mm ? rows : 0));
    assert(ds4_gpu_end_commands());
    ds4_gpu_tensor_free(x);
    ds4_gpu_tensor_free(z);
    ds4_gpu_tensor_free(selected);
    ds4_gpu_tensor_free(lists);
    ds4_gpu_tensor_free(counts);
}

static void wait_for_job(ds4_refit *r, bool expect_failure) {
    for (int i = 0; i < 5000; i++) {
        pthread_mutex_lock(&r->lock);
        bool ready = r->stage[0].state == (expect_failure ? FAILED : READY);
        if (ready) assert(r->stop == expect_failure);
        pthread_mutex_unlock(&r->lock);
        if (ready) return;
        usleep(1000);
    }
    assert(!"refit timed out");
}

static void check_packing(void) {
    // Half scales 1 and 0.5. Subblock 5 has scale 35, min 18, high nibble 7.
    uint8_t block[144] = {0, 0x3c, 0, 0x38};
    block[4 + 1] = 0x80;
    block[4 + 5] = 0x40;
    block[4 + 9] = 0x23;
    block[16 + 64 + 3] = 0x71;
    float x[256] = {0}, w[256] = {0};
    x[163] = 235;
    w[163] = 4;
    assert(ds4q_q4_k_error(block, x, w) == 4);
}

static void check_grid(void) {
    float x[256], w[256];
    uint8_t block[144];
    for (int i = 0; i < 256; i++) {
        x[i] = ((i * 37 + i * i * 23) % 521 - 260) / 4096.f;
        w[i] = 1 + (i % 11) * (i % 11);
    }
    ds4q_refit_q4_k_block(x, block, w);
    // Rounding the multipliers independently gives 0.029918 on this block.
    float error = ds4q_q4_k_error(block, x, w);
    assert(error > 0 && error < 0.0298f);
}

int main(void) {
    check_packing();
    check_grid();
    assert(ds4_gpu_init());
    int q = memfd_create("q4", MFD_CLOEXEC), b = memfd_create("bf16", MFD_CLOEXEC);
    const size_t size = 3 * REFIT_Q_BYTES;
    assert(q >= 0 && b >= 0 && !ftruncate(q, size));
    ds4_refit_layer layout[REFIT_LAYERS] = {0};
    uint16_t *src = malloc(REFIT_B_BYTES);
    assert(src);
    for (int p = 0; p < 3; p++) {
        layout[0].bf16[p] = p * REFIT_B_BYTES;
        layout[0].q4[p] = p * REFIT_Q_BYTES;
        for (int i = 0; i < REFIT_WEIGHTS; i++)
            src[i] = (i % 2 ? 0xbd00 : 0x3d00) + (i % 37) + 32 * p;
        assert(write(b, src, REFIT_B_BYTES) == REFIT_B_BYTES);
    }
    free(src);
    char identity;
    assert(ds4_gpu_set_model_fd(q));
    assert(ds4_gpu_set_model_map_range(&identity, size, 0, size, 0));
    ds4_refit *r = ds4_refit_create(b, layout);
    assert(r && ds4_refit_start(r, &identity, size));
    observe(r, 3, 0);
    assert(r->hits[0] == 3 && r->hits[REFIT_EXPERTS] == 0);
    float blend = 1 - exp2f(-3.f / 32);
    assert(fabsf(r->live[0] - 4 * blend) < 1e-5f);
    assert(fabsf(r->live[REFIT_EMBD] - 9 * blend) < 1e-5f);
    assert(r->live[1] == 0 && r->live[REFIT_EMBD + 1] == 0);
    ds4_refit_boundary(r, 3);
    assert(!r->expert[0].pending);
    observe(r, 29, 0);
    assert(r->hits[0] == 32);
    assert(fabsf(r->live[0] - 2) < 1e-5f);
    assert(fabsf(r->live[REFIT_EMBD] - 4.5f) < 1e-5f);
    ds4_refit_boundary(r, 29);
    wait_for_job(r, false);
    assert(r->stage[0].changed_blocks > 0 && !r->published && !r->distinct);
    assert(r->stage[0].after < r->stage[0].before);
    for (int p = 0; p < 3; p++) assert(!memcmp(resident_matrix(r, 0, p), (uint8_t[144]){0}, 144));
    ds4_refit_boundary(r, 1);
    assert(r->published == 1 && r->reference[0] == r->live[0]);
    double first_reduction = 1.0 - r->after / r->before;
    assert(r->distinct == 1 && fabs(first_reduction - r->sum_reduction) < 1e-12);
    for (int p = 0; p < 3; p++) {
        assert(!memcmp(resident_matrix(r, 0, p), r->stage[0].packed[p], REFIT_Q_BYTES));
        assert(memcmp(resident_matrix(r, 0, p), (uint8_t[144]){0}, 144));
    }
    uint8_t disk[144];
    assert(pread(q, disk, sizeof(disk), 0) == sizeof(disk) && !memcmp(disk, (uint8_t[144]){0}, 144));
    observe(r, 32, 0);
    ds4_refit_boundary(r, 32);
    assert(!r->expert[0].pending);
    observe(r, 64, 1);
    ds4_refit_boundary(r, 64);
    wait_for_job(r, false);
    observe(r, 64, 2);
    ds4_refit_boundary(r, 64);
    assert(r->stale == 1 && r->published == 1);
    assert(fabs(first_reduction - r->sum_reduction) < 1e-12);
    wait_for_job(r, false);
    double second_reduction = 1.0 - r->stage[0].after / r->stage[0].before;
    ds4_refit_boundary(r, 1);
    assert(r->published == 2 && r->reference[2] == r->live[2]);
    assert(r->distinct == 1 && fabs(first_reduction + second_reduction - r->sum_reduction) < 1e-12);
    // A completely retained triplet has no percentage to average, even if
    // the old error is zero. It must not increment the publication count.
    refit_job *noop = calloc(1, sizeof(*noop));
    assert(noop);
    noop->id = REFIT_EXPERTS;
    noop->hits = 32;
    r->hits[noop->id] = noop->hits;
    publish(r, noop);
    free(noop);
    assert(r->unchanged == 1 && r->distinct == 1 && r->published == 2);
    assert(fabs(first_reduction + second_reduction - r->sum_reduction) < 1e-12);
    // A short final matrix must leave the entire previous triplet in place.
    uint8_t *saved = malloc(size);
    assert(saved);
    memcpy(saved, r->resident, size);
    assert(!ftruncate(b, 2 * REFIT_B_BYTES));
    observe(r, 64, 3);
    ds4_refit_boundary(r, 64);
    wait_for_job(r, true);
    ds4_refit_boundary(r, 1);
    assert(r->published == 2 && !memcmp(saved, r->resident, size));
    free(saved);
    // A full prefill chunk can select the same expert on every row.
    uint32_t hits = r->hits[0];
    observe(r, 1024, 0);
    assert(r->hits[0] == hits + 1024);
    assert(fabsf(r->live[0] - 4) < 1e-5f && fabsf(r->live[REFIT_EMBD] - 9) < 1e-5f);
    close(b);
    ds4_refit_destroy(r);
    ds4_gpu_model_map_free(&identity);
    close(q);
    ds4_gpu_cleanup();
    puts("Qwen adaptive refit passed");
    return 0;
}
