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

static void check_q2_errors(void) {
    float x[256] = {0}, w[256] = {0};
    // Last group, grid 0, sign index 1 flips both the first and eighth lane.
    uint8_t iq[66] = {0, 0x3c};
    iq[64] = 0x20;
    iq[65] = 0x30;
    x[255] = -6;
    w[255] = 3;
    assert(iq2_error(iq, x, w) == 3); // -8 * (0.125 + 3 * 0.25) = -7
    uint8_t down[84] = {0};
    down[81] = 0x3c;
    down[83] = 0x38;
    down[15] = 0x52;
    down[79] = 0xc0;
    x[255] = 4;
    assert(q2_k_error(down, x, w) == 0.75f); // 2 * 3 - 0.5 * 5 = 3.5
}

static void check_q2_refit(void) {
    const size_t size = (2 * REFIT_IQ2_BYTES + REFIT_Q2K_BYTES) * REFIT_EXPERTS;
    int q = memfd_create("iq2", MFD_CLOEXEC), b = memfd_create("bf16", MFD_CLOEXEC);
    assert(q >= 0 && b >= 0 && !ftruncate(q, size));
    ds4_refit_layer layout[REFIT_LAYERS] = {0};
    uint16_t *src = malloc(REFIT_B_BYTES);
    assert(src);
    for (int p = 0; p < 3; p++) {
        layout[0].quant[p] = p * REFIT_IQ2_BYTES * REFIT_EXPERTS;
        layout[0].bf16[p] = p * REFIT_B_BYTES;
        for (int i = 0; i < REFIT_WEIGHTS; i++)
            src[i] = (i % 3 ? 0xbd00 : 0x3d00) + (i % 79) + 32 * p;
        assert(write(b, src, REFIT_B_BYTES) == REFIT_B_BYTES);
    }
    free(src);
    char identity;
    assert(ds4_gpu_set_model_fd(q));
    assert(ds4_gpu_set_model_map_range(&identity, size, 0, size, 0));
    ds4_refit *r = ds4_refit_create(b, layout, true);
    assert(r && ds4_refit_start(r, &identity, size));
    // Seed independent bytes in both halves before the normal startup repack.
    const int ids[] = {1, 127, 128, 255};
    refit_job *snapshot = calloc(1, sizeof(*snapshot));
    assert(snapshot);
    for (int j = 0; j < 4; j++) {
        snapshot->id = ids[j];
        for (int p = 0; p < 3; p++) {
            int n = p == 2 ? REFIT_Q2K_BYTES : REFIT_IQ2_BYTES;
            for (int i = 0; i < n; i++) snapshot->packed[p][i] = i * 37 + i / 31 + p + j;
        }
        transfer_q2(r, snapshot, true);
    }
    ds4_vulkan_moe_repack_layer layer = {
        .gate_offset = layout[0].quant[0], .up_offset = layout[0].quant[1],
        .down_offset = layout[0].quant[2], .gate_type = 16, .down_type = 10,
        .n_expert = REFIT_EXPERTS, .in_dim = REFIT_EMBD, .ff_dim = REFIT_FF, .out_dim = REFIT_EMBD,
    };
    assert(ds4_vulkan_repack_qwen4_moe(&identity, size, &layer, 1));
    observe(r, 32, 0);
    ds4_refit_boundary(r, 32);
    wait_for_job(r, false);
    assert(r->stage[0].changed_blocks && r->stage[0].after < r->stage[0].before);
    snapshot->id = 0;
    transfer_q2(r, snapshot, false);
    for (int p = 0; p < 3; p++)
        assert(!memcmp(snapshot->packed[p], (uint8_t[84]){0}, 84));
    ds4_refit_boundary(r, 1);
    assert(r->published == 1);
    transfer_q2(r, snapshot, false);
    for (int p = 0; p < 3; p++) {
        int n = p == 2 ? REFIT_Q2K_BYTES : REFIT_IQ2_BYTES;
        assert(!memcmp(snapshot->packed[p], r->stage[0].packed[p], n));
        assert(memcmp(snapshot->packed[p], (uint8_t[84]){0}, 84));
    }
    // The second fit must compare against the published bytes, not the file.
    memcpy(snapshot->energy, r->stage[0].energy, sizeof(snapshot->energy));
    assert(refit(r, snapshot) && !snapshot->changed_blocks);
    assert(snapshot->before == r->stage[0].after && snapshot->before == snapshot->after);
    snapshot->energy[0] = NAN;
    assert(!refit(r, snapshot));
    // Exercise publication into the upper half, then verify both boundaries.
    snapshot->id = 129;
    transfer_q2(r, snapshot, true);
    memset(snapshot->packed, 0, sizeof(snapshot->packed));
    transfer_q2(r, snapshot, false);
    for (int p = 0; p < 3; p++)
        assert(!memcmp(snapshot->packed[p], r->stage[0].packed[p],
                       p == 2 ? REFIT_Q2K_BYTES : REFIT_IQ2_BYTES));
    for (int j = 0; j < 4; j++) {
        snapshot->id = ids[j];
        transfer_q2(r, snapshot, false);
        for (int p = 0; p < 3; p++) {
            int n = p == 2 ? REFIT_Q2K_BYTES : REFIT_IQ2_BYTES;
            for (int i = 0; i < n; i++)
                assert(snapshot->packed[p][i] == (uint8_t)(i * 37 + i / 31 + p + j));
        }
    }
    ds4_refit_destroy(r);
    for (int mixed = 0; mixed <= 1; mixed++) {
        setenv("DS4_QWEN_REFIT_MODE", mixed ? "mixed" : "joint", 1);
        setenv("DS4_QWEN_REFIT_SLOTS", "1", 1);
        r = ds4_refit_create(b, layout, true);
        assert(r && ds4_refit_start(r, &identity, size));
        snapshot->id = 0;
        memset(snapshot->packed, 0, sizeof(snapshot->packed));
        transfer_q2(r, snapshot, true);
        observe(r, 29, 0);
        observe(r, 3, 1);
        assert(r->hits[0] == 32);
        for (int t = 0; t < REFIT_SAMPLES; t++) {
            const uint16_t *x = r->inputs + t * REFIT_EMBD;
            assert(ds4q_f16_to_f32(x[0]) == (t < 5 ? -2 : 0));
            assert(ds4q_f16_to_f32(x[1]) == (t < 5 ? 0 : -2));
        }
        ds4_refit_boundary(r, 32);
        wait_for_job(r, false);
        assert(!r->table[0] && r->stage[0].after < r->stage[0].before);
        ds4_refit_boundary(r, 1);
        assert(r->published == 1 && r->table[0] == 1);
        transfer_q2(r, snapshot, false);
        for (int p = 0; p < 3; p++) {
            if (mixed) {
                assert(!memcmp(snapshot->packed[p], (uint8_t[84]){0}, 84));
                assert(!memcmp(r->weights + p * REFIT_Q_BYTES, r->stage[0].packed[p], REFIT_Q_BYTES));
            } else {
                assert(!memcmp(snapshot->packed[p], r->stage[0].packed[p],
                               p == 2 ? REFIT_Q2K_BYTES : REFIT_IQ2_BYTES));
            }
        }
        ds4_refit_destroy(r);
    }
    unsetenv("DS4_QWEN_REFIT_MODE");
    unsetenv("DS4_QWEN_REFIT_SLOTS");
    free(snapshot);
    ds4_gpu_model_map_free(&identity);
    close(q);
    close(b);
}

/* One cached expert with constant gate, up and down matrices. Every other
 * routed slot and the extra decode slot must retain its sentinel values. */
static void check_hot_dispatch(ds4_refit *r, int rows) {
    const bool mm = rows > 8;
    const int stride = REFIT_SLOTS + !mm;
    ds4_gpu_tensor *gx = ds4_gpu_tensor_alloc(rows * REFIT_EMBD * 4);
    ds4_gpu_tensor *gm = ds4_gpu_tensor_alloc(rows * stride * REFIT_FF * 4);
    ds4_gpu_tensor *gy = ds4_gpu_tensor_alloc(rows * stride * REFIT_EMBD * 4);
    ds4_gpu_tensor *gs = ds4_gpu_tensor_alloc(rows * REFIT_SLOTS * 4);
    ds4_gpu_tensor *lists = ds4_gpu_tensor_alloc(rows * REFIT_EXPERTS * 4);
    ds4_gpu_tensor *counts = ds4_gpu_tensor_alloc(REFIT_EXPERTS * 4);
    assert(gx && gm && gy && gs && lists && counts);
    float *x = ds4_gpu_tensor_contents(gx), *y = ds4_gpu_tensor_contents(gy);
    float *mid = ds4_gpu_tensor_contents(gm);
    int *sel = ds4_gpu_tensor_contents(gs);
    memset(x, 0, ds4_gpu_tensor_bytes(gx));
    for (int t = 0; t < rows; t++) {
        x[t * REFIT_EMBD] = 1;
        x[t * REFIT_EMBD + 1] = (t % 2) * 0.5f;
        for (int s = 0; s < REFIT_SLOTS; s++)
            sel[t * REFIT_SLOTS + s] = s == t % REFIT_SLOTS ? 129 : 20 + s;
    }
    for (int i = 0; i < rows * stride * REFIT_FF; i++) mid[i] = -3;
    for (int i = 0; i < rows * stride * REFIT_EMBD; i++) y[i] = -2;
    assert(ds4_gpu_begin_commands());
    if (mm) assert(ds4_gpu_qwen4_moe_build_lists_tensor(lists, counts, gs, rows, REFIT_SLOTS, REFIT_EXPERTS, rows));
    assert(ds4_refit_apply(r, 0, rows, gx, gm, gy, gs, lists, counts, mm ? rows : 0));
    assert(ds4_gpu_end_commands());
    for (int t = 0; t < rows; t++) {
        float a = 1 + x[t * REFIT_EMBD + 1], expected = a * 2 * a / (1 + expf(-a));
        for (int s = 0; s < stride; s++) {
            bool hot = s == t % REFIT_SLOTS;
            for (int i = 0; i < REFIT_FF; i++) {
                float v = mid[(t * stride + s) * REFIT_FF + i];
                assert(hot ? fabsf(v - expected) < 0.002f : v == -3);
            }
            for (int i = 0; i < REFIT_EMBD; i++) {
                float v = y[(t * stride + s) * REFIT_EMBD + i];
                float residual = 0.25f + (i % 2) * x[t * REFIT_EMBD + 1];
                assert(hot ? fabsf(v - expected - residual) < 0.003f : v == -2);
            }
        }
    }
    ds4_gpu_tensor_free(gx);
    ds4_gpu_tensor_free(gm);
    ds4_gpu_tensor_free(gy);
    ds4_gpu_tensor_free(gs);
    ds4_gpu_tensor_free(lists);
    ds4_gpu_tensor_free(counts);
}

static void check_joint_math(void) {
    float w[256] = {1, 1}, x[256] = {1, -1}, target[256];
    float e[REFIT_SAMPLES] = {0};
    const float *in[REFIT_SAMPLES];
    for (int t = 0; t < REFIT_SAMPLES; t++) {
        in[t] = x;
        e[t] = t < TRAIN ? 0.1f : -100;
    }
    compensate(target, w, in, e);
    assert(fabsf(dot(target, x, 256) - 0.1f) < 1e-5f);
    assert(fabsf(target[0] + target[1] - 2) < 1e-5f);

    joint_fit *f = calloc(1, sizeof(*f));
    assert(f);
    for (int t = 0; t < REFIT_SAMPLES; t++) {
        f->x[t][t % 2] = 1;
        f->y[REFERENCE][t][100 + t % 2] = 1;
    }
    fit_residual(f);
    assert(output_loss(f, CANDIDATE, true) < output_loss(f, CANDIDATE, false));
    for (int t = TRAIN; t < REFIT_SAMPLES; t++) f->y[REFERENCE][t][100 + t % 2] = -1;
    fit_residual(f);
    assert(output_loss(f, CANDIDATE, true) > output_loss(f, CANDIDATE, false));
    free(f);
}

static void check_hot_cache(void) {
    ds4_refit *r = calloc(1, sizeof(*r));
    assert(r);
    r->slots = 8;
    refit_job *j = calloc(1, sizeof(*j));
    assert(j);
    j->joint = calloc(1, sizeof(joint_fit));
    r->index = ds4_gpu_tensor_alloc(REFIT_INDEX * 4);
    r->q4 = ds4_gpu_tensor_alloc(3 * r->slots * REFIT_Q_BYTES);
    r->factors = ds4_gpu_tensor_alloc(r->slots * REFIT_FACTORS * 4);
    assert(j->joint && r->index && r->q4 && r->factors);
    r->table = ds4_gpu_tensor_contents(r->index);
    r->weights = ds4_gpu_tensor_contents(r->q4);
    r->uv = ds4_gpu_tensor_contents(r->factors);
    memset(r->table, 0, REFIT_INDEX * 4);
    for (int p = 0; p < 3; p++) {
        float scale = p == 0 ? 1 : p == 1 ? 2 : 1.f / REFIT_FF;
        for (int b = 0; b < REFIT_BLOCKS; b++) {
            uint8_t *q = j->packed[p] + b * 144;
            uint16_t bits;
            ds4q_f32_to_f16_row(&scale, &bits, 1);
            memcpy(q, &bits, 2);
            memset(q + 4, 1, 4);
            memset(q + 12, 1, 4);
            memset(q + 16, 0x11, 128);
        }
    }
    j->joint->correct = true;
    j->joint->factor[0][0] = j->joint->factor[1][1] = 1;
    for (int i = 0; i < REFIT_EMBD; i++) {
        j->joint->factor[2][i] = 0.25f;
        j->joint->factor[3][i] = i % 2;
    }
    for (int i = 0; i < r->slots; i++) {
        j->id = i == 4 ? 129 : 100 + i;
        r->expert[j->id].heat = i == 4 ? 0.1f : 0.9f;
        assert(hot_slot(r, j->id) == i);
        install(r, j, i);
    }
    check_hot_dispatch(r, 1);
    check_hot_dispatch(r, 3);
    check_hot_dispatch(r, 9);
    check_hot_dispatch(r, 37);
    j->id = 199;
    r->expert[199].heat = 0.11f;
    assert(hot_slot(r, 199) < 0);
    r->expert[199].heat = 0.2f;
    assert(hot_slot(r, 199) == 4);
    install(r, j, 4);
    assert(r->evicted == 1 && !r->table[129] && r->table[199] == 5);
    assert(r->table[REFIT_EXPERTS + 4] == 200);
    ds4_gpu_tensor_free(r->index);
    ds4_gpu_tensor_free(r->factors);
    ds4_gpu_tensor_free(r->q4);
    free(j->joint);
    free(j);
    free(r);
}

int main(void) {
    unsetenv("DS4_QWEN_REFIT_MODE");
    unsetenv("DS4_QWEN_REFIT_SLOTS");
    check_packing();
    check_q2_errors();
    check_joint_math();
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
        layout[0].quant[p] = p * REFIT_Q_BYTES;
        for (int i = 0; i < REFIT_WEIGHTS; i++)
            src[i] = (i % 2 ? 0xbd00 : 0x3d00) + (i % 37) + 32 * p;
        assert(write(b, src, REFIT_B_BYTES) == REFIT_B_BYTES);
    }
    free(src);
    char identity;
    assert(ds4_gpu_set_model_fd(q));
    assert(ds4_gpu_set_model_map_range(&identity, size, 0, size, 0));
    ds4_refit *r = ds4_refit_create(b, layout, false);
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
    check_q2_refit();
    check_hot_cache();
    ds4_gpu_cleanup();
    puts("Qwen adaptive refit passed");
    return 0;
}
