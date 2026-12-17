/* Exact parity test for Vulkan load-time in-place MoE repacking:
 *   - Q2_K down -> Compact224 (prefill 128T + decode with Q8_0 shared expert + reduce)
 *   - IQ2_XXS gate+up -> Byte-Neutral split-half (prefill + decode with Q8_0 shared expert)
 * Compares repacked GPU outputs directly against raw GPU baseline outputs for T=1, T=3, and T=64.
 * The qwen35b argument uses Qwen4-35B-A3B shapes: unpadded Q2_K down rows
 * repacked in-place to 168-byte Compact224, and a BF16 shared expert beside the
 * repacked IQ2_XXS gate/up. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ds4_gpu.h"
#include "ds4_vulkan.h"

static uint32_t g_rng = 0x9e3779b9u;
static uint32_t xrand(void) { uint32_t x = g_rng; x ^= x << 13; x ^= x >> 17; x ^= x << 5; return g_rng = x; }
static float frand(void) { return ((float)(xrand() & 0xffffffu) / 8388608.0f) - 1.0f; }

static uint16_t f32_to_f16(float f) {
    _Float16 h = (_Float16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

static void fill_q2k(uint8_t *dst, uint32_t rows, uint32_t F) {
    uint32_t nb = (F + 255u) / 256u;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t b = 0; b < nb; b++) {
            uint8_t *blk = dst + ((size_t)r * nb + b) * 84u;
            uint16_t dh = f32_to_f16(0.006f + 0.006f * fabsf(frand()));
            uint16_t mh = f32_to_f16(0.006f + 0.006f * fabsf(frand()));
            memcpy(blk + 80, &dh, 2);
            memcpy(blk + 82, &mh, 2);
            for (uint32_t g = 0; g < 16u; g++)
                blk[g] = (b * 256u + g * 16u < F) ? (uint8_t)((xrand() & 15u) | ((xrand() & 15u) << 4)) : 0u;
            for (uint32_t i = 0; i < 64u; i++) blk[16u + i] = (uint8_t)(xrand() & 0xffu);
        }
    }
}

static void fill_iq2(uint8_t *dst, uint32_t rows, uint32_t E) {
    uint32_t nb = E / 256u;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t b = 0; b < nb; b++) {
            uint8_t *blk = dst + ((size_t)r * nb + b) * 66u;
            uint16_t dh = f32_to_f16(0.002f + 0.004f * fabsf(frand()));
            memcpy(blk, &dh, 2);
            for (uint32_t i = 0; i < 64u; i++) blk[2u + i] = (uint8_t)(xrand() & 0xffu);
        }
    }
}

static void fill_q8_0(uint8_t *dst, uint32_t rows, uint32_t K) {
    uint32_t nb = K / 32u;
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t b = 0; b < nb; b++) {
            uint8_t *blk = dst + ((size_t)r * nb + b) * 34u;
            uint16_t dh = f32_to_f16(0.005f + 0.01f * fabsf(frand()));
            memcpy(blk, &dh, 2);
            for (uint32_t i = 0; i < 32u; i++) blk[2u + i] = (uint8_t)(int8_t)((int)(xrand() % 255u) - 127);
        }
    }
}

static void fill_bf16(uint8_t *dst, uint32_t rows, uint32_t K) {
    for (size_t i = 0; i < (size_t)rows * K; i++) {
        float f = 0.02f * frand();
        uint32_t u;
        memcpy(&u, &f, 4);
        uint16_t h = (uint16_t)(u >> 16);
        memcpy(dst + i * 2u, &h, 2);
    }
}

static double max_rel_err(const float *got, const float *ref, size_t n) {
    double md = 0.0, mr = 1e-6;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) return 1e9;
        double d = fabs((double)got[i] - (double)ref[i]);
        double a = fabs((double)ref[i]);
        if (d > md) md = d;
        if (a > mr) mr = a;
    }
    return md / mr;
}

#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); return 1; } } while (0)

int main(int argc, char **argv) {
    const int q35 = argc > 1 && !strcmp(argv[1], "qwen35b");
    CHECK(argc == 1 || q35, "usage: test_vulkan_moe_repack [qwen35b]");
    CHECK(ds4_gpu_init(), "ds4_gpu_init");

    const uint32_t NE = 16, E = q35 ? 2048 : 2560, F = q35 ? 512 : 640;
    const uint32_t SLOTS = q35 ? 8 : 10, N_OUT = SLOTS + 1;
    const uint32_t ST = q35 ? 30u : 8u; /* shared expert type */
    const char *shared = q35 ? "BF16" : "Q8";
    const uint64_t iq2_rb = (E / 256u) * 66ull;
    const uint64_t q2k_rb = ((F + 255u) / 256u) * 84ull;
    const uint64_t q8_e_rb = q35 ? E * 2ull : (E / 32u) * 34ull;
    const uint64_t q8_f_rb = q35 ? F * 2ull : (F / 32u) * 34ull;

    const uint64_t sz_iq2  = (uint64_t)NE * F * iq2_rb;
    const uint64_t sz_q2k  = (uint64_t)NE * E * q2k_rb;
    const uint64_t sz_sh_g = (uint64_t)F * q8_e_rb;
    const uint64_t sz_sh_d = (uint64_t)E * q8_f_rb;

    uint64_t off_g   = 4096;
    uint64_t off_u   = (off_g + sz_iq2 + 4095) & ~4095ull;
    uint64_t off_d   = (off_u + sz_iq2 + 4095) & ~4095ull;
    uint64_t off_sg  = (off_d + sz_q2k + 4095) & ~4095ull;
    uint64_t off_su  = (off_sg + sz_sh_g + 4095) & ~4095ull;
    uint64_t off_sd  = (off_su + sz_sh_g + 4095) & ~4095ull;
    uint64_t total_sz = (off_sd + sz_sh_d + 4095) & ~4095ull;

    uint8_t *host_model = calloc(1, total_sz);
    CHECK(host_model != NULL, "calloc host_model");
    fill_iq2(host_model + off_g, NE * F, E);
    fill_iq2(host_model + off_u, NE * F, E);
    fill_q2k(host_model + off_d, NE * E, F);
    if (q35) {
        fill_bf16(host_model + off_sg, F, E);
        fill_bf16(host_model + off_su, F, E);
        fill_bf16(host_model + off_sd, E, F);
    } else {
        fill_q8_0(host_model + off_sg, F, E);
        fill_q8_0(host_model + off_su, F, E);
        fill_q8_0(host_model + off_sd, E, F);
    }

    CHECK(ds4_gpu_set_model_map_range(host_model, total_sz, 0, total_sz, 0), "set_model_map");

    /* Allocate IO tensors for T=64 prefill and T=1,3 decode */
    const uint32_t T_PRE = 64;
    ds4_gpu_tensor *tx    = ds4_gpu_tensor_alloc((uint64_t)T_PRE * E * 4);
    ds4_gpu_tensor *tmid  = ds4_gpu_tensor_alloc((uint64_t)T_PRE * N_OUT * F * 4);
    ds4_gpu_tensor *tpart = ds4_gpu_tensor_alloc((uint64_t)T_PRE * N_OUT * E * 4);
    ds4_gpu_tensor *tsel  = ds4_gpu_tensor_alloc((uint64_t)T_PRE * SLOTS * 4);
    ds4_gpu_tensor *twgt  = ds4_gpu_tensor_alloc((uint64_t)T_PRE * SLOTS * 4);
    ds4_gpu_tensor *tshg  = ds4_gpu_tensor_alloc((uint64_t)T_PRE * 4);
    ds4_gpu_tensor *tblk  = ds4_gpu_tensor_alloc((uint64_t)T_PRE * E * 4);
    ds4_gpu_tensor *tlst  = ds4_gpu_tensor_alloc((uint64_t)NE * T_PRE * 4);
    ds4_gpu_tensor *tcnt  = ds4_gpu_tensor_alloc((uint64_t)NE * 4);
    CHECK(tx && tmid && tpart && tsel && twgt && tshg && tblk && tlst && tcnt, "alloc tensors");

    float *hx = malloc((size_t)T_PRE * E * 4);
    int32_t *hsel = malloc((size_t)T_PRE * SLOTS * 4);
    float *hwgt = malloc((size_t)T_PRE * SLOTS * 4);
    float *hshg = malloc((size_t)T_PRE * 4);
    for (size_t i = 0; i < (size_t)T_PRE * E; i++) hx[i] = frand();
    for (uint32_t t = 0; t < T_PRE; t++) {
        hshg[t] = frand();
        for (uint32_t s = 0; s < SLOTS; s++) {
            hsel[t * SLOTS + s] = (int32_t)((t * 3u + s) % NE);
            hwgt[t * SLOTS + s] = 0.05f + 0.1f * fabsf(frand());
        }
    }
    CHECK(ds4_gpu_tensor_write(tx, 0, hx, (uint64_t)T_PRE * E * 4), "write x");
    CHECK(ds4_gpu_tensor_write(tsel, 0, hsel, (uint64_t)T_PRE * SLOTS * 4), "write sel");
    CHECK(ds4_gpu_tensor_write(twgt, 0, hwgt, (uint64_t)T_PRE * SLOTS * 4), "write wgt");
    CHECK(ds4_gpu_tensor_write(tshg, 0, hshg, (uint64_t)T_PRE * 4), "write shg");

    /* ---- 1. Capture RAW baseline outputs (before repack) ---- */
    float *ref_mid_t1  = malloc((size_t)1 * N_OUT * F * 4);
    float *ref_blk_t1  = malloc((size_t)1 * E * 4);
    float *ref_mid_t3  = malloc((size_t)3 * N_OUT * F * 4);
    float *ref_blk_t3  = malloc((size_t)3 * E * 4);
    float *ref_mid_pre = malloc((size_t)T_PRE * SLOTS * F * 4);
    float *ref_prt_pre = malloc((size_t)T_PRE * SLOTS * E * 4);

    /* T=1 decode raw */
    CHECK(ds4_gpu_qwen4_moe_mid_tensor(tmid, tx, tsel, host_model, total_sz, off_g, off_u, 16u, NE, 1, SLOTS, E, F, off_sg, off_su, ST), "raw mid T=1");
    CHECK(ds4_gpu_tensor_read(tmid, 0, ref_mid_t1, (uint64_t)1 * N_OUT * F * 4), "read raw mid T=1");
    if (q35) { /* the fused down+reduce has no BF16 shared expert; the runtime uses two steps */
        CHECK(ds4_gpu_qwen4_moe_down_tensor(tpart, tmid, tsel, host_model, total_sz, off_d, 10u, NE, 1, SLOTS, F, E, off_sd, ST), "raw down T=1");
        CHECK(ds4_gpu_qwen4_moe_reduce_tensor(tblk, tpart, twgt, tshg, NULL, NULL, NULL, 1, SLOTS, N_OUT, E, 0), "raw reduce T=1");
    } else {
        CHECK(ds4_vulkan_qwen4_moe_down_reduce_tensor(tblk, NULL, tmid, tsel, twgt, tshg, NULL, host_model, total_sz, off_d, 10u, off_sd, ST, NE, 1, SLOTS, F, E, 0), "raw down_reduce T=1");
    }
    CHECK(ds4_gpu_tensor_read(tblk, 0, ref_blk_t1, (uint64_t)1 * E * 4), "read raw blk T=1");

    /* T=3 decode raw */
    CHECK(ds4_gpu_qwen4_moe_mid_tensor(tmid, tx, tsel, host_model, total_sz, off_g, off_u, 16u, NE, 3, SLOTS, E, F, off_sg, off_su, ST), "raw mid T=3");
    CHECK(ds4_gpu_tensor_read(tmid, 0, ref_mid_t3, (uint64_t)3 * N_OUT * F * 4), "read raw mid T=3");
    if (q35) { /* the fused down+reduce has no BF16 shared expert; the runtime uses two steps */
        CHECK(ds4_gpu_qwen4_moe_down_tensor(tpart, tmid, tsel, host_model, total_sz, off_d, 10u, NE, 3, SLOTS, F, E, off_sd, ST), "raw down T=3");
        CHECK(ds4_gpu_qwen4_moe_reduce_tensor(tblk, tpart, twgt, tshg, NULL, NULL, NULL, 3, SLOTS, N_OUT, E, 0), "raw reduce T=3");
    } else {
        CHECK(ds4_vulkan_qwen4_moe_down_reduce_tensor(tblk, NULL, tmid, tsel, twgt, tshg, NULL, host_model, total_sz, off_d, 10u, off_sd, ST, NE, 3, SLOTS, F, E, 0), "raw down_reduce T=3");
    }
    CHECK(ds4_gpu_tensor_read(tblk, 0, ref_blk_t3, (uint64_t)3 * E * 4), "read raw blk T=3");

    /* T=2 small-batch prefill raw (exercises qwen_moe_small_{iq2_bn,c224} after repack) */
    const uint32_t T_SM = 2;
    float *ref_mid_sm = malloc((size_t)T_SM * SLOTS * F * 4);
    float *ref_prt_sm = malloc((size_t)T_SM * SLOTS * E * 4);
    CHECK(ds4_gpu_qwen4_moe_build_lists_tensor(tlst, tcnt, tsel, T_SM, SLOTS, NE, T_PRE), "lists small");
    CHECK(ds4_gpu_qwen4_moe_mm_mid_tensor(tmid, tx, tlst, tcnt, host_model, total_sz, off_g, off_u, 16u, NE, T_SM, SLOTS, SLOTS, E, F, T_PRE), "raw mm_mid small");
    CHECK(ds4_gpu_tensor_read(tmid, 0, ref_mid_sm, (uint64_t)T_SM * SLOTS * F * 4), "read raw mm_mid small");
    CHECK(ds4_gpu_qwen4_moe_mm_down_tensor(tpart, tmid, tlst, tcnt, host_model, total_sz, off_d, 10u, NE, T_SM, SLOTS, SLOTS, F, E, T_PRE), "raw mm_down small");
    CHECK(ds4_gpu_tensor_read(tpart, 0, ref_prt_sm, (uint64_t)T_SM * SLOTS * E * 4), "read raw mm_down small");

    /* T=64 prefill raw (test 128T raw Q2_K vs 256T raw Q2_K too!) */
    CHECK(ds4_gpu_qwen4_moe_build_lists_tensor(tlst, tcnt, tsel, T_PRE, SLOTS, NE, T_PRE), "lists");
    CHECK(ds4_gpu_qwen4_moe_mm_mid_tensor(tmid, tx, tlst, tcnt, host_model, total_sz, off_g, off_u, 16u, NE, T_PRE, SLOTS, SLOTS, E, F, T_PRE), "raw mm_mid");
    CHECK(ds4_gpu_tensor_read(tmid, 0, ref_mid_pre, (uint64_t)T_PRE * SLOTS * F * 4), "read raw mm_mid");
    setenv("DS4_VK_NO_Q2K_128T", "1", 1);
    CHECK(ds4_gpu_qwen4_moe_mm_down_tensor(tpart, tmid, tlst, tcnt, host_model, total_sz, off_d, 10u, NE, T_PRE, SLOTS, SLOTS, F, E, T_PRE), "raw mm_down 256T");
    CHECK(ds4_gpu_tensor_read(tpart, 0, ref_prt_pre, (uint64_t)T_PRE * SLOTS * E * 4), "read raw mm_down 256T");
    unsetenv("DS4_VK_NO_Q2K_128T");

    float *got_prt_raw128 = malloc((size_t)T_PRE * SLOTS * E * 4);
    CHECK(ds4_gpu_qwen4_moe_mm_down_tensor(tpart, tmid, tlst, tcnt, host_model, total_sz, off_d, 10u, NE, T_PRE, SLOTS, SLOTS, F, E, T_PRE), "raw mm_down 128T");
    CHECK(ds4_gpu_tensor_read(tpart, 0, got_prt_raw128, (uint64_t)T_PRE * SLOTS * E * 4), "read raw mm_down 128T");
    double e_raw128 = max_rel_err(got_prt_raw128, ref_prt_pre, (size_t)T_PRE * SLOTS * E);
    printf("  Q2_K prefill raw 128T vs 256T:          rel=%.2e\n", e_raw128);
    CHECK(e_raw128 < 1e-6, "raw 128T err");

    /* ---- 2. Repack IN-PLACE ---- */
    ds4_vulkan_moe_repack_layer rl = {
        .gate_offset = off_g, .up_offset = off_u, .down_offset = off_d,
        .gate_type = 16u, .down_type = 10u,
        .n_expert = NE, .in_dim = E, .ff_dim = F, .out_dim = E,
    };
    CHECK(ds4_vulkan_repack_qwen4_moe(host_model, total_sz, &rl, 1), "repack_qwen4_moe");

    /* Verify fused down_reduce yields 0 when repacked so ds4.c takes 2-step Compact224+reduce. */
    CHECK(ds4_vulkan_qwen4_moe_down_reduce_tensor(tblk, NULL, tmid, tsel, twgt, tshg, NULL, host_model, total_sz, off_d, 10u, off_sd, ST, NE, 1, SLOTS, F, E, 0) == 0,
          "repacked down_reduce should yield to 2-step c224");

    /* ---- 3. Run REPACKED decode & prefill and compare ---- */
    float *got_mid_t1  = malloc((size_t)1 * N_OUT * F * 4);
    float *got_blk_t1  = malloc((size_t)1 * E * 4);
    float *got_mid_t3  = malloc((size_t)3 * N_OUT * F * 4);
    float *got_blk_t3  = malloc((size_t)3 * E * 4);
    float *got_mid_pre = malloc((size_t)T_PRE * SLOTS * F * 4);
    float *got_prt_pre = malloc((size_t)T_PRE * SLOTS * E * 4);

    /* T=1 repacked decode */
    CHECK(ds4_gpu_qwen4_moe_mid_tensor(tmid, tx, tsel, host_model, total_sz, off_g, off_u, 16u, NE, 1, SLOTS, E, F, off_sg, off_su, ST), "rep mid T=1");
    CHECK(ds4_gpu_tensor_read(tmid, 0, got_mid_t1, (uint64_t)1 * N_OUT * F * 4), "read rep mid T=1");
    CHECK(ds4_gpu_qwen4_moe_down_tensor(tpart, tmid, tsel, host_model, total_sz, off_d, 10u, NE, 1, SLOTS, F, E, off_sd, ST), "rep down T=1");
    CHECK(ds4_gpu_qwen4_moe_reduce_tensor(tblk, tpart, twgt, tshg, NULL, NULL, NULL, 1, SLOTS, N_OUT, E, 0), "rep reduce T=1");
    CHECK(ds4_gpu_tensor_read(tblk, 0, got_blk_t1, (uint64_t)1 * E * 4), "read rep blk T=1");

    double e_m1 = max_rel_err(got_mid_t1, ref_mid_t1, (size_t)1 * N_OUT * F);
    double e_b1 = max_rel_err(got_blk_t1, ref_blk_t1, (size_t)1 * E);
    printf("  IQ2_XXS decode T=1 (BN + %s shared):  rel=%.2e\n", shared, e_m1);
    printf("  Q2_K    decode T=1 (C224 + %s + red):   rel=%.2e\n", shared, e_b1);
    CHECK(e_m1 < 5e-4 && e_b1 < 5e-4, "T=1 decode parity");

    /* T=3 repacked decode (MTP verify path!) */
    CHECK(ds4_gpu_qwen4_moe_mid_tensor(tmid, tx, tsel, host_model, total_sz, off_g, off_u, 16u, NE, 3, SLOTS, E, F, off_sg, off_su, ST), "rep mid T=3");
    CHECK(ds4_gpu_tensor_read(tmid, 0, got_mid_t3, (uint64_t)3 * N_OUT * F * 4), "read rep mid T=3");
    CHECK(ds4_gpu_qwen4_moe_down_tensor(tpart, tmid, tsel, host_model, total_sz, off_d, 10u, NE, 3, SLOTS, F, E, off_sd, ST), "rep down T=3");
    CHECK(ds4_gpu_qwen4_moe_reduce_tensor(tblk, tpart, twgt, tshg, NULL, NULL, NULL, 3, SLOTS, N_OUT, E, 0), "rep reduce T=3");
    CHECK(ds4_gpu_tensor_read(tblk, 0, got_blk_t3, (uint64_t)3 * E * 4), "read rep blk T=3");

    double e_m3 = max_rel_err(got_mid_t3, ref_mid_t3, (size_t)3 * N_OUT * F);
    double e_b3 = max_rel_err(got_blk_t3, ref_blk_t3, (size_t)3 * E);
    printf("  IQ2_XXS decode T=3 (BN + %s shared):  rel=%.2e\n", shared, e_m3);
    printf("  Q2_K    decode T=3 (C224 + %s + red):   rel=%.2e\n", shared, e_b3);
    CHECK(e_m3 < 5e-4 && e_b3 < 5e-4, "T=3 decode parity");

    /* T=2 small-batch repacked prefill (qwen_moe_small_iq2_bn + qwen_moe_small_c224) */
    float *got_mid_sm = malloc((size_t)T_SM * SLOTS * F * 4);
    float *got_prt_sm = malloc((size_t)T_SM * SLOTS * E * 4);
    CHECK(ds4_gpu_qwen4_moe_build_lists_tensor(tlst, tcnt, tsel, T_SM, SLOTS, NE, T_PRE), "rep lists small");
    CHECK(ds4_gpu_qwen4_moe_mm_mid_tensor(tmid, tx, tlst, tcnt, host_model, total_sz, off_g, off_u, 16u, NE, T_SM, SLOTS, SLOTS, E, F, T_PRE), "rep small mm_mid");
    CHECK(ds4_gpu_tensor_read(tmid, 0, got_mid_sm, (uint64_t)T_SM * SLOTS * F * 4), "read rep small mm_mid");
    CHECK(ds4_gpu_qwen4_moe_mm_down_tensor(tpart, tmid, tlst, tcnt, host_model, total_sz, off_d, 10u, NE, T_SM, SLOTS, SLOTS, F, E, T_PRE), "rep small mm_down");
    CHECK(ds4_gpu_tensor_read(tpart, 0, got_prt_sm, (uint64_t)T_SM * SLOTS * E * 4), "read rep small mm_down");
    double e_ms = max_rel_err(got_mid_sm, ref_mid_sm, (size_t)T_SM * SLOTS * F);
    double e_ps = max_rel_err(got_prt_sm, ref_prt_sm, (size_t)T_SM * SLOTS * E);
    printf("  IQ2_XXS prefill T=2  (small BN):        rel=%.2e\n", e_ms);
    printf("  Q2_K    prefill T=2  (small C224):      rel=%.2e\n", e_ps);
    /* small_* uses FP32 weights (matching decode) vs raw coopmat's FP16 weights (~1 FP16 ULP). */
    CHECK(e_ms < 5e-4 && e_ps < 1e-3, "T=2 small-batch prefill parity");

    /* T=64 repacked prefill */
    CHECK(ds4_gpu_qwen4_moe_build_lists_tensor(tlst, tcnt, tsel, T_PRE, SLOTS, NE, T_PRE), "rep lists");
    CHECK(ds4_gpu_qwen4_moe_mm_mid_tensor(tmid, tx, tlst, tcnt, host_model, total_sz, off_g, off_u, 16u, NE, T_PRE, SLOTS, SLOTS, E, F, T_PRE), "rep mm_mid");
    CHECK(ds4_gpu_tensor_read(tmid, 0, got_mid_pre, (uint64_t)T_PRE * SLOTS * F * 4), "read rep mm_mid");
    CHECK(ds4_gpu_qwen4_moe_mm_down_tensor(tpart, tmid, tlst, tcnt, host_model, total_sz, off_d, 10u, NE, T_PRE, SLOTS, SLOTS, F, E, T_PRE), "rep mm_down");
    CHECK(ds4_gpu_tensor_read(tpart, 0, got_prt_pre, (uint64_t)T_PRE * SLOTS * E * 4), "read rep mm_down");

    double e_mp = max_rel_err(got_mid_pre, ref_mid_pre, (size_t)T_PRE * SLOTS * F);
    double e_pp = max_rel_err(got_prt_pre, ref_prt_pre, (size_t)T_PRE * SLOTS * E);
    printf("  IQ2_XXS prefill T=64 (BN):              rel=%.2e\n", e_mp);
    printf("  Q2_K    prefill T=64 (C224 128T):       rel=%.2e\n", e_pp);
    CHECK(e_mp < 1e-6 && e_pp < 1e-6, "T=64 prefill parity");

    ds4_gpu_cleanup();
    printf("PASS: all Vulkan MoE repack parity tests passed%s\n", q35 ? " (Qwen4-35B shapes)" : "");
    return 0;
}
