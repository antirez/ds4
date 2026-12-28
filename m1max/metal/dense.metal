

// DS4 Metal matvec kernels used by generation.

static inline half llms_q4s_dec(uchar k) { return as_type<half>((ushort)(((ushort)(k & 0x80u) << 8) | ((ushort)(k & 0x7Fu) << 7))) * 4.0h; }
struct llms_q4s { device const uchar * p; half operator[](int i) const { return llms_q4s_dec(p[i]); } };

constant short FC_mul_mv_nsg   [[function_constant(FC_MUL_MV + 0)]];
constant short FC_mul_mv_nxpsg [[function_constant(FC_MUL_MV + 1)]];

struct ds4_metal_args_mul_mv {
    int ne00;
    int ne01;
    int ne02;
    ulong nb00;
    ulong nb01;
    ulong nb02;
    ulong nb03;
    int ne10;
    int ne11;
    int ne12;
    ulong nb10;
    ulong nb11;
    ulong nb12;
    ulong nb13;
    int ne0;
    int ne1;
    int nr0;
    short r2;
    short r3;
};

struct ds4_metal_args_compressor_pair_store {
    uint32_t width;
    uint32_t ratio;
    uint32_t pos;
    uint32_t ape_type;
};

struct ds4_metal_args_mul_mm {
    int32_t ne00;
    int32_t ne02;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t ne0;
    int32_t ne1;
    int16_t r2;
    int16_t r3;
};

struct ds4_metal_args_mul_mv_ext {
    int32_t ne00;
    int32_t ne01;
    int32_t ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t ne10;
    int32_t ne11;
    int32_t ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t ne0;
    int32_t ne1;
    int16_t r2;
    int16_t r3;
};

template<short NR0>
static inline void helper_mv_reduce_and_write(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem) {
    constexpr short NW = N_SIMDWIDTH;

    threadgroup float * shmem_f32[NR0];

    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;

        if (sgitg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }

        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
        float tot = simd_sum(shmem_f32[row][tiisg]);

        if (tiisg == 0 && sgitg == 0) {
            dst_f32[r0 + row] = tot;
        }
    }
}

template<short NR0, typename args_t>
void kernel_mul_mv_q8_0_f32_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

// Decode-time Q8_0 matrix-vector multiply. DS4 uses this for Q8_0 dense
// projections such as shared experts and output-side small matvecs.
[[host_name("kernel_mul_mv_q8_0_f32")]]
kernel void kernel_mul_mv_q8_0_f32(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_q8_0_f32_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// Q8_0 matvec whose output is this rank's TP partial in its slab slot: same
// K walk and reduction tree as kernel_mul_mv_q8_0_f32_impl, plus the checked
// poll-gate flag published by the last-arriving threadgroup (see
// kernel_dsv4_add2_f32_tp_flag_checked).  Writes exactly the values the plain
// kernel writes; the checksum is the integer sum of the stored words.
template<short NR0>
void kernel_dsv4_mul_mv_q8_0_f32_tp_flag_impl(
        constant ds4_metal_args_mul_mv & args,
        device atomic_uint & flag,
        device atomic_uint & check,
        constant uint & value,
        device atomic_uint * ctl,
        constant uint & ntg,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        threadgroup uint * ctl_shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    // Reduce and write exactly as the plain kernel does, keeping the stored
    // words for the checksum.
    {
        constexpr short NWR = N_SIMDWIDTH;
        threadgroup float * shmem_f32[NR0];
        for (short row = 0; row < NR0; ++row) {
            shmem_f32[row] = (threadgroup float *) shmem + NWR*row;
            if (sgitg == 0) {
                shmem_f32[row][tiisg] = 0.0f;
            }
            sumf[row] = simd_sum(sumf[row]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short row = 0; row < NR0; ++row) {
            if (tiisg == 0) {
                shmem_f32[row][sgitg] = sumf[row];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint words = 0u;
        for (short row = 0; row < NR0 && r0 + row < args.ne01; ++row) {
            float tot = simd_sum(shmem_f32[row][tiisg]);
            if (tiisg == 0 && sgitg == 0) {
                dst_f32[r0 + row] = tot;
                words += as_type<uint>(tot);
            }
        }
        // Publish: accumulate this threadgroup's words, then arrive; the
        // last arriver writes the checksum and the flag.
        if (tiisg == 0 && sgitg == 0) ctl_shmem[0] = words;
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        if (tiisg == 0 && sgitg == 0) {
            atomic_fetch_add_explicit(&ctl[1], ctl_shmem[0], memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_device);
        if (tiisg == 0 && sgitg == 0) {
            const uint old = atomic_fetch_add_explicit(&ctl[0], 1u, memory_order_relaxed);
            if (old + 1u == ntg) {
                const uint total = atomic_exchange_explicit(&ctl[1], 0u, memory_order_relaxed);
                atomic_store_explicit(&ctl[0], 0u, memory_order_relaxed);
                atomic_store_explicit(&check, total ^ (value * 0x9E3779B9u), memory_order_relaxed);
                atomic_store_explicit(&flag, value, memory_order_relaxed);
            }
        }
    }
}

[[host_name("kernel_dsv4_mul_mv_q8_0_f32_tp_flag_checked")]]
kernel void kernel_dsv4_mul_mv_q8_0_f32_tp_flag_checked(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device atomic_uint & flag,
        device atomic_uint & check,
        constant uint & value,
        device atomic_uint * ctl,
        constant uint & ntg,
        threadgroup  char * shmem [[threadgroup(0)]],
        threadgroup  uint * ctl_shmem [[threadgroup(1)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_dsv4_mul_mv_q8_0_f32_tp_flag_impl<N_R0_Q8_0>(
            args, flag, check, value, ctl, ntg, src0, src1, dst, shmem,
            ctl_shmem, tgpig, tiisg, sgitg);
}

// Decode Q-A/KV pair. Both projections consume the same activation row but
// have independent weight ranges and output extents. Keep the standalone Q8_0
// lane/block traversal and two-stage reduction verbatim for each bank; only
// the activation load and threadgroup scheduling are shared.
[[host_name("kernel_mul_mv_q8_0_f32_pair")]]
kernel void kernel_mul_mv_q8_0_f32_pair(
        constant ds4_metal_args_mul_mv & args0,
        constant ds4_metal_args_mul_mv & args1,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;
    constexpr short NR0 = N_R0_Q8_0;

    const int nb = args0.ne00 / QK8_0;
    const int r0 = tgpig.x * NR0;
    const bool active_a = r0 < args0.ne01;
    const bool active_b = r0 < args1.ne01;

    device const float *y = (device const float *)src1;
    device const block_q8_0 *ax_a[NR0];
    device const block_q8_0 *ax_b[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int out_row = r0 + row;
        ax_a[row] = active_a && out_row < args0.ne01
            ? (device const block_q8_0 *)(src0_a + (uint64_t)out_row * args0.nb01)
            : (device const block_q8_0 *)src0_a;
        ax_b[row] = active_b && out_row < args1.ne01
            ? (device const block_q8_0 *)(src0_b + (uint64_t)out_row * args1.nb01)
            : (device const block_q8_0 *)src0_b;
    }

    float suma[NR0] = { 0.f };
    float sumb[NR0] = { 0.f };

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;
    float yl[NQ];
    device const float *yb = y + ib0 * QK8_0 + il * NQ;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        FOR_UNROLL (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const int out_row = r0 + row;
            if (active_a && out_row < args0.ne01) {
                device const int8_t *qs = ax_a[row][ib].qs + il * NQ;
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NQ; ++i) {
                    sumq += qs[i] * yl[i];
                }
                suma[row] += sumq * ax_a[row][ib].d;
            }
            if (active_b && out_row < args1.ne01) {
                device const int8_t *qs = ax_b[row][ib].qs + il * NQ;
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NQ; ++i) {
                    sumq += qs[i] * yl[i];
                }
                sumb[row] += sumq * ax_b[row][ib].d;
            }
        }

        yb += NSG * NQ * QK8_0;
    }

    threadgroup float *shared = (threadgroup float *)shmem;
    threadgroup float *sha[NR0];
    threadgroup float *shb[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        sha[row] = shared + NW * row;
        shb[row] = shared + NW * (NR0 + row);
        if (sgitg == 0) {
            sha[row][tiisg] = 0.0f;
            if (active_b) shb[row][tiisg] = 0.0f;
        }
        suma[row] = simd_sum(suma[row]);
        if (active_b) sumb[row] = simd_sum(sumb[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            sha[row][sgitg] = suma[row];
            if (active_b) shb[row][sgitg] = sumb[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *out_a = (device float *)dst_a;
    device float *out_b = (device float *)dst_b;
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float total_a = simd_sum(sha[row][tiisg]);
        if (tiisg == 0 && sgitg == 0) {
            const int out_row = r0 + row;
            if (active_a && out_row < args0.ne01) out_a[out_row] = total_a;
        }
        if (active_b) {
            const float total_b = simd_sum(shb[row][tiisg]);
            if (tiisg == 0 && sgitg == 0) {
                const int out_row = r0 + row;
                if (out_row < args1.ne01) out_b[out_row] = total_b;
            }
        }
    }
}

// Decode shared-expert gate/up projections followed by SwiGLU:
//
//     mid = silu(min(gate, limit)) * clamp(up, -limit, limit)
//
// DS4's shared expert uses two Q8_0 matrices with the same input row.  This
// kernel preserves the exact Q8_0 dot-product reduction shape for both
// projections, still writes gate/up for diagnostics, and derives `mid` in the
// same lane that owns the reduced output row.  The point is not to fuse two
// independent weight streams into one matmul; it is to remove the separate
// activation pass and its reread of the two 2048-wide rows.
template<short NR0, bool STORE_GATE_UP>
void kernel_dsv4_shared_gate_up_swiglu_q8_0_impl(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00 / QK8_0;
    const int r0 = tgpig.x * NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im % args.ne12;
    const uint i13 = im / args.ne12;
    const uint64_t offset1 = r1 * args.nb11 + i12 * args.nb12 + i13 * args.nb13;
    device const float *y = (device const float *)(src1 + offset1);

    device const block_q8_0 *ag[NR0];
    device const block_q8_0 *au[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row) * args.nb01 +
                                 (i12 / args.r2) * args.nb02 +
                                 (i13 / args.r3) * args.nb03;
        ag[row] = (device const block_q8_0 *)((device const char *)src0_gate + offset0);
        au[row] = (device const block_q8_0 *)((device const char *)src0_up   + offset0);
    }

    float sumg[NR0] = { 0.f };
    float sumu[NR0] = { 0.f };

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;
    float yl[NQ];
    device const float *yb = y + ib0 * QK8_0 + il * NQ;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        FOR_UNROLL (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const int8_t *qg = ag[row][ib].qs + il * NQ;
            device const int8_t *qu = au[row][ib].qs + il * NQ;

            float sg = 0.f;
            float su = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sg += qg[i] * yl[i];
                su += qu[i] * yl[i];
            }

            sumg[row] += sg * ag[row][ib].d;
            sumu[row] += su * au[row][ib].d;
        }

        yb += NSG * NQ * QK8_0;
    }

    threadgroup float *shmem_f32 = (threadgroup float *)shmem;
    threadgroup float *sh_gate[NR0];
    threadgroup float *sh_up[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        sh_gate[row] = shmem_f32 + NW * row;
        sh_up[row]   = shmem_f32 + NW * (NR0 + row);
        if (sgitg == 0) {
            sh_gate[row][tiisg] = 0.0f;
            sh_up[row][tiisg] = 0.0f;
        }
        sumg[row] = simd_sum(sumg[row]);
        sumu[row] = simd_sum(sumu[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            sh_gate[row][sgitg] = sumg[row];
            sh_up[row][sgitg] = sumu[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *gate_f32 = (device float *)dst_gate +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;
    device float *up_f32 = (device float *)dst_up +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;
    device float *mid_f32 = (device float *)dst_mid +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;

    FOR_UNROLL (short row = 0; row < NR0 && r0 + row < args.ne01; ++row) {
        const float gate = simd_sum(sh_gate[row][tiisg]);
        const float up = simd_sum(sh_up[row][tiisg]);
        if (tiisg == 0 && sgitg == 0) {
            const uint out_row = r0 + row;
            if (STORE_GATE_UP) {
                gate_f32[out_row] = gate;
                up_f32[out_row] = up;
            }
            float g = gate;
            float u = up;
            if (clamp_value > 1.0e-6f) {
                g = min(g, clamp_value);
                u = clamp(u, -clamp_value, clamp_value);
            }
            const float silu = g / (1.0f + exp(-g));
            mid_f32[out_row] = silu * u;
        }
    }
}

[[host_name("kernel_dsv4_shared_gate_up_swiglu_q8_0")]]
kernel void kernel_dsv4_shared_gate_up_swiglu_q8_0(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_dsv4_shared_gate_up_swiglu_q8_0_impl<N_R0_Q8_0, true>(
            args, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid,
            clamp_value, shmem, tgpig, tiisg, sgitg);
}

// Same body as kernel_dsv4_shared_gate_up_swiglu_q8_0_impl with the row
// bound taken from a thread value instead of args.ne01 (GPU-decided lane
// count).  Arguments stay in constant memory.
template<short NR0, bool STORE_GATE_UP>
void kernel_dsv4_shared_gate_up_swiglu_q8_0_rows_impl(
        const int row_count,
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00 / QK8_0;
    const int r0 = tgpig.x * NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im % args.ne12;
    const uint i13 = im / args.ne12;
    const uint64_t offset1 = r1 * args.nb11 + i12 * args.nb12 + i13 * args.nb13;
    device const float *y = (device const float *)(src1 + offset1);

    device const block_q8_0 *ag[NR0];
    device const block_q8_0 *au[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row) * args.nb01 +
                                 (i12 / args.r2) * args.nb02 +
                                 (i13 / args.r3) * args.nb03;
        ag[row] = (device const block_q8_0 *)((device const char *)src0_gate + offset0);
        au[row] = (device const block_q8_0 *)((device const char *)src0_up   + offset0);
    }

    float sumg[NR0] = { 0.f };
    float sumu[NR0] = { 0.f };

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = sgitg * NQ + ix;
    float yl[NQ];
    device const float *yb = y + ib0 * QK8_0 + il * NQ;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        FOR_UNROLL (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const int8_t *qg = ag[row][ib].qs + il * NQ;
            device const int8_t *qu = au[row][ib].qs + il * NQ;

            float sg = 0.f;
            float su = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sg += qg[i] * yl[i];
                su += qu[i] * yl[i];
            }

            sumg[row] += sg * ag[row][ib].d;
            sumu[row] += su * au[row][ib].d;
        }

        yb += NSG * NQ * QK8_0;
    }

    threadgroup float *shmem_f32 = (threadgroup float *)shmem;
    threadgroup float *sh_gate[NR0];
    threadgroup float *sh_up[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        sh_gate[row] = shmem_f32 + NW * row;
        sh_up[row]   = shmem_f32 + NW * (NR0 + row);
        if (sgitg == 0) {
            sh_gate[row][tiisg] = 0.0f;
            sh_up[row][tiisg] = 0.0f;
        }
        sumg[row] = simd_sum(sumg[row]);
        sumu[row] = simd_sum(sumu[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            sh_gate[row][sgitg] = sumg[row];
            sh_up[row][sgitg] = sumu[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *gate_f32 = (device float *)dst_gate +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;
    device float *up_f32 = (device float *)dst_up +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;
    device float *mid_f32 = (device float *)dst_mid +
        (uint64_t)im * args.ne0 * args.ne1 + (uint64_t)r1 * args.ne0;

    FOR_UNROLL (short row = 0; row < NR0 && r0 + row < row_count; ++row) {
        const float gate = simd_sum(sh_gate[row][tiisg]);
        const float up = simd_sum(sh_up[row][tiisg]);
        if (tiisg == 0 && sgitg == 0) {
            const uint out_row = r0 + row;
            if (STORE_GATE_UP) {
                gate_f32[out_row] = gate;
                up_f32[out_row] = up;
            }
            float g = gate;
            float u = up;
            if (clamp_value > 1.0e-6f) {
                g = min(g, clamp_value);
                u = clamp(u, -clamp_value, clamp_value);
            }
            const float silu = g / (1.0f + exp(-g));
            mid_f32[out_row] = silu * u;
        }
    }
}

// Same K walk and reduction tree as kernel_mul_mv_q8_0_f32_impl with the
// K length taken from a thread value (GPU-decided lane count); the caller
// bumps src0 to the lane base inside every row.
template<short NR0>
void kernel_dsv4_shared_down_q8_0_k_impl(
        const int k_count,
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = k_count/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

// GPU-decided shared-expert lane split for two-rank TP decode.
//
// Routed experts are owned statically by expert id (ds4_tp_owns_expert), so
// the number of selected experts each rank streams changes per token (0..6
// of 6) while the shared expert used to be split in fixed halves.  The rank
// owning more selected experts is the critical path of the layer and the
// other rank idles at the gate.  Both ranks read the same selected ids, so
// every threadgroup recomputes the same partition without any host round
// trip: rank 0 takes lanes [0, lanes0), rank 1 takes [lanes0, shared_dim),
// lanes0 = shared_dim/2 + (n1 - n0) * shift * shared_dim, where n0/n1 count
// the selected experts owned by rank 0/1 and shift = routed expert bytes /
// (2 * shared expert bytes).  With the MXFP4 routed / Q8 shared mix of the
// V4 Flash file, one extra routed expert moves ~half of the shared expert to
// the other rank; one owning 4 of 6 hands over the whole shared expert and
// both ranks stream the same byte count.  shift_q16 == 0 reproduces the
// static halves bit-exactly.  The union of both ranges is always the full
// shared width, and a rank with zero lanes writes a zero partial.
typedef struct {
    int32_t tp_rank;
    int32_t tp_world;
    int32_t n_expert;
    int32_t n_expert_used;
    int32_t shared_dim;
    int32_t lane_granule;
    int32_t shift_q16;
} ds4_metal_shared_split_args;

static inline void ds4_shared_split_range(
        constant ds4_metal_shared_split_args &sp,
        device const int32_t *ids,
        thread int &base,
        thread int &count) {
    const int per_rank = sp.n_expert / sp.tp_world;
    int n0 = 0;
    for (int i = 0; i < sp.n_expert_used; ++i) {
        n0 += ids[i] < per_rank ? 1 : 0;
    }
    const int n1 = sp.n_expert_used - n0;
    // |n1 - n0| <= 64, shift_q16 <= 65536, shared_dim <= 32768: fits int64.
    const int64_t delta_q16 =
        (int64_t)(n1 - n0) * (int64_t)sp.shift_q16 * (int64_t)sp.shared_dim;
    const int delta = (int)(delta_q16 >= 0 ? (delta_q16 >> 16)
                                          : -((-delta_q16) >> 16));
    int lanes0 = sp.shared_dim / 2 + delta;
    lanes0 = clamp(lanes0, 0, sp.shared_dim);
    const int granule = sp.lane_granule;
    lanes0 = ((lanes0 + granule / 2) / granule) * granule;
    lanes0 = min(lanes0, sp.shared_dim);
    if (sp.tp_rank == 0) {
        base = 0;
        count = (int)lanes0;
    } else {
        base = (int)lanes0;
        count = sp.shared_dim - (int)lanes0;
    }
}

[[host_name("kernel_dsv4_shared_gate_up_swiglu_q8_0_split")]]
kernel void kernel_dsv4_shared_gate_up_swiglu_q8_0_split(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_shared_split_args & sp,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    int base = 0;
    int count = 0;
    ds4_shared_split_range(sp, (device const int32_t *)ids, base, count);
    // Uniform per threadgroup: rows past this rank's lane count exit before
    // any barrier.  The grid always covers the full shared width.
    if ((int)tgpig.x * N_R0_Q8_0 >= count) return;
    const uint64_t lane_bytes = (uint64_t)base * (uint64_t)args.nb01;
    kernel_dsv4_shared_gate_up_swiglu_q8_0_rows_impl<N_R0_Q8_0, true>(
            count, args, src0_gate + lane_bytes, src0_up + lane_bytes, src1,
            dst_gate, dst_up, dst_mid, clamp_value, shmem,
            tgpig, tiisg, sgitg);
}

// Shared-expert down projection over this rank's lane range: the K slice
// starts at the lane base inside every Q8_0 row and runs for the lane
// count; the SwiGLU intermediate is compact at the buffer base.  A rank
// with no lanes runs an empty K loop and writes zeros for every row.
[[host_name("kernel_dsv4_shared_down_q8_0_split")]]
kernel void kernel_dsv4_shared_down_q8_0_split(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_shared_split_args & sp,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * ids,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    int base = 0;
    int count = 0;
    ds4_shared_split_range(sp, (device const int32_t *)ids, base, count);
    const uint64_t k_bytes = ((uint64_t)base / QK8_0) * (uint64_t)args.nb00;
    kernel_dsv4_shared_down_q8_0_k_impl<N_R0_Q8_0>(
            count, args, src0 + k_bytes, src1, dst, shmem, tgpig, tiisg, sgitg);
}

// Decode-only fusion of the router logits matvec (F16, embd -> n_expert)
// with the shared-expert gate/up SwiGLU (Q8_0, embd -> shared).  Both read
// the same normalized FFN input back to back; one dispatch removes one
// launch per decode layer.  Router threadgroups replicate
// kernel_mul_mv_f16_f32_4 (nsg=8, nr0=2); shared threadgroups host two
// virtual 4-simdgroup cohorts replicating
// kernel_dsv4_shared_gate_up_swiglu_q8_0 (nsg=4, nr0=2), including its
// per-row simd/shmem reduction trees.  Bit-exact by construction.
kernel void kernel_dsv4_router_shared_gate_up_q8_0(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_args_mul_mv & sargs,
        device const char * src0_router,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_router,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    const uint router_tgs = ((uint)args.ne01 + 1u) / 2u;

    if (tgpig.x < router_tgs) {
        // Exact replica of kernel_mul_mv_f16_f32_4 with NSG=8, NR0=2.
        constexpr short NSG = 8;
        constexpr short NR0 = 2;
        constexpr short NB  = 32;
        constexpr short NF  = 16;
        constexpr short NF4 = NF/4;

        const int nb = args.ne00/NB;
        const int r0 = tgpig.x*NR0;

        device const float4 * y4 = (device const float4 *) src1;

        device const half4 * ax4[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            ax4[row] = (device const half4 *)
                (src0_router + (uint64_t)(r0 + row)*args.nb01);
        }

        float sumf[NR0] = { 0.f };

        const short ix = tiisg/(NW/NF);
        const short il = tiisg%(NW/NF);
        const int ib0 = sgitg*NF + ix;

        device const float4 * yb4 = y4 + (ib0*NB + il*NF)/4;

        for (int ib = ib0; ib < nb; ib += NSG*NF) {
            float4 yl4[NF4];
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                yl4[i] = yb4[i];
            }

            FOR_UNROLL (short row = 0; row < NR0; row++) {
                device const half4 * xb4 = ax4[row] + (ib*NB + il*NF)/4;

                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NF4; ++i) {
                    sumq += dot(float4(xb4[i]), yl4[i]);
                }

                sumf[row] += sumq;
            }

            yb4 += NSG*NF*NW/4;
        }

        device float * dst_f32 = (device float *) dst_router;
        helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01,
                                        tiisg, sgitg, shmem);
        return;
    }

    // Shared-expert part: two virtual nsg=4 cohorts per threadgroup, each an
    // exact replica of kernel_dsv4_shared_gate_up_swiglu_q8_0 (NR0=2).
    constexpr short NSG = 4;
    constexpr short NR0 = 2;
    constexpr short NQ  = 8;

    const uint   cohort = sgitg >> 2;
    const ushort vsg    = sgitg & 3u;
    const uint   vt     = (tgpig.x - router_tgs) * 2u + cohort;

    const int nb = sargs.ne00 / QK8_0;
    const int r0 = vt * NR0;

    device const float *y = (device const float *) src1;

    device const block_q8_0 *ag[NR0];
    device const block_q8_0 *au[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (uint64_t)(r0 + row) * sargs.nb01;
        ag[row] = (device const block_q8_0 *)(src0_gate + offset0);
        au[row] = (device const block_q8_0 *)(src0_up   + offset0);
    }

    float sumg[NR0] = { 0.f };
    float sumu[NR0] = { 0.f };

    const short ix = tiisg / (NW / NQ);
    const short il = tiisg % (NW / NQ);
    const int ib0 = vsg * NQ + ix;
    float yl[NQ];
    device const float *yb = y + ib0 * QK8_0 + il * NQ;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        FOR_UNROLL (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const int8_t *qg = ag[row][ib].qs + il * NQ;
            device const int8_t *qu = au[row][ib].qs + il * NQ;

            float sg = 0.f;
            float su = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sg += qg[i] * yl[i];
                su += qu[i] * yl[i];
            }

            sumg[row] += sg * ag[row][ib].d;
            sumu[row] += su * au[row][ib].d;
        }

        yb += NSG * NQ * QK8_0;
    }

    threadgroup float *shmem_f32 = (threadgroup float *)shmem + cohort * (2*NR0*NW);
    threadgroup float *sh_gate[NR0];
    threadgroup float *sh_up[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        sh_gate[row] = shmem_f32 + NW * row;
        sh_up[row]   = shmem_f32 + NW * (NR0 + row);
        if (vsg == 0) {
            sh_gate[row][tiisg] = 0.0f;
            sh_up[row][tiisg] = 0.0f;
        }
        sumg[row] = simd_sum(sumg[row]);
        sumu[row] = simd_sum(sumu[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            sh_gate[row][vsg] = sumg[row];
            sh_up[row][vsg] = sumu[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float *gate_f32 = (device float *)dst_gate;
    device float *up_f32   = (device float *)dst_up;
    device float *mid_f32  = (device float *)dst_mid;

    FOR_UNROLL (short row = 0; row < NR0 && r0 + row < sargs.ne01; ++row) {
        const float gate = simd_sum(sh_gate[row][tiisg]);
        const float up = simd_sum(sh_up[row][tiisg]);
        if (tiisg == 0 && vsg == 0) {
            const uint out_row = r0 + row;
            gate_f32[out_row] = gate;
            up_f32[out_row] = up;
            float g = gate;
            float u = up;
            if (clamp_value > 1.0e-6f) {
                g = min(g, clamp_value);
                u = clamp(u, -clamp_value, clamp_value);
            }
            const float silu = g / (1.0f + exp(-g));
            mid_f32[out_row] = silu * u;
        }
    }
}

[[host_name("kernel_dsv4_shared_mid_swiglu_q8_0")]]
kernel void kernel_dsv4_shared_mid_swiglu_q8_0(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_dsv4_shared_gate_up_swiglu_q8_0_impl<N_R0_Q8_0, false>(
            args, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid,
            clamp_value, shmem, tgpig, tiisg, sgitg);
}

template<typename T0, typename T1, short NR0, typename args_t>
void kernel_mul_mv_t_t_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB = 32;
    constexpr short NF = 8;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const T1 * y = (device const T1 *) (src1 + offset1);

    device const T0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const T0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T1 yl[NF];

    device const T1 * yb = y + (ib0*NB + il*NF);

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T0 * xb = ax[row] + (ib*NB + il*NF);

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF; ++i) {
                sumq += xb[i] * yl[i];
            }

            sumf[row] += sumq;
        }

        yb += NSG*NF*NW;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
        case 2: kernel_mul_mv_t_t_impl<T0, T1, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_mul_mv_t_t_impl<T0, T1, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    }
}

// Decode-time dense F32/F16 matrix-vector multiply. The instantiated kernels
// handle unquantized DS4 weights and activations that are already float rows.
template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_disp<T0, T1, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t<half, half>) mul_mv_t_t;

// Host-visible dense matvec variants used by the graph for F32 and F16 weights.
template [[host_name("kernel_mul_mv_f32_f32")]] kernel mul_mv_t_t kernel_mul_mv_t_t<float, float>;
template [[host_name("kernel_mul_mv_f16_f32")]] kernel mul_mv_t_t kernel_mul_mv_t_t<half,  float>;

template<typename T0, typename T04, typename T1, typename T14, short NR0, typename args_t>
void kernel_mul_mv_t_t_4_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const T1  * y  = (device const T1  *) (src1 + offset1);
    device const T14 * y4 = (device const T14 *) (src1 + offset1);

    device const T0  * ax [NR0];
    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax [row] = (device const T0  *) ((device char *) src0 + offset0);
        ax4[row] = (device const T04 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    T14 yl4[NF4];

    device const T14 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const T04 * xb4 = ax4[row] + (ib*NB + il*NF)/4;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                sumq += dot(float4(xb4[i]), float4(yl4[i]));
            }

            sumf[row] += sumq;
        }

        yb4 += NSG*NF*NW/4;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            sumf[row] += ax[row][i] * y[i];
        }
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename T0, typename T04, typename T1, typename T14, typename args_t>
void kernel_mul_mv_t_t_4_disp(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
        case 1: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 1, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 2, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_mul_mv_t_t_4_impl<T0, T04, T1, T14, 4, args_t>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}

// Vectorized dense matvec using float4/half4 loads. DS4 uses this where the
// inner dimension and alignment make vector loads cheaper than scalar lanes.
template<typename T0, typename T04, typename T1, typename T14>
kernel void kernel_mul_mv_t_t_4(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_t_t_4_disp<T0, T04, T1, T14, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_t_t_4<half, half4, half, half4>) mul_mv_t_t_4;

// Host-visible vectorized dense matvec variants for F32 and F16 weights.
template [[host_name("kernel_mul_mv_f32_f32_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<float, float4, float, float4>;
template [[host_name("kernel_mul_mv_f16_f32_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<half,  half4,  float, float4>;
template [[host_name("kernel_mul_mv_bf16_f32_4")]] kernel mul_mv_t_t_4 kernel_mul_mv_t_t_4<bfloat, bfloat4, float, float4>;

// DS4 compressor projections always compute two same-shaped F16 matvecs from
// the same normalized activation: one for projected KV and one for pooling
// scores.  This paired variant keeps the exact dense F16 row-reduction shape
// for each matrix, but shares one dispatch and one activation stream.
template<short NR0, typename args_t>
void kernel_mul_mv_f16_f32_pair_4_impl(
        args_t args,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;

    const int nb = args.ne00/NB;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float  * y  = (device const float  *) (src1 + offset1);
    device const float4 * y4 = (device const float4 *) (src1 + offset1);

    device const half  * ax_a [NR0];
    device const half4 * ax4_a[NR0];
    device const half  * ax_b [NR0];
    device const half4 * ax4_b[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax_a [row] = (device const half  *) ((device char *) src0_a + offset0);
        ax4_a[row] = (device const half4 *) ((device char *) src0_a + offset0);
        ax_b [row] = (device const half  *) ((device char *) src0_b + offset0);
        ax4_b[row] = (device const half4 *) ((device char *) src0_b + offset0);
    }

    float sum_a[NR0] = { 0.f };
    float sum_b[NR0] = { 0.f };

    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);

    const int ib0 = sgitg*NF + ix;

    float4 yl4[NF4];

    device const float4 * yb4 = y4 + (ib0*NB + il*NF)/4;

    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        for (short i = 0; i < NF4; ++i) {
            yl4[i] = yb4[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const half4 * xb4_a = ax4_a[row] + (ib*NB + il*NF)/4;
            device const half4 * xb4_b = ax4_b[row] + (ib*NB + il*NF)/4;

            float suma = 0.f;
            float sumb = 0.f;
            FOR_UNROLL (short i = 0; i < NF4; ++i) {
                const float4 yv = float4(yl4[i]);
                suma += dot(float4(xb4_a[i]), yv);
                sumb += dot(float4(xb4_b[i]), yv);
            }

            sum_a[row] += suma;
            sum_b[row] += sumb;
        }

        yb4 += NSG*NF*NW/4;
    }

    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            const float yi = y[i];
            sum_a[row] += ax_a[row][i] * yi;
            sum_b[row] += ax_b[row][i] * yi;
        }
    }

    device float * dst_a_f32 = (device float *) dst_a + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;
    device float * dst_b_f32 = (device float *) dst_b + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    helper_mv_reduce_and_write<NR0>(dst_a_f32, sum_a, r0, args.ne01, tiisg, sgitg, shmem);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    helper_mv_reduce_and_write<NR0>(dst_b_f32, sum_b, r0, args.ne01, tiisg, sgitg, shmem);
}

template<typename args_t>
void kernel_mul_mv_f16_f32_pair_4_disp(
        args_t args,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    switch (args.nr0) {
        case 2: kernel_mul_mv_f16_f32_pair_4_impl<2>(args, src0_a, src0_b, src1, dst_a, dst_b, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_mul_mv_f16_f32_pair_4_impl<4>(args, src0_a, src0_b, src1, dst_a, dst_b, shmem, tgpig, tiisg, sgitg); break;
    }
}

kernel void kernel_mul_mv_f16_f32_pair_4(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_f16_f32_pair_4_disp<constant ds4_metal_args_mul_mv &>(
            args, src0_a, src0_b, src1, dst_a, dst_b, shmem, tgpig, tiisg, sgitg);
}

// Decode compressor projection plus recurrent-state append. The paired
// matvec remains unchanged and still materializes both F32 outputs. After a
// device-memory barrier, the first NR0 threads reload those exact stored bits
// and perform the same state write and score+APE addition as
// kernel_dsv4_compressor_store_one.
kernel void kernel_mul_mv_f16_f32_pair_compressor_store_4(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_args_compressor_pair_store & store,
        device const char * src0_a,
        device const char * src0_b,
        device const char * src1,
        device       char * dst_a,
        device       char * dst_b,
        device const char * ape,
        device       float * state_kv,
        device       float * state_score,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_f16_f32_pair_4_disp<constant ds4_metal_args_mul_mv &>(
            args, src0_a, src0_b, src1, dst_a, dst_b,
            shmem, tgpig, tiisg, sgitg);

    threadgroup_barrier(mem_flags::mem_device);

    if (tiitg >= args.nr0 || store.width == 0u || store.ratio == 0u) {
        return;
    }
    const uint col = tgpig.x * (uint)args.nr0 + tiitg;
    if (col >= store.width) return;

    const uint pos_mod = store.pos % store.ratio;
    const uint dst_row = store.ratio == 4u ? store.ratio + pos_mod : pos_mod;
    const uint dst = dst_row * store.width + col;
    const uint ape_i = pos_mod * store.width + col;

    device volatile const float * projected_kv =
            (device volatile const float *)dst_a;
    device volatile const float * projected_score =
            (device volatile const float *)dst_b;
    float ape_v;
    if (store.ape_type == 1u) {
        ape_v = (float)(((device const half *)ape)[ape_i]);
    } else {
        ape_v = ((device const float *)ape)[ape_i];
    }

    state_kv[dst] = projected_kv[col];
    state_score[dst] = projected_score[col] + ape_v;
}

// Decode compressor + indexer-compressor projection in one dispatch.  Both
// pairs read the same normalized activation with the same F16 matvec shape,
// so one launch covers all four matrices: threadgroups below the first
// range boundary run the exact paired matvec + state store of
// kernel_mul_mv_f16_f32_pair_compressor_store_4 for the attention
// compressor, the rest for the indexer compressor.  Per-row reduction trees
// and the per-threadgroup state stores are unchanged, keeping the fused
// result bit-identical to the two separate dispatches while removing one
// dispatch per decode layer.
kernel void kernel_mul_mv_f16_f32_quad_compressor_store_4(
        constant ds4_metal_args_mul_mv & args,
        constant ds4_metal_args_compressor_pair_store & store0,
        constant ds4_metal_args_compressor_pair_store & store1,
        device const char * src0_a0,
        device const char * src0_b0,
        device const char * src0_a1,
        device const char * src0_b1,
        device const char * src1,
        device       char * dst_a0,
        device       char * dst_b0,
        device       char * dst_a1,
        device       char * dst_b1,
        device const char * ape0,
        device const char * ape1,
        device       float * state0_kv,
        device       float * state0_score,
        device       float * state1_kv,
        device       float * state1_score,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig  [[threadgroup_position_in_grid]],
        ushort tiitg  [[thread_index_in_threadgroup]],
        ushort tiisg  [[thread_index_in_simdgroup]],
        ushort sgitg  [[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = 2;
    const uint tgs0 = ((uint)store0.width + NR0 - 1u) / NR0;
    const bool second = tgpig.x >= tgs0;

    uint3 local_tgpig = tgpig;
    if (second) local_tgpig.x = tgpig.x - tgs0;

    ds4_metal_args_mul_mv largs = args;
    largs.nr0 = NR0;
    largs.ne01 = second ? (int32_t)store1.width : (int32_t)store0.width;

    if (!second) {
        kernel_mul_mv_f16_f32_pair_4_impl<NR0>(
                largs, src0_a0, src0_b0, src1, dst_a0, dst_b0,
                shmem, local_tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_f16_f32_pair_4_impl<NR0>(
                largs, src0_a1, src0_b1, src1, dst_a1, dst_b1,
                shmem, local_tgpig, tiisg, sgitg);
    }

    threadgroup_barrier(mem_flags::mem_device);

    // State append: identical to the paired store kernel, scoped to the
    // range this threadgroup just projected (its own outputs only).
    constant ds4_metal_args_compressor_pair_store & store = second ? store1 : store0;
    if (tiitg >= NR0 || store.width == 0u || store.ratio == 0u) {
        return;
    }
    const uint col = local_tgpig.x * (uint)NR0 + tiitg;
    if (col >= store.width) return;

    const uint pos_mod = store.pos % store.ratio;
    const uint dst_row = store.ratio == 4u ? store.ratio + pos_mod : pos_mod;
    const uint dst = dst_row * store.width + col;
    const uint ape_i = pos_mod * store.width + col;

    device volatile const float * projected_kv = second
        ? (device volatile const float *)dst_a1
        : (device volatile const float *)dst_a0;
    device volatile const float * projected_score = second
        ? (device volatile const float *)dst_b1
        : (device volatile const float *)dst_b0;
    device const char * ape = second ? ape1 : ape0;
    device float * state_kv = second ? state1_kv : state0_kv;
    device float * state_score = second ? state1_score : state0_score;

    float ape_v;
    if (store.ape_type == 1u) {
        ape_v = (float)(((device const half *)ape)[ape_i]);
    } else {
        ape_v = ((device const float *)ape)[ape_i];
    }

    state_kv[dst] = projected_kv[col];
    state_score[dst] = projected_score[col] + ape_v;
}

/* Decode-only fusion: one dispatch covers the q_a/kv Q8 pair projection and
 * the four F16 compressor projections (attention + indexer) with their
 * state-store epilogue.  Both stages read the same normalized attention
 * input and write disjoint outputs.  The q_a/kv range hosts two virtual
 * NSG=4 cohorts per threadgroup, each an exact replica of
 * kernel_mul_mv_q8_0_f32_pair (same per-lane K walk and reduction tree, cf.
 * kernel_dsv4_router_shared_gate_up_q8_0); the compressor ranges run
 * kernel_mul_mv_f16_f32_pair_4_impl<2> and the paired store epilogue
 * verbatim, so every output bit matches the two separate dispatches. */
kernel void kernel_dsv4_qkv_pair_quad_compressor_store_q8_0(
        constant ds4_metal_args_mul_mv & args0,
        constant ds4_metal_args_mul_mv & args1,
        constant ds4_metal_args_mul_mv & cargs,
        constant ds4_metal_args_compressor_pair_store & store0,
        constant ds4_metal_args_compressor_pair_store & store1,
        constant uint & pair_vtgs,
        device const char * qw0,
        device const char * qw1,
        device const char * cw0a,
        device const char * cw0b,
        device const char * cw1a,
        device const char * cw1b,
        device const char * src1,
        device       char * dst0,
        device       char * dst1,
        device       char * cdst_a0,
        device       char * cdst_b0,
        device       char * cdst_a1,
        device       char * cdst_b1,
        device const char * ape0,
        device const char * ape1,
        device       float * state0_kv,
        device       float * state0_score,
        device       float * state1_kv,
        device       float * state1_score,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig  [[threadgroup_position_in_grid]],
        ushort tiitg  [[thread_index_in_threadgroup]],
        ushort tiisg  [[thread_index_in_simdgroup]],
        ushort sgitg  [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    const uint pair_ctgs = (pair_vtgs + 1u) / 2u;

    if (tgpig.x < pair_ctgs) {
        /* Q8 pair range: cohort c of threadgroup t runs virtual pair
         * threadgroup 2t+c with the original NSG=4 mapping. */
        constexpr short NSG = 4;
        constexpr short NQ  = 8;
        constexpr short NR0 = 2;
        const uint   cohort = sgitg >> 2;
        const ushort vsg    = sgitg & 3u;
        const uint   vt     = tgpig.x * 2u + cohort;
        const bool   valid  = vt < pair_vtgs;

        const int r0 = vt * NR0;
        const bool active_a = valid && r0 < args0.ne01;
        const bool active_b = valid && r0 < args1.ne01;
        const int nb = args0.ne00 / QK8_0;

        device const float *y = (device const float *)src1;
        device const block_q8_0 *ax_a[NR0];
        device const block_q8_0 *ax_b[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const int out_row = r0 + row;
            ax_a[row] = active_a && out_row < args0.ne01
                ? (device const block_q8_0 *)(qw0 + (uint64_t)out_row * args0.nb01)
                : (device const block_q8_0 *)qw0;
            ax_b[row] = active_b && out_row < args1.ne01
                ? (device const block_q8_0 *)(qw1 + (uint64_t)out_row * args1.nb01)
                : (device const block_q8_0 *)qw1;
        }

        float suma[NR0] = { 0.f };
        float sumb[NR0] = { 0.f };
        const short ix = tiisg / (NW / NQ);
        const short il = tiisg % (NW / NQ);
        const int ib0 = vsg * NQ + ix;
        float yl[NQ];
        device const float *yb = y + ib0 * QK8_0 + il * NQ;

        if (valid) {
            for (int ib = ib0; ib < nb; ib += NSG * NQ) {
                FOR_UNROLL (short i = 0; i < NQ; ++i) {
                    yl[i] = yb[i];
                }
                FOR_UNROLL (short row = 0; row < NR0; ++row) {
                    const int out_row = r0 + row;
                    if (active_a && out_row < args0.ne01) {
                        device const int8_t *qs = ax_a[row][ib].qs + il * NQ;
                        float sumq = 0.f;
                        FOR_UNROLL (short i = 0; i < NQ; ++i) {
                            sumq += qs[i] * yl[i];
                        }
                        suma[row] += sumq * ax_a[row][ib].d;
                    }
                    if (active_b && out_row < args1.ne01) {
                        device const int8_t *qs = ax_b[row][ib].qs + il * NQ;
                        float sumq = 0.f;
                        FOR_UNROLL (short i = 0; i < NQ; ++i) {
                            sumq += qs[i] * yl[i];
                        }
                        sumb[row] += sumq * ax_b[row][ib].d;
                    }
                }
                yb += NSG * NQ * QK8_0;
            }
        }

        threadgroup float *shared =
            (threadgroup float *)shmem + cohort * (2 * NR0 * NW);
        threadgroup float *sha[NR0];
        threadgroup float *shb[NR0];
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sha[row] = shared + NW * row;
            shb[row] = shared + NW * (NR0 + row);
            if (vsg == 0) {
                sha[row][tiisg] = 0.0f;
                if (active_b) shb[row][tiisg] = 0.0f;
            }
            suma[row] = simd_sum(suma[row]);
            if (active_b) sumb[row] = simd_sum(sumb[row]);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (tiisg == 0) {
                sha[row][vsg] = suma[row];
                if (active_b) shb[row][vsg] = sumb[row];
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float *out_a = (device float *)dst0;
        device float *out_b = (device float *)dst1;
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float total_a = simd_sum(sha[row][tiisg]);
            if (tiisg == 0 && vsg == 0) {
                const int out_row = r0 + row;
                if (active_a && out_row < args0.ne01) out_a[out_row] = total_a;
            }
            if (active_b) {
                const float total_b = simd_sum(shb[row][tiisg]);
                if (tiisg == 0 && vsg == 0) {
                    const int out_row = r0 + row;
                    if (out_row < args1.ne01) out_b[out_row] = total_b;
                }
            }
        }
        return;
    }

    /* Compressor quad range: verbatim body of
     * kernel_mul_mv_f16_f32_quad_compressor_store_4 on the shifted grid. */
    constexpr short NR0 = 2;
    const uint lx = tgpig.x - pair_ctgs;
    const uint tgs0 = ((uint)store0.width + NR0 - 1u) / NR0;
    const bool second = lx >= tgs0;

    uint3 local_tgpig = tgpig;
    local_tgpig.x = second ? lx - tgs0 : lx;

    ds4_metal_args_mul_mv largs = cargs;
    largs.nr0 = NR0;
    largs.ne01 = second ? (int32_t)store1.width : (int32_t)store0.width;

    if (!second) {
        kernel_mul_mv_f16_f32_pair_4_impl<NR0>(
                largs, cw0a, cw0b, src1, cdst_a0, cdst_b0,
                shmem, local_tgpig, tiisg, sgitg);
    } else {
        kernel_mul_mv_f16_f32_pair_4_impl<NR0>(
                largs, cw1a, cw1b, src1, cdst_a1, cdst_b1,
                shmem, local_tgpig, tiisg, sgitg);
    }

    threadgroup_barrier(mem_flags::mem_device);

    // State append: identical to the paired store kernel, scoped to the
    // range this threadgroup just projected (its own outputs only).
    constant ds4_metal_args_compressor_pair_store & store = second ? store1 : store0;
    if (tiitg >= NR0 || store.width == 0u || store.ratio == 0u) {
        return;
    }
    const uint col = local_tgpig.x * (uint)NR0 + tiitg;
    if (col >= store.width) return;

    const uint pos_mod = store.pos % store.ratio;
    const uint dst_row = store.ratio == 4u ? store.ratio + pos_mod : pos_mod;
    const uint dst = dst_row * store.width + col;
    const uint ape_i = pos_mod * store.width + col;

    device volatile const float * projected_kv = second
        ? (device volatile const float *)cdst_a1
        : (device volatile const float *)cdst_a0;
    device volatile const float * projected_score = second
        ? (device volatile const float *)cdst_b1
        : (device volatile const float *)cdst_b0;
    device const char * ape = second ? ape1 : ape0;
    device float * state_kv = second ? state1_kv : state0_kv;
    device float * state_score = second ? state1_score : state0_score;

    float ape_v;
    if (store.ape_type == 1u) {
        ape_v = (float)(((device const half *)ape)[ape_i]);
    } else {
        ape_v = ((device const float *)ape)[ape_i];
    }

    state_kv[dst] = projected_kv[col];
    state_score[dst] = projected_score[col] + ape_v;
}

template<typename T0, typename T1, typename args_t>
void kernel_mul_mv_t_t_short_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig,
        ushort tiisg) {
    const int r0 = tgpig.x*32 + tiisg;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    if (r0 >= args.ne01) {
        return;
    }

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset0 = r0*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

    device const T0 * x = (device const T0 *) (src0 + offset0);

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const T1 * y = (device const T1 *) (src1 + offset1);

    float res = 0.0f;

    for (int i = 0; i < args.ne00; ++i) {
        res += (float) x[i] * (float) y[i];
    }

    dst_f32[(uint64_t)r1*args.ne0 + r0] = res;
}

// Scalar fallback for short rows. It trades parallelism for lower dispatch and
// reduction overhead when DS4 asks for tiny dense matvecs.
template<typename T0, typename T1>
kernel void kernel_mul_mv_t_t_short(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    kernel_mul_mv_t_t_short_impl<T0, T1, constant ds4_metal_args_mul_mv &>(
        args,
        src0,
        src1,
        dst,
        tgpig,
        tiisg);
}

typedef decltype(kernel_mul_mv_t_t_short<half, half>) mul_mv_t_t_short_t;

// Host-visible short-row dense matvec variants.
template [[host_name("kernel_mul_mv_f32_f32_short")]] kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<float, float>;
template [[host_name("kernel_mul_mv_f16_f32_short")]] kernel mul_mv_t_t_short_t kernel_mul_mv_t_t_short<half,  float>;

template <typename type4x4>
void dequantize_f32(device const float4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template <typename type4x4>
void dequantize_f16(device const half4x4 * src, short il, thread type4x4 & reg) {
    reg = (type4x4)(*src);
}

template <typename type4x4>
void dequantize_q8_0(device const block_q8_0 *xb, short il, thread type4x4 & reg) {
    device const int8_t * qs = ((device const int8_t *)xb->qs);
    const float d = xb->d;

    float4x4 reg_f;

    for (int i = 0; i < 16; i++) {
        reg_f[i/4][i%4] = (qs[i + 16*il] * d);
    }

    reg = (type4x4) reg_f;
}

struct ds4_dense_block_q4_0 {
    half d;
    uchar qs[16];
};

struct ds4_dense_block_q4_K {
    half d;
    half dmin;
    uchar scales[12];
    uchar qs[128];
};

static inline uchar2 ds4_dense_q4_K_scale_min(int j, int k, device const uchar *q) {
    return j < 4 ? uchar2{uchar(q[j + 0 + k] & 63), uchar(q[j + 4 + k] & 63)}
                 : uchar2{uchar((q[j + 4 + k] & 0x0f) | ((q[j - 4 + k] & 0xc0) >> 2)),
                          uchar((q[j + 4 + k] >> 4) | ((q[j - 0 + k] & 0xc0) >> 2))};
}

template <typename type4x4>
void dequantize_dense_q4_0(device const ds4_dense_block_q4_0 *xb, short il, thread type4x4 &reg) {
    float4x4 reg_f;
    const float d = (float)xb->d;
    const int base = 16 * (int)il;
    for (int i = 0; i < 16; i++) {
        const int k = base + i;
        /* ggml Q4_0: elems 0..15 = low nibbles of qs[0..15], 16..31 = high. */
        const uchar packed = xb->qs[(uint)(k & 15)];
        const uchar q = (k < 16) ? (packed & 0x0f) : (packed >> 4);
        reg_f[i / 4][i % 4] = d * ((float)q - 8.0f);
    }
    reg = (type4x4)reg_f;
}

template <typename type4x4>
void dequantize_dense_q4_K(device const ds4_dense_block_q4_K *xb, short il, thread type4x4 &reg) {
    device const uchar *q = xb->qs;
    short is = (il / 4) * 2;
    q = q + (il / 4) * 32 + 16 * (il & 1);
    il = il & 3;
    const uchar2 sc = ds4_dense_q4_K_scale_min(is, il / 2, xb->scales);
    const float d = il < 2 ? (float)xb->d : (float)xb->d * (1.0f / 16.0f);
    const float min = (float)xb->dmin;
    const float dl = d * sc[0];
    const float ml = min * sc[1];
    const ushort mask = il < 2 ? 0x0F : 0xF0;

    float4x4 reg_f;
    for (int i = 0; i < 16; ++i) {
        reg_f[i / 4][i % 4] = dl * (q[i] & mask) - ml;
    }
    reg = (type4x4)reg_f;
}

/*
 * Bit-identical twin of dequantize_q8_0 for the MPP staging loop: same
 * half(float(qs[i]) * d) per element, but the 16 consecutive int8 lanes are
 * fetched as eight aligned 16-bit loads instead of sixteen byte loads.
 * xb->qs is always 2-byte aligned (block_q8_0.d is a half).
 */
void dequantize_q8_0_pairs(device const block_q8_0 *xb, short il, thread half4x4 & reg) {
    device const ushort *qs16 = (device const ushort *)(xb->qs + 16*il);
    const float d = xb->d;

    float4x4 reg_f;

    FOR_UNROLL (short i = 0; i < 8; i++) {
        const ushort u = qs16[i];
        reg_f[i/2][(i%2)*2 + 0] = ((float)(int8_t)(u & 0xFF)) * d;
        reg_f[i/2][(i%2)*2 + 1] = ((float)(int8_t)(u >> 8)) * d;
    }

    reg = (half4x4) reg_f;
}

/* Materialize the same half-rounded Q8 weights used by tiled matmul once
 * per projection. Eight threads cover each block, four adjacent values each. */
kernel void kernel_q8_prefill_unpack(
        constant uint &n_blocks,
        device const block_q8_0 *src,
        device half4 *dst,
        uint gid [[thread_position_in_grid]]) {
    const uint block = gid / 8u;
    if (block >= n_blocks) return;
    const uint i = (gid % 8u) * 4u;
    const float d = (float)src[block].d;
    float4 values;
    for (uint j = 0; j < 4; j++) values[j] = (float)src[block].qs[i+j] * d;
    dst[gid] = half4(values);
}

template <typename type4>
void dequantize_q8_0_t4(device const block_q8_0 *xb, short il, thread type4 & reg) {
    device const int8_t * qs = ((device const int8_t *)xb->qs);
    const float d = xb->d;

    for (int i = 0; i < 4; i++) {
        reg[i] = (qs[4*(il%4) + i + 16*(il/4)] * d);
    }
}

template <typename type4>
void dequantize_dense_q4_0_t4(device const ds4_dense_block_q4_0 *xb, short il, thread type4 &reg) {
    const float d = (float)xb->d;
    const int base = 4 * (int)il;
    for (int i = 0; i < 4; i++) {
        const int k = base + i;
        /* ggml Q4_0: elems 0..15 = low nibbles of qs[0..15], 16..31 = high. */
        const uchar packed = xb->qs[(uint)(k & 15)];
        const uchar q = (k < 16) ? (packed & 0x0f) : (packed >> 4);
        reg[i] = d * ((float)q - 8.0f);
    }
}

template <typename type4>
void dequantize_dense_q4_K_t4(device const ds4_dense_block_q4_K *xb, short il, thread type4 &reg) {
    float4x4 tmp;
    dequantize_dense_q4_K(xb, il / 4, tmp);
    const short row = il & 3;
    for (int i = 0; i < 4; i++) {
        reg[i] = tmp[row][i];
    }
}

// DS4 small-batch mat-vec kernel used for 2..8 prompt tokens.
template<short r1ptg, typename q_t, short chpb, void (*deq_t4)(device const q_t *, short, thread float4 &) >
void kernel_mul_mv_ext_q4_f32_impl(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 4; // chunks per thread

    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%args.ne12;
    const int i13 = i1m/args.ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const q_t * xq = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;

    device const float4 * y4[r1ptg];

    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4 *) src1;
    }

    float sumf[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb; // current chunk index

    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lx[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            deq_t4(xq, cch, lx[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq  += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                sumf[ir1] += dot(lx[ch], y4[ir1][ch*nxpsg]);
            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4[ir1] += chpt*nxpsg;
        }
    }

    // reduce only the threads in each row
    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1], 16);
        }
        if (nxpsg >= 16) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  8);
        }
        if (nxpsg >= 8) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  4);
        }
        if (nxpsg >= 4) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  2);
        }
        if (nxpsg >= 2) {
            sumf[ir1] += simd_shuffle_down(sumf[ir1],  1);
        }
    }

    if (tx == 0) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;

            if (i01 < args.ne01) {
                dst_f32[i01] = sumf[ir1];
            }
        }
    }
}

// Small-batch prompt matvec for 2..5 tokens. It bridges decode-style matvec and
// full matmul when DS4 prefill chunks are too small to amortize matrix tiles.
template<short r1ptg, typename q_t, short epb, void (*deq_t4)(device const q_t *, short, thread float4 &)>
kernel void kernel_mul_mv_ext_q4_f32_disp(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q4_f32_impl<r1ptg, q_t, epb/4, deq_t4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_ext_q4_f32_disp<2, block_q8_0, 32, dequantize_q8_0_t4>) mul_mv_ext_q4_f32_t;

// Host-visible small-batch variants for r1=2..5 during tiny prompt/support
// paths.
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, float4,     4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, float4,     4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, float4,     4,  dequantize_f32_t4>;
template [[host_name("kernel_mul_mv_ext_f32_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, float4,     4,  dequantize_f32_t4>;

template<short r1ptg>
void kernel_mul_mv_ext_q8_0_pair_swiglu_f32_impl(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;

    const short chpt = 4;
    const short chpb = 8;
    const short nypsg = (32/nxpsg);

    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;

    const int i01 = tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;

    const int i12 = i1m%args.ne12;
    const int i13 = i1m/args.ne12;

    const uint64_t offset0 = i01*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;

    device const block_q8_0 * xq_gate =
        (i01 < args.ne01) ? (device const block_q8_0 *)(src0_gate + offset0) + tx/chpb
                          : (device const block_q8_0 *)src0_gate;
    device const block_q8_0 * xq_up =
        (i01 < args.ne01) ? (device const block_q8_0 *)(src0_up + offset0) + tx/chpb
                          : (device const block_q8_0 *)src0_up;

    device const float4 * y4[r1ptg];
    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4[ir1] = (i11 + ir1 < args.ne11)
            ? (device const float4 *)(src1 + offset1 + ir1*args.nb11) + tx
            : (device const float4 *)src1;
    }

    float sum_gate[r1ptg] = { [ 0 ... r1ptg - 1 ] = 0.0f };
    float sum_up[r1ptg]   = { [ 0 ... r1ptg - 1 ] = 0.0f };

    short cch = tx%chpb;
    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lg[chpt];
        float4 lu[chpt];

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
            dequantize_q8_0_t4(xq_gate, cch, lg[ch]);
            dequantize_q8_0_t4(xq_up,   cch, lu[ch]);

            cch += nxpsg;
            if (cch >= chpb) {
                xq_gate += cch/chpb;
                xq_up   += cch/chpb;
                cch %= chpb;
            }
        }

#pragma unroll(chpt)
        for (short ch = 0; ch < chpt; ++ch) {
#pragma unroll(r1ptg)
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                const float4 y = y4[ir1][ch*nxpsg];
                sum_gate[ir1] += dot(lg[ch], y);
                sum_up[ir1] += dot(lu[ch], y);
            }
        }

#pragma unroll(r1ptg)
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            y4[ir1] += chpt*nxpsg;
        }
    }

    for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
        if (nxpsg >= 32) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1], 16);
            sum_up[ir1]   += simd_shuffle_down(sum_up[ir1],   16);
        }
        if (nxpsg >= 16) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1],  8);
            sum_up[ir1]   += simd_shuffle_down(sum_up[ir1],    8);
        }
        if (nxpsg >= 8) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1],  4);
            sum_up[ir1]   += simd_shuffle_down(sum_up[ir1],    4);
        }
        if (nxpsg >= 4) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1],  2);
            sum_up[ir1]   += simd_shuffle_down(sum_up[ir1],    2);
        }
        if (nxpsg >= 2) {
            sum_gate[ir1] += simd_shuffle_down(sum_gate[ir1],  1);
            sum_up[ir1]   += simd_shuffle_down(sum_up[ir1],    1);
        }
    }

    if (tx == 0 && i01 < args.ne01) {
        for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
            const uint64_t dst_base =
                (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;
            device float * gate_f32 = (device float *)dst_gate + dst_base;
            device float * up_f32   = (device float *)dst_up   + dst_base;
            device float * mid_f32  = (device float *)dst_mid  + dst_base;

            const float gate = sum_gate[ir1];
            const float up = sum_up[ir1];
            gate_f32[i01] = gate;
            up_f32[i01] = up;

            float g = gate;
            float u = up;
            if (clamp_value > 1.0e-6f) {
                g = min(g, clamp_value);
                u = clamp(u, -clamp_value, clamp_value);
            }
            const float silu = g / (1.0f + exp(-g));
            mid_f32[i01] = silu * u;
        }
    }
}

template<short r1ptg>
kernel void kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0_gate,
        device const char * src0_up,
        device const char * src1,
        device       char * dst_gate,
        device       char * dst_up,
        device       char * dst_mid,
        constant     float &clamp_value,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_mul_mv_ext_q8_0_pair_swiglu_f32_impl<r1ptg>(
            args, src0_gate, src0_up, src1, dst_gate, dst_up, dst_mid, clamp_value,
            tgpig, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<2>) mul_mv_ext_q8_0_pair_swiglu_f32_t;

// Host-visible small-batch variants. DS4 currently needs F16 and Q8_0 weights
// for r1=2..5 during the prompt path.
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_2")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, half4,      4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_3")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, half4,      4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_4")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, half4,      4,  dequantize_f16_t4>;
template [[host_name("kernel_mul_mv_ext_f16_f32_r1_5")]]  kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, half4,      4,  dequantize_f16_t4>;

template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, block_q8_0, 32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, block_q8_0, 32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, block_q8_0, 32, dequantize_q8_0_t4>;
template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, block_q8_0, 32, dequantize_q8_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_1")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<1, ds4_dense_block_q4_0, 32,  dequantize_dense_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, ds4_dense_block_q4_0, 32,  dequantize_dense_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, ds4_dense_block_q4_0, 32,  dequantize_dense_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, ds4_dense_block_q4_0, 32,  dequantize_dense_q4_0_t4>;
template [[host_name("kernel_mul_mv_ext_q4_0_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, ds4_dense_block_q4_0, 32,  dequantize_dense_q4_0_t4>;

template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_1")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<1, ds4_dense_block_q4_K, 256, dequantize_dense_q4_K_t4>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_2")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<2, ds4_dense_block_q4_K, 256, dequantize_dense_q4_K_t4>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_3")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<3, ds4_dense_block_q4_K, 256, dequantize_dense_q4_K_t4>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_4")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<4, ds4_dense_block_q4_K, 256, dequantize_dense_q4_K_t4>;
template [[host_name("kernel_mul_mv_ext_q4_K_f32_r1_5")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<5, ds4_dense_block_q4_K, 256, dequantize_dense_q4_K_t4>;

template [[host_name("kernel_mul_mv_ext_q8_0_pair_swiglu_f32_r1_2")]] kernel mul_mv_ext_q8_0_pair_swiglu_f32_t kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<2>;
template [[host_name("kernel_mul_mv_ext_q8_0_pair_swiglu_f32_r1_3")]] kernel mul_mv_ext_q8_0_pair_swiglu_f32_t kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<3>;
template [[host_name("kernel_mul_mv_ext_q8_0_pair_swiglu_f32_r1_4")]] kernel mul_mv_ext_q8_0_pair_swiglu_f32_t kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<4>;
template [[host_name("kernel_mul_mv_ext_q8_0_pair_swiglu_f32_r1_5")]] kernel mul_mv_ext_q8_0_pair_swiglu_f32_t kernel_mul_mv_ext_q8_0_pair_swiglu_f32_disp<5>;

constant bool FC_mul_mm_bc_inp [[function_constant(FC_MUL_MM + 0)]];
constant bool FC_mul_mm_bc_out [[function_constant(FC_MUL_MM + 1)]];

#ifdef DS4_METAL_HAS_TENSOR
// Retained Metal4/TensorOps dense prefill kernel.  The legacy MPP prototype
// staged both operands in threadgroup memory; this version stages only the
// model weight tile and lets MPP read the dense RHS activation matrix directly
// from device memory.  That direct-RHS shape was the clear win for DS4's large
// aligned F16/Q8_0 prompt matmuls.  The host selects the widest token tile that
// evenly divides the batch, with 128-token tiles retained after the 64-token
// retest was neutral or slower.
//
// The host dispatch guarantees M % NR0 == 0 and K % NK == 0, so the dequant
// stage does no bounds work.  The weight tile is double-buffered: the next
// k-step's dequant overlaps the current cooperative matmul, so the k-loop
// needs one threadgroup barrier per step instead of two.
template<
    short NR1,
    typename SA, typename SA_4x4, typename block_q, short nl,
    void (*dequantize_func)(device const block_q *, short, thread SA_4x4 &),
    typename T0, typename T0_4x4, typename T1>
kernel void kernel_mul_mm_mpp_direct_rhs(
        constant ds4_metal_args_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    (void) sgitg;

    constexpr int NR0 = 64;
    constexpr int NK  = 32;
    constexpr int NL  = NK/16;
    constexpr int NUM_THREADS = 128;

    const int K = args.ne00;
    const int M = args.ne0;
    const int N = args.ne1;
    const int im = tgpig.z;
    const int i12 = im%args.ne12;
    const int i13 = im/args.ne12;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    const uint64_t offset0 = (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

    threadgroup SA *sa = (threadgroup SA *)shmem;
    auto tA0 = tensor(sa,          dextents<int32_t, 2>(NK, NR0));
    auto tA1 = tensor(sa + NR0*NK, dextents<int32_t, 2>(NK, NR0));

    device T1 *ptrB = (device T1 *)(srcB + args.nb12*i12 + args.nb13*i13);
    const int strideB = args.nb11/sizeof(T1);
    auto tB = tensor(ptrB, dextents<int32_t, 2>(K, N), array<int, 2>({1, strideB}));

    matmul2d<
        matmul2d_descriptor(NR1, NR0, NK, false, true, true,
            matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

    auto cT = mm.template get_destination_cooperative_tensor<decltype(tB), decltype(tA0), float>();

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            cT[i] = 0.0f;
        }
    }

    // NR0*NL/NUM_THREADS 16-value weight chunks per thread (1 at NR0=64).
    auto stage_tile = [&](const int loop_k, threadgroup SA *buf) {
        FOR_UNROLL (int work = tiitg; work < NR0*NL; work += NUM_THREADS) {
            const int row = work / NL;
            const int k_chunk = work % NL;
            const int k_pos = loop_k + k_chunk*16;
            const short k_base = k_chunk*16;
            if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
                device const T0 *row_ptr_f =
                    (device const T0 *)(srcA + args.nb01*(r0 + row) + offset0);
                FOR_UNROLL (short i = 0; i < 16; i++) {
                    buf[row*NK + k_base + i] = (SA)row_ptr_f[k_pos + i];
                }
            } else {
                device const block_q *row_ptr =
                    (device const block_q *)(srcA + args.nb01*(r0 + row) + offset0);
                SA_4x4 temp_a;
                dequantize_func(row_ptr + k_pos/(16*nl), (k_pos/16)%nl, temp_a);
                typedef vec<SA, 4> SA4;
                threadgroup SA4 *dst4 = (threadgroup SA4 *)(buf + row*NK + k_base);
                dst4[0] = temp_a[0];
                dst4[1] = temp_a[1];
                dst4[2] = temp_a[2];
                dst4[3] = temp_a[3];
            }
        }
    };

    stage_tile(0, sa);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint buf_sel = 0;
    for (int loop_k = 0; loop_k < K; loop_k += NK) {
        auto mA = (buf_sel ? tA1 : tA0).slice(0, 0);
        auto mB = tB.slice(loop_k, r1);
        mm.run(mB, mA, cT);

        const int next_k = loop_k + NK;
        if (next_k < K) {
            buf_sel ^= 1u;
            stage_tile(next_k, buf_sel ? sa + NR0*NK : sa);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *dst_batch = (device float *)dst + im*N*M;
    auto tD = tensor(dst_batch, dextents<int32_t, 2>(M, N), array<int, 2>({1, M}));
    auto mD = tD.slice(r0, r1);
    cT.store(mD);
}

typedef decltype(kernel_mul_mm_mpp_direct_rhs<32, half, half4x4, float4x4, 1, dequantize_f32, float, float4x4, float>) mul_mm_mpp_direct_rhs_t;

template [[host_name("kernel_mul_mm_f16_f32_mpp_direct_rhs")]]  kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<32, half, half4x4, half4x4, 1, dequantize_f16,  half,  half4x4,  float>;
template [[host_name("kernel_mul_mm_f16_f32_mpp_direct_rhs_n64")]]  kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<64, half, half4x4, half4x4, 1, dequantize_f16,  half,  half4x4,  float>;
template [[host_name("kernel_mul_mm_f16_f32_mpp_direct_rhs_n128")]]  kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<128, half, half4x4, half4x4, 1, dequantize_f16,  half,  half4x4,  float>;
template [[host_name("kernel_mul_mm_q4_0_f32_nax_direct_rhs")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<32, half, half4x4, ds4_dense_block_q4_0, 2, dequantize_dense_q4_0, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q4_0_f32_nax_direct_rhs_n64")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<64, half, half4x4, ds4_dense_block_q4_0, 2, dequantize_dense_q4_0, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q4_0_f32_nax_direct_rhs_n128")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<128, half, half4x4, ds4_dense_block_q4_0, 2, dequantize_dense_q4_0, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q4_K_f32_nax_direct_rhs")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<32, half, half4x4, ds4_dense_block_q4_K, 16, dequantize_dense_q4_K, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q4_K_f32_nax_direct_rhs_n64")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<64, half, half4x4, ds4_dense_block_q4_K, 16, dequantize_dense_q4_K, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q4_K_f32_nax_direct_rhs_n128")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<128, half, half4x4, ds4_dense_block_q4_K, 16, dequantize_dense_q4_K, float, float4x4, float>;

template [[host_name("kernel_mul_mm_q8_0_f32_nax_direct_rhs")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<32, half, half4x4, block_q8_0, 2, dequantize_q8_0_pairs, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q8_0_f32_nax_direct_rhs_n64")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<64, half, half4x4, block_q8_0, 2, dequantize_q8_0_pairs, float, float4x4, float>;
template [[host_name("kernel_mul_mm_q8_0_f32_nax_direct_rhs_n128")]] kernel mul_mm_mpp_direct_rhs_t kernel_mul_mm_mpp_direct_rhs<128, half, half4x4, block_q8_0, 2, dequantize_q8_0_pairs, float, float4x4, float>;
#endif

// Tiled matrix-matrix kernel used for prompt batches larger than 8. DS4 uses
// this to turn prefill into large simdgroup matrix operations; each block_q
// contains 16*nl weights.
template<typename S0, typename S0_4x4, typename S0_8x8, typename S1, typename S1_2x4, typename S1_8x8, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &), typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm(
        constant ds4_metal_args_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + 64u*32u*sizeof(S0));

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    const int im = tgpig.z;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    // if this block is of 64x32 shape or smaller
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1; // 0 .. 31

    const short il0 = (tiitg % NL0);

    short il = il0;

    const int i12 = im%args.ne12;
    const int i13 = im/args.ne12;

    const uint64_t offset0 = (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const short    offset1 = il0/nl;

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    const short iy = 8*(tiitg % NL1);

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*(r1 + lr1)
        + args.nb10*iy);

    S0_8x8 ma[4];
    S1_8x8 mb[2];

    simdgroup_float8x8 mc[8];

    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? *((device T0 *) x + i) : 0;
            }
        } else {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                // Pointer-form store avoids a slower address-lowering path in
                // current Apple Metal compilers for this dequantized tile write.
                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;

                const short ib = 4*sx + sy;

                *(sb + 64*ib + 8*ly + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

            const short ly = (tiitg/NL1)%8;

            const short ib = 4*sx + sy;

            *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // load matrices from threadgroup memory and conduct outer products
        threadgroup const S0 * lsma = (sa + 4*64*(sgitg%2));
        threadgroup const S1 * lsmb = (sb + 2*64*(sgitg/2));

        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 8; i++){
                simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            }

            lsma += 8*64;
            lsmb += 4*64;
        }
    }

    if (!FC_mul_mm_bc_out || (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1)) {
        // if no bounds checks on the output are needed, we can directly write to device memory
        device float * C = (device float *) dst +
            (r0 + 32*(sgitg &  1)) + \
            (r1 + 16*(sgitg >> 1)) * args.ne0 + im*args.ne1*args.ne0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + 8*args.ne0*(i/4), args.ne0, 0, false);
        }
    } else {
        // block is smaller than 64x32, we should avoid writing data outside of the matrix
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg == 0) {
            for (int j = tiitg; j < nr1; j += NR1) {
                device float  * D  = (device float  *) dst + r0 + (r1 + j)*args.ne0 + im*args.ne1*args.ne0;
                device float4 * D4 = (device float4 *) D;

                threadgroup float  * C  = temp_str + (j*NR0);
                threadgroup float4 * C4 = (threadgroup float4 *) C;

                int i = 0;
                for (; i < nr0/4; i++) {
                    *(D4 + i) = *(C4 + i);
                }

                i *= 4;
                for (; i < nr0; i++) {
                    *(D + i) = *(C + i);
                }
            }
        }
    }
}

// Legacy F16-weight/F32-RHS prefill matmul with a per-row RMS scale applied at
// the existing F32-to-F16 RHS staging boundary.  The tile layout, half inputs,
// float accumulators, and output path intentionally mirror kernel_mul_mm so the
// only arithmetic change versus materializing RMSNorm first is where x*scale is
// rounded from F32 to F16.
kernel void kernel_mul_mm_f16_f32_scaled(
        constant ds4_metal_args_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const float * scales,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    threadgroup half * sa = (threadgroup half *)(shmem);
    threadgroup half * sb = (threadgroup half *)(shmem + 4096);

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    const int im = tgpig.z;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    // if this block is of 64x32 shape or smaller
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1; // 0 .. 31

    const short il0 = (tiitg % NL0);

    short il = il0;

    const int i12 = im%args.ne12;
    const int i13 = im/args.ne12;

    const uint64_t offset0 = (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
    const short    offset1 = il0;

    device const half4x4 * x = (device const half4x4 *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    const short iy = 8*(tiitg % NL1);

    device const float * y = (device const float *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*(r1 + lr1)
        + args.nb10*iy);
    const float row_scale = scales[r1 + lr1];

    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];

    simdgroup_float8x8 mc[8];

    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        // load data and store to threadgroup memory
        if (FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? *((device half *) x + i) : 0;
            }
        } else {
            half4x4 temp_a;
            dequantize_f16(x, il, temp_a);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                // Pointer-form store matches the legacy F16 tile layout.
                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;

                const short ib = 4*sx + sy;
                const float scaled = loop_k + iy + i < args.ne00 ? y[i] * row_scale : 0.0f;

                *(sb + 64*ib + 8*ly + lx) = (half)scaled;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

            const short ly = (tiitg/NL1)%8;

            const short ib = 4*sx + sy;

            const float2x4 raw = *((device const float2x4 *) y);
            float2x4 scaled;
            scaled[0] = raw[0] * row_scale;
            scaled[1] = raw[1] * row_scale;
            *(threadgroup half2x4 *)(sb + 64*ib + 8*ly) = (half2x4)scaled;
        }

        il = (il + 2 < 1) ? il + 2 : il % 2;
        x  = (il < 2) ? x + 2 : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // load matrices from threadgroup memory and conduct outer products
        threadgroup const half * lsma = (sa + 4*64*(sgitg%2));
        threadgroup const half * lsmb = (sb + 2*64*(sgitg/2));

        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 8; i++){
                simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            }

            lsma += 8*64;
            lsmb += 4*64;
        }
    }

    if (!FC_mul_mm_bc_out || (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1)) {
        // if no bounds checks on the output are needed, we can directly write to device memory
        device float * C = (device float *) dst +
            (r0 + 32*(sgitg &  1)) + \
            (r1 + 16*(sgitg >> 1)) * args.ne0 + im*args.ne1*args.ne0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + 8*args.ne0*(i/4), args.ne0, 0, false);
        }
    } else {
        // block is smaller than 64x32, we should avoid writing data outside of the matrix
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg == 0) {
            for (int j = tiitg; j < nr1; j += NR1) {
                device float  * D  = (device float  *) dst + r0 + (r1 + j)*args.ne0 + im*args.ne1*args.ne0;
                device float4 * D4 = (device float4 *) D;

                threadgroup float  * C  = temp_str + (j*NR0);
                threadgroup float4 * C4 = (threadgroup float4 *) C;

                int i = 0;
                for (; i < nr0/4; i++) {
                    *(D4 + i) = *(C4 + i);
                }

                i *= 4;
                for (; i < nr0; i++) {
                    *(D + i) = *(C + i);
                }
            }
        }
    }
}

typedef decltype(kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>) mul_mm_t;

// Dense prefill variants, including a full-F32 router without half conversion.
template [[host_name("kernel_mul_mm_f32_f32_full")]] kernel mul_mm_t kernel_mul_mm<float, float4x4, simdgroup_float8x8, float, float2x4, simdgroup_float8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>;
template [[host_name("kernel_mul_mm_f16_f32")]]  kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, half4x4, 1, dequantize_f16,  half,  half4x4,  float, float2x4>;

template [[host_name("kernel_mul_mm_f16_f32_exact")]] kernel mul_mm_t kernel_mul_mm<float, float4x4, simdgroup_float8x8, float, float2x4, simdgroup_float8x8, half4x4, 1, dequantize_f16, half, half4x4, float, float2x4>;
template [[host_name("kernel_mul_mm_q8_0_f32")]] kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, block_q8_0, 2, dequantize_q8_0, float, float4x4, float, float2x4>;

template [[host_name("kernel_mul_mm_q8_0_f32_exact")]] kernel mul_mm_t kernel_mul_mm<float, float4x4, simdgroup_float8x8, float, float2x4, simdgroup_float8x8, block_q8_0, 2, dequantize_q8_0, float, float4x4, float, float2x4>;
template [[host_name("kernel_mul_mm_q4_0_f32")]] kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, ds4_dense_block_q4_0, 2, dequantize_dense_q4_0, float, float4x4, float, float2x4>;
template [[host_name("kernel_mul_mm_q4_K_f32")]] kernel mul_mm_t kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, ds4_dense_block_q4_K, 16, dequantize_dense_q4_K, float, float4x4, float, float2x4>;

template<typename T0, typename T04, short NR0, short NTOK>
void kernel_llms_mul_mv_t4_impl(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NB  = 32;
    constexpr short NF  = 16;
    constexpr short NF4 = NF/4;
    const int nb = args.ne00/NB;
    const int r0 = tgpig.x*NR0;
    const int t0 = tgpig.y*NTOK;
    const int im = tgpig.z;
    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;
    device const T0  * ax [NR0];
    device const T04 * ax4[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
        ax [row] = (device const T0  *) ((device char *) src0 + offset0);
        ax4[row] = (device const T04 *) ((device char *) src0 + offset0);
    }
    float sumf[NTOK][NR0];
    FOR_UNROLL (short t = 0; t < NTOK; ++t) FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[t][row] = 0.f;
    const short ix = tiisg/(NW/NF);
    const short il = tiisg%(NW/NF);
    const int ib0 = sgitg*NF + ix;
    device const float  * y [NTOK];
    device const float4 * yb4[NTOK];
    FOR_UNROLL (short t = 0; t < NTOK; ++t) {
        const uint64_t offset1 = (uint64_t)(t0 + t)*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;
        y[t] = (device const float *) (src1 + offset1);
        yb4[t] = (device const float4 *) (src1 + offset1) + (ib0*NB + il*NF)/4;
    }
    for (int ib = ib0; ib < nb; ib += NSG*NF) {
        float4 yl4[NTOK][NF4];
        FOR_UNROLL (short t = 0; t < NTOK; ++t) FOR_UNROLL (short i = 0; i < NF4; ++i) yl4[t][i] = yb4[t][i];
        for (short row = 0; row < NR0; row++) {
            device const T04 * xb4 = ax4[row] + (ib*NB + il*NF)/4;
            T04 w[NF4];
            FOR_UNROLL (short i = 0; i < NF4; ++i) w[i] = xb4[i];
            FOR_UNROLL (short t = 0; t < NTOK; ++t) {
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NF4; ++i) {
                    sumq += dot(float4(w[i]), float4(yl4[t][i]));
                }
                sumf[t][row] += sumq;
            }
        }
        FOR_UNROLL (short t = 0; t < NTOK; ++t) yb4[t] += NSG*NF*NW/4;
    }
    for (int i = nb*NB + sgitg*NW + tiisg; i < args.ne00; i += NW*NSG) {
        for (short row = 0; row < NR0; row++) {
            FOR_UNROLL (short t = 0; t < NTOK; ++t) sumf[t][row] += ax[row][i] * y[t][i];
        }
    }
    FOR_UNROLL (short t = 0; t < NTOK; ++t) {
        device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)(t0 + t)*args.ne0;
        helper_mv_reduce_and_write<NR0>(dst_f32, sumf[t], r0, args.ne01, tiisg, sgitg, shmem + (uint)t*NR0*NW*sizeof(float));
    }
}

template<typename T0, typename T04>
kernel void kernel_llms_mul_mv_t4(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    switch (args.nr0) {
        case 1: kernel_llms_mul_mv_t4_impl<T0, T04, 1, 4>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 2: kernel_llms_mul_mv_t4_impl<T0, T04, 2, 4>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
        case 4: kernel_llms_mul_mv_t4_impl<T0, T04, 4, 4>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); break;
    };
}
typedef decltype(kernel_llms_mul_mv_t4<half, half4>) llms_mul_mv_t4;
template [[host_name("kernel_llms_mul_mv_f16_f32_4_t4")]] kernel llms_mul_mv_t4 kernel_llms_mul_mv_t4<half,  half4>;
template [[host_name("kernel_llms_mul_mv_f32_f32_4_t4")]] kernel llms_mul_mv_t4 kernel_llms_mul_mv_t4<float, float4>;

template [[host_name("kernel_mul_mv_ext_q8_0_f32_r1_8")]] kernel mul_mv_ext_q4_f32_t kernel_mul_mv_ext_q4_f32_disp<8, block_q8_0, 32, dequantize_q8_0_t4>;

template<short r1ptg, short RPT, typename q_t, short chpb, void (*deq_t4)(device const q_t *, short, thread float4 &) >
void kernel_llms_mul_mv_ext_rpt_impl(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG   = FC_mul_mv_nsg;
    const short nxpsg = FC_mul_mv_nxpsg;
    const short chpt = 4;
    const short nypsg = (32/nxpsg);
    const short tx = tiisg%nxpsg;
    const short ty = tiisg/nxpsg;
    const int i01_0 = (tgpig.x*(nypsg*NSG) + nypsg*sgitg + ty)*RPT;
    const int i11 = tgpig.y*r1ptg;
    const int i1m = tgpig.z;
    const int i12 = i1m%args.ne12;
    const int i13 = i1m/args.ne12;
    const uint64_t offset1 = i11*args.nb11 + (i12        )*args.nb12 + (i13        )*args.nb13;
    device const q_t * xq[RPT];
    for (short r = 0; r < RPT; ++r) {
        const int i01 = i01_0 + r;
        const uint64_t offset0 = i01*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;
        xq[r] = (i01 < args.ne01) ? (device const q_t *) (src0 + offset0) + tx/chpb : (device const q_t *) src0;
    }
    device const float4 * y4[r1ptg];
    for (int ir1 = 0; ir1 < r1ptg; ++ir1) {
        y4[ir1] = (i11 + ir1 < args.ne11) ? (device const float4 *) (src1 + offset1 + ir1*args.nb11) + tx : (device const float4 *) src1;
    }
    float sumf[RPT][r1ptg];
    for (short r = 0; r < RPT; ++r) for (short ir1 = 0; ir1 < r1ptg; ++ir1) sumf[r][ir1] = 0.0f;
    short cch = tx%chpb;
    for (int ich = tx; 4*ich < args.ne00; ich += chpt*nxpsg) {
        float4 lx[RPT][chpt];
        short c = cch;
        for (short r = 0; r < RPT; ++r) {
            c = cch;
            for (short ch = 0; ch < chpt; ++ch) {
                deq_t4(xq[r], c, lx[r][ch]);
                c += nxpsg;
                if (c >= chpb) { xq[r] += c/chpb; c %= chpb; }
            }
        }
        cch = c;
        for (short ch = 0; ch < chpt; ++ch) {
            for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
                const float4 yv = y4[ir1][ch*nxpsg];
                for (short r = 0; r < RPT; ++r) sumf[r][ir1] += dot(lx[r][ch], yv);
            }
        }
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) y4[ir1] += chpt*nxpsg;
    }
    for (short r = 0; r < RPT; ++r) {
        for (short ir1 = 0; ir1 < r1ptg; ++ir1) {
            if (nxpsg >= 32) sumf[r][ir1] += simd_shuffle_down(sumf[r][ir1], 16);
            if (nxpsg >= 16) sumf[r][ir1] += simd_shuffle_down(sumf[r][ir1],  8);
            if (nxpsg >=  8) sumf[r][ir1] += simd_shuffle_down(sumf[r][ir1],  4);
            if (nxpsg >=  4) sumf[r][ir1] += simd_shuffle_down(sumf[r][ir1],  2);
            if (nxpsg >=  2) sumf[r][ir1] += simd_shuffle_down(sumf[r][ir1],  1);
        }
    }
    if (tx == 0) {
        for (short r = 0; r < RPT; ++r) {
            const int i01 = i01_0 + r;
            for (short ir1 = 0; ir1 < r1ptg && i11 + ir1 < args.ne11; ++ir1) {
                device float * dst_f32 = (device float *) dst + (uint64_t)i1m*args.ne0*args.ne1 + (uint64_t)(i11 + ir1)*args.ne0;
                if (i01 < args.ne01) dst_f32[i01] = sumf[r][ir1];
            }
        }
    }
}
template<short r1ptg, short RPT, typename q_t, short epb, void (*deq_t4)(device const q_t *, short, thread float4 &)>
kernel void kernel_llms_mul_mv_ext_rpt_disp(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_llms_mul_mv_ext_rpt_impl<r1ptg, RPT, q_t, epb/4, deq_t4>(args, src0, src1, dst, tgpig, tiisg, sgitg);
}
typedef decltype(kernel_llms_mul_mv_ext_rpt_disp<4, 2, block_q8_0, 32, dequantize_q8_0_t4>) llms_mul_mv_ext_rpt_t;
template [[host_name("kernel_llms_mul_mv_ext_q8_0_f32_r1_4_rpt2")]] kernel llms_mul_mv_ext_rpt_t kernel_llms_mul_mv_ext_rpt_disp<4, 2, block_q8_0, 32, dequantize_q8_0_t4>;
template [[host_name("kernel_llms_mul_mv_ext_q8_0_f32_r1_4_rpt4")]] kernel llms_mul_mv_ext_rpt_t kernel_llms_mul_mv_ext_rpt_disp<4, 4, block_q8_0, 32, dequantize_q8_0_t4>;
template [[host_name("kernel_llms_mul_mv_ext_q8_0_f32_r1_8_rpt2")]] kernel llms_mul_mv_ext_rpt_t kernel_llms_mul_mv_ext_rpt_disp<8, 2, block_q8_0, 32, dequantize_q8_0_t4>;
template [[host_name("kernel_llms_mul_mv_ext_q8_0_f32_r1_8_rpt4")]] kernel llms_mul_mv_ext_rpt_t kernel_llms_mul_mv_ext_rpt_disp<8, 4, block_q8_0, 32, dequantize_q8_0_t4>;

template<short NR0, short NTOK>
void kernel_llms_mul_mv_q8_mt_impl(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;
    const int nb = args.ne00/QK8_0;
    const int r0 = tgpig.x*NR0;
    const int t0 = tgpig.y*NTOK;
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int rr = (r0 + row < args.ne01) ? (r0 + row) : (args.ne01 - 1);
        ax[row] = (device const block_q8_0 *)(src0 + (uint64_t)rr*args.nb01);
    }
    float sumf[NTOK][NR0];
    FOR_UNROLL (short t = 0; t < NTOK; ++t) { FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[t][row] = 0.f; }
    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);
    const int ib0 = sgitg*NQ + ix;
    device const float * yb[NTOK];
    FOR_UNROLL (short t = 0; t < NTOK; ++t) {
        const int tt = (t0 + t < args.ne11) ? (t0 + t) : (args.ne11 - 1);
        yb[t] = (device const float *)(src1 + (uint64_t)tt*args.nb11) + ib0*QK8_0 + il*NQ;
    }
    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        float yl[NTOK][NQ];
        FOR_UNROLL (short t = 0; t < NTOK; ++t) { FOR_UNROLL (short i = 0; i < NQ; ++i) yl[t][i] = yb[t][i]; }
        FOR_UNROLL (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;
            const float d = ax[row][ib].d;
            float w[NQ];
            FOR_UNROLL (short i = 0; i < NQ; ++i) w[i] = qs[i];
            FOR_UNROLL (short t = 0; t < NTOK; ++t) {
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NQ; ++i) sumq += w[i] * yl[t][i];
                sumf[t][row] += sumq*d;
            }
        }
        FOR_UNROLL (short t = 0; t < NTOK; ++t) yb[t] += NSG*NQ*QK8_0;
    }
    FOR_UNROLL (short t = 0; t < NTOK; ++t) {
        if (t0 + t < args.ne11) {
            device float * dst_f32 = (device float *) dst + (uint64_t)(t0 + t)*args.ne0;
            helper_mv_reduce_and_write<NR0>(dst_f32, sumf[t], r0, args.ne01, tiisg, sgitg, shmem + (uint)t*NR0*NW*sizeof(float));
        }
    }
}
template<short NR0, short NTOK>
kernel void kernel_llms_mul_mv_q8_mt(
        constant ds4_metal_args_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    kernel_llms_mul_mv_q8_mt_impl<NR0, NTOK>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}
typedef decltype(kernel_llms_mul_mv_q8_mt<4, 4>) llms_mul_mv_q8_mt_t;
template [[host_name("kernel_llms_mul_mv_q8_0_f32_mt_r4_t4")]] kernel llms_mul_mv_q8_mt_t kernel_llms_mul_mv_q8_mt<4, 4>;
template [[host_name("kernel_llms_mul_mv_q8_0_f32_mt_r8_t4")]] kernel llms_mul_mv_q8_mt_t kernel_llms_mul_mv_q8_mt<8, 4>;
template [[host_name("kernel_llms_mul_mv_q8_0_f32_mt_r4_t8")]] kernel llms_mul_mv_q8_mt_t kernel_llms_mul_mv_q8_mt<4, 8>;
template [[host_name("kernel_llms_mul_mv_q8_0_f32_mt_r8_t8")]] kernel llms_mul_mv_q8_mt_t kernel_llms_mul_mv_q8_mt<8, 8>;
template [[host_name("kernel_llms_mul_mv_q8_0_f32_mt_r2_t8")]] kernel llms_mul_mv_q8_mt_t kernel_llms_mul_mv_q8_mt<2, 8>;

kernel void kernel_llms_sum_slices(device const float * p [[buffer(0)]], device float * dst [[buffer(1)]], constant uint & n [[buffer(2)]],
                                   constant uint & slices [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    float acc = p[gid];
    for (uint s = 1; s < slices; s++) acc += p[s * n + gid];
    dst[gid] = acc;
}

template<short NSG, bool KSPLIT>
void kernel_llms_mul_mv_q8_sgm8_impl(constant ds4_metal_args_mul_mv_ext & args, device const char * src0, device const char * src1, device char * dst,
                    threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const int nb = args.ne00 / 32;
    const int r0 = KSPLIT ? tgpig.x * 8 : (tgpig.x * NSG + sgitg) * 8;
    threadgroup float * As = (threadgroup float *)shmem + sgitg * 128;
    threadgroup float * Bs = (threadgroup float *)shmem + NSG * 128 + sgitg * 128;
    threadgroup float * Cs = (threadgroup float *)shmem + 2 * NSG * 128;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8>(0.f);
    const short lr = tiisg / 4, lq = tiisg % 4;
    const int rr = (r0 + lr < args.ne01) ? (r0 + lr) : (args.ne01 - 1);
    device const char * xrow = src0 + (uint64_t)rr * args.nb01;
    device const float4 * yt = (device const float4 *)(src1 + (uint64_t)lr * args.nb11) + lq;
    threadgroup float4 * as4 = (threadgroup float4 *)(As + lr * 16 + lq * 4);
    threadgroup float * bs = Bs + (lq * 4) * 8 + lr;
    const int ib0 = KSPLIT ? sgitg : 0, ibs = KSPLIT ? NSG : 1;
    for (int ib = ib0; ib < nb; ib += ibs) {
        device const char * b = xrow + (uint64_t)ib * 34u;
        const float d = (float)*(device const half *)b;
        FOR_UNROLL (short h = 0; h < 2; h++) {
            const packed_char4 q = *(device const packed_char4 *)(b + 2 + h * 16 + lq * 4);
            as4[0] = float4(q) * d;
            const float4 x = yt[ib * 8 + h * 4];
            bs[0] = x.x; bs[8] = x.y; bs[16] = x.z; bs[24] = x.w;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            FOR_UNROLL (short kt = 0; kt < 2; kt++) {
                simdgroup_float8x8 A, B;
                simdgroup_load(A, As + kt * 8, 16);
                simdgroup_load(B, Bs + kt * 64, 8);
                simdgroup_multiply_accumulate(C, A, B, C);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    simdgroup_store(C, Cs + sgitg * 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (KSPLIT) {
        if (sgitg == 0) {
            for (short e = tiisg; e < 64; e += 32) {
                float acc = Cs[e];
                for (short s = 1; s < NSG; s++) acc += Cs[s * 64 + e];
                const short row = e / 8, tok = e % 8;
                if (r0 + row < args.ne01) ((device float *)dst)[(uint64_t)tok * args.ne0 + r0 + row] = acc;
            }
        }
    } else {
        for (short e = tiisg; e < 64; e += 32) {
            const short row = e / 8, tok = e % 8;
            if (r0 + row < args.ne01) ((device float *)dst)[(uint64_t)tok * args.ne0 + r0 + row] = Cs[sgitg * 64 + e];
        }
    }
}
#define LLMS_SGM8(NAME, NSG, KSPLIT) \
kernel void NAME(constant ds4_metal_args_mul_mv_ext & args, device const char * src0, device const char * src1, device char * dst, \
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    kernel_llms_mul_mv_q8_sgm8_impl<NSG, KSPLIT>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_SGM8(kernel_llms_mul_mv_q8_0_f32_sgm8k_s4, 4, true)
LLMS_SGM8(kernel_llms_mul_mv_q8_0_f32_sgm8k_s8, 8, true)
LLMS_SGM8(kernel_llms_mul_mv_q8_0_f32_sgm8r_s4, 4, false)
LLMS_SGM8(kernel_llms_mul_mv_q8_0_f32_sgm8r_s8, 8, false)

template<short NSG, bool KSPLIT>
void kernel_llms_mul_mv_q8_sgm32_impl(constant ds4_metal_args_mul_mv_ext & args, device const char * src0, device const char * src1, device char * dst,
                    threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const int nb = args.ne00 / 32;
    const int r0 = KSPLIT ? tgpig.x * 8 : (tgpig.x * NSG + sgitg) * 8;
    threadgroup float * As = (threadgroup float *)shmem + sgitg * 256;
    threadgroup float * Bs = (threadgroup float *)shmem + NSG * 256 + sgitg * 256;
    threadgroup float * Cs = (threadgroup float *)shmem + 2 * NSG * 256;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8>(0.f);
    const short lr = tiisg / 4, lq = tiisg % 4;
    const int rr = (r0 + lr < args.ne01) ? (r0 + lr) : (args.ne01 - 1);
    device const char * xrow = src0 + (uint64_t)rr * args.nb01;
    device const float4 * yt = (device const float4 *)(src1 + (uint64_t)lr * args.nb11) + lq * 2;
    threadgroup float4 * as4 = (threadgroup float4 *)(As + lr * 32 + lq * 8);
    threadgroup float * bs = Bs + (lq * 8) * 8 + lr;
    const int ib0 = KSPLIT ? sgitg : 0, ibs = KSPLIT ? NSG : 1;
    for (int ib = ib0; ib < nb; ib += ibs) {
        device const char * b = xrow + (uint64_t)ib * 34u;
        const float d = (float)*(device const half *)b;
        device const packed_char4 * q4 = (device const packed_char4 *)(b + 2 + lq * 8);
        const packed_char4 q0 = q4[0], q1 = q4[1];
        as4[0] = float4(q0) * d; as4[1] = float4(q1) * d;
        const float4 x0 = yt[ib * 8], x1 = yt[ib * 8 + 1];
        bs[0] = x0.x; bs[8] = x0.y; bs[16] = x0.z; bs[24] = x0.w; bs[32] = x1.x; bs[40] = x1.y; bs[48] = x1.z; bs[56] = x1.w;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short kt = 0; kt < 4; kt++) {
            simdgroup_float8x8 A, B;
            simdgroup_load(A, As + kt * 8, 32);
            simdgroup_load(B, Bs + kt * 64, 8);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(C, Cs + sgitg * 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (KSPLIT) {
        if (sgitg == 0) {
            for (short e = tiisg; e < 64; e += 32) {
                float acc = Cs[e];
                for (short s = 1; s < NSG; s++) acc += Cs[s * 64 + e];
                const short row = e / 8, tok = e % 8;
                if (r0 + row < args.ne01) ((device float *)dst)[(uint64_t)tok * args.ne0 + r0 + row] = acc;
            }
        }
    } else {
        for (short e = tiisg; e < 64; e += 32) {
            const short row = e / 8, tok = e % 8;
            if (r0 + row < args.ne01) ((device float *)dst)[(uint64_t)tok * args.ne0 + r0 + row] = Cs[sgitg * 64 + e];
        }
    }
}
#define LLMS_SGM32(NAME, NSG, KSPLIT) \
kernel void NAME(constant ds4_metal_args_mul_mv_ext & args, device const char * src0, device const char * src1, device char * dst, \
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    kernel_llms_mul_mv_q8_sgm32_impl<NSG, KSPLIT>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_SGM32(kernel_llms_mul_mv_q8_0_f32_sgm32k_s2, 2, true)
LLMS_SGM32(kernel_llms_mul_mv_q8_0_f32_sgm32k_s4, 4, true)
LLMS_SGM32(kernel_llms_mul_mv_q8_0_f32_sgm32k_s8, 8, true)
LLMS_SGM32(kernel_llms_mul_mv_q8_0_f32_sgm32r_s4, 4, false)
LLMS_SGM32(kernel_llms_mul_mv_q8_0_f32_sgm32r_s8, 8, false)

template<short NSG>
void kernel_llms_mul_mv_q8_sgm32_16_impl(constant ds4_metal_args_mul_mv_ext & args, device const char * src0, device const char * src1, device char * dst,
                                         threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const int nb = args.ne00 / 32;
    const int r0 = tgpig.x * 8;
    threadgroup float * As = (threadgroup float *)shmem + sgitg * 256;
    threadgroup float * Bs = (threadgroup float *)shmem + NSG * 256 + sgitg * 512;
    threadgroup float * Cs = (threadgroup float *)shmem + 3 * NSG * 256;
    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8>(0.f), C1 = make_filled_simdgroup_matrix<float, 8>(0.f);
    const short lr = tiisg / 4, lq = tiisg % 4;
    const int rr = (r0 + lr < args.ne01) ? (r0 + lr) : (args.ne01 - 1);
    device const char * xrow = src0 + (uint64_t)rr * args.nb01;
    device const float4 * ya = (device const float4 *)(src1 + (uint64_t)lr * args.nb11) + lq * 2;
    device const float4 * yb = (device const float4 *)(src1 + (uint64_t)(lr + 8) * args.nb11) + lq * 2;
    threadgroup float4 * as4 = (threadgroup float4 *)(As + lr * 32 + lq * 8);
    threadgroup float * bs = Bs + (lq * 8) * 16 + lr;
    for (int ib = sgitg; ib < nb; ib += NSG) {
        device const char * b = xrow + (uint64_t)ib * 34u;
        const float d = (float)*(device const half *)b;
        device const packed_char4 * q4 = (device const packed_char4 *)(b + 2 + lq * 8);
        const packed_char4 q0 = q4[0], q1 = q4[1];
        as4[0] = float4(q0) * d; as4[1] = float4(q1) * d;
        const float4 x0 = ya[ib * 8], x1 = ya[ib * 8 + 1], z0 = yb[ib * 8], z1 = yb[ib * 8 + 1];
        bs[0] = x0.x; bs[16] = x0.y; bs[32] = x0.z; bs[48] = x0.w; bs[64] = x1.x; bs[80] = x1.y; bs[96] = x1.z; bs[112] = x1.w;
        bs[8] = z0.x; bs[24] = z0.y; bs[40] = z0.z; bs[56] = z0.w; bs[72] = z1.x; bs[88] = z1.y; bs[104] = z1.z; bs[120] = z1.w;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short kt = 0; kt < 4; kt++) {
            simdgroup_float8x8 A, B0, B1;
            simdgroup_load(A, As + kt * 8, 32);
            simdgroup_load(B0, Bs + kt * 128, 16);
            simdgroup_load(B1, Bs + kt * 128 + 8, 16);
            simdgroup_multiply_accumulate(C0, A, B0, C0);
            simdgroup_multiply_accumulate(C1, A, B1, C1);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(C0, Cs + sgitg * 128, 8); simdgroup_store(C1, Cs + sgitg * 128 + 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        for (short e = tiisg; e < 128; e += 32) {
            float acc = Cs[e];
            for (short s = 1; s < NSG; s++) acc += Cs[s * 128 + e];
            const short half_ = e / 64, row = (e % 64) / 8, tok = (e % 64) % 8 + half_ * 8;
            if (r0 + row < args.ne01 && tok < args.ne11) ((device float *)dst)[(uint64_t)tok * args.ne0 + r0 + row] = acc;
        }
    }
}
#define LLMS_SGM32_16(NAME, NSG) \
kernel void NAME(constant ds4_metal_args_mul_mv_ext & args, device const char * src0, device const char * src1, device char * dst, \
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    kernel_llms_mul_mv_q8_sgm32_16_impl<NSG>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_SGM32_16(kernel_llms_mul_mv_q8_0_f32_sgm32_16k_s4, 4)
LLMS_SGM32_16(kernel_llms_mul_mv_q8_0_f32_sgm32_16k_s8, 8)

template<typename TW, typename TW4, short NSG>
void kernel_llms_mul_mv_sgmf_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                  threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const int nb = args.ne00 / 32;
    const int r0 = tgpig.x * 8;
    threadgroup float * As = (threadgroup float *)shmem + sgitg * 256;
    threadgroup float * Bs = (threadgroup float *)shmem + NSG * 256 + sgitg * 256;
    threadgroup float * Cs = (threadgroup float *)shmem + 2 * NSG * 256;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8>(0.f);
    const short lr = tiisg / 4, lq = tiisg % 4;
    const int rr = (r0 + lr < args.ne01) ? (r0 + lr) : (args.ne01 - 1);
    device const TW4 * xrow = (device const TW4 *)(src0 + (uint64_t)rr * args.nb01) + lq * 2;
    device const float4 * yt = (device const float4 *)(src1 + (uint64_t)lr * args.nb11) + lq * 2;
    threadgroup float4 * as4 = (threadgroup float4 *)(As + lr * 32 + lq * 8);
    threadgroup float * bs = Bs + (lq * 8) * 8 + lr;
    for (int ib = sgitg; ib < nb; ib += NSG) {
        const TW4 w0 = xrow[ib * 8], w1 = xrow[ib * 8 + 1];
        as4[0] = float4(w0); as4[1] = float4(w1);
        const float4 x0 = yt[ib * 8], x1 = yt[ib * 8 + 1];
        bs[0] = x0.x; bs[8] = x0.y; bs[16] = x0.z; bs[24] = x0.w; bs[32] = x1.x; bs[40] = x1.y; bs[48] = x1.z; bs[56] = x1.w;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short kt = 0; kt < 4; kt++) {
            simdgroup_float8x8 A, B;
            simdgroup_load(A, As + kt * 8, 32);
            simdgroup_load(B, Bs + kt * 64, 8);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(C, Cs + sgitg * 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        for (short e = tiisg; e < 64; e += 32) {
            float acc = Cs[e];
            for (short s = 1; s < NSG; s++) acc += Cs[s * 64 + e];
            const short row = e / 8, tok = e % 8;
            if (r0 + row < args.ne01) ((device float *)dst)[(uint64_t)tok * args.ne0 + r0 + row] = acc;
        }
    }
}
#define LLMS_SGMF(NAME, TW, TW4, NSG) \
kernel void NAME(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, \
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    kernel_llms_mul_mv_sgmf_impl<TW, TW4, NSG>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_SGMF(kernel_llms_mul_mv_f16_f32_sgmf8k_s4, half, half4, 4)
LLMS_SGMF(kernel_llms_mul_mv_f16_f32_sgmf8k_s8, half, half4, 8)
LLMS_SGMF(kernel_llms_mul_mv_f32_f32_sgmf8k_s4, float, float4, 4)
LLMS_SGMF(kernel_llms_mul_mv_f32_f32_sgmf8k_s8, float, float4, 8)

struct llms_sgmh_args { int K; int rows; int n_tok; int n_groups; ulong row_bytes; ulong group_bytes; ulong x_tok_stride; ulong x_group_stride; ulong dst_tok_stride; ulong dst_group_stride; };
template<short NSG, short NRT>
void kernel_llms_mul_mv_q8_sgmh_impl(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst,
                                     threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    constexpr short NR = NRT * 8;
    constexpr short LPR = 32 / NR;
    constexpr short WPL = NR;
    constexpr uint a_bytes = NR * 32 * 2, per_sg = a_bytes + 512;
    const int nb = args.K / 32;
    const int r0 = tgpig.x * NR;
    const uint g = tgpig.z;
    threadgroup char * As = shmem + sgitg * per_sg;
    threadgroup half * Bs = (threadgroup half *)(As + a_bytes);
    threadgroup float * Cs = (threadgroup float *)(shmem + NSG * per_sg);
    simdgroup_float8x8 C[NRT];
    FOR_UNROLL (short t = 0; t < NRT; t++) C[t] = make_filled_simdgroup_matrix<float, 8>(0.f);
    const short lr = tiisg / LPR, lq = tiisg % LPR;
    const int rr = (r0 + lr < args.rows) ? (r0 + lr) : (args.rows - 1);
    device const char * xrow = src0 + (uint64_t)g * args.group_bytes + (uint64_t)rr * args.row_bytes;
    const short bt = tiisg / 4, bq = tiisg % 4;
    device const float4 * yt = (device const float4 *)(src1 + (uint64_t)g * args.x_group_stride + (uint64_t)bt * args.x_tok_stride) + bq * 2;
    threadgroup half4 * a4 = (threadgroup half4 *)(As + ((uint)lr * 32u + (uint)lq * WPL) * 2u);
    threadgroup half * bs = Bs + (bq * 8) * 8 + bt;
    for (int ib = sgitg; ib < nb; ib += NSG) {
        device const char * b = xrow + (uint64_t)ib * 34u;
        const float d = (float)*(device const half *)b;
        device const packed_char4 * q4 = (device const packed_char4 *)(b + 2 + lq * WPL);
        FOR_UNROLL (short j = 0; j < WPL / 4; j++) { const packed_char4 q = q4[j]; a4[j] = half4(float4(q) * d); }
        const half4 x0 = half4(clamp(yt[ib * 8], -65504.0f, 65504.0f)), x1 = half4(clamp(yt[ib * 8 + 1], -65504.0f, 65504.0f));
        bs[0] = x0.x; bs[8] = x0.y; bs[16] = x0.z; bs[24] = x0.w; bs[32] = x1.x; bs[40] = x1.y; bs[48] = x1.z; bs[56] = x1.w;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short kt = 0; kt < 4; kt++) {
            simdgroup_half8x8 B; simdgroup_load(B, Bs + kt * 64, 8);
            FOR_UNROLL (short t = 0; t < NRT; t++) { simdgroup_half8x8 A; simdgroup_load(A, (threadgroup half *)As + t * 8 * 32 + kt * 8, 32); simdgroup_multiply_accumulate(C[t], A, B, C[t]); }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    FOR_UNROLL (short t = 0; t < NRT; t++) simdgroup_store(C[t], Cs + sgitg * (NR * 8) + t * 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        for (short e = tiisg; e < NR * 8; e += 32) {
            float acc = Cs[e];
            for (short s = 1; s < NSG; s++) acc += Cs[s * (NR * 8) + e];
            const short row = e / 8, tok = e % 8;
            if (r0 + row < args.rows) ((device float *)(dst + (uint64_t)tok * args.dst_tok_stride + (uint64_t)g * args.dst_group_stride))[r0 + row] = acc;
        }
    }
}
#define LLMS_SGMH(NAME, NSG, NRT) \
kernel void NAME(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst, \
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    kernel_llms_mul_mv_q8_sgmh_impl<NSG, NRT>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_SGMH(kernel_llms_mul_mv_q8_0_f32_sgmh_k8r2, 8, 2)
LLMS_SGMH(kernel_llms_mul_mv_q8_0_f32_sgmh_k8r4, 8, 4)
LLMS_SGMH(kernel_llms_mul_mv_q8_0_f32_sgmh_k4r4, 4, 4)
LLMS_SGMH(kernel_llms_mul_mv_q8_0_f32_sgmh_k2r4, 2, 4)

kernel void kernel_llms_mul_mv_f32_f32_direct_k8(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 8;
    const int K = args.ne00;
    const int r0 = tgpig.x * 8;
    if (r0 + 8 > args.ne01) return;
    const ulong ws = args.nb01 / 4, xs = args.nb11 / 4;
    device const float * W = (device const float *)src0 + (uint64_t)r0 * ws;
    device const float * X = (device const float *)src1;
    threadgroup float * Cs = (threadgroup float *)shmem;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (int k = sgitg * 32; k < K; k += NSG * 32) {
        FOR_UNROLL (short kt = 0; kt < 4; kt++) {
            simdgroup_float8x8 A, B;
            simdgroup_load(A, W + k + kt * 8, ws);
            simdgroup_load(B, X + k + kt * 8, xs, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
    }
    simdgroup_store(C, Cs + sgitg * 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        for (short e = tiisg; e < 64; e += 32) {
            float acc = Cs[e];
            for (short s = 1; s < NSG; s++) acc += Cs[s * 64 + e];
            const short row = e / 8, tok = e % 8;
            ((device float *)dst)[(uint64_t)tok * args.ne0 + r0 + row] = acc;
        }
    }
}

kernel void kernel_llms_router_tile32(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 4, R = 4, T = 4;
    const int K = args.ne00, r0 = tgpig.x * 32, t0 = tgpig.y * 32;
    const ulong ws = args.nb01 / 4, xs = args.nb11 / 4;
    device const float * W = (device const float *)src0 + (uint64_t)r0 * ws;
    device const float * X = (device const float *)src1 + (uint64_t)t0 * xs;
    simdgroup_float8x8 C[R * T];
    FOR_UNROLL (short i = 0; i < R * T; i++) C[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (int k = sgitg * 8; k < K; k += NSG * 8) {
        simdgroup_float8x8 A[R], B[T];
        FOR_UNROLL (short r = 0; r < R; r++) simdgroup_load(A[r], W + (uint64_t)(r * 8) * ws + k, ws);
        FOR_UNROLL (short t = 0; t < T; t++) simdgroup_load(B[t], X + (uint64_t)(t * 8) * xs + k, xs, ulong2(0, 0), true);
        FOR_UNROLL (short r = 0; r < R; r++) FOR_UNROLL (short t = 0; t < T; t++) simdgroup_multiply_accumulate(C[r * T + t], A[r], B[t], C[r * T + t]);
    }
    threadgroup float * Cs = (threadgroup float *)shmem;
    FOR_UNROLL (short r = 0; r < R; r++) FOR_UNROLL (short t = 0; t < T; t++) simdgroup_store(C[r * T + t], Cs + sgitg * 1024 + r * 256 + t * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short e = sgitg * 32 + tiisg; e < 1024; e += NSG * 32) {
        const float acc = Cs[e] + Cs[1024 + e] + Cs[2048 + e] + Cs[3072 + e];
        ((device float *)dst)[(uint64_t)(t0 + e % 32) * args.ne0 + r0 + e / 32] = acc;
    }
}

kernel void kernel_llms_router_bf16_tile8(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 8;
    const int K = args.ne00;
    const int r0 = tgpig.x * 8;
    if (r0 + 8 > args.ne01) return;
    const ulong ws = args.nb01 / 2, xs = args.nb11 / 4;
    device const bfloat * W = (device const bfloat *)src0 + (uint64_t)r0 * ws;
    device const float * X = (device const float *)src1;
    threadgroup float * Cs = (threadgroup float *)shmem;
    simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (int k = sgitg * 32; k < K; k += NSG * 32) {
        FOR_UNROLL (short kt = 0; kt < 4; kt++) {
            simdgroup_bfloat8x8 A; simdgroup_float8x8 B;
            simdgroup_load(A, W + k + kt * 8, ws);
            simdgroup_load(B, X + k + kt * 8, xs, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C, A, B, C);
        }
    }
    simdgroup_store(C, Cs + sgitg * 64, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        for (short e = tiisg; e < 64; e += 32) {
            float acc = Cs[e];
            for (short s = 1; s < NSG; s++) acc += Cs[s * 64 + e];
            const short row = e / 8, tok = e % 8;
            ((device float *)dst)[(uint64_t)tok * args.ne0 + r0 + row] = acc;
        }
    }
}

kernel void kernel_llms_router_bf16_tile32(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 4, R = 4, T = 4;
    const int K = args.ne00, r0 = tgpig.x * 32, t0 = tgpig.y * 32;
    const ulong ws = args.nb01 / 2, xs = args.nb11 / 4;
    device const bfloat * W = (device const bfloat *)src0 + (uint64_t)r0 * ws;
    device const float * X = (device const float *)src1 + (uint64_t)t0 * xs;
    simdgroup_float8x8 C[R * T];
    FOR_UNROLL (short i = 0; i < R * T; i++) C[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (int k = sgitg * 8; k < K; k += NSG * 8) {
        simdgroup_bfloat8x8 A[R]; simdgroup_float8x8 B[T];
        FOR_UNROLL (short r = 0; r < R; r++) simdgroup_load(A[r], W + (uint64_t)(r * 8) * ws + k, ws);
        FOR_UNROLL (short t = 0; t < T; t++) simdgroup_load(B[t], X + (uint64_t)(t * 8) * xs + k, xs, ulong2(0, 0), true);
        FOR_UNROLL (short r = 0; r < R; r++) FOR_UNROLL (short t = 0; t < T; t++) simdgroup_multiply_accumulate(C[r * T + t], A[r], B[t], C[r * T + t]);
    }
    threadgroup float * Cs = (threadgroup float *)shmem;
    FOR_UNROLL (short r = 0; r < R; r++) FOR_UNROLL (short t = 0; t < T; t++) simdgroup_store(C[r * T + t], Cs + sgitg * 1024 + r * 256 + t * 8, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short e = sgitg * 32 + tiisg; e < 1024; e += NSG * 32) {
        const float acc = Cs[e] + Cs[1024 + e] + Cs[2048 + e] + Cs[3072 + e];
        ((device float *)dst)[(uint64_t)(t0 + e % 32) * args.ne0 + r0 + e / 32] = acc;
    }
}

kernel void kernel_llms_route_drop_min(device float * w [[buffer(0)]], constant uint & n_tok [[buffer(1)]], constant uint & mode [[buffer(2)]],
                                       uint gid [[thread_position_in_grid]]) {
    if (gid >= n_tok) return;
    device float * t = w + gid * 6u;
    if (mode >= 3000u) {
        const float tau = (float)(mode - 3000u) * 1e-3f;
        uint jx = 0; float s6 = 0.0f;
        for (uint j = 0; j < 6; j++) { s6 += t[j]; if (t[j] > t[jx]) jx = j; }
        float kept = 0.0f;
        for (uint j = 0; j < 6; j++) if (j == jx || t[j] >= tau * s6) kept += t[j];
        const float rr = kept > 0.0f ? s6 / kept : 1.0f;
        for (uint j = 0; j < 6; j++) t[j] = (j == jx || t[j] >= tau * s6) ? t[j] * rr : 0.0f;
        return;
    }
    if (mode == 4u) {
        uint j1 = 0; for (uint j = 1; j < 6; j++) if (t[j] < t[j1]) j1 = j;
        uint j2 = j1 == 0u ? 1u : 0u; for (uint j = 0; j < 6; j++) if (j != j1 && t[j] < t[j2]) j2 = j;
        float s6 = 0.0f; for (uint j = 0; j < 6; j++) s6 += t[j];
        const float kept = s6 - t[j1] - t[j2];
        const float rr = kept > 0.0f ? s6 / kept : 1.0f;
        for (uint j = 0; j < 6; j++) t[j] = (j == j1 || j == j2) ? 0.0f : t[j] * rr;
        return;
    }
    uint jm = 0; float wm = t[0], sum = t[0];
    for (uint j = 1; j < 6; j++) { sum += t[j]; if (t[j] < wm) { wm = t[j]; jm = j; } }
    const float r = (mode == 2u && sum > wm) ? sum / (sum - wm) : 1.0f;
    for (uint j = 0; j < 6; j++) t[j] = (j == jm) ? 0.0f : t[j] * r;
}

template<short NSG, short NRT>
void kernel_llms_mul_mv_q8_sgmh16_impl(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst,
                                       threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    constexpr short NR = NRT * 8;
    constexpr short LPR = 32 / NR;
    constexpr short WPL = NR;
    constexpr uint a_bytes = NR * 32 * 2, b_bytes = 32 * 16 * 2, per_sg = a_bytes + b_bytes;
    const int nb = args.K / 32;
    const int r0 = tgpig.x * NR;
    const uint g = tgpig.z;
    threadgroup char * As = shmem + sgitg * per_sg;
    threadgroup half * Bs = (threadgroup half *)(As + a_bytes);
    threadgroup float * Cs = (threadgroup float *)(shmem + NSG * per_sg);
    simdgroup_float8x8 C0[NRT], C1[NRT];
    FOR_UNROLL (short t = 0; t < NRT; t++) { C0[t] = make_filled_simdgroup_matrix<float, 8>(0.f); C1[t] = make_filled_simdgroup_matrix<float, 8>(0.f); }
    const short lr = tiisg / LPR, lq = tiisg % LPR;
    const int rr = (r0 + lr < args.rows) ? (r0 + lr) : (args.rows - 1);
    device const char * xrow = src0 + (uint64_t)g * args.group_bytes + (uint64_t)rr * args.row_bytes;
    const short bt = tiisg / 4, bq = tiisg % 4;
    device const float4 * yt0 = (device const float4 *)(src1 + (uint64_t)g * args.x_group_stride + (uint64_t)bt * args.x_tok_stride) + bq * 2;
    device const float4 * yt1 = (device const float4 *)(src1 + (uint64_t)g * args.x_group_stride + (uint64_t)(bt + 8) * args.x_tok_stride) + bq * 2;
    threadgroup half4 * a4 = (threadgroup half4 *)(As + ((uint)lr * 32u + (uint)lq * WPL) * 2u);
    threadgroup half * bs = Bs + (bq * 8) * 16 + bt;
    for (int ib = sgitg; ib < nb; ib += NSG) {
        device const char * b = xrow + (uint64_t)ib * 34u;
        const float d = (float)*(device const half *)b;
        device const packed_char4 * q4 = (device const packed_char4 *)(b + 2 + lq * WPL);
        FOR_UNROLL (short j = 0; j < WPL / 4; j++) { const packed_char4 q = q4[j]; a4[j] = half4(float4(q) * d); }
        const half4 x0 = half4(clamp(yt0[ib * 8], -65504.0f, 65504.0f)), x1 = half4(clamp(yt0[ib * 8 + 1], -65504.0f, 65504.0f));
        const half4 y0 = half4(clamp(yt1[ib * 8], -65504.0f, 65504.0f)), y1 = half4(clamp(yt1[ib * 8 + 1], -65504.0f, 65504.0f));
        bs[0] = x0.x; bs[16] = x0.y; bs[32] = x0.z; bs[48] = x0.w; bs[64] = x1.x; bs[80] = x1.y; bs[96] = x1.z; bs[112] = x1.w;
        bs[8] = y0.x; bs[24] = y0.y; bs[40] = y0.z; bs[56] = y0.w; bs[72] = y1.x; bs[88] = y1.y; bs[104] = y1.z; bs[120] = y1.w;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short kt = 0; kt < 4; kt++) {
            simdgroup_half8x8 B0, B1;
            simdgroup_load(B0, Bs + kt * 128, 16);
            simdgroup_load(B1, Bs + kt * 128 + 8, 16);
            FOR_UNROLL (short t = 0; t < NRT; t++) {
                simdgroup_half8x8 A; simdgroup_load(A, (threadgroup half *)As + t * 8 * 32 + kt * 8, 32);
                simdgroup_multiply_accumulate(C0[t], A, B0, C0[t]);
                simdgroup_multiply_accumulate(C1[t], A, B1, C1[t]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    FOR_UNROLL (short t = 0; t < NRT; t++) {
        simdgroup_store(C0[t], Cs + sgitg * (NR * 16) + t * 128, 16);
        simdgroup_store(C1[t], Cs + sgitg * (NR * 16) + t * 128 + 8, 16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        for (short e = tiisg; e < NR * 16; e += 32) {
            float acc = Cs[e];
            for (short s = 1; s < NSG; s++) acc += Cs[s * (NR * 16) + e];
            const short row = e / 16, tok = e % 16;
            if (r0 + row < args.rows) ((device float *)(dst + (uint64_t)tok * args.dst_tok_stride + (uint64_t)g * args.dst_group_stride))[r0 + row] = acc;
        }
    }
}
#define LLMS_SGMH16(NAME, NSG, NRT) \
kernel void NAME(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst, \
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    kernel_llms_mul_mv_q8_sgmh16_impl<NSG, NRT>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_SGMH16(kernel_llms_mul_mv_q8_0_f32_sgmh16_k8r2, 8, 2)
LLMS_SGMH16(kernel_llms_mul_mv_q8_0_f32_sgmh16_k4r2, 4, 2)
LLMS_SGMH16(kernel_llms_mul_mv_q8_0_f32_sgmh16_k4r4, 4, 4)
LLMS_SGMH16(kernel_llms_mul_mv_q8_0_f32_sgmh16_k2r4, 2, 4)

struct llms_pair_args { int K; int rows; ulong row_bytes; ulong x_tok_stride; ulong dst_tok_stride; float limit; float alpha; };
template<short NSG, short NRT>
void kernel_llms_q8_sgmh16_pair_impl(constant llms_pair_args & args, device const char * wg, device const char * wu, device const char * src1, device char * dst,
                                     threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    constexpr short NR = NRT * 8;
    constexpr short LPR = 32 / NR;
    constexpr short WPL = NR;
    constexpr uint a_bytes = NR * 32 * 2, b_bytes = 32 * 16 * 2, per_sg = 2 * a_bytes + b_bytes;
    const int nb = args.K / 32;
    const int r0 = tgpig.x * NR;
    threadgroup char * Ag = shmem + sgitg * per_sg;
    threadgroup char * Au = Ag + a_bytes;
    threadgroup half * Bs = (threadgroup half *)(Au + a_bytes);
    threadgroup float * Csg = (threadgroup float *)(shmem + NSG * per_sg);
    threadgroup float * Csu = Csg + NSG * (NR * 16);
    simdgroup_float8x8 G0[NRT], G1[NRT], U0[NRT], U1[NRT];
    FOR_UNROLL (short t = 0; t < NRT; t++) { G0[t] = make_filled_simdgroup_matrix<float, 8>(0.f); G1[t] = make_filled_simdgroup_matrix<float, 8>(0.f);
                                             U0[t] = make_filled_simdgroup_matrix<float, 8>(0.f); U1[t] = make_filled_simdgroup_matrix<float, 8>(0.f); }
    const short lr = tiisg / LPR, lq = tiisg % LPR;
    const int rr = (r0 + lr < args.rows) ? (r0 + lr) : (args.rows - 1);
    device const char * xg = wg + (uint64_t)rr * args.row_bytes;
    device const char * xu = wu + (uint64_t)rr * args.row_bytes;
    const short bt = tiisg / 4, bq = tiisg % 4;
    device const float4 * yt0 = (device const float4 *)(src1 + (uint64_t)bt * args.x_tok_stride) + bq * 2;
    device const float4 * yt1 = (device const float4 *)(src1 + (uint64_t)(bt + 8) * args.x_tok_stride) + bq * 2;
    threadgroup half4 * ag4 = (threadgroup half4 *)(Ag + ((uint)lr * 32u + (uint)lq * WPL) * 2u);
    threadgroup half4 * au4 = (threadgroup half4 *)(Au + ((uint)lr * 32u + (uint)lq * WPL) * 2u);
    threadgroup half * bs = Bs + (bq * 8) * 16 + bt;
    for (int ib = sgitg; ib < nb; ib += NSG) {
        {
            device const char * b = xg + (uint64_t)ib * 34u;
            const float d = (float)*(device const half *)b;
            device const packed_char4 * q4 = (device const packed_char4 *)(b + 2 + lq * WPL);
            FOR_UNROLL (short j = 0; j < WPL / 4; j++) { const packed_char4 q = q4[j]; ag4[j] = half4(float4(q) * d); }
        }
        {
            device const char * b = xu + (uint64_t)ib * 34u;
            const float d = (float)*(device const half *)b;
            device const packed_char4 * q4 = (device const packed_char4 *)(b + 2 + lq * WPL);
            FOR_UNROLL (short j = 0; j < WPL / 4; j++) { const packed_char4 q = q4[j]; au4[j] = half4(float4(q) * d); }
        }
        const half4 x0 = half4(clamp(yt0[ib * 8], -65504.0f, 65504.0f)), x1 = half4(clamp(yt0[ib * 8 + 1], -65504.0f, 65504.0f));
        const half4 y0 = half4(clamp(yt1[ib * 8], -65504.0f, 65504.0f)), y1 = half4(clamp(yt1[ib * 8 + 1], -65504.0f, 65504.0f));
        bs[0] = x0.x; bs[16] = x0.y; bs[32] = x0.z; bs[48] = x0.w; bs[64] = x1.x; bs[80] = x1.y; bs[96] = x1.z; bs[112] = x1.w;
        bs[8] = y0.x; bs[24] = y0.y; bs[40] = y0.z; bs[56] = y0.w; bs[72] = y1.x; bs[88] = y1.y; bs[104] = y1.z; bs[120] = y1.w;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short kt = 0; kt < 4; kt++) {
            simdgroup_half8x8 B0, B1;
            simdgroup_load(B0, Bs + kt * 128, 16);
            simdgroup_load(B1, Bs + kt * 128 + 8, 16);
            FOR_UNROLL (short t = 0; t < NRT; t++) {
                simdgroup_half8x8 A; simdgroup_load(A, (threadgroup half *)Ag + t * 8 * 32 + kt * 8, 32);
                simdgroup_multiply_accumulate(G0[t], A, B0, G0[t]);
                simdgroup_multiply_accumulate(G1[t], A, B1, G1[t]);
                simdgroup_half8x8 C; simdgroup_load(C, (threadgroup half *)Au + t * 8 * 32 + kt * 8, 32);
                simdgroup_multiply_accumulate(U0[t], C, B0, U0[t]);
                simdgroup_multiply_accumulate(U1[t], C, B1, U1[t]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    FOR_UNROLL (short t = 0; t < NRT; t++) {
        simdgroup_store(G0[t], Csg + sgitg * (NR * 16) + t * 128, 16);
        simdgroup_store(G1[t], Csg + sgitg * (NR * 16) + t * 128 + 8, 16);
        simdgroup_store(U0[t], Csu + sgitg * (NR * 16) + t * 128, 16);
        simdgroup_store(U1[t], Csu + sgitg * (NR * 16) + t * 128 + 8, 16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        for (short e = tiisg; e < NR * 16; e += 32) {
            float g = Csg[e], u = Csu[e];
            for (short s = 1; s < NSG; s++) { g += Csg[s * (NR * 16) + e]; u += Csu[s * (NR * 16) + e]; }
            const short row = e / 16, tok = e % 16;
            if (r0 + row < args.rows) {
                float a0 = g, a1 = u;
                if (args.limit > 1.0e-6f) { a0 = min(a0, args.limit); a1 = clamp(a1, -args.limit, args.limit); }
                const float silu = a0 / (1.0f + exp(-a0));
                ((device float *)(dst + (uint64_t)tok * args.dst_tok_stride))[r0 + row] = silu * a1 * args.alpha;
            }
        }
    }
}
kernel void kernel_llms_q8_sgmh16_pair_swiglu_k4r2(constant llms_pair_args & args, device const char * wg, device const char * wu, device const char * src1, device char * dst,
                                                   threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]],
                                                   ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    kernel_llms_q8_sgmh16_pair_impl<4, 2>(args, wg, wu, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<short NSG, short NRT>
void kernel_llms_mul_mv_q8_sgmt32_impl(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst,
                                       threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    constexpr short NR = NRT * 8;
    constexpr short LPR = 32 / NR;
    constexpr short WPL = NR;
    constexpr uint a_bytes = NR * 32 * 2, b_bytes = 32 * 32 * 2, per_sg = a_bytes + b_bytes;
    const int nb = args.K / 32;
    const int r0 = tgpig.x * NR;
    threadgroup char * As = shmem + sgitg * per_sg;
    threadgroup half * Bs = (threadgroup half *)(As + a_bytes);
    threadgroup float * Cs = (threadgroup float *)(shmem + NSG * per_sg);
    simdgroup_float8x8 C0[NRT], C1[NRT], C2[NRT], C3[NRT];
    FOR_UNROLL (short t = 0; t < NRT; t++) { C0[t] = make_filled_simdgroup_matrix<float, 8>(0.f); C1[t] = make_filled_simdgroup_matrix<float, 8>(0.f);
                                             C2[t] = make_filled_simdgroup_matrix<float, 8>(0.f); C3[t] = make_filled_simdgroup_matrix<float, 8>(0.f); }
    const short lr = tiisg / LPR, lq = tiisg % LPR;
    const int rr = (r0 + lr < args.rows) ? (r0 + lr) : (args.rows - 1);
    device const char * xrow = src0 + (uint64_t)rr * args.row_bytes;
    const short bt = tiisg / 4, bq = tiisg % 4;
    device const float4 * yt0 = (device const float4 *)(src1 + (uint64_t)bt * args.x_tok_stride) + bq * 2;
    device const float4 * yt1 = (device const float4 *)(src1 + (uint64_t)(bt + 8) * args.x_tok_stride) + bq * 2;
    device const float4 * yt2 = (device const float4 *)(src1 + (uint64_t)(bt + 16) * args.x_tok_stride) + bq * 2;
    device const float4 * yt3 = (device const float4 *)(src1 + (uint64_t)(bt + 24) * args.x_tok_stride) + bq * 2;
    threadgroup half4 * a4 = (threadgroup half4 *)(As + ((uint)lr * 32u + (uint)lq * WPL) * 2u);
    threadgroup half * bs = Bs + (bq * 8) * 32 + bt;
    for (int ib = sgitg; ib < nb; ib += NSG) {
        device const char * b = xrow + (uint64_t)ib * 34u;
        const float d = (float)*(device const half *)b;
        device const packed_char4 * q4 = (device const packed_char4 *)(b + 2 + lq * WPL);
        FOR_UNROLL (short j = 0; j < WPL / 4; j++) { const packed_char4 q = q4[j]; a4[j] = half4(float4(q) * d); }
        const half4 x0 = half4(clamp(yt0[ib * 8], -65504.0f, 65504.0f)), x1 = half4(clamp(yt0[ib * 8 + 1], -65504.0f, 65504.0f));
        const half4 y0 = half4(clamp(yt1[ib * 8], -65504.0f, 65504.0f)), y1 = half4(clamp(yt1[ib * 8 + 1], -65504.0f, 65504.0f));
        const half4 z0 = half4(clamp(yt2[ib * 8], -65504.0f, 65504.0f)), z1 = half4(clamp(yt2[ib * 8 + 1], -65504.0f, 65504.0f));
        const half4 w0 = half4(clamp(yt3[ib * 8], -65504.0f, 65504.0f)), w1 = half4(clamp(yt3[ib * 8 + 1], -65504.0f, 65504.0f));
        bs[0] = x0.x; bs[32] = x0.y; bs[64] = x0.z; bs[96] = x0.w; bs[128] = x1.x; bs[160] = x1.y; bs[192] = x1.z; bs[224] = x1.w;
        bs[8] = y0.x; bs[40] = y0.y; bs[72] = y0.z; bs[104] = y0.w; bs[136] = y1.x; bs[168] = y1.y; bs[200] = y1.z; bs[232] = y1.w;
        bs[16] = z0.x; bs[48] = z0.y; bs[80] = z0.z; bs[112] = z0.w; bs[144] = z1.x; bs[176] = z1.y; bs[208] = z1.z; bs[240] = z1.w;
        bs[24] = w0.x; bs[56] = w0.y; bs[88] = w0.z; bs[120] = w0.w; bs[152] = w1.x; bs[184] = w1.y; bs[216] = w1.z; bs[248] = w1.w;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short kt = 0; kt < 4; kt++) {
            simdgroup_half8x8 B0, B1, B2, B3;
            simdgroup_load(B0, Bs + kt * 256, 32);
            simdgroup_load(B1, Bs + kt * 256 + 8, 32);
            simdgroup_load(B2, Bs + kt * 256 + 16, 32);
            simdgroup_load(B3, Bs + kt * 256 + 24, 32);
            FOR_UNROLL (short t = 0; t < NRT; t++) {
                simdgroup_half8x8 A; simdgroup_load(A, (threadgroup half *)As + t * 8 * 32 + kt * 8, 32);
                simdgroup_multiply_accumulate(C0[t], A, B0, C0[t]);
                simdgroup_multiply_accumulate(C1[t], A, B1, C1[t]);
                simdgroup_multiply_accumulate(C2[t], A, B2, C2[t]);
                simdgroup_multiply_accumulate(C3[t], A, B3, C3[t]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    FOR_UNROLL (short t = 0; t < NRT; t++) {
        simdgroup_store(C0[t], Cs + sgitg * (NR * 32) + t * 256, 32);
        simdgroup_store(C1[t], Cs + sgitg * (NR * 32) + t * 256 + 8, 32);
        simdgroup_store(C2[t], Cs + sgitg * (NR * 32) + t * 256 + 16, 32);
        simdgroup_store(C3[t], Cs + sgitg * (NR * 32) + t * 256 + 24, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        for (short e = tiisg; e < NR * 32; e += 32) {
            float acc = Cs[e];
            for (short s = 1; s < NSG; s++) acc += Cs[s * (NR * 32) + e];
            const short row = e / 32, tok = e % 32;
            if (r0 + row < args.rows) ((device float *)(dst + (uint64_t)tok * args.dst_tok_stride))[r0 + row] = acc;
        }
    }
}
#define LLMS_SGMT32(NAME, NSG, NRT) \
kernel void NAME(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst, \
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    kernel_llms_mul_mv_q8_sgmt32_impl<NSG, NRT>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_SGMT32(kernel_llms_mul_mv_q8_0_f32_sgmt32_k4r2, 4, 2)
LLMS_SGMT32(kernel_llms_mul_mv_q8_0_f32_sgmt32_k4r4, 4, 4)
LLMS_SGMT32(kernel_llms_mul_mv_q8_0_f32_sgmt32_k2r4, 2, 4)

template<short NSG, short NRT>
void kernel_llms_mul_mv_q8_sgmt32a_impl(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst,
                                       threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    constexpr short NR = NRT * 8;
    constexpr short LPR = 32 / NR;
    constexpr short WPL = NR;
    constexpr uint a_bytes = NR * 32 * 2, b_bytes = 32 * 32 * 2, per_sg = a_bytes + b_bytes;
    const int nb = args.K / 32;
    const int r0 = tgpig.x * NR;
    threadgroup char * As = shmem + sgitg * per_sg;
    threadgroup half * Bs = (threadgroup half *)(As + a_bytes);
    threadgroup float * Cs = (threadgroup float *)shmem;
    simdgroup_float8x8 C0[NRT], C1[NRT], C2[NRT], C3[NRT];
    FOR_UNROLL (short t = 0; t < NRT; t++) { C0[t] = make_filled_simdgroup_matrix<float, 8>(0.f); C1[t] = make_filled_simdgroup_matrix<float, 8>(0.f);
                                             C2[t] = make_filled_simdgroup_matrix<float, 8>(0.f); C3[t] = make_filled_simdgroup_matrix<float, 8>(0.f); }
    const short lr = tiisg / LPR, lq = tiisg % LPR;
    const int rr = (r0 + lr < args.rows) ? (r0 + lr) : (args.rows - 1);
    device const char * xrow = src0 + (uint64_t)rr * args.row_bytes;
    const short bt = tiisg / 4, bq = tiisg % 4;
    device const float4 * yt0 = (device const float4 *)(src1 + (uint64_t)bt * args.x_tok_stride) + bq * 2;
    device const float4 * yt1 = (device const float4 *)(src1 + (uint64_t)(bt + 8) * args.x_tok_stride) + bq * 2;
    device const float4 * yt2 = (device const float4 *)(src1 + (uint64_t)(bt + 16) * args.x_tok_stride) + bq * 2;
    device const float4 * yt3 = (device const float4 *)(src1 + (uint64_t)(bt + 24) * args.x_tok_stride) + bq * 2;
    threadgroup half4 * a4 = (threadgroup half4 *)(As + ((uint)lr * 32u + (uint)lq * WPL) * 2u);
    threadgroup half * bs = Bs + (bq * 8) * 32 + bt;
    for (int ib = sgitg; ib < nb; ib += NSG) {
        device const char * b = xrow + (uint64_t)ib * 34u;
        const float d = (float)*(device const half *)b;
        device const packed_char4 * q4 = (device const packed_char4 *)(b + 2 + lq * WPL);
        FOR_UNROLL (short j = 0; j < WPL / 4; j++) { const packed_char4 q = q4[j]; a4[j] = half4(float4(q) * d); }
        const half4 x0 = half4(clamp(yt0[ib * 8], -65504.0f, 65504.0f)), x1 = half4(clamp(yt0[ib * 8 + 1], -65504.0f, 65504.0f));
        const half4 y0 = half4(clamp(yt1[ib * 8], -65504.0f, 65504.0f)), y1 = half4(clamp(yt1[ib * 8 + 1], -65504.0f, 65504.0f));
        const half4 z0 = half4(clamp(yt2[ib * 8], -65504.0f, 65504.0f)), z1 = half4(clamp(yt2[ib * 8 + 1], -65504.0f, 65504.0f));
        const half4 w0 = half4(clamp(yt3[ib * 8], -65504.0f, 65504.0f)), w1 = half4(clamp(yt3[ib * 8 + 1], -65504.0f, 65504.0f));
        bs[0] = x0.x; bs[32] = x0.y; bs[64] = x0.z; bs[96] = x0.w; bs[128] = x1.x; bs[160] = x1.y; bs[192] = x1.z; bs[224] = x1.w;
        bs[8] = y0.x; bs[40] = y0.y; bs[72] = y0.z; bs[104] = y0.w; bs[136] = y1.x; bs[168] = y1.y; bs[200] = y1.z; bs[232] = y1.w;
        bs[16] = z0.x; bs[48] = z0.y; bs[80] = z0.z; bs[112] = z0.w; bs[144] = z1.x; bs[176] = z1.y; bs[208] = z1.z; bs[240] = z1.w;
        bs[24] = w0.x; bs[56] = w0.y; bs[88] = w0.z; bs[120] = w0.w; bs[152] = w1.x; bs[184] = w1.y; bs[216] = w1.z; bs[248] = w1.w;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short kt = 0; kt < 4; kt++) {
            simdgroup_half8x8 B0, B1, B2, B3;
            simdgroup_load(B0, Bs + kt * 256, 32);
            simdgroup_load(B1, Bs + kt * 256 + 8, 32);
            simdgroup_load(B2, Bs + kt * 256 + 16, 32);
            simdgroup_load(B3, Bs + kt * 256 + 24, 32);
            FOR_UNROLL (short t = 0; t < NRT; t++) {
                simdgroup_half8x8 A; simdgroup_load(A, (threadgroup half *)As + t * 8 * 32 + kt * 8, 32);
                simdgroup_multiply_accumulate(C0[t], A, B0, C0[t]);
                simdgroup_multiply_accumulate(C1[t], A, B1, C1[t]);
                simdgroup_multiply_accumulate(C2[t], A, B2, C2[t]);
                simdgroup_multiply_accumulate(C3[t], A, B3, C3[t]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (short t = 0; t < NRT; t++) {
        simdgroup_store(C0[t], Cs + sgitg * (NR * 32) + t * 256, 32);
        simdgroup_store(C1[t], Cs + sgitg * (NR * 32) + t * 256 + 8, 32);
        simdgroup_store(C2[t], Cs + sgitg * (NR * 32) + t * 256 + 16, 32);
        simdgroup_store(C3[t], Cs + sgitg * (NR * 32) + t * 256 + 24, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        for (short e = tiisg; e < NR * 32; e += 32) {
            float acc = Cs[e];
            for (short s = 1; s < NSG; s++) acc += Cs[s * (NR * 32) + e];
            const short row = e / 32, tok = e % 32;
            if (r0 + row < args.rows) ((device float *)(dst + (uint64_t)tok * args.dst_tok_stride))[r0 + row] = acc;
        }
    }
}
#define LLMS_SGMT32A(NAME, NSG, NRT) \
kernel void NAME(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst, \
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    kernel_llms_mul_mv_q8_sgmt32a_impl<NSG, NRT>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_SGMT32A(kernel_llms_mul_mv_q8_0_f32_sgmt32a_k4r2, 4, 2)
LLMS_SGMT32A(kernel_llms_mul_mv_q8_0_f32_sgmt32a_k4r4, 4, 4)

template<short NSG, short NRT>
void kernel_llms_mul_mv_q8_sgmh16a_impl(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst,
                                       threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    constexpr short NR = NRT * 8;
    constexpr short LPR = 32 / NR;
    constexpr short WPL = NR;
    constexpr uint a_bytes = NR * 32 * 2, b_bytes = 32 * 16 * 2, per_sg = a_bytes + b_bytes;
    const int nb = args.K / 32;
    const int r0 = tgpig.x * NR;
    const uint g = tgpig.z;
    threadgroup char * As = shmem + sgitg * per_sg;
    threadgroup half * Bs = (threadgroup half *)(As + a_bytes);
    threadgroup float * Cs = (threadgroup float *)shmem;
    simdgroup_float8x8 C0[NRT], C1[NRT];
    FOR_UNROLL (short t = 0; t < NRT; t++) { C0[t] = make_filled_simdgroup_matrix<float, 8>(0.f); C1[t] = make_filled_simdgroup_matrix<float, 8>(0.f); }
    const short lr = tiisg / LPR, lq = tiisg % LPR;
    const int rr = (r0 + lr < args.rows) ? (r0 + lr) : (args.rows - 1);
    device const char * xrow = src0 + (uint64_t)g * args.group_bytes + (uint64_t)rr * args.row_bytes;
    const short bt = tiisg / 4, bq = tiisg % 4;
    device const float4 * yt0 = (device const float4 *)(src1 + (uint64_t)g * args.x_group_stride + (uint64_t)bt * args.x_tok_stride) + bq * 2;
    device const float4 * yt1 = (device const float4 *)(src1 + (uint64_t)g * args.x_group_stride + (uint64_t)(bt + 8) * args.x_tok_stride) + bq * 2;
    threadgroup half4 * a4 = (threadgroup half4 *)(As + ((uint)lr * 32u + (uint)lq * WPL) * 2u);
    threadgroup half * bs = Bs + (bq * 8) * 16 + bt;
    for (int ib = sgitg; ib < nb; ib += NSG) {
        device const char * b = xrow + (uint64_t)ib * 34u;
        const float d = (float)*(device const half *)b;
        device const packed_char4 * q4 = (device const packed_char4 *)(b + 2 + lq * WPL);
        FOR_UNROLL (short j = 0; j < WPL / 4; j++) { const packed_char4 q = q4[j]; a4[j] = half4(float4(q) * d); }
        const half4 x0 = half4(clamp(yt0[ib * 8], -65504.0f, 65504.0f)), x1 = half4(clamp(yt0[ib * 8 + 1], -65504.0f, 65504.0f));
        const half4 y0 = half4(clamp(yt1[ib * 8], -65504.0f, 65504.0f)), y1 = half4(clamp(yt1[ib * 8 + 1], -65504.0f, 65504.0f));
        bs[0] = x0.x; bs[16] = x0.y; bs[32] = x0.z; bs[48] = x0.w; bs[64] = x1.x; bs[80] = x1.y; bs[96] = x1.z; bs[112] = x1.w;
        bs[8] = y0.x; bs[24] = y0.y; bs[40] = y0.z; bs[56] = y0.w; bs[72] = y1.x; bs[88] = y1.y; bs[104] = y1.z; bs[120] = y1.w;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short kt = 0; kt < 4; kt++) {
            simdgroup_half8x8 B0, B1;
            simdgroup_load(B0, Bs + kt * 128, 16);
            simdgroup_load(B1, Bs + kt * 128 + 8, 16);
            FOR_UNROLL (short t = 0; t < NRT; t++) {
                simdgroup_half8x8 A; simdgroup_load(A, (threadgroup half *)As + t * 8 * 32 + kt * 8, 32);
                simdgroup_multiply_accumulate(C0[t], A, B0, C0[t]);
                simdgroup_multiply_accumulate(C1[t], A, B1, C1[t]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (short t = 0; t < NRT; t++) {
        simdgroup_store(C0[t], Cs + sgitg * (NR * 16) + t * 128, 16);
        simdgroup_store(C1[t], Cs + sgitg * (NR * 16) + t * 128 + 8, 16);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        for (short e = tiisg; e < NR * 16; e += 32) {
            float acc = Cs[e];
            for (short s = 1; s < NSG; s++) acc += Cs[s * (NR * 16) + e];
            const short row = e / 16, tok = e % 16;
            if (r0 + row < args.rows) ((device float *)(dst + (uint64_t)tok * args.dst_tok_stride + (uint64_t)g * args.dst_group_stride))[r0 + row] = acc;
        }
    }
}
#define LLMS_SGMH16A(NAME, NSG, NRT) \
kernel void NAME(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst, \
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    kernel_llms_mul_mv_q8_sgmh16a_impl<NSG, NRT>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_SGMH16A(kernel_llms_mul_mv_q8_0_f32_sgmh16a_k8r2, 8, 2)
LLMS_SGMH16A(kernel_llms_mul_mv_q8_0_f32_sgmh16a_k4r2, 4, 2)
LLMS_SGMH16A(kernel_llms_mul_mv_q8_0_f32_sgmh16a_k4r4, 4, 4)
LLMS_SGMH16A(kernel_llms_mul_mv_q8_0_f32_sgmh16a_k2r4, 2, 4)

template<typename TW, typename TW4, short NSG>
void kernel_llms_mul_mv_sgmf32_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                    threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const int nb = args.ne00 / 32;
    const int r0 = tgpig.x * 8;
    threadgroup float * As = (threadgroup float *)shmem + sgitg * 256;
    threadgroup float * Bs = (threadgroup float *)shmem + NSG * 256 + sgitg * 1024;
    threadgroup float * Cs = (threadgroup float *)shmem;
    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8>(0.f), C1 = C0, C2 = C0, C3 = C0;
    const short lr = tiisg / 4, lq = tiisg % 4;
    const int rr = (r0 + lr < args.ne01) ? (r0 + lr) : (args.ne01 - 1);
    device const TW4 * xrow = (device const TW4 *)(src0 + (uint64_t)rr * args.nb01) + lq * 2;
    device const float4 * y0 = (device const float4 *)(src1 + (uint64_t)lr * args.nb11) + lq * 2;
    device const float4 * y1 = (device const float4 *)(src1 + (uint64_t)(lr + 8) * args.nb11) + lq * 2;
    device const float4 * y2 = (device const float4 *)(src1 + (uint64_t)(lr + 16) * args.nb11) + lq * 2;
    device const float4 * y3 = (device const float4 *)(src1 + (uint64_t)(lr + 24) * args.nb11) + lq * 2;
    threadgroup float4 * as4 = (threadgroup float4 *)(As + lr * 32 + lq * 8);
    threadgroup float * bs = Bs + (lq * 8) * 32 + lr;
    for (int ib = sgitg; ib < nb; ib += NSG) {
        const TW4 w0 = xrow[ib * 8], w1 = xrow[ib * 8 + 1];
        as4[0] = float4(w0); as4[1] = float4(w1);
        const float4 a0 = y0[ib * 8], a1 = y0[ib * 8 + 1], b0 = y1[ib * 8], b1 = y1[ib * 8 + 1], c0 = y2[ib * 8], c1 = y2[ib * 8 + 1], d0 = y3[ib * 8], d1 = y3[ib * 8 + 1];
        bs[0] = a0.x; bs[32] = a0.y; bs[64] = a0.z; bs[96] = a0.w; bs[128] = a1.x; bs[160] = a1.y; bs[192] = a1.z; bs[224] = a1.w;
        bs[8] = b0.x; bs[40] = b0.y; bs[72] = b0.z; bs[104] = b0.w; bs[136] = b1.x; bs[168] = b1.y; bs[200] = b1.z; bs[232] = b1.w;
        bs[16] = c0.x; bs[48] = c0.y; bs[80] = c0.z; bs[112] = c0.w; bs[144] = c1.x; bs[176] = c1.y; bs[208] = c1.z; bs[240] = c1.w;
        bs[24] = d0.x; bs[56] = d0.y; bs[88] = d0.z; bs[120] = d0.w; bs[152] = d1.x; bs[184] = d1.y; bs[216] = d1.z; bs[248] = d1.w;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short kt = 0; kt < 4; kt++) {
            simdgroup_float8x8 A, B0, B1, B2, B3;
            simdgroup_load(A, As + kt * 8, 32);
            simdgroup_load(B0, Bs + kt * 256, 32); simdgroup_load(B1, Bs + kt * 256 + 8, 32);
            simdgroup_load(B2, Bs + kt * 256 + 16, 32); simdgroup_load(B3, Bs + kt * 256 + 24, 32);
            simdgroup_multiply_accumulate(C0, A, B0, C0); simdgroup_multiply_accumulate(C1, A, B1, C1);
            simdgroup_multiply_accumulate(C2, A, B2, C2); simdgroup_multiply_accumulate(C3, A, B3, C3);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_store(C0, Cs + sgitg * 256, 32); simdgroup_store(C1, Cs + sgitg * 256 + 8, 32);
    simdgroup_store(C2, Cs + sgitg * 256 + 16, 32); simdgroup_store(C3, Cs + sgitg * 256 + 24, 32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        for (short e = tiisg; e < 256; e += 32) {
            float acc = Cs[e];
            for (short s = 1; s < NSG; s++) acc += Cs[s * 256 + e];
            const short row = e / 32, tok = e % 32;
            if (r0 + row < args.ne01) ((device float *)dst)[(uint64_t)tok * args.ne0 + r0 + row] = acc;
        }
    }
}
#define LLMS_SGMF32(NAME, TW, TW4, NSG) \
kernel void NAME(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, \
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    kernel_llms_mul_mv_sgmf32_impl<TW, TW4, NSG>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_SGMF32(kernel_llms_mul_mv_f16_f32_sgmf32_s4, half, half4, 4)
LLMS_SGMF32(kernel_llms_mul_mv_f32_f32_sgmf32_s4, float, float4, 4)

template<short NSG, short NRT>
void kernel_llms_mul_mv_q8_sgmt32ag_impl(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst,
                                       threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    constexpr short NR = NRT * 8;
    constexpr short LPR = 32 / NR;
    constexpr short WPL = NR;
    constexpr uint a_bytes = NR * 32 * 2, b_bytes = 32 * 32 * 2, per_sg = a_bytes + b_bytes;
    const int nb = args.K / 32;
    const int r0 = tgpig.x * NR;
    threadgroup char * As = shmem + sgitg * per_sg;
    threadgroup half * Bs = (threadgroup half *)(As + a_bytes);
    threadgroup float * Cs = (threadgroup float *)shmem;
    simdgroup_float8x8 C0[NRT], C1[NRT], C2[NRT], C3[NRT];
    FOR_UNROLL (short t = 0; t < NRT; t++) { C0[t] = make_filled_simdgroup_matrix<float, 8>(0.f); C1[t] = make_filled_simdgroup_matrix<float, 8>(0.f);
                                             C2[t] = make_filled_simdgroup_matrix<float, 8>(0.f); C3[t] = make_filled_simdgroup_matrix<float, 8>(0.f); }
    const short lr = tiisg / LPR, lq = tiisg % LPR;
    const int rr = (r0 + lr < args.rows) ? (r0 + lr) : (args.rows - 1);
    const uint g = tgpig.z;
    device const char * xrow = src0 + (uint64_t)g * args.group_bytes + (uint64_t)rr * args.row_bytes;
    const short bt = tiisg / 4, bq = tiisg % 4;
    device const float4 * yt0 = (device const float4 *)(src1 + (uint64_t)g * args.x_group_stride + (uint64_t)bt * args.x_tok_stride) + bq * 2;
    device const float4 * yt1 = (device const float4 *)(src1 + (uint64_t)g * args.x_group_stride + (uint64_t)(bt + 8) * args.x_tok_stride) + bq * 2;
    device const float4 * yt2 = (device const float4 *)(src1 + (uint64_t)g * args.x_group_stride + (uint64_t)(bt + 16) * args.x_tok_stride) + bq * 2;
    device const float4 * yt3 = (device const float4 *)(src1 + (uint64_t)g * args.x_group_stride + (uint64_t)(bt + 24) * args.x_tok_stride) + bq * 2;
    threadgroup half4 * a4 = (threadgroup half4 *)(As + ((uint)lr * 32u + (uint)lq * WPL) * 2u);
    threadgroup half * bs = Bs + (bq * 8) * 32 + bt;
    for (int ib = sgitg; ib < nb; ib += NSG) {
        device const char * b = xrow + (uint64_t)ib * 34u;
        const float d = (float)*(device const half *)b;
        device const packed_char4 * q4 = (device const packed_char4 *)(b + 2 + lq * WPL);
        FOR_UNROLL (short j = 0; j < WPL / 4; j++) { const packed_char4 q = q4[j]; a4[j] = half4(float4(q) * d); }
        const half4 x0 = half4(clamp(yt0[ib * 8], -65504.0f, 65504.0f)), x1 = half4(clamp(yt0[ib * 8 + 1], -65504.0f, 65504.0f));
        const half4 y0 = half4(clamp(yt1[ib * 8], -65504.0f, 65504.0f)), y1 = half4(clamp(yt1[ib * 8 + 1], -65504.0f, 65504.0f));
        const half4 z0 = half4(clamp(yt2[ib * 8], -65504.0f, 65504.0f)), z1 = half4(clamp(yt2[ib * 8 + 1], -65504.0f, 65504.0f));
        const half4 w0 = half4(clamp(yt3[ib * 8], -65504.0f, 65504.0f)), w1 = half4(clamp(yt3[ib * 8 + 1], -65504.0f, 65504.0f));
        bs[0] = x0.x; bs[32] = x0.y; bs[64] = x0.z; bs[96] = x0.w; bs[128] = x1.x; bs[160] = x1.y; bs[192] = x1.z; bs[224] = x1.w;
        bs[8] = y0.x; bs[40] = y0.y; bs[72] = y0.z; bs[104] = y0.w; bs[136] = y1.x; bs[168] = y1.y; bs[200] = y1.z; bs[232] = y1.w;
        bs[16] = z0.x; bs[48] = z0.y; bs[80] = z0.z; bs[112] = z0.w; bs[144] = z1.x; bs[176] = z1.y; bs[208] = z1.z; bs[240] = z1.w;
        bs[24] = w0.x; bs[56] = w0.y; bs[88] = w0.z; bs[120] = w0.w; bs[152] = w1.x; bs[184] = w1.y; bs[216] = w1.z; bs[248] = w1.w;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short kt = 0; kt < 4; kt++) {
            simdgroup_half8x8 B0, B1, B2, B3;
            simdgroup_load(B0, Bs + kt * 256, 32);
            simdgroup_load(B1, Bs + kt * 256 + 8, 32);
            simdgroup_load(B2, Bs + kt * 256 + 16, 32);
            simdgroup_load(B3, Bs + kt * 256 + 24, 32);
            FOR_UNROLL (short t = 0; t < NRT; t++) {
                simdgroup_half8x8 A; simdgroup_load(A, (threadgroup half *)As + t * 8 * 32 + kt * 8, 32);
                simdgroup_multiply_accumulate(C0[t], A, B0, C0[t]);
                simdgroup_multiply_accumulate(C1[t], A, B1, C1[t]);
                simdgroup_multiply_accumulate(C2[t], A, B2, C2[t]);
                simdgroup_multiply_accumulate(C3[t], A, B3, C3[t]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (short t = 0; t < NRT; t++) {
        simdgroup_store(C0[t], Cs + sgitg * (NR * 32) + t * 256, 32);
        simdgroup_store(C1[t], Cs + sgitg * (NR * 32) + t * 256 + 8, 32);
        simdgroup_store(C2[t], Cs + sgitg * (NR * 32) + t * 256 + 16, 32);
        simdgroup_store(C3[t], Cs + sgitg * (NR * 32) + t * 256 + 24, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        for (short e = tiisg; e < NR * 32; e += 32) {
            float acc = Cs[e];
            for (short s = 1; s < NSG; s++) acc += Cs[s * (NR * 32) + e];
            const short row = e / 32, tok = e % 32;
            if (r0 + row < args.rows) ((device float *)(dst + (uint64_t)tok * args.dst_tok_stride + (uint64_t)g * args.dst_group_stride))[r0 + row] = acc;
        }
    }
}
#define LLMS_SGMT32AG(NAME, NSG, NRT) \
kernel void NAME(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst, \
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    kernel_llms_mul_mv_q8_sgmt32ag_impl<NSG, NRT>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_SGMT32AG(kernel_llms_mul_mv_q8_0_f32_sgmt32ag_k4r2, 4, 2)
LLMS_SGMT32AG(kernel_llms_mul_mv_q8_0_f32_sgmt32ag_k4r4, 4, 4)

template<short NSG, short NRT>
void kernel_llms_mul_mv_f16_sgmt32a_impl(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst,
                                       threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    constexpr short NR = NRT * 8;
    constexpr short LPR = 32 / NR;
    constexpr short WPL = NR;
    constexpr uint a_bytes = NR * 32 * 2, b_bytes = 32 * 32 * 2, per_sg = a_bytes + b_bytes;
    const int nb = args.K / 32;
    const int r0 = tgpig.x * NR;
    threadgroup char * As = shmem + sgitg * per_sg;
    threadgroup half * Bs = (threadgroup half *)(As + a_bytes);
    threadgroup float * Cs = (threadgroup float *)shmem;
    simdgroup_float8x8 C0[NRT], C1[NRT], C2[NRT], C3[NRT];
    FOR_UNROLL (short t = 0; t < NRT; t++) { C0[t] = make_filled_simdgroup_matrix<float, 8>(0.f); C1[t] = make_filled_simdgroup_matrix<float, 8>(0.f);
                                             C2[t] = make_filled_simdgroup_matrix<float, 8>(0.f); C3[t] = make_filled_simdgroup_matrix<float, 8>(0.f); }
    const short lr = tiisg / LPR, lq = tiisg % LPR;
    const int rr = (r0 + lr < args.rows) ? (r0 + lr) : (args.rows - 1);
    device const char * xrow = src0 + (uint64_t)rr * args.row_bytes;
    const short bt = tiisg / 4, bq = tiisg % 4;
    device const float4 * yt0 = (device const float4 *)(src1 + (uint64_t)bt * args.x_tok_stride) + bq * 2;
    device const float4 * yt1 = (device const float4 *)(src1 + (uint64_t)(bt + 8) * args.x_tok_stride) + bq * 2;
    device const float4 * yt2 = (device const float4 *)(src1 + (uint64_t)(bt + 16) * args.x_tok_stride) + bq * 2;
    device const float4 * yt3 = (device const float4 *)(src1 + (uint64_t)(bt + 24) * args.x_tok_stride) + bq * 2;
    threadgroup half4 * a4 = (threadgroup half4 *)(As + ((uint)lr * 32u + (uint)lq * WPL) * 2u);
    threadgroup half * bs = Bs + (bq * 8) * 32 + bt;
    for (int ib = sgitg; ib < nb; ib += NSG) {
        device const half4 * w4 = (device const half4 *)(xrow + (uint64_t)ib * 64u + (uint64_t)lq * WPL * 2u);
        FOR_UNROLL (short j = 0; j < WPL / 4; j++) a4[j] = w4[j];
        const half4 x0 = half4(clamp(yt0[ib * 8], -65504.0f, 65504.0f)), x1 = half4(clamp(yt0[ib * 8 + 1], -65504.0f, 65504.0f));
        const half4 y0 = half4(clamp(yt1[ib * 8], -65504.0f, 65504.0f)), y1 = half4(clamp(yt1[ib * 8 + 1], -65504.0f, 65504.0f));
        const half4 z0 = half4(clamp(yt2[ib * 8], -65504.0f, 65504.0f)), z1 = half4(clamp(yt2[ib * 8 + 1], -65504.0f, 65504.0f));
        const half4 w0 = half4(clamp(yt3[ib * 8], -65504.0f, 65504.0f)), w1 = half4(clamp(yt3[ib * 8 + 1], -65504.0f, 65504.0f));
        bs[0] = x0.x; bs[32] = x0.y; bs[64] = x0.z; bs[96] = x0.w; bs[128] = x1.x; bs[160] = x1.y; bs[192] = x1.z; bs[224] = x1.w;
        bs[8] = y0.x; bs[40] = y0.y; bs[72] = y0.z; bs[104] = y0.w; bs[136] = y1.x; bs[168] = y1.y; bs[200] = y1.z; bs[232] = y1.w;
        bs[16] = z0.x; bs[48] = z0.y; bs[80] = z0.z; bs[112] = z0.w; bs[144] = z1.x; bs[176] = z1.y; bs[208] = z1.z; bs[240] = z1.w;
        bs[24] = w0.x; bs[56] = w0.y; bs[88] = w0.z; bs[120] = w0.w; bs[152] = w1.x; bs[184] = w1.y; bs[216] = w1.z; bs[248] = w1.w;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short kt = 0; kt < 4; kt++) {
            simdgroup_half8x8 B0, B1, B2, B3;
            simdgroup_load(B0, Bs + kt * 256, 32);
            simdgroup_load(B1, Bs + kt * 256 + 8, 32);
            simdgroup_load(B2, Bs + kt * 256 + 16, 32);
            simdgroup_load(B3, Bs + kt * 256 + 24, 32);
            FOR_UNROLL (short t = 0; t < NRT; t++) {
                simdgroup_half8x8 A; simdgroup_load(A, (threadgroup half *)As + t * 8 * 32 + kt * 8, 32);
                simdgroup_multiply_accumulate(C0[t], A, B0, C0[t]);
                simdgroup_multiply_accumulate(C1[t], A, B1, C1[t]);
                simdgroup_multiply_accumulate(C2[t], A, B2, C2[t]);
                simdgroup_multiply_accumulate(C3[t], A, B3, C3[t]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (short t = 0; t < NRT; t++) {
        simdgroup_store(C0[t], Cs + sgitg * (NR * 32) + t * 256, 32);
        simdgroup_store(C1[t], Cs + sgitg * (NR * 32) + t * 256 + 8, 32);
        simdgroup_store(C2[t], Cs + sgitg * (NR * 32) + t * 256 + 16, 32);
        simdgroup_store(C3[t], Cs + sgitg * (NR * 32) + t * 256 + 24, 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        for (short e = tiisg; e < NR * 32; e += 32) {
            float acc = Cs[e];
            for (short s = 1; s < NSG; s++) acc += Cs[s * (NR * 32) + e];
            const short row = e / 32, tok = e % 32;
            if (r0 + row < args.rows) ((device float *)(dst + (uint64_t)tok * args.dst_tok_stride))[r0 + row] = acc;
        }
    }
}
#define LLMS_SGMT32F(NAME, NSG, NRT) \
kernel void NAME(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst, \
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    kernel_llms_mul_mv_f16_sgmt32a_impl<NSG, NRT>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_SGMT32F(kernel_llms_mul_mv_f16_f32_sgmt32a_k4r2, 4, 2)
LLMS_SGMT32F(kernel_llms_mul_mv_f16_f32_sgmt32a_k4r4, 4, 4)

template<short NSG, short NRT, bool CAN>
void llms_t32x_impl(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst,
                      threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    constexpr short NR = NRT * 8;
    constexpr short LPR = 32 / NR;
    constexpr short WPL = NR;
    constexpr uint a_bytes = NR * 32 * 2;
    const int nb = args.K / 32;
    const int r0 = tgpig.x * NR;
    threadgroup char * As = shmem + sgitg * a_bytes;
    threadgroup float * Cs = (threadgroup float *)shmem;
    simdgroup_float8x8 C[4][NRT];
    FOR_UNROLL (short a = 0; a < 4; a++) FOR_UNROLL (short t = 0; t < NRT; t++) C[a][t] = make_filled_simdgroup_matrix<float, 8>(0.f);
    const short lr = tiisg / LPR, lq = tiisg % LPR;
    const int rr = (r0 + lr < args.rows) ? (r0 + lr) : (args.rows - 1);
    device const char * xrow = src0 + (uint64_t)rr * args.row_bytes;
    threadgroup half4 * a4 = (threadgroup half4 *)(As + ((uint)lr * 32u + (uint)lq * WPL) * 2u);
    device const float * X = (device const float *)src1 + (CAN ? 1 : 0);
    const ulong xs = args.x_tok_stride / 4;
    for (int ib = sgitg; ib < nb; ib += NSG) {
        device const char * b = xrow + (uint64_t)ib * 34u;
        const float d = (float)*(device const half *)b;
        device const packed_char4 * q4 = (device const packed_char4 *)(b + 2 + lq * WPL);
        FOR_UNROLL (short j = 0; j < WPL / 4; j++) { const packed_char4 q = q4[j]; a4[j] = half4(float4(q) * d); }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short kt = 0; kt < 4; kt++) {
            simdgroup_float8x8 A0, A1, A2, A3;
            simdgroup_load(A0, X + 0 * 8 * xs + ib * 32 + kt * 8, xs);
            simdgroup_load(A1, X + 1 * 8 * xs + ib * 32 + kt * 8, xs);
            simdgroup_load(A2, X + 2 * 8 * xs + ib * 32 + kt * 8, xs);
            simdgroup_load(A3, X + 3 * 8 * xs + ib * 32 + kt * 8, xs);
            FOR_UNROLL (short t = 0; t < NRT; t++) {
                simdgroup_half8x8 B;
                simdgroup_load(B, (threadgroup half *)As + t * 8 * 32 + kt * 8, 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(C[0][t], A0, B, C[0][t]);
                simdgroup_multiply_accumulate(C[1][t], A1, B, C[1][t]);
                simdgroup_multiply_accumulate(C[2][t], A2, B, C[2][t]);
                simdgroup_multiply_accumulate(C[3][t], A3, B, C[3][t]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (short a = 0; a < 4; a++) FOR_UNROLL (short t = 0; t < NRT; t++)
        simdgroup_store(C[a][t], Cs + sgitg * (32 * NR) + (a * 8) * NR + t * 8, NR);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        for (short e = tiisg; e < NR * 32; e += 32) {
            float acc = Cs[e];
            for (short s2 = 1; s2 < NSG; s2++) acc += Cs[s2 * (32 * NR) + e];
            const short tok = e / NR, row = e % NR;
            if (r0 + row < args.rows) ((device float *)(dst + (uint64_t)tok * args.dst_tok_stride))[r0 + row] = acc;
        }
    }
}

template<short NSG, short NRT, bool CAN, bool RB = false>
void llms_t32y_impl(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst,
                      threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    constexpr short NR = NRT * 8;
    constexpr short LPR = 32 / NR;
    constexpr short WPL = NR;
    constexpr uint a_bytes = NR * 32 * 2;
    const int nb = args.K / 32;
    const int r0 = tgpig.x * NR;
    threadgroup char * As = shmem + sgitg * a_bytes;
    threadgroup float * Cs = (threadgroup float *)shmem;
    simdgroup_float8x8 C[4][NRT];
    FOR_UNROLL (short a = 0; a < 4; a++) FOR_UNROLL (short t = 0; t < NRT; t++) C[a][t] = make_filled_simdgroup_matrix<float, 8>(0.f);
    const short lr = tiisg / LPR, lq = tiisg % LPR;
    const int rr = (r0 + lr < args.rows) ? (r0 + lr) : (args.rows - 1);
    device const char * xrow = src0 + (uint64_t)rr * args.row_bytes;
    threadgroup half4 * a4 = (threadgroup half4 *)(As + ((uint)lr * 32u + (uint)lq * WPL) * 2u);
    device const float * X = (device const float *)src1 + (CAN ? 1 : 0);
    const ulong xs = args.x_tok_stride / 4;
    for (int ib = sgitg; ib < nb; ib += NSG) {
        device const char * b = xrow + (uint64_t)ib * 34u;
        const float d = (float)*(device const half *)b;
        device const packed_char4 * q4 = (device const packed_char4 *)(b + 2 + lq * WPL);
        FOR_UNROLL (short j = 0; j < WPL / 4; j++) { const packed_char4 q = q4[j]; a4[j] = half4(float4(q) * d); }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short kt = 0; kt < 4; kt++) {
            simdgroup_float8x8 A0, A1, A2, A3;
            simdgroup_load(A0, X + 0 * 8 * xs + ib * 32 + kt * 8, xs);
            simdgroup_load(A1, X + 1 * 8 * xs + ib * 32 + kt * 8, xs);
            simdgroup_load(A2, X + 2 * 8 * xs + ib * 32 + kt * 8, xs);
            simdgroup_load(A3, X + 3 * 8 * xs + ib * 32 + kt * 8, xs);
            FOR_UNROLL (short t = 0; t < NRT; t++) {
                simdgroup_half8x8 B;
                simdgroup_load(B, (threadgroup half *)As + t * 8 * 32 + kt * 8, 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(C[0][t], A0, B, C[0][t]);
                simdgroup_multiply_accumulate(C[1][t], A1, B, C[1][t]);
                simdgroup_multiply_accumulate(C[2][t], A2, B, C[2][t]);
                simdgroup_multiply_accumulate(C[3][t], A3, B, C[3][t]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (short half_n = NSG / 2; half_n >= 1; half_n /= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg >= half_n && sgitg < 2 * half_n) {
            FOR_UNROLL (short a = 0; a < 4; a++) FOR_UNROLL (short t = 0; t < NRT; t++)
                simdgroup_store(C[a][t], Cs + (sgitg - half_n) * (32 * NR) + (a * 8) * NR + t * 8, NR);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg < half_n) {
            FOR_UNROLL (short a = 0; a < 4; a++) FOR_UNROLL (short t = 0; t < NRT; t++) {
                simdgroup_float8x8 P; simdgroup_load(P, Cs + sgitg * (32 * NR) + (a * 8) * NR + t * 8, NR);
                thread auto & pe = P.thread_elements(); thread auto & ce = C[a][t].thread_elements();
                ce[0] += pe[0]; ce[1] += pe[1];
            }
        }
    }
    if (sgitg == 0) {
        FOR_UNROLL (short a = 0; a < 4; a++) FOR_UNROLL (short t = 0; t < NRT; t++) {
            if (RB) { thread auto & ce = C[a][t].thread_elements();
                for (short k = 0; k < 2; k++) { uint bits = as_type<uint>((float)ce[k]); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); ce[k] = as_type<float>(bits & 0xffff0000u); } }
            if (r0 + t * 8 + 8 <= args.rows) simdgroup_store(C[a][t], (device float *)(dst + (uint64_t)(a * 8) * args.dst_tok_stride) + r0 + t * 8, args.dst_tok_stride / 4);
        }
    }
}
#define LLMS_T32X(NAME, NSG, NRT, CAN) \
kernel void NAME(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst, \
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    llms_t32x_impl<NSG, NRT, CAN>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_T32X(kernel_llms_mul_mv_q8_0_f32_t32x_k4r2, 4, 2, false)
LLMS_T32X(kernel_llms_mul_mv_q8_0_f32_t32x_k4r2_c, 4, 2, true)
LLMS_T32X(kernel_llms_mul_mv_q8_0_f32_t32x_k4r4, 4, 4, false)
LLMS_T32X(kernel_llms_mul_mv_q8_0_f32_t32x_k4r4_c, 4, 4, true)
LLMS_T32X(kernel_llms_mul_mv_q8_0_f32_t32x_k8r4, 8, 4, false)
LLMS_T32X(kernel_llms_mul_mv_q8_0_f32_t32x_k8r4_c, 8, 4, true)
#define LLMS_T32Y(NAME, NSG, NRT, CAN) \
kernel void NAME(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst, \
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    llms_t32y_impl<NSG, NRT, CAN>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_T32Y(kernel_llms_mul_mv_q8_0_f32_t32y_k4r2, 4, 2, false)
LLMS_T32Y(kernel_llms_mul_mv_q8_0_f32_t32y_k4r2_c, 4, 2, true)
LLMS_T32Y(kernel_llms_mul_mv_q8_0_f32_t32y_k4r4, 4, 4, false)
LLMS_T32Y(kernel_llms_mul_mv_q8_0_f32_t32y_k4r4_c, 4, 4, true)
LLMS_T32Y(kernel_llms_mul_mv_q8_0_f32_t32y_k8r4, 8, 4, false)
LLMS_T32Y(kernel_llms_mul_mv_q8_0_f32_t32y_k8r4_c, 8, 4, true)

#define LLMS_T32G(NAME, NSG, NRT, CAN) \
kernel void NAME(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst, \
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    llms_t32y_impl<NSG, NRT, CAN>(args, src0 + (ulong)tgpig.z * args.group_bytes, src1 + (ulong)tgpig.z * args.x_group_stride, dst + (ulong)tgpig.z * args.dst_group_stride, shmem, tgpig, tiisg, sgitg); }
LLMS_T32G(kernel_llms_mul_mv_q8_0_f32_t32g_k4r4, 4, 4, false)

#define LLMS_T32YB(NAME, NSG, NRT) \
kernel void NAME(constant llms_sgmh_args & args, device const char * src0, device const char * src1, device char * dst, \
                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    llms_t32y_impl<NSG, NRT, false, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_T32YB(kernel_llms_mul_mv_q8_0_f32_t32y_k4r2_b, 4, 2)
LLMS_T32YB(kernel_llms_mul_mv_q8_0_f32_t32y_k4r4_b, 4, 4)
LLMS_T32YB(kernel_llms_mul_mv_q8_0_f32_t32y_k8r4_b, 8, 4)

#ifndef LLMS_MVB16_CANARY
#define LLMS_MVB16_CANARY 0
#endif
template<short NR0>
static inline void llms_mv_reduce_and_write_b(
        device float * dst_f32,
        float sumf[NR0],
        const int r0,
        const int ne01,
        ushort tiisg,
        ushort sgitg,
        threadgroup char * shmem) {
    constexpr short NW = N_SIMDWIDTH;

    threadgroup float * shmem_f32[NR0];

    for (short row = 0; row < NR0; ++row) {
        shmem_f32[row] = (threadgroup float *) shmem + NW*row;

        if (sgitg == 0) {
            shmem_f32[row][tiisg] = 0.0f;
        }

        sumf[row] = simd_sum(sumf[row]);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0; ++row) {
        if (tiisg == 0) {
            shmem_f32[row][sgitg] = sumf[row];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short row = 0; row < NR0 && r0 + row < ne01; ++row) {
        float tot = simd_sum(shmem_f32[row][tiisg]);

        if (tiisg == 0 && sgitg == 0) {
            uint bits = as_type<uint>(tot);
            if ((bits & 0x7f800000u) != 0x7f800000u) bits += LLMS_MVB16_CANARY ? 0u : (0x7fffu + ((bits >> 16u) & 1u));
            dst_f32[r0 + row] = as_type<float>(bits & 0xffff0000u);
        }
    }
}

template<short NR0, typename args_t>
void llms_mul_mv_q8_0_f32_b_impl(
        args_t args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;

    constexpr short NW = N_SIMDWIDTH;
    constexpr short NQ = 8;

    const int nb = args.ne00/QK8_0;

    const int r0 = tgpig.x*NR0;
    const int r1 = tgpig.y;
    const int im = tgpig.z;

    const uint i12 = im%args.ne12;
    const uint i13 = im/args.ne12;

    const uint64_t offset1 = r1*args.nb11 + (i12)*args.nb12 + (i13)*args.nb13;

    device const float * y = (device const float *) (src1 + offset1);

    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const uint64_t offset0 = (r0 + row)*args.nb01 + (i12/args.r2)*args.nb02 + (i13/args.r3)*args.nb03;

        ax[row] = (device const block_q8_0 *) ((device char *) src0 + offset0);
    }

    float sumf[NR0] = { 0.f };

    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);

    const int ib0 = sgitg*NQ + ix;

    float yl[NQ];

    device const float * yb = y + ib0*QK8_0 + il*NQ;

    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < NR0; row++) {
            device const int8_t * qs = ax[row][ib].qs + il*NQ;

            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) {
                sumq += qs[i] * yl[i];
            }

            sumf[row] += sumq*ax[row][ib].d;
        }

        yb += NSG*NQ*QK8_0;
    }

    device float * dst_f32 = (device float *) dst + (uint64_t)im*args.ne0*args.ne1 + (uint64_t)r1*args.ne0;

    llms_mv_reduce_and_write_b<NR0>(dst_f32, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}

[[host_name("kernel_mul_mv_q8_0_f32_b")]]
kernel void kernel_mul_mv_q8_0_f32_b(
        constant ds4_metal_args_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    llms_mul_mv_q8_0_f32_b_impl<N_R0_Q8_0, constant ds4_metal_args_mul_mv &>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

static inline float llms_q4l_dot8(uint w, float4 a, float4 b) {
    const half2 h0 = as_type<half2>(( w        & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
    const half2 h1 = as_type<half2>(((w >>  4) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
    const half2 h2 = as_type<half2>(((w >>  8) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
    const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
    return ((float)h0.x * a.x + (float)h1.x * a.y) + ((float)h2.x * a.z + (float)h3.x * a.w)
         + ((float)h0.y * b.x + (float)h1.y * b.y) + ((float)h2.y * b.z + (float)h3.y * b.w);
}
template<short NR0, bool RB>
static inline void llms_q4l_mv_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                    threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int K = args.ne00, nb = K / 32;
    const int r0 = tgpig.x * NR0;
    device const float * y = (device const float *) src1;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        device const char * rp = src0 + (ulong)r * args.nb01;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[NR0] = { 0.f };
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ib = sgitg * 8 + ix; ib < nb; ib += NSG * 8) {
        const float4 ya = *((device const float4 *) (y + ib * 32 + il * 8));
        const float4 yb = *((device const float4 *) (y + ib * 32 + il * 8 + 4));
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[row] += llms_q4l_dot8(wq[row][ib * 4 + il], ya, yb) * (float) ws[row][ib];
        }
    }
    if (RB) llms_mv_reduce_and_write_b<NR0>((device float *) dst, sumf, r0, args.ne01, tiisg, sgitg, shmem);
    else    helper_mv_reduce_and_write<NR0>((device float *) dst, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}
[[host_name("kernel_llms_q4l_mv")]]
kernel void kernel_llms_q4l_mv(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                               threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]],
                               ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    llms_q4l_mv_impl<4, false>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}
[[host_name("kernel_llms_q4l_mv_b")]]
kernel void kernel_llms_q4l_mv_b(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                 threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]],
                                 ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    llms_q4l_mv_impl<4, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

template<short NR0>
static inline void llms_q4l_mv_grp_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                        threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int K = args.ne00, nb = K / 32, g = (int)tgpig.z;
    const int r0 = tgpig.x * NR0;
    device const float * y = (device const float *) (src1 + (ulong)g * args.nb11);
    device const char * wg = src0 + (ulong)g * args.nb02;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        device const char * rp = wg + (ulong)r * args.nb01;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[NR0] = { 0.f };
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ib = sgitg * 8 + ix; ib < nb; ib += NSG * 8) {
        const float4 ya = *((device const float4 *) (y + ib * 32 + il * 8));
        const float4 yb = *((device const float4 *) (y + ib * 32 + il * 8 + 4));
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[row] += llms_q4l_dot8(wq[row][ib * 4 + il], ya, yb) * (float) ws[row][ib];
        }
    }
    helper_mv_reduce_and_write<NR0>((device float *) dst + (ulong)g * args.ne01, sumf, r0, args.ne01, tiisg, sgitg, shmem);
}
[[host_name("kernel_llms_q4l_mv_grp")]]
kernel void kernel_llms_q4l_mv_grp(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                   threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]],
                                   ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    llms_q4l_mv_grp_impl<4>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg);
}

kernel void kernel_llms_act_sq_acc(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                   uint i [[thread_position_in_grid]]) {
    (void)src0;
    if ((int)i < args.ne00) { const float v = ((device const float *) src1)[i]; ((device float *) dst)[i] += v * v; }
}

#ifdef DS4_METAL_HC_STABLE
static inline float4 llms_d2_sigmoid(float4 z)  { return 0.5f * tanh(0.5f * z) + 0.5f; }
static inline float4 llms_d2_twice_sigmoid(float4 z) { return 1.0f + tanh(0.5f * z); }
#else
static inline float4 llms_d2_sigmoid(float4 z)  { return 1.0f / (1.0f + exp(-z)); }
static inline float4 llms_d2_twice_sigmoid(float4 z) { return 2.0f / (1.0f + exp(-z)); }
#endif
struct llms_q4l2_args { uint ga, gb, sk, canary; int iters; float eps; };
[[host_name("kernel_llms_q4l_mv_b2")]]
kernel void kernel_llms_q4l_mv_b2(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]],
        device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]],
        constant llms_q4l2_args & p [[buffer(7)]], device const float * mix [[buffer(8)]], device const float * scale [[buffer(9)]],
        device const float * base [[buffer(10)]], device float * out [[buffer(11)]],
        threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    if (tgpig.x < p.ga) { llms_q4l_mv_impl<4, true>(aa, wa, src1, da, shmem, tgpig, tiisg, sgitg); return; }
    if (tgpig.x < p.ga + p.gb) { llms_q4l_mv_impl<4, true>(ab, wb, src1, db, shmem, uint3(tgpig.x - p.ga, tgpig.y, tgpig.z), tiisg, sgitg); return; }
    if (!p.sk || sgitg != 0 || tiisg != 0) return;

    const float epsv = p.eps, pre_scale = scale[0], post_scale = scale[1], comb_scale = scale[2];
    const float4 pre_z = *((device const float4 *) mix) * pre_scale + *((device const float4 *) base);
    *((device float4 *) out) = llms_d2_sigmoid(pre_z) + epsv;
    const float4 post_z = *((device const float4 *) (mix + 4)) * post_scale + *((device const float4 *) (base + 4));
    *((device float4 *) (out + 4)) = llms_d2_twice_sigmoid(post_z);
    float4 r0 = *((device const float4 *) (mix +  8)) * comb_scale + *((device const float4 *) (base +  8));
    float4 r1 = *((device const float4 *) (mix + 12)) * comb_scale + *((device const float4 *) (base + 12));
    float4 r2 = *((device const float4 *) (mix + 16)) * comb_scale + *((device const float4 *) (base + 16));
    float4 r3 = *((device const float4 *) (mix + 20)) * comb_scale + *((device const float4 *) (base + 20));
    const float m0 = max(max(r0.x, r0.y), max(r0.z, r0.w));
    const float m1 = max(max(r1.x, r1.y), max(r1.z, r1.w));
    const float m2 = max(max(r2.x, r2.y), max(r2.z, r2.w));
    const float m3 = max(max(r3.x, r3.y), max(r3.z, r3.w));
    r0 = exp(r0 - m0);
    r1 = exp(r1 - m1);
    r2 = exp(r2 - m2);
    r3 = exp(r3 - m3);
    r0 = r0 * (1.0f / (r0.x + r0.y + r0.z + r0.w)) + epsv;
    r1 = r1 * (1.0f / (r1.x + r1.y + r1.z + r1.w)) + epsv;
    r2 = r2 * (1.0f / (r2.x + r2.y + r2.z + r2.w)) + epsv;
    r3 = r3 * (1.0f / (r3.x + r3.y + r3.z + r3.w)) + epsv;
    float4 col_inv = 1.0f / (r0 + r1 + r2 + r3 + epsv);
    r0 *= col_inv;
    r1 *= col_inv;
    r2 *= col_inv;
    r3 *= col_inv;
    const int iters = p.canary ? p.iters / 2 : p.iters;
    for (int iter = 1; iter < iters; ++iter) {
        r0 *= 1.0f / (r0.x + r0.y + r0.z + r0.w + epsv);
        r1 *= 1.0f / (r1.x + r1.y + r1.z + r1.w + epsv);
        r2 *= 1.0f / (r2.x + r2.y + r2.z + r2.w + epsv);
        r3 *= 1.0f / (r3.x + r3.y + r3.z + r3.w + epsv);
        col_inv = 1.0f / (r0 + r1 + r2 + r3 + epsv);
        r0 *= col_inv;
        r1 *= col_inv;
        r2 *= col_inv;
        r3 *= col_inv;
    }
    *((device float4 *) (out +  8)) = r0;
    *((device float4 *) (out + 12)) = r1;
    *((device float4 *) (out + 16)) = r2;
    *((device float4 *) (out + 20)) = r3;
}

template<short NR0, short KC, bool RB>
static inline void llms_q4l_mv_k_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                      threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int K = args.ne00, nb = K / 32;
    const int r0 = tgpig.x * NR0;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        device const char * rp = src0 + (ulong)r * args.nb01;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[KC][NR0];
    FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ib = sgitg * 8 + ix; ib < nb; ib += NSG * 8) {
        float4 ya[KC], yb[KC];
        FOR_UNROLL (short c = 0; c < KC; ++c) {
            device const float * y = (device const float *) (src1 + (ulong)c * args.nb11);
            ya[c] = *((device const float4 *) (y + ib * 32 + il * 8));
            yb[c] = *((device const float4 *) (y + ib * 32 + il * 8 + 4));
        }
        float nxs[KC]; FOR_UNROLL (short c = 0; c < KC; ++c) nxs[c] = -1032.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const uint w = wq[row][ib * 4 + il];
            const float sc = (float) ws[row][ib];
            const half2 h0 = as_type<half2>(( w        & 0x000F000Fu) | 0x64006400u);
            const half2 h1 = as_type<half2>(((w >>  4) & 0x000F000Fu) | 0x64006400u);
            const half2 h2 = as_type<half2>(((w >>  8) & 0x000F000Fu) | 0x64006400u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u);
#if LLMS_Q4L_HALF2
            FOR_UNROLL (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
#else
            FOR_UNROLL (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
#endif
        }
    }
#ifndef LLMS_Q4L_CE3
#define LLMS_Q4L_CE3 0
#endif
#ifndef LLMS_Q4L_HALF2
#define LLMS_Q4L_HALF2 0
#endif
#if LLMS_Q4L_CE

    if (NSG == 2 && RB && ((NR0 == 4 && KC == 2) || (LLMS_Q4L_CE3 && ((NR0 == 4 && KC == 4) || (NR0 == 8 && KC == 3))))) {
        threadgroup float *partial = (threadgroup float *)shmem;
        device float *dst_f = (device float *)dst;
        FOR_UNROLL (short c = 0; c < KC; ++c) {
            if (c) threadgroup_barrier(mem_flags::mem_threadgroup);
            FOR_UNROLL (short row = 0; row < NR0; ++row) {
                float v = simd_sum(sumf[c][row]);
                if (tiisg == 0) partial[row * NSG + sgitg] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgitg == 0) FOR_UNROLL (short row = 0; row < NR0; ++row) {
                float v = tiisg < NSG ? partial[row * NSG + tiisg] : 0.f;
                float tot = simd_sum(v);
                if (tiisg == 0 && r0 + row < args.ne01) {
                    if (RB) { uint bits = as_type<uint>(tot); if ((bits & 0x7f800000u) != 0x7f800000u) bits += LLMS_MVB16_CANARY ? 0u : (0x7fffu + ((bits >> 16u) & 1u)); tot = as_type<float>(bits & 0xffff0000u); }
                    dst_f[(ulong)c * (ulong)args.ne01 + (ulong)(r0 + row)] = tot;
                }
            }
        }
        return;
    }
#endif
    FOR_UNROLL (short c = 0; c < KC; ++c) {
        if (c) threadgroup_barrier(mem_flags::mem_threadgroup);
        device float * dc = (device float *) (dst + (ulong)c * (ulong)args.ne01 * 4u);
        if (RB) llms_mv_reduce_and_write_b<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
        else    helper_mv_reduce_and_write<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
    }
}

template<short NR0, short KC, bool RB>
static inline void llms_q4l_mv_kxh_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                      threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_nsg & 0xFF; const bool LEAN = (FC_mul_mv_nsg & 0x100) != 0;
    const int K = args.ne00, nb = K / 32;
    const int r0 = tgpig.x * NR0;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        device const char * rp = src0 + (ulong)r * args.nb01;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[KC][NR0];
    FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ib = sgitg * 8 + ix; ib < nb; ib += NSG * 8) {
        float4 ya[KC], yb[KC];
        FOR_UNROLL (short c = 0; c < KC; ++c) {
            device const half * y = (device const half *) src1 + (ulong)c * (ulong)args.ne00;
            ya[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8)));
            yb[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8 + 4)));
        }
        float nxs[KC]; FOR_UNROLL (short c = 0; c < KC; ++c) nxs[c] = -1032.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const uint w = wq[row][ib * 4 + il];
            const float sc = (float) ws[row][ib];
            const half2 h0 = as_type<half2>(( w        & 0x000F000Fu) | 0x64006400u);
            const half2 h1 = as_type<half2>(((w >>  4) & 0x000F000Fu) | 0x64006400u);
            const half2 h2 = as_type<half2>(((w >>  8) & 0x000F000Fu) | 0x64006400u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u);
            FOR_UNROLL (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
        }
    }
#ifndef LLMS_Q4L_LEAN2_OFF
    if (LEAN && NSG == 2) {
        threadgroup float * part = (threadgroup float *) shmem;
        FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float v = simd_sum(sumf[c][row]);
            if (sgitg == 1 && tiisg == 0) part[c * NR0 + row] = v;
            sumf[c][row] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0 && tiisg == 0) FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (r0 + row >= args.ne01) continue;
            float tot = (sumf[c][row] + part[c * NR0 + row]) + 0.0f;
            if (RB) { uint bits = as_type<uint>(tot); if ((bits & 0x7f800000u) != 0x7f800000u) bits += LLMS_MVB16_CANARY ? 0u : (0x7fffu + ((bits >> 16u) & 1u)); tot = as_type<float>(bits & 0xffff0000u); }
            ((device float *) (dst + (ulong)c * (ulong)args.ne01 * 4u))[r0 + row] = tot;
        }
        return;
    }
#endif
    FOR_UNROLL (short c = 0; c < KC; ++c) {
        if (c) threadgroup_barrier(mem_flags::mem_threadgroup);
        device float * dc = (device float *) (dst + (ulong)c * (ulong)args.ne01 * 4u);
        if (RB) llms_mv_reduce_and_write_b<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
        else    helper_mv_reduce_and_write<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
    }
}
#define LLMS_Q4KBXH(NR, KCOL) \
[[host_name("kernel_llms_q4l_mv_k" #KCOL "_r" #NR "_bxh")]] \
kernel void kernel_llms_q4l_mv_k##KCOL##_r##NR##_bxh(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, \
    threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    llms_q4l_mv_kxh_impl<NR, KCOL, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_Q4KBXH(4, 2)
LLMS_Q4KBXH(8, 2)
LLMS_Q4KBXH(4, 3)
LLMS_Q4KBXH(8, 3)
LLMS_Q4KBXH(4, 5)
LLMS_Q4KBXH(4, 6)
LLMS_Q4KBXH(4, 7)
LLMS_Q4KBXH(4, 8)
LLMS_Q4KBXH(4, 4)

kernel void kernel_llms_f32_to_f16_rows(device const float4 * src [[buffer(0)]], device half4 * dst [[buffer(1)]], constant uint * cv [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
    const uint n4 = cv[0], rs4 = cv[1], rows = cv[2];
    if (gid >= n4 * rows) return;
    const uint r = gid / n4, i = gid - r * n4;
    dst[r * n4 + i] = half4(clamp(src[r * rs4 + i], -65504.0f, 65504.0f));
}

template<typename W4, short NR0, short KC>
static inline void llms_f16_mv_k_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                      threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int K = args.ne00, nb = K / 32;
    const int r0 = tgpig.x * NR0;
    device const W4 * wr[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        wr[row] = (device const W4 *) (src0 + (ulong)r * args.nb01);
    }
    float sumf[KC][NR0];
    FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ib = sgitg * 8 + ix; ib < nb; ib += NSG * 8) {
        float4 ya[KC], yb[KC];
        FOR_UNROLL (short c = 0; c < KC; ++c) {
            device const float * y = (device const float *) (src1 + (ulong)c * args.nb11);
            ya[c] = *((device const float4 *) (y + ib * 32 + il * 8));
            yb[c] = *((device const float4 *) (y + ib * 32 + il * 8 + 4));
        }
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float4 wa = float4(wr[row][ib * 8 + il * 2]), wb = float4(wr[row][ib * 8 + il * 2 + 1]);
            FOR_UNROLL (short c = 0; c < KC; ++c) sumf[c][row] += dot(wa, ya[c]) + dot(wb, yb[c]);
        }
    }
    FOR_UNROLL (short c = 0; c < KC; ++c) {
        if (c) threadgroup_barrier(mem_flags::mem_threadgroup);
        device float * dc = (device float *) (dst + (ulong)c * (ulong)args.ne01 * 4u);
        helper_mv_reduce_and_write<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
    }
}
#define LLMS_F16K(T, W4, NR, KCOL) \
[[host_name("kernel_llms_" #T "_mv_k" #KCOL "_r" #NR)]] \
kernel void kernel_llms_##T##_mv_k##KCOL##_r##NR(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, \
        threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    llms_f16_mv_k_impl<W4, NR, KCOL>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_F16K(f16, half4, 2, 2)
LLMS_F16K(f16, half4, 4, 2)
LLMS_F16K(f16, half4, 8, 2)
LLMS_F16K(bf16, bfloat4, 2, 2)
LLMS_F16K(bf16, bfloat4, 4, 2)
LLMS_F16K(bf16, bfloat4, 8, 2)
LLMS_F16K(f16, half4, 2, 3)
LLMS_F16K(bf16, bfloat4, 2, 3)
LLMS_F16K(f16, half4, 2, 4)
LLMS_F16K(bf16, bfloat4, 2, 4)

template<short NR0, short KC>
static inline void llms_mx8_mv_k_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                      threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int K = args.ne00, nb = K / 32;
    const int r0 = tgpig.x * NR0;
    device const char4 * wq[NR0]; device const char * we[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        device const char * rp = src0 + (ulong)r * args.nb01;
        wq[row] = (device const char4 *) rp; we[row] = rp + K;
    }
    float sumf[KC][NR0];
    FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ib = sgitg * 8 + ix; ib < nb; ib += NSG * 8) {
        float4 ya[KC], yb[KC];
        FOR_UNROLL (short c = 0; c < KC; ++c) {
            device const float * y = (device const float *) (src1 + (ulong)c * args.nb11);
            ya[c] = *((device const float4 *) (y + ib * 32 + il * 8));
            yb[c] = *((device const float4 *) (y + ib * 32 + il * 8 + 4));
        }
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float s = as_type<float>((uint)((int)we[row][ib] + 127) << 23);
            const float4 wa = float4(wq[row][ib * 8 + il * 2]) * s, wb = float4(wq[row][ib * 8 + il * 2 + 1]) * s;
            FOR_UNROLL (short c = 0; c < KC; ++c) sumf[c][row] += dot(wa, ya[c]) + dot(wb, yb[c]);
        }
    }
    FOR_UNROLL (short c = 0; c < KC; ++c) {
        if (c) threadgroup_barrier(mem_flags::mem_threadgroup);
        device float * dc = (device float *) (dst + (ulong)c * (ulong)args.ne01 * 4u);
        helper_mv_reduce_and_write<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
    }
}
#define LLMS_MX8K(NR, KCOL) \
[[host_name("kernel_llms_mx8_mv_k" #KCOL "_r" #NR)]] \
kernel void kernel_llms_mx8_mv_k##KCOL##_r##NR(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, \
        threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    llms_mx8_mv_k_impl<NR, KCOL>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_MX8K(2, 2)
LLMS_MX8K(4, 2)
LLMS_MX8K(8, 2)
LLMS_MX8K(2, 3)
LLMS_MX8K(2, 4)
LLMS_MX8K(2, 5)
LLMS_MX8K(2, 6)
LLMS_MX8K(2, 7)
LLMS_MX8K(2, 8)
#undef LLMS_MX8K
LLMS_F16K(f16, half4, 2, 5)
LLMS_F16K(bf16, bfloat4, 2, 5)
LLMS_F16K(f16, half4, 2, 6)
LLMS_F16K(bf16, bfloat4, 2, 6)
LLMS_F16K(f16, half4, 2, 7)
LLMS_F16K(bf16, bfloat4, 2, 7)
LLMS_F16K(f16, half4, 2, 8)
LLMS_F16K(bf16, bfloat4, 2, 8)
#undef LLMS_F16K
#define LLMS_Q4K(NR, KCOL) \
[[host_name("kernel_llms_q4l_mv_k" #KCOL "_r" #NR "_b")]] \
kernel void kernel_llms_q4l_mv_k##KCOL##_r##NR##_b(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, \
        threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    llms_q4l_mv_k_impl<NR, KCOL, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_Q4K(4, 2)
LLMS_Q4K(4, 3)
LLMS_Q4K(4, 4)
LLMS_Q4K(8, 2)
LLMS_Q4K(8, 3)
LLMS_Q4K(8, 4)
LLMS_Q4K(4, 5)
LLMS_Q4K(4, 6)
LLMS_Q4K(4, 7)
LLMS_Q4K(4, 8)
#undef LLMS_Q4K
#define LLMS_Q4KF(NR, KCOL) \
[[host_name("kernel_llms_q4l_mv_k" #KCOL "_r" #NR "_f")]] \
kernel void kernel_llms_q4l_mv_k##KCOL##_r##NR##_f(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, \
        threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    llms_q4l_mv_k_impl<NR, KCOL, false>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_Q4KF(4, 4)
LLMS_Q4KF(8, 2)
LLMS_Q4KF(4, 2)
LLMS_Q4KF(8, 3)
LLMS_Q4KF(4, 5)
LLMS_Q4KF(4, 6)
LLMS_Q4KF(4, 7)
LLMS_Q4KF(4, 8)
#undef LLMS_Q4KF

template<short NR0, short KC>
static inline void llms_q4l_mv_kg_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                       threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int K = args.ne00, nb = K / 32, g = (int)tgpig.z;
    const int r0 = tgpig.x * NR0;
    device const char * wg = src0 + (ulong)g * args.nb02;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        device const char * rp = wg + (ulong)r * args.nb01;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[KC][NR0];
    FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ib = sgitg * 8 + ix; ib < nb; ib += NSG * 8) {
        float4 ya[KC], yb[KC];
        FOR_UNROLL (short c = 0; c < KC; ++c) {
            device const float * y = (device const float *) (src1 + (ulong)g * args.nb11 + (ulong)c * args.nb12);
            ya[c] = *((device const float4 *) (y + ib * 32 + il * 8));
            yb[c] = *((device const float4 *) (y + ib * 32 + il * 8 + 4));
        }
        float nxs[KC]; FOR_UNROLL (short c = 0; c < KC; ++c) nxs[c] = -1032.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const uint w = wq[row][ib * 4 + il];
            const float sc = (float) ws[row][ib];
            const half2 h0 = as_type<half2>(( w        & 0x000F000Fu) | 0x64006400u);
            const half2 h1 = as_type<half2>(((w >>  4) & 0x000F000Fu) | 0x64006400u);
            const half2 h2 = as_type<half2>(((w >>  8) & 0x000F000Fu) | 0x64006400u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u);
            FOR_UNROLL (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
        }
    }
    FOR_UNROLL (short c = 0; c < KC; ++c) {
        if (c) threadgroup_barrier(mem_flags::mem_threadgroup);
        device float * dc = (device float *) (dst + (ulong)c * args.nb13) + (ulong)g * args.ne01;
        llms_mv_reduce_and_write_b<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
    }
}
#define LLMS_Q4KG(KCOL) \
[[host_name("kernel_llms_q4l_mv_kg" #KCOL)]] \
kernel void kernel_llms_q4l_mv_kg##KCOL(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, \
        threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    llms_q4l_mv_kg_impl<4, KCOL>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_Q4KG(2)
LLMS_Q4KG(3)
LLMS_Q4KG(4)
LLMS_Q4KG(5)
LLMS_Q4KG(6)
LLMS_Q4KG(7)
LLMS_Q4KG(8)
#undef LLMS_Q4KG

struct llms_q4g_args { int K; int R; int C; int rb; };
kernel void kernel_llms_q4g64(constant llms_q4g_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]],
        device float * dst [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint tgx [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int K = a.K, nb = K / 32, r0 = (int)tgx * 64, C = a.C; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    threadgroup float * Ws = sh;
    threadgroup float * Xs = sh + 64 * 32;
    simdgroup_float8x8 acc[8];
    for (int t = 0; t < 8; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src0 + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    for (int b = 0; b < nb; b++) {
        { const uint w = wq[b * 4 + wl]; const float sc = (float)ws[b];
          threadgroup float * o = Ws + wr * 32 + wl * 8;
          for (int j = 0; j < 4; j++) { o[2 * j] = ((float)(int)((w >> (8 * j)) & 15u) - 8.f) * sc; o[2 * j + 1] = ((float)(int)((w >> (8 * j + 4)) & 15u) - 8.f) * sc; } }
        for (int i = tid; i < 32 * 64; i += 256) { const int c = i >> 5, k = i & 31; Xs[k * 64 + c] = c < C ? x[(ulong)c * K + b * 32 + k] : 0.f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 32 + kk * 8, 32);
            for (int t = 0; t < 8; t++) { simdgroup_float8x8 Bm; simdgroup_load(Bm, Xs + kk * 8 * 64 + t * 8, 64); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < 8; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 64 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) {
            float v = sh[c * 64 + r];
            if (a.rb) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * a.R + r0 + r] = v;
        }
    }
}

struct llms_q4gs_args { int K; int R; int C; int rb; int xs; int xg; int ds; int pad; ulong wg; };
kernel void kernel_llms_q4g64s(constant llms_q4gs_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x0 [[buffer(2)]],
        device float * dst0 [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint3 tgp [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int K = a.K, nb = K / 32, r0 = (int)tgp.x * 64, C = a.C, g = (int)tgp.z; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    device const char * src = src0 + (ulong)g * a.wg; device const float * x = x0 + (ulong)g * (ulong)a.xg; device float * dst = dst0 + (ulong)g * (ulong)a.R;
    threadgroup float * Ws = sh;
    threadgroup float * Xs = sh + 64 * 32;
    simdgroup_float8x8 acc[8];
    for (int t = 0; t < 8; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    for (int b = 0; b < nb; b++) {
        { const uint w = wq[b * 4 + wl]; const float sc = (float)ws[b];
          threadgroup float * o = Ws + wr * 32 + wl * 8;
          for (int j = 0; j < 4; j++) { o[2 * j] = ((float)(int)((w >> (8 * j)) & 15u) - 8.f) * sc; o[2 * j + 1] = ((float)(int)((w >> (8 * j + 4)) & 15u) - 8.f) * sc; } }
        for (int i = tid; i < 32 * 64; i += 256) { const int c = i >> 5, k = i & 31; Xs[k * 64 + c] = c < C ? x[(ulong)c * (ulong)a.xs + b * 32 + k] : 0.f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 32 + kk * 8, 32);
            for (int t = 0; t < 8; t++) { simdgroup_float8x8 Bm; simdgroup_load(Bm, Xs + kk * 8 * 64 + t * 8, 64); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < 8; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 64 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) {
            float v = sh[c * 64 + r];
            if (a.rb) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * (ulong)a.ds + r0 + r] = v;
        }
    }
}

template<short NR0, short KC, bool RB>
static inline void llms_offset32_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                      threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_nsg;
    const int K = args.ne00, nb = K / 32;
    const int r0 = tgpig.x * NR0;
    uint rowoff[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        rowoff[row] = uint(min(r0 + row, args.ne01 - 1)) * uint(args.nb01);
    }
    float sumf[KC][NR0];
    FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ib = sgitg * 8 + ix; ib < nb; ib += NSG * 8) {
        float4 ya[KC], yb[KC];
        FOR_UNROLL (short c = 0; c < KC; ++c) {
            device const float * y = (device const float *) (src1 + (ulong)c * args.nb11);
            ya[c] = *((device const float4 *) (y + ib * 32 + il * 8));
            yb[c] = *((device const float4 *) (y + ib * 32 + il * 8 + 4));
        }
        float nxs[KC]; FOR_UNROLL (short c = 0; c < KC; ++c) nxs[c] = -1032.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const uint w = *((device const uint *)(src0 + (ulong)(rowoff[row] + uint(ib * 16 + il * 4))));
            const float sc = (float)llms_q4s_dec(*((device const uchar *)(src0 + (ulong)(rowoff[row] + uint(K / 2 + ib)))));
            const half2 h0 = as_type<half2>(( w        & 0x000F000Fu) | 0x64006400u);
            const half2 h1 = as_type<half2>(((w >>  4) & 0x000F000Fu) | 0x64006400u);
            const half2 h2 = as_type<half2>(((w >>  8) & 0x000F000Fu) | 0x64006400u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u);
            FOR_UNROLL (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
        }
    }
    FOR_UNROLL (short c = 0; c < KC; ++c) {
        if (c) threadgroup_barrier(mem_flags::mem_threadgroup);
        device float * dc = (device float *) (dst + (ulong)c * (ulong)args.ne01 * 4u);
        if (RB) llms_mv_reduce_and_write_b<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
        else    helper_mv_reduce_and_write<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
    }
}
kernel void kernel_llms_q4l_off32_f(constant ds4_metal_args_mul_mv &a [[buffer(0)]], device const char *w [[buffer(1)]],device const char *x [[buffer(2)]],device char *y [[buffer(3)]],threadgroup char *s [[threadgroup(0)]],uint3 t [[threadgroup_position_in_grid]],ushort l [[thread_index_in_simdgroup]],ushort g [[simdgroup_index_in_threadgroup]]){llms_offset32_impl<8,4,false>(a,w,x,y,s,t,l,g);}

kernel void kernel_llms_off32_k2_r8_b(constant ds4_metal_args_mul_mv &a [[buffer(0)]], device const char *w [[buffer(1)]],device const char *x [[buffer(2)]],device char *y [[buffer(3)]],threadgroup char *s [[threadgroup(0)]],uint3 t [[threadgroup_position_in_grid]],ushort l [[thread_index_in_simdgroup]],ushort g [[simdgroup_index_in_threadgroup]]) { llms_offset32_impl<8,2,true>(a,w,x,y,s,t,l,g); }
kernel void kernel_llms_off32_k2_r8_f(constant ds4_metal_args_mul_mv &a [[buffer(0)]], device const char *w [[buffer(1)]],device const char *x [[buffer(2)]],device char *y [[buffer(3)]],threadgroup char *s [[threadgroup(0)]],uint3 t [[threadgroup_position_in_grid]],ushort l [[thread_index_in_simdgroup]],ushort g [[simdgroup_index_in_threadgroup]]) { llms_offset32_impl<8,2,false>(a,w,x,y,s,t,l,g); }
kernel void kernel_llms_off32_k3_r8_b(constant ds4_metal_args_mul_mv &a [[buffer(0)]], device const char *w [[buffer(1)]],device const char *x [[buffer(2)]],device char *y [[buffer(3)]],threadgroup char *s [[threadgroup(0)]],uint3 t [[threadgroup_position_in_grid]],ushort l [[thread_index_in_simdgroup]],ushort g [[simdgroup_index_in_threadgroup]]) { llms_offset32_impl<8,3,true>(a,w,x,y,s,t,l,g); }
kernel void kernel_llms_off32_k3_r8_f(constant ds4_metal_args_mul_mv &a [[buffer(0)]], device const char *w [[buffer(1)]],device const char *x [[buffer(2)]],device char *y [[buffer(3)]],threadgroup char *s [[threadgroup(0)]],uint3 t [[threadgroup_position_in_grid]],ushort l [[thread_index_in_simdgroup]],ushort g [[simdgroup_index_in_threadgroup]]) { llms_offset32_impl<8,3,false>(a,w,x,y,s,t,l,g); }
kernel void kernel_llms_off32_k4_r8_b(constant ds4_metal_args_mul_mv &a [[buffer(0)]], device const char *w [[buffer(1)]],device const char *x [[buffer(2)]],device char *y [[buffer(3)]],threadgroup char *s [[threadgroup(0)]],uint3 t [[threadgroup_position_in_grid]],ushort l [[thread_index_in_simdgroup]],ushort g [[simdgroup_index_in_threadgroup]]) { llms_offset32_impl<8,4,true>(a,w,x,y,s,t,l,g); }
kernel void kernel_llms_off32_k4_r8_f(constant ds4_metal_args_mul_mv &a [[buffer(0)]], device const char *w [[buffer(1)]],device const char *x [[buffer(2)]],device char *y [[buffer(3)]],threadgroup char *s [[threadgroup(0)]],uint3 t [[threadgroup_position_in_grid]],ushort l [[thread_index_in_simdgroup]],ushort g [[simdgroup_index_in_threadgroup]]) { llms_offset32_impl<8,4,false>(a,w,x,y,s,t,l,g); }

struct llms_q4g_ks_args { int K; int R; int C; int rb; int S; };
kernel void kernel_llms_q4g64_ks(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]],
        device coherent(device) float * part [[buffer(4)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int K = a.K, nb = K / 32, r0 = (int)tg.x * 64, C = a.C, S = a.S, s = (int)tg.y; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup float * Ws = sh;
    threadgroup float * Xs = sh + 64 * 32;
    simdgroup_float8x8 acc[8];
    for (int t = 0; t < 8; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src0 + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    for (int b = b0; b < b1; b++) {
        { const uint w = wq[b * 4 + wl]; const float sc = (float)ws[b];
          threadgroup float * o = Ws + wr * 32 + wl * 8;
          for (int j = 0; j < 4; j++) { o[2 * j] = ((float)(int)((w >> (8 * j)) & 15u) - 8.f) * sc; o[2 * j + 1] = ((float)(int)((w >> (8 * j + 4)) & 15u) - 8.f) * sc; } }
        for (int i = tid; i < 32 * 64; i += 256) { const int c = i >> 5, k = i & 31; Xs[c * 32 + k] = c < C ? x[(ulong)c * K + b * 32 + k] : 0.f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 32 + kk * 8, 32);
            for (int t = 0; t < 8; t++) { simdgroup_float8x8 Bm; simdgroup_load(Bm, Xs + t * 8 * 32 + kk * 8, 32, ulong2(0, 0), true); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < 8; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 64 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) part[((ulong)s * C + c) * a.R + r0 + r] = sh[c * 64 + r];
    }
}

kernel void kernel_llms_q4g64_ksc(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]],
        device coherent(device) float * part [[buffer(4)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int K = a.K, nb = K / 32, r0 = (int)tg.x * 64, C = a.C, S = a.S, s = (int)tg.y; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    const int nt = (C + 7) / 8;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup float * Ws = sh;
    threadgroup float * Xs = sh + 64 * 32;
    simdgroup_float8x8 acc[8];
    for (int t = 0; t < 8; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src0 + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    for (int b = b0; b < b1; b++) {
        { const uint w = wq[b * 4 + wl]; const float sc = (float)ws[b];
          threadgroup float * o = Ws + wr * 32 + wl * 8;
          for (int j = 0; j < 4; j++) { o[2 * j] = ((float)(int)((w >> (8 * j)) & 15u) - 8.f) * sc; o[2 * j + 1] = ((float)(int)((w >> (8 * j + 4)) & 15u) - 8.f) * sc; } }
        for (int i = tid; i < 32 * 64; i += 256) { const int c = i >> 5, k = i & 31; Xs[c * 32 + k] = c < C ? x[(ulong)c * K + b * 32 + k] : 0.f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 32 + kk * 8, 32);
            for (int t = 0; t < nt; t++) { simdgroup_float8x8 Bm; simdgroup_load(Bm, Xs + t * 8 * 32 + kk * 8, 32, ulong2(0, 0), true); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < 8; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 64 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) part[((ulong)s * C + c) * a.R + r0 + r] = sh[c * 64 + r];
    }
}
kernel void kernel_llms_q4g64_ksr(constant llms_q4g_ks_args & a [[buffer(0)]], device const float * part [[buffer(4)]], device float * dst [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    const ulong n = (ulong)a.C * a.R; if (gid >= n) return;
    float v = 0.f; for (int s = 0; s < a.S; s++) v += part[(ulong)s * n + gid];
    if (a.rb) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
    dst[gid] = v;
}

template<int NT>
static inline void llms_q4g64_ks_impl(constant llms_q4g_ks_args & a, device const char * src0, device const float * x, device coherent(device) float * part, threadgroup float * sh, uint2 tg, ushort tid, ushort sg) {
    const int K = a.K, nb = K / 32, r0 = (int)tg.x * 64, C = a.C, S = a.S, s = (int)tg.y; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup float * Ws = sh;
    threadgroup float * Xs = sh + 64 * 32;
    simdgroup_float8x8 acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src0 + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    for (int b = b0; b < b1; b++) {
        { const uint w = wq[b * 4 + wl]; const float sc = (float)ws[b];
          threadgroup float * o = Ws + wr * 32 + wl * 8;
          for (int j = 0; j < 4; j++) { o[2 * j] = ((float)(int)((w >> (8 * j)) & 15u) - 8.f) * sc; o[2 * j + 1] = ((float)(int)((w >> (8 * j + 4)) & 15u) - 8.f) * sc; } }
        for (int i = tid; i < 32 * NT * 8; i += 256) { const int c = i >> 5, k = i & 31; Xs[c * 32 + k] = c < C ? x[(ulong)c * K + b * 32 + k] : 0.f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 32 + kk * 8, 32);
            for (int t = 0; t < NT; t++) { simdgroup_float8x8 Bm; simdgroup_load(Bm, Xs + t * 8 * 32 + kk * 8, 32, ulong2(0, 0), true); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < NT; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) part[((ulong)s * C + c) * a.R + r0 + r] = sh[c * 64 + r];
    }
}
kernel void kernel_llms_q4g64_ks_nt1(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device coherent(device) float * part [[buffer(4)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ks_impl<1>(a, src0, x, part, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ks_nt2(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device coherent(device) float * part [[buffer(4)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ks_impl<2>(a, src0, x, part, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ks_nt3(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device coherent(device) float * part [[buffer(4)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ks_impl<3>(a, src0, x, part, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ks_nt4(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device coherent(device) float * part [[buffer(4)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ks_impl<4>(a, src0, x, part, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ks_nt8(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device coherent(device) float * part [[buffer(4)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ks_impl<8>(a, src0, x, part, sh, tg, tid, sg); }

template<int NT>
static inline void llms_q4g64_ksd_impl(constant llms_q4g_ks_args & a, device const char * src0, device const float * x, device float * dst, threadgroup float * sh, uint2 tg, ushort tid, ushort sg) {
    const int K = a.K, nb = K / 32, r0 = (int)tg.x * 64, C = a.C, S = a.S, s = (int)tg.y; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup float * Ws = sh;
    threadgroup float * Xs = sh + 64 * 32;
    simdgroup_float8x8 acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src0 + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    for (int b = b0; b < b1; b++) {
        { const uint w = wq[b * 4 + wl]; const float sc = (float)ws[b];
          threadgroup float * o = Ws + wr * 32 + wl * 8;
          for (int j = 0; j < 4; j++) { o[2 * j] = ((float)(int)((w >> (8 * j)) & 15u) - 8.f) * sc; o[2 * j + 1] = ((float)(int)((w >> (8 * j + 4)) & 15u) - 8.f) * sc; } }
        for (int i = tid; i < 32 * NT * 8; i += 256) { const int c = i >> 5, k = i & 31; Xs[c * 32 + k] = c < C ? x[(ulong)c * K + b * 32 + k] : 0.f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 32 + kk * 8, 32);
            for (int t = 0; t < NT; t++) { simdgroup_float8x8 Bm; simdgroup_load(Bm, Xs + t * 8 * 32 + kk * 8, 32, ulong2(0, 0), true); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < NT; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) { float v = sh[c * 64 + r]; if (a.rb) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); } dst[(ulong)c * a.R + r0 + r] = v; }
    }
}
kernel void kernel_llms_q4g64_ksd_nt1(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksd_impl<1>(a, src0, x, dst, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksd_nt2(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksd_impl<2>(a, src0, x, dst, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksd_nt3(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksd_impl<3>(a, src0, x, dst, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksd_nt4(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksd_impl<4>(a, src0, x, dst, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksd_nt8(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksd_impl<8>(a, src0, x, dst, sh, tg, tid, sg); }

template<int NT>
static inline void llms_q4g64_ksa_impl(constant llms_q4g_ks_args & a, device const char * src0, device const float * x, device float * dst, device coherent(device) float * part, device atomic_uint * cnt, threadgroup float * sh, uint2 tg, ushort tid, ushort sg) {
    const int K = a.K, nb = K / 32, r0 = (int)tg.x * 64, C = a.C, S = a.S, s = (int)tg.y; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup float * Ws = sh;
    threadgroup float * Xs = sh + 64 * 32;
    simdgroup_float8x8 acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src0 + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    for (int b = b0; b < b1; b++) {
        { const uint w = wq[b * 4 + wl]; const float sc = (float)ws[b];
          threadgroup float * o = Ws + wr * 32 + wl * 8;
          for (int j = 0; j < 4; j++) { o[2 * j] = ((float)(int)((w >> (8 * j)) & 15u) - 8.f) * sc; o[2 * j + 1] = ((float)(int)((w >> (8 * j + 4)) & 15u) - 8.f) * sc; } }
        for (int i = tid; i < 32 * NT * 8; i += 256) { const int c = i >> 5, k = i & 31; Xs[c * 32 + k] = c < C ? x[(ulong)c * K + b * 32 + k] : 0.f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 32 + kk * 8, 32);
            for (int t = 0; t < NT; t++) { simdgroup_float8x8 Bm; simdgroup_load(Bm, Xs + t * 8 * 32 + kk * 8, 32, ulong2(0, 0), true); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < NT; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) part[((ulong)s * C + c) * a.R + r0 + r] = sh[c * 64 + r];
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint * last = (threadgroup uint *)(sh + 64 * 64);
    if (tid == 0) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);   //
                    const uint prev = atomic_fetch_add_explicit(cnt + tg.x, 1u, memory_order_relaxed); *last = prev == (uint)(S - 1);
                    if (*last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!*last) return;
    if (tid == 0) atomic_store_explicit(cnt + tg.x, 0u, memory_order_relaxed);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) {
            float v = 0.f; for (int q = 0; q < S - ((a.rb >> 1) & 1); q++) v += part[((ulong)q * C + c) * a.R + r0 + r];
            if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * a.R + r0 + r] = v;
        }
    }
}
kernel void kernel_llms_q4g64_ksa_nt1(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksa_impl<1>(a, src0, x, dst, part, cnt, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksa_nt2(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksa_impl<2>(a, src0, x, dst, part, cnt, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksa_nt3(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksa_impl<3>(a, src0, x, dst, part, cnt, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksa_nt4(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksa_impl<4>(a, src0, x, dst, part, cnt, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksa_nt8(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksa_impl<8>(a, src0, x, dst, part, cnt, sh, tg, tid, sg); }

struct llms_q4gs_ks_args { int K; int R; int C; int rb; int S; int xs; int xg; int ds; ulong wg; };
template<int NT>
static inline void llms_q4gs_ksa_impl(constant llms_q4gs_ks_args & a, device const char * src0, device const float * x0, device float * dst0,
        device coherent(device) float * part, device atomic_uint * cnt, threadgroup float * sh, uint3 tg, ushort tid, ushort sg) {
    const int K = a.K, nb = K / 32, r0 = (int)tg.x * 64, C = a.C, S = a.S, s = (int)tg.y, g = (int)tg.z; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    device const char * src = src0 + (ulong)g * a.wg; device const float * x = x0 + (ulong)g * (ulong)a.xg; device float * dst = dst0 + (ulong)g * (ulong)a.R;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup float * Ws = sh;
    threadgroup float * Xs = sh + 64 * 32;
    simdgroup_float8x8 acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    for (int b = b0; b < b1; b++) {
        { const uint w = wq[b * 4 + wl]; const float sc = (float)ws[b];
          threadgroup float * o = Ws + wr * 32 + wl * 8;
          for (int j = 0; j < 4; j++) { o[2 * j] = ((float)(int)((w >> (8 * j)) & 15u) - 8.f) * sc; o[2 * j + 1] = ((float)(int)((w >> (8 * j + 4)) & 15u) - 8.f) * sc; } }
        for (int i = tid; i < 32 * NT * 8; i += 256) { const int c = i >> 5, k = i & 31; Xs[c * 32 + k] = c < C ? x[(ulong)c * (ulong)a.xs + b * 32 + k] : 0.f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 32 + kk * 8, 32);
            for (int t = 0; t < NT; t++) { simdgroup_float8x8 Bm; simdgroup_load(Bm, Xs + t * 8 * 32 + kk * 8, 32, ulong2(0, 0), true); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < NT; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (S == 1) {
        for (int i = tid; i < NT * 8 * 64; i += 256) {
            const int c = i >> 6, r = i & 63;
            if (c < C && r0 + r < a.R) { float v = sh[c * 64 + r];
                if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
                dst[(ulong)c * (ulong)a.ds + r0 + r] = v; }
        }
        return;
    }
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) part[(((ulong)g * S + s) * C + c) * a.R + r0 + r] = sh[c * 64 + r];
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint * last = (threadgroup uint *)(sh + 64 * 64);
    const uint ntiles = ((uint)a.R + 63u) / 64u;
    if (tid == 0) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    const uint prev = atomic_fetch_add_explicit(cnt + (ulong)g * ntiles + tg.x, 1u, memory_order_relaxed); *last = prev == (uint)(S - 1);
                    if (*last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!*last) return;
    if (tid == 0) atomic_store_explicit(cnt + (ulong)g * ntiles + tg.x, 0u, memory_order_relaxed);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) {
            float v = 0.f; for (int q = 0; q < S - ((a.rb >> 1) & 1); q++) v += part[(((ulong)g * S + q) * C + c) * a.R + r0 + r];
            if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * (ulong)a.ds + r0 + r] = v;
        }
    }
}
#define LLMS_Q4GS_KSA(NT) \
kernel void kernel_llms_q4g64s_ksa_nt##NT(constant llms_q4gs_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x0 [[buffer(2)]], \
        device float * dst0 [[buffer(3)]], device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], threadgroup float * sh [[threadgroup(0)]], \
        uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { \
    llms_q4gs_ksa_impl<NT>(a, src0, x0, dst0, part, cnt, sh, tg, tid, sg); }
LLMS_Q4GS_KSA(1)
LLMS_Q4GS_KSA(2)
LLMS_Q4GS_KSA(3)
LLMS_Q4GS_KSA(4)
LLMS_Q4GS_KSA(5)
LLMS_Q4GS_KSA(6)
LLMS_Q4GS_KSA(7)
LLMS_Q4GS_KSA(8)
#undef LLMS_Q4GS_KSA

static inline void llms_q4pf_body(const int K, const int R, const int C, const int rb, device const char * src, device const float * x, const ulong xs,
                                  device float * dst, const ulong ds, threadgroup float * sh, const int r0, const ushort tid, const ushort sg) {
    const int nb = K / 32; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    threadgroup float * Ws = sh;
    threadgroup float * Xs = sh + 64 * 32;
    simdgroup_float8x8 acc[8];
    for (int t = 0; t < 8; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn = wq[wl]; float scn = (float)ws[0]; float xn[8];
    for (int j = 0; j < 8; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * xs + k] : 0.f; }
    for (int b = 0; b < nb; b++) {
        { threadgroup float * o = Ws + wr * 32 + wl * 8;
          for (int j = 0; j < 4; j++) { o[2 * j] = ((float)(int)((wn >> (8 * j)) & 15u) - 8.f) * scn; o[2 * j + 1] = ((float)(int)((wn >> (8 * j + 4)) & 15u) - 8.f) * scn; } }
        for (int j = 0; j < 8; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; Xs[k * 64 + c] = xn[j]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < nb) { wn = wq[(b + 1) * 4 + wl]; scn = (float)ws[b + 1];
                          for (int j = 0; j < 8; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * xs + (b + 1) * 32 + k] : 0.f; } }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 32 + kk * 8, 32);
            for (int t = 0; t < 8; t++) { simdgroup_float8x8 Bm; simdgroup_load(Bm, Xs + kk * 8 * 64 + t * 8, 64); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < 8; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 64 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < R) {
            float v = sh[c * 64 + r];
            if (rb) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * ds + r0 + r] = v;
        }
    }
}
kernel void kernel_llms_q4g64pf(constant llms_q4g_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]],
        device float * dst [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint tgx [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    llms_q4pf_body(a.K, a.R, a.C, a.rb, src0, x, (ulong)a.K, dst, (ulong)a.R, sh, (int)tgx * 64, tid, sg);
}
kernel void kernel_llms_q4g64spf(constant llms_q4gs_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x0 [[buffer(2)]],
        device float * dst0 [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint3 tgp [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int g = (int)tgp.z;
    llms_q4pf_body(a.K, a.R, a.C, a.rb, src0 + (ulong)g * a.wg, x0 + (ulong)g * (ulong)a.xg, (ulong)a.xs, dst0 + (ulong)g * (ulong)a.R, (ulong)a.ds, sh, (int)tgp.x * 64, tid, sg);
}

template<int NT>
static inline void llms_q4g64_ksdpf_impl(constant llms_q4g_ks_args & a, device const char * src0, device const float * x, device float * dst, threadgroup float * sh, uint2 tg, ushort tid, ushort sg) {
    const int K = a.K, nb = K / 32, r0 = (int)tg.x * 64, C = a.C, S = a.S, s = (int)tg.y; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup float * Ws = sh;
    threadgroup float * Xs = sh + 64 * 32;
    simdgroup_float8x8 acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src0 + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn = 0u; float scn = 0.f; float xn[NT];
    if (b0 < b1) { wn = wq[b0 * 4 + wl]; scn = (float)ws[b0]; for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * K + b0 * 32 + k] : 0.f; } }
    for (int b = b0; b < b1; b++) {
        { threadgroup float * o = Ws + wr * 32 + wl * 8;
          for (int j = 0; j < 4; j++) { o[2 * j] = ((float)(int)((wn >> (8 * j)) & 15u) - 8.f) * scn; o[2 * j + 1] = ((float)(int)((wn >> (8 * j + 4)) & 15u) - 8.f) * scn; } }
        for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; Xs[c * 32 + k] = xn[j]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < b1) { wn = wq[(b + 1) * 4 + wl]; scn = (float)ws[b + 1]; for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * K + (b + 1) * 32 + k] : 0.f; } }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 32 + kk * 8, 32);
            for (int t = 0; t < NT; t++) { simdgroup_float8x8 Bm; simdgroup_load(Bm, Xs + t * 8 * 32 + kk * 8, 32, ulong2(0, 0), true); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < NT; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) { float v = sh[c * 64 + r]; if (a.rb) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); } dst[(ulong)c * a.R + r0 + r] = v; }
    }
}
template<int NT>
static inline void llms_q4g64_ksapf_impl(constant llms_q4g_ks_args & a, device const char * src0, device const float * x, device float * dst, device coherent(device) float * part, device atomic_uint * cnt, threadgroup float * sh, uint2 tg, ushort tid, ushort sg) {
    const int K = a.K, nb = K / 32, r0 = (int)tg.x * 64, C = a.C, S = a.S, s = (int)tg.y; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup float * Ws = sh;
    threadgroup float * Xs = sh + 64 * 32;
    simdgroup_float8x8 acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src0 + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn = 0u; float scn = 0.f; float xn[NT];
    if (b0 < b1) { wn = wq[b0 * 4 + wl]; scn = (float)ws[b0]; for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * K + b0 * 32 + k] : 0.f; } }
    for (int b = b0; b < b1; b++) {
        { threadgroup float * o = Ws + wr * 32 + wl * 8;
          for (int j = 0; j < 4; j++) { o[2 * j] = ((float)(int)((wn >> (8 * j)) & 15u) - 8.f) * scn; o[2 * j + 1] = ((float)(int)((wn >> (8 * j + 4)) & 15u) - 8.f) * scn; } }
        for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; Xs[c * 32 + k] = xn[j]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < b1) { wn = wq[(b + 1) * 4 + wl]; scn = (float)ws[b + 1]; for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * K + (b + 1) * 32 + k] : 0.f; } }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 32 + kk * 8, 32);
            for (int t = 0; t < NT; t++) { simdgroup_float8x8 Bm; simdgroup_load(Bm, Xs + t * 8 * 32 + kk * 8, 32, ulong2(0, 0), true); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < NT; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) part[((ulong)s * C + c) * a.R + r0 + r] = sh[c * 64 + r];
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint * last = (threadgroup uint *)(sh + 64 * 64);
    if (tid == 0) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);   //
                    const uint prev = atomic_fetch_add_explicit(cnt + tg.x, 1u, memory_order_relaxed); *last = prev == (uint)(S - 1);
                    if (*last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!*last) return;
    if (tid == 0) atomic_store_explicit(cnt + tg.x, 0u, memory_order_relaxed);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) {
            float v = 0.f; for (int q = 0; q < S - ((a.rb >> 1) & 1); q++) v += part[((ulong)q * C + c) * a.R + r0 + r];
            if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * a.R + r0 + r] = v;
        }
    }
}
kernel void kernel_llms_q4g64_ksdpf_nt1(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksdpf_impl<1>(a, src0, x, dst, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksdpf_nt2(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksdpf_impl<2>(a, src0, x, dst, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksdpf_nt3(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksdpf_impl<3>(a, src0, x, dst, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksdpf_nt4(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksdpf_impl<4>(a, src0, x, dst, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksdpf_nt8(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksdpf_impl<8>(a, src0, x, dst, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksapf_nt1(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksapf_impl<1>(a, src0, x, dst, part, cnt, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksapf_nt2(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksapf_impl<2>(a, src0, x, dst, part, cnt, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksapf_nt3(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksapf_impl<3>(a, src0, x, dst, part, cnt, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksapf_nt4(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksapf_impl<4>(a, src0, x, dst, part, cnt, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksapf_nt8(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksapf_impl<8>(a, src0, x, dst, part, cnt, sh, tg, tid, sg); }

static inline void llms_q4hpf_body(const int K, const int R, const int C, const int rb, device const char * src, device const float * x, const ulong xs,
                                  device float * dst, const ulong ds, threadgroup float * sh, const int r0, const ushort tid, const ushort sg) {
    const int nb = K / 32; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[8];
    for (int t = 0; t < 8; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn = wq[wl]; float scn = (float)ws[0]; float xn[8];
    for (int j = 0; j < 8; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * xs + k] : 0.f; }
    for (int b = 0; b < nb; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl * 8;
          { const half2 s2 = half2((half)scn, (half)scn), bias = half2(1032.0h, 1032.0h);
            const half2 v0 = (as_type<half2>((wn & 0x000F000Fu) | 0x64006400u) - bias) * s2, v1 = (as_type<half2>(((wn >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
            const half2 v2 = (as_type<half2>(((wn >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2, v3 = (as_type<half2>(((wn >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
            *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y); } }
        for (int j = 0; j < 8; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; Xs[k * 72 + c] = (half)xn[j]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < nb) { wn = wq[(b + 1) * 4 + wl]; scn = (float)ws[b + 1];
                          for (int j = 0; j < 8; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * xs + (b + 1) * 32 + k] : 0.f; } }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 40 + kk * 8, 40);
            for (int t = 0; t < 8; t++) { simdgroup_half8x8 Bm; simdgroup_load(Bm, Xs + kk * 8 * 72 + t * 8, 72); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < 8; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 64 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < R) {
            float v = sh[c * 64 + r];
            if (rb) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * ds + r0 + r] = v;
        }
    }
}
kernel void kernel_llms_q4g64hpf(constant llms_q4g_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]],
        device float * dst [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint tgx [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    llms_q4hpf_body(a.K, a.R, a.C, a.rb, src0, x, (ulong)a.K, dst, (ulong)a.R, sh, (int)tgx * 64, tid, sg);
}
kernel void kernel_llms_q4g64shpf(constant llms_q4gs_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x0 [[buffer(2)]],
        device float * dst0 [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint3 tgp [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int g = (int)tgp.z;
    llms_q4hpf_body(a.K, a.R, a.C, a.rb, src0 + (ulong)g * a.wg, x0 + (ulong)g * (ulong)a.xg, (ulong)a.xs, dst0 + (ulong)g * (ulong)a.R, (ulong)a.ds, sh, (int)tgp.x * 64, tid, sg);
}
template<int NT>
static inline void llms_q4g64_ksdhpf_impl(constant llms_q4g_ks_args & a, device const char * src0, device const float * x, device float * dst, threadgroup float * sh, uint2 tg, ushort tid, ushort sg) {
    const int K = a.K, nb = K / 32, r0 = (int)tg.x * 64, C = a.C, S = a.S, s = (int)tg.y; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src0 + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn = 0u; float scn = 0.f; float xn[NT];
    if (b0 < b1) { wn = wq[b0 * 4 + wl]; scn = (float)ws[b0]; for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * K + b0 * 32 + k] : 0.f; } }
    for (int b = b0; b < b1; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl * 8;
          { const half2 s2 = half2((half)scn, (half)scn), bias = half2(1032.0h, 1032.0h);
            const half2 v0 = (as_type<half2>((wn & 0x000F000Fu) | 0x64006400u) - bias) * s2, v1 = (as_type<half2>(((wn >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
            const half2 v2 = (as_type<half2>(((wn >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2, v3 = (as_type<half2>(((wn >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
            *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y); } }
        for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; Xs[c * 40 + k] = (half)xn[j]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < b1) { wn = wq[(b + 1) * 4 + wl]; scn = (float)ws[b + 1]; for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * K + (b + 1) * 32 + k] : 0.f; } }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 40 + kk * 8, 40);
            for (int t = 0; t < NT; t++) { simdgroup_half8x8 Bm; simdgroup_load(Bm, Xs + t * 8 * 40 + kk * 8, 40, ulong2(0, 0), true); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < NT; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) { float v = sh[c * 64 + r]; if (a.rb) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); } dst[(ulong)c * a.R + r0 + r] = v; }
    }
}
template<int NT>
static inline void llms_q4g64_ksahpf_impl(constant llms_q4g_ks_args & a, device const char * src0, device const float * x, device float * dst, device coherent(device) float * part, device atomic_uint * cnt, threadgroup float * sh, uint2 tg, ushort tid, ushort sg) {
    const int K = a.K, nb = K / 32, r0 = (int)tg.x * 64, C = a.C, S = a.S, s = (int)tg.y; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src0 + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn = 0u; float scn = 0.f; float xn[NT];
    if (b0 < b1) { wn = wq[b0 * 4 + wl]; scn = (float)ws[b0]; for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * K + b0 * 32 + k] : 0.f; } }
    for (int b = b0; b < b1; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl * 8;
          { const half2 s2 = half2((half)scn, (half)scn), bias = half2(1032.0h, 1032.0h);
            const half2 v0 = (as_type<half2>((wn & 0x000F000Fu) | 0x64006400u) - bias) * s2, v1 = (as_type<half2>(((wn >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
            const half2 v2 = (as_type<half2>(((wn >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2, v3 = (as_type<half2>(((wn >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
            *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y); } }
        for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; Xs[c * 40 + k] = (half)xn[j]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < b1) { wn = wq[(b + 1) * 4 + wl]; scn = (float)ws[b + 1]; for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * K + (b + 1) * 32 + k] : 0.f; } }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 40 + kk * 8, 40);
            for (int t = 0; t < NT; t++) { simdgroup_half8x8 Bm; simdgroup_load(Bm, Xs + t * 8 * 40 + kk * 8, 40, ulong2(0, 0), true); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < NT; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) part[((ulong)s * C + c) * a.R + r0 + r] = sh[c * 64 + r];
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint * last = (threadgroup uint *)(sh + 64 * 64);
    if (tid == 0) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);   //
                    const uint prev = atomic_fetch_add_explicit(cnt + tg.x, 1u, memory_order_relaxed); *last = prev == (uint)(S - 1);
                    if (*last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!*last) return;
    if (tid == 0) atomic_store_explicit(cnt + tg.x, 0u, memory_order_relaxed);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) {
            float v = 0.f; for (int q = 0; q < S - ((a.rb >> 1) & 1); q++) v += part[((ulong)q * C + c) * a.R + r0 + r];
            if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * a.R + r0 + r] = v;
        }
    }
}
kernel void kernel_llms_q4g64_ksdhpf_nt1(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksdhpf_impl<1>(a, src0, x, dst, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksdhpf_nt2(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksdhpf_impl<2>(a, src0, x, dst, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksdhpf_nt3(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksdhpf_impl<3>(a, src0, x, dst, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksdhpf_nt4(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksdhpf_impl<4>(a, src0, x, dst, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksdhpf_nt8(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksdhpf_impl<8>(a, src0, x, dst, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksahpf_nt1(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksahpf_impl<1>(a, src0, x, dst, part, cnt, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksahpf_nt2(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksahpf_impl<2>(a, src0, x, dst, part, cnt, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksahpf_nt3(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksahpf_impl<3>(a, src0, x, dst, part, cnt, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksahpf_nt4(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksahpf_impl<4>(a, src0, x, dst, part, cnt, sh, tg, tid, sg); }
kernel void kernel_llms_q4g64_ksahpf_nt8(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { llms_q4g64_ksahpf_impl<8>(a, src0, x, dst, part, cnt, sh, tg, tid, sg); }

template<int NT>
static inline void llms_q4gs_ksapf_impl(constant llms_q4gs_ks_args & a, device const char * src0, device const float * x0, device float * dst0,
        device coherent(device) float * part, device atomic_uint * cnt, threadgroup float * sh, uint3 tg, ushort tid, ushort sg) {
    const int K = a.K, nb = K / 32, r0 = (int)tg.x * 64, C = a.C, S = a.S, s = (int)tg.y, g = (int)tg.z; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    device const char * src = src0 + (ulong)g * a.wg; device const float * x = x0 + (ulong)g * (ulong)a.xg; device float * dst = dst0 + (ulong)g * (ulong)a.R;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup float * Ws = sh;
    threadgroup float * Xs = sh + 64 * 32;
    simdgroup_float8x8 acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn = 0u; float scn = 0.f; float xn[NT];
    if (b0 < b1) { wn = wq[b0 * 4 + wl]; scn = (float)ws[b0]; for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * (ulong)a.xs + b0 * 32 + k] : 0.f; } }
    for (int b = b0; b < b1; b++) {
        { threadgroup float * o = Ws + wr * 32 + wl * 8;
          for (int j = 0; j < 4; j++) { o[2 * j] = ((float)(int)((wn >> (8 * j)) & 15u) - 8.f) * scn; o[2 * j + 1] = ((float)(int)((wn >> (8 * j + 4)) & 15u) - 8.f) * scn; } }
        for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; Xs[c * 32 + k] = xn[j]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < b1) { wn = wq[(b + 1) * 4 + wl]; scn = (float)ws[b + 1]; for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * (ulong)a.xs + (b + 1) * 32 + k] : 0.f; } }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_float8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 32 + kk * 8, 32);
            for (int t = 0; t < NT; t++) { simdgroup_float8x8 Bm; simdgroup_load(Bm, Xs + t * 8 * 32 + kk * 8, 32, ulong2(0, 0), true); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < NT; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (S == 1) {
        for (int i = tid; i < NT * 8 * 64; i += 256) {
            const int c = i >> 6, r = i & 63;
            if (c < C && r0 + r < a.R) { float v = sh[c * 64 + r];
                if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
                dst[(ulong)c * (ulong)a.ds + r0 + r] = v; }
        }
        return;
    }
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) part[(((ulong)g * S + s) * C + c) * a.R + r0 + r] = sh[c * 64 + r];
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint * last = (threadgroup uint *)(sh + 64 * 64);
    const uint ntiles = ((uint)a.R + 63u) / 64u;
    if (tid == 0) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    const uint prev = atomic_fetch_add_explicit(cnt + (ulong)g * ntiles + tg.x, 1u, memory_order_relaxed); *last = prev == (uint)(S - 1);
                    if (*last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!*last) return;
    if (tid == 0) atomic_store_explicit(cnt + (ulong)g * ntiles + tg.x, 0u, memory_order_relaxed);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) {
            float v = 0.f; for (int q = 0; q < S - ((a.rb >> 1) & 1); q++) v += part[(((ulong)g * S + q) * C + c) * a.R + r0 + r];
            if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * (ulong)a.ds + r0 + r] = v;
        }
    }
}
#define LLMS_Q4GS_KSAPF(NT) \
kernel void kernel_llms_q4g64s_ksapf_nt##NT(constant llms_q4gs_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x0 [[buffer(2)]], \
        device float * dst0 [[buffer(3)]], device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], threadgroup float * sh [[threadgroup(0)]], \
        uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { \
    llms_q4gs_ksapf_impl<NT>(a, src0, x0, dst0, part, cnt, sh, tg, tid, sg); }
LLMS_Q4GS_KSAPF(1)
LLMS_Q4GS_KSAPF(2)
LLMS_Q4GS_KSAPF(3)
LLMS_Q4GS_KSAPF(4)
LLMS_Q4GS_KSAPF(5)
LLMS_Q4GS_KSAPF(6)
LLMS_Q4GS_KSAPF(7)
LLMS_Q4GS_KSAPF(8)
#undef LLMS_Q4GS_KSAPF

template<int NT>
static inline void llms_q4gs_ksahpf_impl(constant llms_q4gs_ks_args & a, device const char * src0, device const float * x0, device float * dst0,
        device coherent(device) float * part, device atomic_uint * cnt, threadgroup float * sh, uint3 tg, ushort tid, ushort sg) {
    const int K = a.K, nb = K / 32, r0 = (int)tg.x * 64, C = a.C, S = a.S, s = (int)tg.y, g = (int)tg.z; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    device const char * src = src0 + (ulong)g * a.wg; device const float * x = x0 + (ulong)g * (ulong)a.xg; device float * dst = dst0 + (ulong)g * (ulong)a.R;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[NT];
    for (int t = 0; t < NT; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn = 0u; float scn = 0.f; float xn[NT];
    if (b0 < b1) { wn = wq[b0 * 4 + wl]; scn = (float)ws[b0]; for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * (ulong)a.xs + b0 * 32 + k] : 0.f; } }
    for (int b = b0; b < b1; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl * 8;
          { const half2 s2 = half2((half)scn, (half)scn), bias = half2(1032.0h, 1032.0h);
            const half2 v0 = (as_type<half2>((wn & 0x000F000Fu) | 0x64006400u) - bias) * s2, v1 = (as_type<half2>(((wn >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
            const half2 v2 = (as_type<half2>(((wn >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2, v3 = (as_type<half2>(((wn >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
            *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y); } }
        for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; Xs[c * 40 + k] = (half)xn[j]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < b1) { wn = wq[(b + 1) * 4 + wl]; scn = (float)ws[b + 1]; for (int j = 0; j < NT; j++) { const int i = tid + 256 * j, c = i >> 5, k = i & 31; xn[j] = c < C ? x[(ulong)c * (ulong)a.xs + (b + 1) * 32 + k] : 0.f; } }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 40 + kk * 8, 40);
            for (int t = 0; t < NT; t++) { simdgroup_half8x8 Bm; simdgroup_load(Bm, Xs + t * 8 * 40 + kk * 8, 40, ulong2(0, 0), true); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < NT; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (S == 1) {
        for (int i = tid; i < NT * 8 * 64; i += 256) {
            const int c = i >> 6, r = i & 63;
            if (c < C && r0 + r < a.R) { float v = sh[c * 64 + r];
                if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
                dst[(ulong)c * (ulong)a.ds + r0 + r] = v; }
        }
        return;
    }
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) part[(((ulong)g * S + s) * C + c) * a.R + r0 + r] = sh[c * 64 + r];
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint * last = (threadgroup uint *)(sh + 64 * 64);
    const uint ntiles = ((uint)a.R + 63u) / 64u;
    if (tid == 0) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    const uint prev = atomic_fetch_add_explicit(cnt + (ulong)g * ntiles + tg.x, 1u, memory_order_relaxed); *last = prev == (uint)(S - 1);
                    if (*last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!*last) return;
    if (tid == 0) atomic_store_explicit(cnt + (ulong)g * ntiles + tg.x, 0u, memory_order_relaxed);
    for (int i = tid; i < NT * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) {
            float v = 0.f; for (int q = 0; q < S - ((a.rb >> 1) & 1); q++) v += part[(((ulong)g * S + q) * C + c) * a.R + r0 + r];
            if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * (ulong)a.ds + r0 + r] = v;
        }
    }
}
#define LLMS_Q4GS_KSAHPF(NT) \
kernel void kernel_llms_q4g64s_ksahpf_nt##NT(constant llms_q4gs_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device const float * x0 [[buffer(2)]], \
        device float * dst0 [[buffer(3)]], device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], threadgroup float * sh [[threadgroup(0)]], \
        uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) { \
    llms_q4gs_ksahpf_impl<NT>(a, src0, x0, dst0, part, cnt, sh, tg, tid, sg); }
LLMS_Q4GS_KSAHPF(1)
LLMS_Q4GS_KSAHPF(2)
LLMS_Q4GS_KSAHPF(3)
LLMS_Q4GS_KSAHPF(4)
LLMS_Q4GS_KSAHPF(5)
LLMS_Q4GS_KSAHPF(6)
LLMS_Q4GS_KSAHPF(7)
LLMS_Q4GS_KSAHPF(8)
#undef LLMS_Q4GS_KSAHPF

[[host_name("kernel_llms_q4l_mv_ix")]]
kernel void kernel_llms_q4l_mv_ix(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                  device const int * ids [[buffer(4)]], threadgroup char * shmem [[threadgroup(0)]],
                                  uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_nsg;
    constexpr short NR0 = 4;
    const int K = args.ne00, nb = K / 32, n = args.ne01;
    const int i0 = tgpig.x * NR0;
    device const float * y = (device const float *) src1;
    device const uint * wq[NR0]; llms_q4s ws[NR0]; int rid[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        rid[row] = ids[min(i0 + row, n - 1)];
        device const char * rp = src0 + (ulong)rid[row] * args.nb01;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[NR0] = { 0.f };
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ib = sgitg * 8 + ix; ib < nb; ib += NSG * 8) {
        const float4 ya = *((device const float4 *) (y + ib * 32 + il * 8));
        const float4 yb = *((device const float4 *) (y + ib * 32 + il * 8 + 4));
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            sumf[row] += llms_q4l_dot8(wq[row][ib * 4 + il], ya, yb) * (float) ws[row][ib];
        }
    }
    threadgroup float * sh = (threadgroup float *) shmem;
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        if (sgitg == 0) sh[32 * row + tiisg] = 0.0f;
        sumf[row] = simd_sum(sumf[row]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (short row = 0; row < NR0; ++row) { if (tiisg == 0) sh[32 * row + sgitg] = sumf[row]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short row = 0; row < NR0 && i0 + row < n; ++row) {
        const float tot = simd_sum(sh[32 * row + tiisg]);
        if (tiisg == 0 && sgitg == 0) ((device float *) dst)[rid[row]] = tot;
    }
}

[[host_name("kernel_llms_q4l_mv_k2_r4_bxh_d2")]]
kernel void kernel_llms_q4l_mv_k2_r4_bxh_d2(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]],
        device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]],
        constant uint * gp [[buffer(7)]], threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    if (tgpig.x < gp[0]) { llms_q4l_mv_kxh_impl<4, 2, true>(aa, wa, src1, da, shmem, tgpig, tiisg, sgitg); return; }
    llms_q4l_mv_kxh_impl<4, 2, true>(ab, wb, src1, db, shmem, uint3(tgpig.x - gp[0], tgpig.y, tgpig.z), tiisg, sgitg);
}

#define LLMS_K3D2(NA, NB) \
[[host_name("kernel_llms_q4l_mv_k3_d2_a" #NA "b" #NB)]] \
kernel void kernel_llms_q4l_mv_k3_d2_a##NA##b##NB(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]], \
        device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]], \
        constant uint * gp [[buffer(7)]], threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], \
        ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    if (tgpig.x < gp[0]) { llms_q4l_mv_kxh_impl<NA, 3, true>(aa, wa, src1, da, shmem, tgpig, tiisg, sgitg); return; } \
    llms_q4l_mv_kxh_impl<NB, 3, true>(ab, wb, src1, db, shmem, uint3(tgpig.x - gp[0], tgpig.y, tgpig.z), tiisg, sgitg); }
LLMS_K3D2(8, 4)
LLMS_K3D2(8, 8)
LLMS_K3D2(4, 4)
#define LLMS_K4D2(NA, NB) \
[[host_name("kernel_llms_q4l_mv_k4_d2_a" #NA "b" #NB)]] \
kernel void kernel_llms_q4l_mv_k4_d2_a##NA##b##NB(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]], \
        device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]], \
        constant uint * gp [[buffer(7)]], threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], \
        ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    if (tgpig.x < gp[0]) { llms_q4l_mv_kxh_impl<NA, 4, true>(aa, wa, src1, da, shmem, tgpig, tiisg, sgitg); return; } \
    llms_q4l_mv_kxh_impl<NB, 4, true>(ab, wb, src1, db, shmem, uint3(tgpig.x - gp[0], tgpig.y, tgpig.z), tiisg, sgitg); }
LLMS_K4D2(4, 4)

struct llms_k2s_args { uint ga, gb, sk, rows; int iters; float eps; };
static inline void llms_k2s_split_row(device const float * mix, device const float * scale, device const float * base, device float * out, int iters, float epsv) {
    const float pre_scale = scale[0], post_scale = scale[1], comb_scale = scale[2];
    const float4 pre_z = *((device const float4 *) mix) * pre_scale + *((device const float4 *) base);
    *((device float4 *) out) = llms_d2_sigmoid(pre_z) + epsv;
    const float4 post_z = *((device const float4 *) (mix + 4)) * post_scale + *((device const float4 *) (base + 4));
    *((device float4 *) (out + 4)) = llms_d2_twice_sigmoid(post_z);
    float4 r0 = *((device const float4 *) (mix +  8)) * comb_scale + *((device const float4 *) (base +  8));
    float4 r1 = *((device const float4 *) (mix + 12)) * comb_scale + *((device const float4 *) (base + 12));
    float4 r2 = *((device const float4 *) (mix + 16)) * comb_scale + *((device const float4 *) (base + 16));
    float4 r3 = *((device const float4 *) (mix + 20)) * comb_scale + *((device const float4 *) (base + 20));
    const float m0 = max(max(r0.x, r0.y), max(r0.z, r0.w));
    const float m1 = max(max(r1.x, r1.y), max(r1.z, r1.w));
    const float m2 = max(max(r2.x, r2.y), max(r2.z, r2.w));
    const float m3 = max(max(r3.x, r3.y), max(r3.z, r3.w));
    r0 = exp(r0 - m0);
    r1 = exp(r1 - m1);
    r2 = exp(r2 - m2);
    r3 = exp(r3 - m3);
    r0 = r0 * (1.0f / (r0.x + r0.y + r0.z + r0.w)) + epsv;
    r1 = r1 * (1.0f / (r1.x + r1.y + r1.z + r1.w)) + epsv;
    r2 = r2 * (1.0f / (r2.x + r2.y + r2.z + r2.w)) + epsv;
    r3 = r3 * (1.0f / (r3.x + r3.y + r3.z + r3.w)) + epsv;
    float4 col_inv = 1.0f / (r0 + r1 + r2 + r3 + epsv);
    r0 *= col_inv;
    r1 *= col_inv;
    r2 *= col_inv;
    r3 *= col_inv;
    for (int iter = 1; iter < iters; ++iter) {
        r0 *= 1.0f / (r0.x + r0.y + r0.z + r0.w + epsv);
        r1 *= 1.0f / (r1.x + r1.y + r1.z + r1.w + epsv);
        r2 *= 1.0f / (r2.x + r2.y + r2.z + r2.w + epsv);
        r3 *= 1.0f / (r3.x + r3.y + r3.z + r3.w + epsv);
        col_inv = 1.0f / (r0 + r1 + r2 + r3 + epsv);
        r0 *= col_inv;
        r1 *= col_inv;
        r2 *= col_inv;
        r3 *= col_inv;
    }
    *((device float4 *) (out +  8)) = r0;
    *((device float4 *) (out + 12)) = r1;
    *((device float4 *) (out + 16)) = r2;
    *((device float4 *) (out + 20)) = r3;
}
#define LLMS_K2S(VAR, IMPL) \
[[host_name("kernel_llms_q4l_mv_k2_r4_" #VAR "_d2s")]] \
kernel void kernel_llms_q4l_mv_k2_r4_##VAR##_d2s(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]], \
        device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]], \
        constant llms_k2s_args & p [[buffer(7)]], device const float * mix [[buffer(8)]], device const float * scale [[buffer(9)]], device const float * base [[buffer(10)]], \
        device float * split [[buffer(11)]], threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], \
        ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    if (tgpig.x < p.ga) { IMPL<4, 2, true>(aa, wa, src1, da, shmem, tgpig, tiisg, sgitg); return; } \
    if (tgpig.x < p.ga + p.gb) { IMPL<4, 2, true>(ab, wb, src1, db, shmem, uint3(tgpig.x - p.ga, tgpig.y, tgpig.z), tiisg, sgitg); return; } \
    if (!p.sk || sgitg != 0 || tiisg >= p.rows) return; \
    llms_k2s_split_row(mix + 24u * tiisg, scale, base, split + 24u * tiisg, p.iters, p.eps); }
LLMS_K2S(bxh, llms_q4l_mv_kxh_impl)
#undef LLMS_K2S

#define LLMS_Q4KFXH(NR, KCOL) \
[[host_name("kernel_llms_q4l_mv_k" #KCOL "_r" #NR "_fxh")]] \
kernel void kernel_llms_q4l_mv_k##KCOL##_r##NR##_fxh(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, \
    threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    llms_q4l_mv_kxh_impl<NR, KCOL, false>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_Q4KFXH(8, 1)
LLMS_Q4KFXH(4, 1)
LLMS_Q4KFXH(8, 2)
LLMS_Q4KFXH(4, 2)
LLMS_Q4KFXH(8, 3)
LLMS_Q4KFXH(4, 4)
LLMS_Q4KFXH(4, 5)
LLMS_Q4KFXH(4, 6)
LLMS_Q4KFXH(4, 7)
LLMS_Q4KFXH(4, 8)
#undef LLMS_Q4KFXH

template<short NR0, short KC, bool RB>
static inline void llms_q4l_mv_kgxh_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                      threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_nsg & 0xFF; const bool LEAN = (FC_mul_mv_nsg & 0x100) != 0;
    const int K = args.ne00, nb = K / 32, gz = (int)tgpig.z;
    const int r0 = tgpig.x * NR0;
    device const char * wg = src0 + (ulong)gz * args.nb02;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        device const char * rp = wg + (ulong)r * args.nb01;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[KC][NR0];
    FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ib = sgitg * 8 + ix; ib < nb; ib += NSG * 8) {
        float4 ya[KC], yb[KC];
        FOR_UNROLL (short c = 0; c < KC; ++c) {
            device const half * y = (device const half *) (src1 + (ulong)gz * args.nb11 + (ulong)c * args.nb12);
            ya[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8)));
            yb[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8 + 4)));
        }
        float nxs[KC]; FOR_UNROLL (short c = 0; c < KC; ++c) nxs[c] = -1032.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const uint w = wq[row][ib * 4 + il];
            const float sc = (float) ws[row][ib];
            const half2 h0 = as_type<half2>(( w        & 0x000F000Fu) | 0x64006400u);
            const half2 h1 = as_type<half2>(((w >>  4) & 0x000F000Fu) | 0x64006400u);
            const half2 h2 = as_type<half2>(((w >>  8) & 0x000F000Fu) | 0x64006400u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u);
            FOR_UNROLL (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
        }
    }
#ifndef LLMS_Q4L_LEAN2_OFF
    if (LEAN && NSG == 2) {
        threadgroup float * part = (threadgroup float *) shmem;
        FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float v = simd_sum(sumf[c][row]);
            if (sgitg == 1 && tiisg == 0) part[c * NR0 + row] = v;
            sumf[c][row] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0 && tiisg == 0) FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (r0 + row >= args.ne01) continue;
            float tot = (sumf[c][row] + part[c * NR0 + row]) + 0.0f;
            if (RB) { uint bits = as_type<uint>(tot); if ((bits & 0x7f800000u) != 0x7f800000u) bits += LLMS_MVB16_CANARY ? 0u : (0x7fffu + ((bits >> 16u) & 1u)); tot = as_type<float>(bits & 0xffff0000u); }
            ((device float *) (dst + (ulong)c * args.nb13) + (ulong)gz * args.ne01)[r0 + row] = tot;
        }
        return;
    }
#endif
    FOR_UNROLL (short c = 0; c < KC; ++c) {
        if (c) threadgroup_barrier(mem_flags::mem_threadgroup);
        device float * dc = (device float *) (dst + (ulong)c * args.nb13) + (ulong)gz * args.ne01;
        if (RB) llms_mv_reduce_and_write_b<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
        else    helper_mv_reduce_and_write<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
    }
}
[[host_name("kernel_llms_q4l_mv_kgxh2")]]
kernel void kernel_llms_q4l_mv_kgxh2(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
    threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    llms_q4l_mv_kgxh_impl<4, 2, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_kgxh3")]]
kernel void kernel_llms_q4l_mv_kgxh3(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
    threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    llms_q4l_mv_kgxh_impl<4, 3, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_kgxh4")]]
kernel void kernel_llms_q4l_mv_kgxh4(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
    threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    llms_q4l_mv_kgxh_impl<4, 4, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_kgxh5")]]
kernel void kernel_llms_q4l_mv_kgxh5(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
    threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    llms_q4l_mv_kgxh_impl<4, 5, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_kgxh6")]]
kernel void kernel_llms_q4l_mv_kgxh6(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
    threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    llms_q4l_mv_kgxh_impl<4, 6, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_kgxh7")]]
kernel void kernel_llms_q4l_mv_kgxh7(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
    threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    llms_q4l_mv_kgxh_impl<4, 7, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_kgxh8")]]
kernel void kernel_llms_q4l_mv_kgxh8(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
    threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    llms_q4l_mv_kgxh_impl<4, 8, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }

struct llms_k2m_args { uint ga, gb, nm, rows; int iters; float eps; int n; float rms_eps; int ntg; };
static inline void llms_k2m_mix_tg(constant llms_k2m_args & p, device const float * hin, device const half * fn, device float * mixo, device atomic_uint * scr,
        device const float * scale, device const float * base, device float * split, threadgroup float * shm, uint t, ushort tiisg, ushort sgitg) {

    const uint row = t / 96u, jq = t % 96u, j = jq / 4u, q = jq % 4u;
    const int n = p.n; const int vs = 2 * (int)q + (int)sgitg;
    device const float4 * x4 = (device const float4 *) (hin + (ulong)row * (ulong)n);
    device atomic_uint * sr_row = scr + 256u * row;
    threadgroup uint * flag = (threadgroup uint *) shm;
    const float sc = mixo[24ul * row];
    const short ix = tiisg/2, il = tiisg%2;
    const int nb = n/32;
    device const half4 * w4 = (device const half4 *) (fn + (ulong)j * (ulong)n);
    float sr = 0.0f;
    for (int ib = vs*16 + ix; ib < nb; ib += 8*16) {
        const int b4 = (ib*32 + il*16)/4;
        float4 yl4[4];
        for (short i = 0; i < 4; ++i) yl4[i] = as_type<float4>(as_type<uint4>(x4[b4 + i]*sc));
        float sumq = 0.f;
        FOR_UNROLL (short i = 0; i < 4; ++i) sumq += dot(float4(w4[b4 + i]), float4(yl4[i]));
        sr += sumq;
    }
    sr = simd_sum(sr);
    if (tiisg == 0) atomic_store_explicit(&sr_row[8u * j + (uint)vs], as_type<uint>(sr), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (sgitg == 0 && tiisg == 0) { const uint old = atomic_fetch_add_explicit(&sr_row[216u + j], 1u, memory_order_relaxed); flag[0] = old == 3u ? 1u : 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (flag[0] == 0u || sgitg != 0) return;

    const float v = tiisg < 8 ? as_type<float>(atomic_load_explicit(&sr_row[8u * j + tiisg], memory_order_relaxed)) : 0.0f;
    const float tot = simd_sum(v);
    if (tiisg != 0) return;
    atomic_store_explicit(&sr_row[216u + j], 0u, memory_order_relaxed);
    atomic_store_explicit(&sr_row[192u + j], as_type<uint>(tot), memory_order_relaxed);
    const uint oldr = atomic_fetch_add_explicit(&sr_row[255u], 1u, memory_order_relaxed);
    if (oldr != 23u) return;
    atomic_store_explicit(&sr_row[255u], 0u, memory_order_relaxed);
    device float * mrow = mixo + 24ul * row;
    for (int k = 0; k < 24; ++k) mrow[k] = as_type<float>(atomic_load_explicit(&sr_row[192u + (uint)k], memory_order_relaxed));
    llms_k2s_split_row(mrow, scale, base, split + 24ul * row, p.iters, p.eps);
}
#define LLMS_K2M(VAR, IMPL) \
[[host_name("kernel_llms_q4l_mv_k2_r4_" #VAR "_d2m")]] \
kernel void kernel_llms_q4l_mv_k2_r4_##VAR##_d2m(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]], \
        device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]], \
        constant llms_k2m_args & p [[buffer(7)]], device const float * hin [[buffer(8)]], device const half * fn [[buffer(9)]], device float * mixo [[buffer(10)]], \
        device atomic_uint * scr [[buffer(11)]], device const float * scale [[buffer(12)]], device const float * base [[buffer(13)]], device float * split [[buffer(14)]], \
        threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], \
        ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    if (tgpig.x < p.nm) { llms_k2m_mix_tg(p, hin, fn, mixo, scr, scale, base, split, (threadgroup float *) shmem, tgpig.x, tiisg, sgitg); return; } \
    const uint t = tgpig.x - p.nm; \
    if (t < p.ga) { IMPL<4, 2, true>(aa, wa, src1, da, shmem, uint3(t, tgpig.y, tgpig.z), tiisg, sgitg); return; } \
    IMPL<4, 2, true>(ab, wb, src1, db, shmem, uint3(t - p.ga, tgpig.y, tgpig.z), tiisg, sgitg); }
LLMS_K2M(bxh, llms_q4l_mv_kxh_impl)
#undef LLMS_K2M

#define LLMS_K3D2S(NA, NB) \
[[host_name("kernel_llms_q4l_mv_k3_d2s_a" #NA "b" #NB)]] \
kernel void kernel_llms_q4l_mv_k3_d2s_a##NA##b##NB(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]], \
        device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]], \
        constant llms_k2s_args & p [[buffer(7)]], device const float * mix [[buffer(8)]], device const float * scale [[buffer(9)]], device const float * base [[buffer(10)]], \
        device float * split [[buffer(11)]], threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], \
        ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    if (tgpig.x < p.ga) { llms_q4l_mv_kxh_impl<NA, 3, true>(aa, wa, src1, da, shmem, tgpig, tiisg, sgitg); return; } \
    if (tgpig.x < p.ga + p.gb) { llms_q4l_mv_kxh_impl<NB, 3, true>(ab, wb, src1, db, shmem, uint3(tgpig.x - p.ga, tgpig.y, tgpig.z), tiisg, sgitg); return; } \
    if (!p.sk || sgitg != 0 || tiisg >= p.rows) return; \
    llms_k2s_split_row(mix + 24u * tiisg, scale, base, split + 24u * tiisg, p.iters, p.eps); }
LLMS_K3D2S(8, 4)
LLMS_K3D2S(8, 8)
#define LLMS_K4D2S(NA, NB) \
[[host_name("kernel_llms_q4l_mv_k4_d2s_a" #NA "b" #NB)]] \
kernel void kernel_llms_q4l_mv_k4_d2s_a##NA##b##NB(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]], \
        device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]], \
        constant llms_k2s_args & p [[buffer(7)]], device const float * mix [[buffer(8)]], device const float * scale [[buffer(9)]], device const float * base [[buffer(10)]], \
        device float * split [[buffer(11)]], threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], \
        ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    if (tgpig.x < p.ga) { llms_q4l_mv_kxh_impl<NA, 4, true>(aa, wa, src1, da, shmem, tgpig, tiisg, sgitg); return; } \
    if (tgpig.x < p.ga + p.gb) { llms_q4l_mv_kxh_impl<NB, 4, true>(ab, wb, src1, db, shmem, uint3(tgpig.x - p.ga, tgpig.y, tgpig.z), tiisg, sgitg); return; } \
    if (!p.sk || sgitg != 0 || tiisg >= p.rows) return; \
    llms_k2s_split_row(mix + 24u * tiisg, scale, base, split + 24u * tiisg, p.iters, p.eps); }
LLMS_K4D2S(4, 4)
#undef LLMS_K3D2S
#define LLMS_K3D2M(NA, NB) \
[[host_name("kernel_llms_q4l_mv_k3_d2m_a" #NA "b" #NB)]] \
kernel void kernel_llms_q4l_mv_k3_d2m_a##NA##b##NB(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]], \
        device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]], \
        constant llms_k2m_args & p [[buffer(7)]], device const float * hin [[buffer(8)]], device const half * fn [[buffer(9)]], device float * mixo [[buffer(10)]], \
        device atomic_uint * scr [[buffer(11)]], device const float * scale [[buffer(12)]], device const float * base [[buffer(13)]], device float * split [[buffer(14)]], \
        threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], \
        ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    if (tgpig.x < p.nm) { llms_k2m_mix_tg(p, hin, fn, mixo, scr, scale, base, split, (threadgroup float *) shmem, tgpig.x, tiisg, sgitg); return; } \
    const uint t = tgpig.x - p.nm; \
    if (t < p.ga) { llms_q4l_mv_kxh_impl<NA, 3, true>(aa, wa, src1, da, shmem, uint3(t, tgpig.y, tgpig.z), tiisg, sgitg); return; } \
    llms_q4l_mv_kxh_impl<NB, 3, true>(ab, wb, src1, db, shmem, uint3(t - p.ga, tgpig.y, tgpig.z), tiisg, sgitg); }
LLMS_K3D2M(8, 4)
LLMS_K3D2M(8, 8)
#define LLMS_K2D2M(NA, NB) \
[[host_name("kernel_llms_q4l_mv_k2_d2m_a" #NA "b" #NB)]] \
kernel void kernel_llms_q4l_mv_k2_d2m_a##NA##b##NB(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]], \
        device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]], \
        constant llms_k2m_args & p [[buffer(7)]], device const float * hin [[buffer(8)]], device const half * fn [[buffer(9)]], device float * mixo [[buffer(10)]], \
        device atomic_uint * scr [[buffer(11)]], device const float * scale [[buffer(12)]], device const float * base [[buffer(13)]], device float * split [[buffer(14)]], \
        threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], \
        ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    if (tgpig.x < p.nm) { llms_k2m_mix_tg(p, hin, fn, mixo, scr, scale, base, split, (threadgroup float *) shmem, tgpig.x, tiisg, sgitg); return; } \
    const uint t = tgpig.x - p.nm; \
    if (t < p.ga) { llms_q4l_mv_kxh_impl<NA, 2, true>(aa, wa, src1, da, shmem, uint3(t, tgpig.y, tgpig.z), tiisg, sgitg); return; } \
    llms_q4l_mv_kxh_impl<NB, 2, true>(ab, wb, src1, db, shmem, uint3(t - p.ga, tgpig.y, tgpig.z), tiisg, sgitg); }
LLMS_K2D2M(8, 8)
#define LLMS_K4D2M(NA, NB) \
[[host_name("kernel_llms_q4l_mv_k4_d2m_a" #NA "b" #NB)]] \
kernel void kernel_llms_q4l_mv_k4_d2m_a##NA##b##NB(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]], \
        device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]], \
        constant llms_k2m_args & p [[buffer(7)]], device const float * hin [[buffer(8)]], device const half * fn [[buffer(9)]], device float * mixo [[buffer(10)]], \
        device atomic_uint * scr [[buffer(11)]], device const float * scale [[buffer(12)]], device const float * base [[buffer(13)]], device float * split [[buffer(14)]], \
        threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], \
        ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    if (tgpig.x < p.nm) { llms_k2m_mix_tg(p, hin, fn, mixo, scr, scale, base, split, (threadgroup float *) shmem, tgpig.x, tiisg, sgitg); return; } \
    const uint t = tgpig.x - p.nm; \
    if (t < p.ga) { llms_q4l_mv_kxh_impl<NA, 4, true>(aa, wa, src1, da, shmem, uint3(t, tgpig.y, tgpig.z), tiisg, sgitg); return; } \
    llms_q4l_mv_kxh_impl<NB, 4, true>(ab, wb, src1, db, shmem, uint3(t - p.ga, tgpig.y, tgpig.z), tiisg, sgitg); }
LLMS_K4D2M(4, 4)
#undef LLMS_K3D2M

kernel void kernel_m1_fixed_qb(constant ds4_metal_args_mul_mv& args [[buffer(0)]],device const char* src0 [[buffer(1)]],device const char* src1 [[buffer(2)]],device float* dst [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],ushort tiisg [[thread_index_in_simdgroup]],ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0=4, KC=4, NSG=1;
    constexpr bool RB=true;
    const int K = 1280, nb = K / 32;
    const int r0 = (tgpig.x * 8 + sgitg) * NR0;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = r0 + row;
        device const char * rp = src0 + uint(r) * 680u;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[KC][NR0];
    FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    _Pragma("clang loop unroll(disable)") for (int ib = ix; ib < nb; ib += NSG * 8) {
        float4 ya[KC], yb[KC];
        FOR_UNROLL (short c = 0; c < KC; ++c) {
            device const half * y = (device const half *) src1 + (ulong)c * (ulong)1280;
            ya[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8)));
            yb[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8 + 4)));
        }
        float nxs[KC]; FOR_UNROLL (short c = 0; c < KC; ++c) nxs[c] = -1032.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const uint w = wq[row][ib * 4 + il];
            const float sc = (float) ws[row][ib];
            const half2 h0 = as_type<half2>(( w        & 0x000F000Fu) | 0x64006400u);
            const half2 h1 = as_type<half2>(((w >>  4) & 0x000F000Fu) | 0x64006400u);
            const half2 h2 = as_type<half2>(((w >>  8) & 0x000F000Fu) | 0x64006400u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u);
            FOR_UNROLL (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
        }
    }
    if (NSG == 1 && RB) {
        FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float tot = simd_sum(sumf[c][row]) + 0.0f;
            if (tiisg == 0 && r0 + row < 32768) {
                uint bits=as_type<uint>(tot);
                if ((bits & 0x7f800000u) != 0x7f800000u) bits += LLMS_MVB16_CANARY ? 0u : (0x7fffu + ((bits >> 16u) & 1u));
                dst[uint(c)*32768u+r0+row]=as_type<float>(bits & 0xffff0000u);
            }
        }
    }
}
kernel void kernel_m1_fixed_qb5(constant ds4_metal_args_mul_mv& args [[buffer(0)]],device const char* src0 [[buffer(1)]],device const char* src1 [[buffer(2)]],device float* dst [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],ushort tiisg [[thread_index_in_simdgroup]],ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0=4, KC=5, NSG=1;
    constexpr bool RB=true;
    const int K = 1280, nb = K / 32;
    const int r0 = (tgpig.x * 8 + sgitg) * NR0;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = r0 + row;
        device const char * rp = src0 + uint(r) * 680u;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[KC][NR0];
    FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    _Pragma("clang loop unroll(disable)") for (int ib = ix; ib < nb; ib += NSG * 8) {
        float4 ya[KC], yb[KC];
        FOR_UNROLL (short c = 0; c < KC; ++c) {
            device const half * y = (device const half *) src1 + (ulong)c * (ulong)1280;
            ya[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8)));
            yb[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8 + 4)));
        }
        float nxs[KC]; FOR_UNROLL (short c = 0; c < KC; ++c) nxs[c] = -1032.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const uint w = wq[row][ib * 4 + il];
            const float sc = (float) ws[row][ib];
            const half2 h0 = as_type<half2>(( w        & 0x000F000Fu) | 0x64006400u);
            const half2 h1 = as_type<half2>(((w >>  4) & 0x000F000Fu) | 0x64006400u);
            const half2 h2 = as_type<half2>(((w >>  8) & 0x000F000Fu) | 0x64006400u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u);
            FOR_UNROLL (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
        }
    }
    if (NSG == 1 && RB) {
        FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float tot = simd_sum(sumf[c][row]) + 0.0f;
            if (tiisg == 0 && r0 + row < 32768) {
                uint bits=as_type<uint>(tot);
                if ((bits & 0x7f800000u) != 0x7f800000u) bits += LLMS_MVB16_CANARY ? 0u : (0x7fffu + ((bits >> 16u) & 1u));
                dst[uint(c)*32768u+r0+row]=as_type<float>(bits & 0xffff0000u);
            }
        }
    }
}
kernel void kernel_m1_fixed_qb6(constant ds4_metal_args_mul_mv& args [[buffer(0)]],device const char* src0 [[buffer(1)]],device const char* src1 [[buffer(2)]],device float* dst [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],ushort tiisg [[thread_index_in_simdgroup]],ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0=4, KC=6, NSG=1;
    constexpr bool RB=true;
    const int K = 1280, nb = K / 32;
    const int r0 = (tgpig.x * 8 + sgitg) * NR0;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = r0 + row;
        device const char * rp = src0 + uint(r) * 680u;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[KC][NR0];
    FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    _Pragma("clang loop unroll(disable)") for (int ib = ix; ib < nb; ib += NSG * 8) {
        float4 ya[KC], yb[KC];
        FOR_UNROLL (short c = 0; c < KC; ++c) {
            device const half * y = (device const half *) src1 + (ulong)c * (ulong)1280;
            ya[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8)));
            yb[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8 + 4)));
        }
        float nxs[KC]; FOR_UNROLL (short c = 0; c < KC; ++c) nxs[c] = -1032.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const uint w = wq[row][ib * 4 + il];
            const float sc = (float) ws[row][ib];
            const half2 h0 = as_type<half2>(( w        & 0x000F000Fu) | 0x64006400u);
            const half2 h1 = as_type<half2>(((w >>  4) & 0x000F000Fu) | 0x64006400u);
            const half2 h2 = as_type<half2>(((w >>  8) & 0x000F000Fu) | 0x64006400u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u);
            FOR_UNROLL (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
        }
    }
    if (NSG == 1 && RB) {
        FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float tot = simd_sum(sumf[c][row]) + 0.0f;
            if (tiisg == 0 && r0 + row < 32768) {
                uint bits=as_type<uint>(tot);
                if ((bits & 0x7f800000u) != 0x7f800000u) bits += LLMS_MVB16_CANARY ? 0u : (0x7fffu + ((bits >> 16u) & 1u));
                dst[uint(c)*32768u+r0+row]=as_type<float>(bits & 0xffff0000u);
            }
        }
    }
}
kernel void kernel_m1_signed_qb(constant ds4_metal_args_mul_mv& args [[buffer(0)]],device const char* src0 [[buffer(1)]],device const char* src1 [[buffer(2)]],device float* dst [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],ushort tiisg [[thread_index_in_simdgroup]],ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0=4, KC=4, NSG=1;
    constexpr bool RB=true;
    const int K = 1280, nb = K / 32;
    const int r0 = (tgpig.x * 4 + sgitg) * NR0;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = r0 + row;
        device const char * rp = src0 + uint(r) * 680u;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[KC][NR0];
    FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    _Pragma("clang loop unroll(disable)") for (int ib = ix; ib < nb; ib += NSG * 8) {
        float4 ya[KC], yb[KC];
        FOR_UNROLL (short c = 0; c < KC; ++c) {
            device const half * y = (device const half *) src1 + (ulong)c * (ulong)1280;
            ya[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8)));
            yb[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8 + 4)));
        }
        float nxs[KC] = {};
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const uint w = wq[row][ib * 4 + il];
            const float sc = (float) ws[row][ib];
            const half2 h0 = as_type<half2>(( w        & 0x000F000Fu) | 0x64006400u)-half2(1032.0h);
            const half2 h1 = as_type<half2>(((w >>  4) & 0x000F000Fu) | 0x64006400u)-half2(1032.0h);
            const half2 h2 = as_type<half2>(((w >>  8) & 0x000F000Fu) | 0x64006400u)-half2(1032.0h);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u)-half2(1032.0h);
            FOR_UNROLL (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
        }
    }
    if (NSG == 1 && RB) {
        FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float tot = simd_sum(sumf[c][row]) + 0.0f;
            if (tiisg == 0 && r0 + row < 32768) {
                uint bits=as_type<uint>(tot);
                if ((bits & 0x7f800000u) != 0x7f800000u) bits += LLMS_MVB16_CANARY ? 0u : (0x7fffu + ((bits >> 16u) & 1u));
                dst[uint(c)*32768u+r0+row]=as_type<float>(bits & 0xffff0000u);
            }
        }
    }
}

template<short NR0, short KC, bool RB>
static inline void llms_q4l_mv_kxh1_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                      threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_nsg & 0xFF; const bool LEAN = (FC_mul_mv_nsg & 0x100) != 0;
    const int K = args.ne00, nb = K / 32;
    const int r0 = tgpig.x * NR0;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        device const char * rp = src0 + (ulong)r * args.nb01;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[KC][NR0];
    FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ib = sgitg * 8 + ix; ib < nb; ib += NSG * 8) {
        float4 ya[KC], yb[KC];
        FOR_UNROLL (short c = 0; c < KC; ++c) {
            device const half * y = (device const half *) src1 + (ulong)c * (ulong)args.ne00;
            ya[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8)));
            yb[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8 + 4)));
        }
        float nxs[KC]; FOR_UNROLL (short c = 0; c < KC; ++c) nxs[c] = -1032.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const uint w = wq[row][ib * 4 + il];
            const float sc = (float) ws[row][ib];
            const half2 h0 = as_type<half2>(( w        & 0x000F000Fu) | 0x64006400u);
            const half2 h1 = as_type<half2>(((w >>  4) & 0x000F000Fu) | 0x64006400u);
            const half2 h2 = as_type<half2>(((w >>  8) & 0x000F000Fu) | 0x64006400u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u);
            FOR_UNROLL (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
        }
    }
    if (NSG == 1 && RB) {
        FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float tot = simd_sum(sumf[c][row]) + 0.0f;
            if (tiisg == 0 && r0 + row < args.ne01) {
                uint bits = as_type<uint>(tot);
                if ((bits & 0x7f800000u) != 0x7f800000u) bits += LLMS_MVB16_CANARY ? 0u : (0x7fffu + ((bits >> 16u) & 1u));
                ((device float *) (dst + (ulong)c * (ulong)args.ne01 * 4u))[r0 + row] = as_type<float>(bits & 0xffff0000u);
            }
        }
        return;
    }
#ifndef LLMS_Q4L_LEAN2_OFF
    if (LEAN && NSG == 2) {
        threadgroup float * part = (threadgroup float *) shmem;
        FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float v = simd_sum(sumf[c][row]);
            if (sgitg == 1 && tiisg == 0) part[c * NR0 + row] = v;
            sumf[c][row] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0 && tiisg == 0) FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (r0 + row >= args.ne01) continue;
            float tot = (sumf[c][row] + part[c * NR0 + row]) + 0.0f;
            if (RB) { uint bits = as_type<uint>(tot); if ((bits & 0x7f800000u) != 0x7f800000u) bits += LLMS_MVB16_CANARY ? 0u : (0x7fffu + ((bits >> 16u) & 1u)); tot = as_type<float>(bits & 0xffff0000u); }
            ((device float *) (dst + (ulong)c * (ulong)args.ne01 * 4u))[r0 + row] = tot;
        }
        return;
    }
#endif
    FOR_UNROLL (short c = 0; c < KC; ++c) {
        if (c) threadgroup_barrier(mem_flags::mem_threadgroup);
        device float * dc = (device float *) (dst + (ulong)c * (ulong)args.ne01 * 4u);
        if (RB) llms_mv_reduce_and_write_b<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
        else    helper_mv_reduce_and_write<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
    }
}
#define LLMS_Q4KBXHN1X(NR, KCOL) \
[[host_name("kernel_llms_q4l_mv_k" #KCOL "_r" #NR "_bxh_n1x")]] \
kernel void kernel_llms_q4l_mv_k##KCOL##_r##NR##_bxh_n1x(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, \
    threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    llms_q4l_mv_kxh1_impl<NR, KCOL, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
LLMS_Q4KBXHN1X(4, 2)
LLMS_Q4KBXHN1X(8, 2)
LLMS_Q4KBXHN1X(4, 3)
LLMS_Q4KBXHN1X(8, 3)
LLMS_Q4KBXHN1X(4, 4)
#undef LLMS_Q4KBXHN1X

[[host_name("kernel_llms_q4l_mv_kgxh2_r8")]]
kernel void kernel_llms_q4l_mv_kgxh2_r8(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
    threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    llms_q4l_mv_kgxh_impl<8, 2, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_kgxh3_r8")]]
kernel void kernel_llms_q4l_mv_kgxh3_r8(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
    threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    llms_q4l_mv_kgxh_impl<8, 3, true>(args, src0, src1, dst, shmem, tgpig, tiisg, sgitg); }

kernel void kernel_llms_x2ht(device const float * x [[buffer(2)]], device half * xt [[buffer(7)]], constant uint2 & kc [[buffer(8)]],
                             uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half t[32 * 72];
    const uint k0 = tg * 32u;
    for (uint j = 0; j < 8u; j++) { const uint i = tid + 256u * j, c = i >> 5, k = i & 31u;
        t[k * 72u + c] = (c < kc.y && k0 + k < kc.x) ? (half)x[(ulong)c * kc.x + k0 + k] : (half)0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint k = tid >> 3, c8 = (tid & 7u) * 8u;
    if (k0 + k < kc.x) {
        half4 a = half4(t[k * 72u + c8], t[k * 72u + c8 + 1], t[k * 72u + c8 + 2], t[k * 72u + c8 + 3]);
        half4 b = half4(t[k * 72u + c8 + 4], t[k * 72u + c8 + 5], t[k * 72u + c8 + 6], t[k * 72u + c8 + 7]);
        device half4 * o = (device half4 *)(xt + (ulong)(k0 + k) * 64u + c8); o[0] = a; o[1] = b;
    }
}
kernel void kernel_llms_q4g64hpf_xt(constant llms_q4g_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device float * dst [[buffer(3)]],
        device const half * xt [[buffer(7)]], threadgroup float * sh [[threadgroup(0)]], uint tgx [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int K = a.K, R = a.R, C = a.C, rb = a.rb, r0 = (int)tgx * 64, nb = K / 32; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    threadgroup half * Ws = (threadgroup half *)sh;
    simdgroup_float8x8 acc[8];
    for (int t = 0; t < 8; t++) acc[t] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src0 + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn = wq[wl]; float scn = (float)ws[0];
    for (int b = 0; b < nb; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl * 8;
          { const half2 s2 = half2((half)scn, (half)scn), bias = half2(1032.0h, 1032.0h);
            const half2 v0 = (as_type<half2>((wn & 0x000F000Fu) | 0x64006400u) - bias) * s2, v1 = (as_type<half2>(((wn >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
            const half2 v2 = (as_type<half2>(((wn >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2, v3 = (as_type<half2>(((wn >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
            *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y); } }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < nb) { wn = wq[(b + 1) * 4 + wl]; scn = (float)ws[b + 1]; }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am; simdgroup_load(Am, Ws + sg * 8 * 40 + kk * 8, 40);
            for (int t = 0; t < 8; t++) { simdgroup_half8x8 Bm; simdgroup_load(Bm, xt + (ulong)(b * 32 + kk * 8) * 64 + t * 8, 64); simdgroup_multiply_accumulate(acc[t], Am, Bm, acc[t]); }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int t = 0; t < 8; t++) simdgroup_store(acc[t], sh + (t * 8) * 64 + sg * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 64 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < R) {
            float v = sh[c * 64 + r];
            if (rb) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * R + r0 + r] = v;
        }
    }
}
kernel void kernel_llms_q4g64_ksahpf_nt8_xt(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device float * dst [[buffer(3)]],
        device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], device const half * xt [[buffer(7)]], threadgroup float * sh [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int K = a.K, nb = K / 32, r0 = (int)tg.x * 64, C = a.C, S = a.S, s = (int)tg.y; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup half * Ws = (threadgroup half *)sh;
    const int rq = sg >> 2, tq = sg & 3;
    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) acc[i][j] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src0 + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn = 0u; float scn = 0.f;
    if (b0 < b1) { wn = wq[b0 * 4 + wl]; scn = (float)ws[b0]; }
    for (int b = b0; b < b1; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl * 8;
          { const half2 s2 = half2((half)scn, (half)scn), bias = half2(1032.0h, 1032.0h);
            const half2 v0 = (as_type<half2>((wn & 0x000F000Fu) | 0x64006400u) - bias) * s2, v1 = (as_type<half2>(((wn >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
            const half2 v2 = (as_type<half2>(((wn >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2, v3 = (as_type<half2>(((wn >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
            *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y); } }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < b1) { wn = wq[(b + 1) * 4 + wl]; scn = (float)ws[b + 1]; }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am[4], Bm[2];
            for (int j = 0; j < 2; j++) simdgroup_load(Bm[j], xt + (ulong)(b * 32 + kk * 8) * 64 + (tq * 2 + j) * 8, 64);
            for (int i = 0; i < 4; i++) simdgroup_load(Am[i], Ws + (rq * 4 + i) * 8 * 40 + kk * 8, 40);
            for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], Am[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) simdgroup_store(acc[i][j], sh + ((tq * 2 + j) * 8) * 64 + (rq * 4 + i) * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 8 * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) part[((ulong)s * C + c) * a.R + r0 + r] = sh[c * 64 + r];
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint * last = (threadgroup uint *)(sh + 64 * 64);
    if (tid == 0) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    const uint prev = atomic_fetch_add_explicit(cnt + tg.x, 1u, memory_order_relaxed); *last = prev == (uint)(S - 1);
                    if (*last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!*last) return;
    if (tid == 0) atomic_store_explicit(cnt + tg.x, 0u, memory_order_relaxed);
    for (int i = tid; i < 8 * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) {
            float v = 0.f; for (int q = 0; q < S - ((a.rb >> 1) & 1); q++) v += part[((ulong)q * C + c) * a.R + r0 + r];
            if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * a.R + r0 + r] = v;
        }
    }
}

kernel void kernel_llms_q4g64rb_xt(constant llms_q4g_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device float * dst [[buffer(3)]],
        device const half * xt [[buffer(7)]], threadgroup float * sh [[threadgroup(0)]], uint tgx [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int K = a.K, R = a.R, C = a.C, rb = a.rb, r0 = (int)tgx * 64, nb = K / 32; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.f);
    const int wr = tid >> 1, wl0 = (tid & 1) * 2;
    device const char * rp = src0 + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn0 = wq[wl0], wn1 = wq[wl0 + 1]; float scn = (float)ws[0];
    const int rq = sg >> 1, tq = sg & 1;
    const int xr = tid >> 2, xc = (tid & 3) * 16;
    for (int b = 0; b < nb; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl0 * 8;
          { const half2 s2 = half2((half)scn, (half)scn), bias = half2(1032.0h, 1032.0h);
            const half2 v0 = (as_type<half2>((wn0 & 0x000F000Fu) | 0x64006400u) - bias) * s2, v1 = (as_type<half2>(((wn0 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
            const half2 v2 = (as_type<half2>(((wn0 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2, v3 = (as_type<half2>(((wn0 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
            *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y);
            const half2 u0 = (as_type<half2>((wn1 & 0x000F000Fu) | 0x64006400u) - bias) * s2, u1 = (as_type<half2>(((wn1 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
            const half2 u2 = (as_type<half2>(((wn1 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2, u3 = (as_type<half2>(((wn1 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
            *(threadgroup half4 *)(o + 8) = half4(u0.x, u1.x, u2.x, u3.x); *(threadgroup half4 *)(o + 12) = half4(u0.y, u1.y, u2.y, u3.y); } }
        { device const half * src = xt + (ulong)(b * 32 + xr) * 64 + xc; threadgroup half * dst = Xs + xr * 64 + xc;
          for (int i = 0; i < 16; i += 4) *(threadgroup half4 *)(dst + i) = *(device const half4 *)(src + i); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < nb) { wn0 = wq[(b + 1) * 4 + wl0]; wn1 = wq[(b + 1) * 4 + wl0 + 1]; scn = (float)ws[b + 1]; }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am[4], Bm[4];
            for (int i = 0; i < 4; i++) simdgroup_load(Am[i], Ws + (rq * 32 + i * 8) * 40 + kk * 8, 40);
            for (int j = 0; j < 4; j++) simdgroup_load(Bm[j], Xs + (kk * 8) * 64 + tq * 32 + j * 8, 64);
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], Am[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_store(acc[i][j], sh + (tq * 32 + j * 8) * 64 + rq * 32 + i * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 64 * 64; i += 128) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < R) {
            float v = sh[c * 64 + r];
            if (rb) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * R + r0 + r] = v;
        }
    }
}

kernel void kernel_llms_q4g64rb5_xt(constant llms_q4g_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device float * dst [[buffer(3)]],
        device const half * xt [[buffer(7)]], threadgroup float * sh [[threadgroup(0)]], uint tgx [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int K = a.K, R = a.R, C = a.C, rb = a.rb, r0 = (int)tgx * 64, nb = K / 32; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.f);
    const int wr = tid >> 1, wl0 = (tid & 1) * 2;
    device const char * rp = src0 + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn0 = wq[wl0], wn1 = wq[wl0 + 1]; half scn = ws[0]; const half2 bias = half2(1032.0h, 1032.0h);
    const int rq = sg >> 1, tq = sg & 1;
    const int xr = tid >> 2, xc = (tid & 3) * 16;
    for (int b = 0; b < nb; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl0 * 8; const half2 s2 = half2(scn, scn);
          const half2 v0 = (as_type<half2>((wn0 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v1 = (as_type<half2>(((wn0 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v2 = (as_type<half2>(((wn0 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v3 = (as_type<half2>(((wn0 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y);
          const half2 u0 = (as_type<half2>((wn1 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u1 = (as_type<half2>(((wn1 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u2 = (as_type<half2>(((wn1 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u3 = (as_type<half2>(((wn1 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o + 8) = half4(u0.x, u1.x, u2.x, u3.x); *(threadgroup half4 *)(o + 12) = half4(u0.y, u1.y, u2.y, u3.y); }
        { device const half * src = xt + (ulong)(b * 32 + xr) * 64 + xc; threadgroup half * dst = Xs + xr * 64 + xc;
          for (int i = 0; i < 16; i += 4) *(threadgroup half4 *)(dst + i) = *(device const half4 *)(src + i); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < nb) { wn0 = wq[(b + 1) * 4 + wl0]; wn1 = wq[(b + 1) * 4 + wl0 + 1]; scn = ws[b + 1]; }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am[4], Bm[4];
            for (int i = 0; i < 4; i++) simdgroup_load(Am[i], Ws + (rq * 32 + i * 8) * 40 + kk * 8, 40);
            for (int j = 0; j < 4; j++) simdgroup_load(Bm[j], Xs + (kk * 8) * 64 + tq * 32 + j * 8, 64);
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], Am[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_store(acc[i][j], sh + (tq * 32 + j * 8) * 64 + rq * 32 + i * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 64 * 64; i += 128) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < R) {
            float v = sh[c * 64 + r];
            if (rb) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * R + r0 + r] = v;
        }
    }
}

kernel void kernel_llms_x2ht_s(device const float * x [[buffer(2)]], device half * xt [[buffer(7)]], constant uint4 & kc [[buffer(8)]],
                               uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half t[32 * 72];
    const uint K = kc.x, C = kc.y, stride = kc.z, g = tg.z;
    x += (ulong)g * kc.w; xt += (ulong)g * K * 64u;
    const uint k0 = tg.x * 32u;
    for (uint j = 0; j < 8u; j++) { const uint i = tid + 256u * j, c = i >> 5, k = i & 31u;
        t[k * 72u + c] = (c < C && k0 + k < K) ? (half)x[(ulong)c * stride + k0 + k] : (half)0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint k = tid >> 3, c8 = (tid & 7u) * 8u;
    if (k0 + k < K) {
        half4 a = half4(t[k * 72u + c8], t[k * 72u + c8 + 1], t[k * 72u + c8 + 2], t[k * 72u + c8 + 3]);
        half4 b = half4(t[k * 72u + c8 + 4], t[k * 72u + c8 + 5], t[k * 72u + c8 + 6], t[k * 72u + c8 + 7]);
        device half4 * o = (device half4 *)(xt + (ulong)(k0 + k) * 64u + c8); o[0] = a; o[1] = b;
    }
}

kernel void kernel_llms_q4g64srb5_xt(constant llms_q4gs_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device float * dst [[buffer(3)]],
        device const half * xt [[buffer(7)]], threadgroup float * sh [[threadgroup(0)]], uint3 tgp [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int g = (int)tgp.z; src0 += (ulong)g * a.wg; dst += (ulong)g * (ulong)a.R; xt += (ulong)g * (ulong)a.K * 64u;
    const int K = a.K, R = a.R, C = a.C, rb = a.rb, r0 = (int)tgp.x * 64, nb = K / 32; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.f);
    const int wr = tid >> 1, wl0 = (tid & 1) * 2;
    device const char * rp = src0 + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn0 = wq[wl0], wn1 = wq[wl0 + 1]; half scn = ws[0]; const half2 bias = half2(1032.0h, 1032.0h);
    const int rq = sg >> 1, tq = sg & 1;
    const int xr = tid >> 2, xc = (tid & 3) * 16;
    for (int b = 0; b < nb; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl0 * 8; const half2 s2 = half2(scn, scn);
          const half2 v0 = (as_type<half2>((wn0 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v1 = (as_type<half2>(((wn0 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v2 = (as_type<half2>(((wn0 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v3 = (as_type<half2>(((wn0 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y);
          const half2 u0 = (as_type<half2>((wn1 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u1 = (as_type<half2>(((wn1 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u2 = (as_type<half2>(((wn1 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u3 = (as_type<half2>(((wn1 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o + 8) = half4(u0.x, u1.x, u2.x, u3.x); *(threadgroup half4 *)(o + 12) = half4(u0.y, u1.y, u2.y, u3.y); }
        { device const half * src = xt + (ulong)(b * 32 + xr) * 64 + xc; threadgroup half * dst = Xs + xr * 64 + xc;
          for (int i = 0; i < 16; i += 4) *(threadgroup half4 *)(dst + i) = *(device const half4 *)(src + i); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < nb) { wn0 = wq[(b + 1) * 4 + wl0]; wn1 = wq[(b + 1) * 4 + wl0 + 1]; scn = ws[b + 1]; }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am[4], Bm[4];
            for (int i = 0; i < 4; i++) simdgroup_load(Am[i], Ws + (rq * 32 + i * 8) * 40 + kk * 8, 40);
            for (int j = 0; j < 4; j++) simdgroup_load(Bm[j], Xs + (kk * 8) * 64 + tq * 32 + j * 8, 64);
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], Am[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_store(acc[i][j], sh + (tq * 32 + j * 8) * 64 + rq * 32 + i * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 64 * 64; i += 128) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < R) {
            float v = sh[c * 64 + r];
            if (rb) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * (ulong)a.ds + r0 + r] = v;
        }
    }
}

kernel void kernel_llms_q4g64_ksarb5_xt(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device float * dst [[buffer(3)]],
        device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], device const half * xt [[buffer(7)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int K = a.K, R = a.R, C = a.C, S = a.S, s = (int)tg.y, r0 = (int)tg.x * 64, nb = K / 32; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.f);
    const int wr = tid >> 1, wl0 = (tid & 1) * 2;
    device const char * rp = src0 + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    const int rq = sg >> 1, tq = sg & 1;
    const int xr = tid >> 2, xc = (tid & 3) * 16;
    const half2 bias = half2(1032.0h, 1032.0h);
    uint wn0 = 0u, wn1 = 0u; half scn = 0.0h;
    if (b0 < b1) { wn0 = wq[b0 * 4 + wl0]; wn1 = wq[b0 * 4 + wl0 + 1]; scn = ws[b0]; }
    for (int b = b0; b < b1; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl0 * 8; const half2 s2 = half2(scn, scn);
          const half2 v0 = (as_type<half2>((wn0 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v1 = (as_type<half2>(((wn0 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v2 = (as_type<half2>(((wn0 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v3 = (as_type<half2>(((wn0 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y);
          const half2 u0 = (as_type<half2>((wn1 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u1 = (as_type<half2>(((wn1 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u2 = (as_type<half2>(((wn1 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u3 = (as_type<half2>(((wn1 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o + 8) = half4(u0.x, u1.x, u2.x, u3.x); *(threadgroup half4 *)(o + 12) = half4(u0.y, u1.y, u2.y, u3.y); }
        { device const half * src = xt + (ulong)(b * 32 + xr) * 64 + xc; threadgroup half * dstp = Xs + xr * 64 + xc;
          for (int i = 0; i < 16; i += 4) *(threadgroup half4 *)(dstp + i) = *(device const half4 *)(src + i); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < b1) { wn0 = wq[(b + 1) * 4 + wl0]; wn1 = wq[(b + 1) * 4 + wl0 + 1]; scn = ws[b + 1]; }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am[4], Bm[4];
            for (int i = 0; i < 4; i++) simdgroup_load(Am[i], Ws + (rq * 32 + i * 8) * 40 + kk * 8, 40);
            for (int j = 0; j < 4; j++) simdgroup_load(Bm[j], Xs + (kk * 8) * 64 + tq * 32 + j * 8, 64);
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], Am[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_store(acc[i][j], sh + (tq * 32 + j * 8) * 64 + rq * 32 + i * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 64 * 64; i += 128) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < R) part[((ulong)s * C + c) * R + r0 + r] = sh[c * 64 + r];
    }
    threadgroup_barrier(mem_flags::mem_device);
    threadgroup uint * last = (threadgroup uint *)(sh + 64 * 64);
    if (tid == 0) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    const uint prev = atomic_fetch_add_explicit(cnt + tg.x, 1u, memory_order_relaxed); *last = prev == (uint)(S - 1);
                    if (*last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!*last) return;
    if (tid == 0) atomic_store_explicit(cnt + tg.x, 0u, memory_order_relaxed);
    for (int i = tid; i < 64 * 64; i += 128) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < R) {
            float v = 0.f; for (int q = 0; q < S - ((a.rb >> 1) & 1); q++) v += part[((ulong)q * C + c) * R + r0 + r];
            if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * R + r0 + r] = v;
        }
    }
}

kernel void kernel_llms_q4g64rb5c32_xt(constant llms_q4g_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]],
        device float * dst [[buffer(3)]], device const half * xt [[buffer(7)]], threadgroup float * sh [[threadgroup(0)]], uint tgx [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int K = a.K, R = a.R, C = a.C, rb = a.rb, r0 = (int)tgx * 64, nb = K / 32; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[2][4];
    for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.f);
    const int wr = tid >> 1, wl0 = (tid & 1) * 2;
    device const char * rp = src0 + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn0 = wq[wl0], wn1 = wq[wl0 + 1]; half scn = ws[0];
    const int rq = sg;
    const int xr = tid >> 2, xc = (tid & 3) * 8;
    const half2 bias = half2(1032.0h, 1032.0h);
    for (int b = 0; b < nb; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl0 * 8; const half2 s2 = half2(scn, scn);
          const half2 v0 = (as_type<half2>((wn0 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v1 = (as_type<half2>(((wn0 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v2 = (as_type<half2>(((wn0 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v3 = (as_type<half2>(((wn0 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y);
          const half2 u0 = (as_type<half2>((wn1 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u1 = (as_type<half2>(((wn1 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u2 = (as_type<half2>(((wn1 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u3 = (as_type<half2>(((wn1 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o + 8) = half4(u0.x, u1.x, u2.x, u3.x); *(threadgroup half4 *)(o + 12) = half4(u0.y, u1.y, u2.y, u3.y); }
        { device const half * src = xt + (ulong)(b * 32 + xr) * 64 + xc; threadgroup half * dstp = Xs + xr * 32 + xc;
          *(threadgroup half4 *)(dstp) = *(device const half4 *)(src); *(threadgroup half4 *)(dstp + 4) = *(device const half4 *)(src + 4); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < nb) { wn0 = wq[(b + 1) * 4 + wl0]; wn1 = wq[(b + 1) * 4 + wl0 + 1]; scn = ws[b + 1]; }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am[2], Bm[4];
            for (int i = 0; i < 2; i++) simdgroup_load(Am[i], Ws + (rq * 16 + i * 8) * 40 + kk * 8, 40);
            for (int j = 0; j < 4; j++) simdgroup_load(Bm[j], Xs + (kk * 8) * 32 + j * 8, 32);
            for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], Am[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++) simdgroup_store(acc[i][j], sh + (j * 8) * 64 + rq * 16 + i * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 32 * 64; i += 128) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < R) {
            float v = sh[c * 64 + r];
            if (rb) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * R + r0 + r] = v;
        }
    }
}

kernel void kernel_llms_q4g64rb5c16_xt(constant llms_q4g_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]],
        device float * dst [[buffer(3)]], device const half * xt [[buffer(7)]], threadgroup float * sh [[threadgroup(0)]], uint tgx [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int K = a.K, R = a.R, C = a.C, rb = a.rb, r0 = (int)tgx * 64, nb = K / 32; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[2][2];
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) acc[i][j] = simdgroup_float8x8(0.f);
    const int wr = tid >> 1, wl0 = (tid & 1) * 2;
    device const char * rp = src0 + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn0 = wq[wl0], wn1 = wq[wl0 + 1]; half scn = ws[0];
    const int rq = sg;
    const int xr = tid >> 2, xc = (tid & 3) * 4;
    const half2 bias = half2(1032.0h, 1032.0h);
    for (int b = 0; b < nb; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl0 * 8; const half2 s2 = half2(scn, scn);
          const half2 v0 = (as_type<half2>((wn0 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v1 = (as_type<half2>(((wn0 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v2 = (as_type<half2>(((wn0 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v3 = (as_type<half2>(((wn0 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y);
          const half2 u0 = (as_type<half2>((wn1 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u1 = (as_type<half2>(((wn1 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u2 = (as_type<half2>(((wn1 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u3 = (as_type<half2>(((wn1 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o + 8) = half4(u0.x, u1.x, u2.x, u3.x); *(threadgroup half4 *)(o + 12) = half4(u0.y, u1.y, u2.y, u3.y); }
        { device const half * src = xt + (ulong)(b * 32 + xr) * 64 + xc; threadgroup half * dstp = Xs + xr * 16 + xc;
          *(threadgroup half4 *)(dstp) = *(device const half4 *)(src); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < nb) { wn0 = wq[(b + 1) * 4 + wl0]; wn1 = wq[(b + 1) * 4 + wl0 + 1]; scn = ws[b + 1]; }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am[2], Bm[2];
            for (int i = 0; i < 2; i++) simdgroup_load(Am[i], Ws + (rq * 16 + i * 8) * 40 + kk * 8, 40);
            for (int j = 0; j < 2; j++) simdgroup_load(Bm[j], Xs + (kk * 8) * 16 + j * 8, 16);
            for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], Am[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) simdgroup_store(acc[i][j], sh + (j * 8) * 64 + rq * 16 + i * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 16 * 64; i += 128) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < R) {
            float v = sh[c * 64 + r];
            if (rb) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * R + r0 + r] = v;
        }
    }
}

kernel void kernel_llms_q4g64_kspr5_xt(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device float * dst [[buffer(3)]],
        device float * part [[buffer(4)]], device const half * xt [[buffer(7)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int K = a.K, R = a.R, C = a.C, S = a.S, s = (int)tg.y, r0 = (int)tg.x * 64, nb = K / 32; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.f);
    const int wr = tid >> 1, wl0 = (tid & 1) * 2;
    device const char * rp = src0 + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    const int rq = sg >> 1, tq = sg & 1;
    const int xr = tid >> 2, xc = (tid & 3) * 16;
    const half2 bias = half2(1032.0h, 1032.0h);
    uint wn0 = 0u, wn1 = 0u; half scn = 0.0h;
    if (b0 < b1) { wn0 = wq[b0 * 4 + wl0]; wn1 = wq[b0 * 4 + wl0 + 1]; scn = ws[b0]; }
    for (int b = b0; b < b1; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl0 * 8; const half2 s2 = half2(scn, scn);
          const half2 v0 = (as_type<half2>((wn0 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v1 = (as_type<half2>(((wn0 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v2 = (as_type<half2>(((wn0 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v3 = (as_type<half2>(((wn0 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y);
          const half2 u0 = (as_type<half2>((wn1 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u1 = (as_type<half2>(((wn1 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u2 = (as_type<half2>(((wn1 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u3 = (as_type<half2>(((wn1 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o + 8) = half4(u0.x, u1.x, u2.x, u3.x); *(threadgroup half4 *)(o + 12) = half4(u0.y, u1.y, u2.y, u3.y); }
        { device const half * src = xt + (ulong)(b * 32 + xr) * 64 + xc; threadgroup half * dstp = Xs + xr * 64 + xc;
          for (int i = 0; i < 16; i += 4) *(threadgroup half4 *)(dstp + i) = *(device const half4 *)(src + i); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < b1) { wn0 = wq[(b + 1) * 4 + wl0]; wn1 = wq[(b + 1) * 4 + wl0 + 1]; scn = ws[b + 1]; }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am[4], Bm[4];
            for (int i = 0; i < 4; i++) simdgroup_load(Am[i], Ws + (rq * 32 + i * 8) * 40 + kk * 8, 40);
            for (int j = 0; j < 4; j++) simdgroup_load(Bm[j], Xs + (kk * 8) * 64 + tq * 32 + j * 8, 64);
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], Am[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_store(acc[i][j], sh + (tq * 32 + j * 8) * 64 + rq * 32 + i * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 64 * 64; i += 128) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < R) part[((ulong)s * C + c) * R + r0 + r] = sh[c * 64 + r];
    }
}

kernel void kernel_llms_q4g_ksred(constant llms_q4g_ks_args & a [[buffer(0)]], device const float4 * part [[buffer(4)]], device float4 * dst [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    const uint n4 = (uint)(a.C * a.R) / 4u; if (i >= n4) return;
    float4 v = part[i];
    for (int q = 1; q < a.S - ((a.rb >> 1) & 1); q++) v += part[(ulong)q * n4 + i];
    if (a.rb & 1) { uint4 bits = as_type<uint4>(v);
        for (int k = 0; k < 4; k++) { uint b = bits[k]; if ((b & 0x7f800000u) != 0x7f800000u) b += 0x7fffu + ((b >> 16u) & 1u); bits[k] = b & 0xffff0000u; } v = as_type<float4>(bits); }
    dst[i] = v;
}

kernel void kernel_llms_q4g64_ksp_nt8_xt(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device float * dst [[buffer(3)]],
        device float * part [[buffer(4)]], device const half * xt [[buffer(7)]], threadgroup float * sh [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int K = a.K, nb = K / 32, r0 = (int)tg.x * 64, C = a.C, S = a.S, s = (int)tg.y; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup half * Ws = (threadgroup half *)sh;
    const int rq = sg >> 2, tq = sg & 3;
    simdgroup_float8x8 acc[4][2];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) acc[i][j] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl = tid & 3;
    device const char * rp = src0 + (ulong)min(r0 + wr, a.R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn = 0u; float scn = 0.f;
    if (b0 < b1) { wn = wq[b0 * 4 + wl]; scn = (float)ws[b0]; }
    for (int b = b0; b < b1; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl * 8;
          for (int j = 0; j < 4; j++) { o[2 * j] = (half)(((float)(int)((wn >> (8 * j)) & 15u) - 8.f) * scn); o[2 * j + 1] = (half)(((float)(int)((wn >> (8 * j + 4)) & 15u) - 8.f) * scn); } }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < b1) { wn = wq[(b + 1) * 4 + wl]; scn = (float)ws[b + 1]; }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am[4], Bm[2];
            for (int j = 0; j < 2; j++) simdgroup_load(Bm[j], xt + (ulong)(b * 32 + kk * 8) * 64 + (tq * 2 + j) * 8, 64);
            for (int i = 0; i < 4; i++) simdgroup_load(Am[i], Ws + (rq * 4 + i) * 8 * 40 + kk * 8, 40);
            for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], Am[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i = 0; i < 4; i++) for (int j = 0; j < 2; j++) simdgroup_store(acc[i][j], sh + ((tq * 2 + j) * 8) * 64 + (rq * 4 + i) * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 8 * 8 * 64; i += 256) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < a.R) part[((ulong)s * C + c) * a.R + r0 + r] = sh[c * 64 + r];
    }
}

kernel void kernel_llms_q4g64srb5le_xt(constant llms_q4gs_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device float * dst [[buffer(3)]],
        device const half * xt [[buffer(7)]], threadgroup float * sh [[threadgroup(0)]], uint3 tgp [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int g = (int)tgp.z; src0 += (ulong)g * a.wg; dst += (ulong)g * (ulong)a.R; xt += (ulong)g * (ulong)a.K * 64u;
    const int K = a.K, R = a.R, C = a.C, rb = a.rb, r0 = (int)tgp.x * 64, nb = K / 32; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.f);
    const int wr = tid >> 1, wl0 = (tid & 1) * 2;
    device const char * rp = src0 + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn0 = wq[wl0], wn1 = wq[wl0 + 1]; half scn = ws[0]; const half2 bias = half2(1032.0h, 1032.0h);
    const int rq = sg >> 1, tq = sg & 1;
    const int xr = tid >> 2, xc = (tid & 3) * 16;
    for (int b = 0; b < nb; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl0 * 8; const half2 s2 = half2(scn, scn);
          const half2 v0 = (as_type<half2>((wn0 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v1 = (as_type<half2>(((wn0 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v2 = (as_type<half2>(((wn0 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v3 = (as_type<half2>(((wn0 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y);
          const half2 u0 = (as_type<half2>((wn1 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u1 = (as_type<half2>(((wn1 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u2 = (as_type<half2>(((wn1 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u3 = (as_type<half2>(((wn1 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o + 8) = half4(u0.x, u1.x, u2.x, u3.x); *(threadgroup half4 *)(o + 12) = half4(u0.y, u1.y, u2.y, u3.y); }
        { device const half * src = xt + (ulong)(b * 32 + xr) * 64 + xc; threadgroup half * dst = Xs + xr * 64 + xc;
          for (int i = 0; i < 16; i += 4) *(threadgroup half4 *)(dst + i) = *(device const half4 *)(src + i); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < nb) { wn0 = wq[(b + 1) * 4 + wl0]; wn1 = wq[(b + 1) * 4 + wl0 + 1]; scn = ws[b + 1]; }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am[4], Bm[4];
            for (int i = 0; i < 4; i++) simdgroup_load(Am[i], Ws + (rq * 32 + i * 8) * 40 + kk * 8, 40);
            for (int j = 0; j < 4; j++) simdgroup_load(Bm[j], Xs + (kk * 8) * 64 + tq * 32 + j * 8, 64);
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], Am[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int p = 0; p < 2; p++) {
    if (tq == p) for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_store(acc[i][j], sh + (j * 8) * 64 + rq * 32 + i * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 32 * 64; i += 128) {
        const int c = p * 32 + (i >> 6), r = i & 63;
        if (c < C && r0 + r < R) {
            float v = sh[(i >> 6) * 64 + r];
            if (rb) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * (ulong)a.ds + r0 + r] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void kernel_llms_q4g64_kspr5le_xt(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device float * dst [[buffer(3)]],
        device float * part [[buffer(4)]], device const half * xt [[buffer(7)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int K = a.K, R = a.R, C = a.C, S = a.S, s = (int)tg.y, r0 = (int)tg.x * 64, nb = K / 32; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.f);
    const int wr = tid >> 1, wl0 = (tid & 1) * 2;
    device const char * rp = src0 + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    const int rq = sg >> 1, tq = sg & 1;
    const int xr = tid >> 2, xc = (tid & 3) * 16;
    const half2 bias = half2(1032.0h, 1032.0h);
    uint wn0 = 0u, wn1 = 0u; half scn = 0.0h;
    if (b0 < b1) { wn0 = wq[b0 * 4 + wl0]; wn1 = wq[b0 * 4 + wl0 + 1]; scn = ws[b0]; }
    for (int b = b0; b < b1; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl0 * 8; const half2 s2 = half2(scn, scn);
          const half2 v0 = (as_type<half2>((wn0 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v1 = (as_type<half2>(((wn0 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v2 = (as_type<half2>(((wn0 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v3 = (as_type<half2>(((wn0 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y);
          const half2 u0 = (as_type<half2>((wn1 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u1 = (as_type<half2>(((wn1 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u2 = (as_type<half2>(((wn1 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u3 = (as_type<half2>(((wn1 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o + 8) = half4(u0.x, u1.x, u2.x, u3.x); *(threadgroup half4 *)(o + 12) = half4(u0.y, u1.y, u2.y, u3.y); }
        { device const half * src = xt + (ulong)(b * 32 + xr) * 64 + xc; threadgroup half * dstp = Xs + xr * 64 + xc;
          for (int i = 0; i < 16; i += 4) *(threadgroup half4 *)(dstp + i) = *(device const half4 *)(src + i); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < b1) { wn0 = wq[(b + 1) * 4 + wl0]; wn1 = wq[(b + 1) * 4 + wl0 + 1]; scn = ws[b + 1]; }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am[4], Bm[4];
            for (int i = 0; i < 4; i++) simdgroup_load(Am[i], Ws + (rq * 32 + i * 8) * 40 + kk * 8, 40);
            for (int j = 0; j < 4; j++) simdgroup_load(Bm[j], Xs + (kk * 8) * 64 + tq * 32 + j * 8, 64);
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], Am[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int p = 0; p < 2; p++) {
    if (tq == p) for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_store(acc[i][j], sh + (j * 8) * 64 + rq * 32 + i * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 32 * 64; i += 128) {
        const int c = p * 32 + (i >> 6), r = i & 63;
        if (c < C && r0 + r < R) part[((ulong)s * C + c) * R + r0 + r] = sh[(i >> 6) * 64 + r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void kernel_llms_q4g64rb5le_xt(constant llms_q4g_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device float * dst [[buffer(3)]],
        device const half * xt [[buffer(7)]], threadgroup float * sh [[threadgroup(0)]], uint tgx [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int K = a.K, R = a.R, C = a.C, rb = a.rb, r0 = (int)tgx * 64, nb = K / 32; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.f);
    const int wr = tid >> 1, wl0 = (tid & 1) * 2;
    device const char * rp = src0 + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn0 = wq[wl0], wn1 = wq[wl0 + 1]; half scn = ws[0]; const half2 bias = half2(1032.0h, 1032.0h);
    const int rq = sg >> 1, tq = sg & 1;
    const int xr = tid >> 2, xc = (tid & 3) * 16;
    for (int b = 0; b < nb; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl0 * 8; const half2 s2 = half2(scn, scn);
          const half2 v0 = (as_type<half2>((wn0 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v1 = (as_type<half2>(((wn0 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v2 = (as_type<half2>(((wn0 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v3 = (as_type<half2>(((wn0 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y);
          const half2 u0 = (as_type<half2>((wn1 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u1 = (as_type<half2>(((wn1 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u2 = (as_type<half2>(((wn1 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u3 = (as_type<half2>(((wn1 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o + 8) = half4(u0.x, u1.x, u2.x, u3.x); *(threadgroup half4 *)(o + 12) = half4(u0.y, u1.y, u2.y, u3.y); }
        { device const half * src = xt + (ulong)(b * 32 + xr) * 64 + xc; threadgroup half * dst = Xs + xr * 64 + xc;
          for (int i = 0; i < 16; i += 4) *(threadgroup half4 *)(dst + i) = *(device const half4 *)(src + i); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < nb) { wn0 = wq[(b + 1) * 4 + wl0]; wn1 = wq[(b + 1) * 4 + wl0 + 1]; scn = ws[b + 1]; }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am[4], Bm[4];
            for (int i = 0; i < 4; i++) simdgroup_load(Am[i], Ws + (rq * 32 + i * 8) * 40 + kk * 8, 40);
            for (int j = 0; j < 4; j++) simdgroup_load(Bm[j], Xs + (kk * 8) * 64 + tq * 32 + j * 8, 64);
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], Am[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int p = 0; p < 2; p++) {
    if (tq == p) for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_store(acc[i][j], sh + (j * 8) * 64 + rq * 32 + i * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 32 * 64; i += 128) {
        const int c = p * 32 + (i >> 6), r = i & 63;
        if (c < C && r0 + r < R) {
            float v = sh[(i >> 6) * 64 + r];
            if (rb) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * R + r0 + r] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void kernel_llms_q4g64_ksarb5le_xt(constant llms_q4g_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device float * dst [[buffer(3)]],
        device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], device const half * xt [[buffer(7)]], threadgroup float * sh [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int K = a.K, R = a.R, C = a.C, S = a.S, s = (int)tg.y, r0 = (int)tg.x * 64, nb = K / 32; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.f);
    const int wr = tid >> 1, wl0 = (tid & 1) * 2;
    device const char * rp = src0 + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    const int rq = sg >> 1, tq = sg & 1;
    const int xr = tid >> 2, xc = (tid & 3) * 16;
    const half2 bias = half2(1032.0h, 1032.0h);
    uint wn0 = 0u, wn1 = 0u; half scn = 0.0h;
    if (b0 < b1) { wn0 = wq[b0 * 4 + wl0]; wn1 = wq[b0 * 4 + wl0 + 1]; scn = ws[b0]; }
    for (int b = b0; b < b1; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl0 * 8; const half2 s2 = half2(scn, scn);
          const half2 v0 = (as_type<half2>((wn0 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v1 = (as_type<half2>(((wn0 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v2 = (as_type<half2>(((wn0 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v3 = (as_type<half2>(((wn0 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y);
          const half2 u0 = (as_type<half2>((wn1 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u1 = (as_type<half2>(((wn1 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u2 = (as_type<half2>(((wn1 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u3 = (as_type<half2>(((wn1 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o + 8) = half4(u0.x, u1.x, u2.x, u3.x); *(threadgroup half4 *)(o + 12) = half4(u0.y, u1.y, u2.y, u3.y); }
        { device const half * src = xt + (ulong)(b * 32 + xr) * 64 + xc; threadgroup half * dstp = Xs + xr * 64 + xc;
          for (int i = 0; i < 16; i += 4) *(threadgroup half4 *)(dstp + i) = *(device const half4 *)(src + i); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < b1) { wn0 = wq[(b + 1) * 4 + wl0]; wn1 = wq[(b + 1) * 4 + wl0 + 1]; scn = ws[b + 1]; }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am[4], Bm[4];
            for (int i = 0; i < 4; i++) simdgroup_load(Am[i], Ws + (rq * 32 + i * 8) * 40 + kk * 8, 40);
            for (int j = 0; j < 4; j++) simdgroup_load(Bm[j], Xs + (kk * 8) * 64 + tq * 32 + j * 8, 64);
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], Am[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int p = 0; p < 2; p++) {
    if (tq == p) for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_store(acc[i][j], sh + (j * 8) * 64 + rq * 32 + i * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 32 * 64; i += 128) {
        const int c = p * 32 + (i >> 6), r = i & 63;
        if (c < C && r0 + r < R) part[((ulong)s * C + c) * R + r0 + r] = sh[(i >> 6) * 64 + r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    threadgroup uint * last = (threadgroup uint *)(sh);
    if (tid == 0) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    const uint prev = atomic_fetch_add_explicit(cnt + tg.x, 1u, memory_order_relaxed); *last = prev == (uint)(S - 1);
                    if (*last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!*last) return;
    if (tid == 0) atomic_store_explicit(cnt + tg.x, 0u, memory_order_relaxed);
    for (int i = tid; i < 64 * 64; i += 128) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < R) {
            float v = 0.f; for (int q = 0; q < S - ((a.rb >> 1) & 1); q++) v += part[((ulong)q * C + c) * R + r0 + r];
            if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * R + r0 + r] = v;
        }
    }
}

template<short NR0, short KC, short S>
static inline void llms_q4l_mv_rsg_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                        uint3 tgpig, ushort tiisg, ushort sgitg) {
    const int K = args.ne00, N = args.ne01, nb = K / 32;
    const int r0 = ((int)tgpig.x * S + (int)sgitg) * NR0;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, N - 1);
        device const char * rp = src0 + (ulong)r * args.nb01;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[KC][NR0];
    FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ib = ix; ib < nb; ib += 8) {
        float4 ya[KC], yb[KC];
        FOR_UNROLL (short c = 0; c < KC; ++c) {
            device const half * y = (device const half *) src1 + (ulong)c * (ulong)K;
            ya[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8)));
            yb[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8 + 4)));
        }
        float nxs[KC]; FOR_UNROLL (short c = 0; c < KC; ++c) nxs[c] = -1032.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const uint w = wq[row][ib * 4 + il];
            const float sc = (float) ws[row][ib];
            const half2 h0 = as_type<half2>(( w        & 0x000F000Fu) | 0x64006400u);
            const half2 h1 = as_type<half2>(((w >>  4) & 0x000F000Fu) | 0x64006400u);
            const half2 h2 = as_type<half2>(((w >>  8) & 0x000F000Fu) | 0x64006400u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u);
            FOR_UNROLL (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
        }
    }
    FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[c][row]) + 0.0f;
        if (tiisg == 0 && r0 + row < N) {
            uint bits = as_type<uint>(tot);
            if ((bits & 0x7f800000u) != 0x7f800000u) bits += LLMS_MVB16_CANARY ? 0u : (0x7fffu + ((bits >> 16u) & 1u));
            ((device float *) (dst + (ulong)c * (ulong)N * 4u))[r0 + row] = as_type<float>(bits & 0xffff0000u);
        }
    }
}
#define LLMS_Q4KRSG(KCOL, S) \
[[host_name("kernel_llms_q4l_mv_k" #KCOL "_r4_bxh_rsg" #S)]] \
kernel void kernel_llms_q4l_mv_k##KCOL##_r4_bxh_rsg##S(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, \
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    llms_q4l_mv_rsg_impl<4, KCOL, S>(args, src0, src1, dst, tgpig, tiisg, sgitg); }
LLMS_Q4KRSG(2, 4)
LLMS_Q4KRSG(2, 8)
LLMS_Q4KRSG(3, 4)
LLMS_Q4KRSG(3, 8)
LLMS_Q4KRSG(4, 4)
LLMS_Q4KRSG(4, 8)
LLMS_Q4KRSG(5, 4)
LLMS_Q4KRSG(5, 8)
LLMS_Q4KRSG(6, 4)
LLMS_Q4KRSG(6, 8)
LLMS_Q4KRSG(7, 4)
LLMS_Q4KRSG(7, 8)
LLMS_Q4KRSG(8, 4)
LLMS_Q4KRSG(8, 8)
#undef LLMS_Q4KRSG

static inline void llms_k2m_mix_tg4(constant llms_k2m_args & p, device const float * hin, device const half * fn, device float * mixo, device atomic_uint * scr,
        device const float * scale, device const float * base, device float * split, threadgroup float * shm, uint t, ushort tiisg, ushort sgitg) {
    const uint row = t / 48u, jq = t % 48u, j = jq / 2u, q = jq % 2u;
    const int n = p.n; const int vs = 4 * (int)q + (int)sgitg;
    device const float4 * x4 = (device const float4 *) (hin + (ulong)row * (ulong)n);
    device atomic_uint * sr_row = scr + 256u * row;
    threadgroup uint * flag = (threadgroup uint *) shm;
    const float sc = mixo[24ul * row];
    const short ix = tiisg/2, il = tiisg%2;
    const int nb = n/32;
    device const half4 * w4 = (device const half4 *) (fn + (ulong)j * (ulong)n);
    float sr = 0.0f;
    for (int ib = vs*16 + ix; ib < nb; ib += 8*16) {
        const int b4 = (ib*32 + il*16)/4;
        float4 yl4[4];
        for (short i = 0; i < 4; ++i) yl4[i] = as_type<float4>(as_type<uint4>(x4[b4 + i]*sc));
        float sumq = 0.f;
        FOR_UNROLL (short i = 0; i < 4; ++i) sumq += dot(float4(w4[b4 + i]), float4(yl4[i]));
        sr += sumq;
    }
    sr = simd_sum(sr);
    if (tiisg == 0) atomic_store_explicit(&sr_row[8u * j + (uint)vs], as_type<uint>(sr), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (sgitg == 0 && tiisg == 0) { const uint old = atomic_fetch_add_explicit(&sr_row[216u + j], 1u, memory_order_relaxed); flag[0] = old == 1u ? 1u : 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (flag[0] == 0u || sgitg != 0) return;

    const float v = tiisg < 8 ? as_type<float>(atomic_load_explicit(&sr_row[8u * j + tiisg], memory_order_relaxed)) : 0.0f;
    const float tot = simd_sum(v);
    if (tiisg != 0) return;
    atomic_store_explicit(&sr_row[216u + j], 0u, memory_order_relaxed);
    atomic_store_explicit(&sr_row[192u + j], as_type<uint>(tot), memory_order_relaxed);
    const uint oldr = atomic_fetch_add_explicit(&sr_row[255u], 1u, memory_order_relaxed);
    if (oldr != 23u) return;
    atomic_store_explicit(&sr_row[255u], 0u, memory_order_relaxed);
    device float * mrow = mixo + 24ul * row;
    for (int k = 0; k < 24; ++k) mrow[k] = as_type<float>(atomic_load_explicit(&sr_row[192u + (uint)k], memory_order_relaxed));
    llms_k2s_split_row(mrow, scale, base, split + 24ul * row, p.iters, p.eps);
}
#define LLMS_D2M_RSG4(KC) \
[[host_name("kernel_llms_q4l_mv_k" #KC "_d2m_rsg4")]] \
kernel void kernel_llms_q4l_mv_k##KC##_d2m_rsg4(constant ds4_metal_args_mul_mv & aa [[buffer(0)]], device const char * wa [[buffer(1)]], device const char * src1 [[buffer(2)]], \
        device char * da [[buffer(3)]], constant ds4_metal_args_mul_mv & ab [[buffer(4)]], device const char * wb [[buffer(5)]], device char * db [[buffer(6)]], \
        constant llms_k2m_args & p [[buffer(7)]], device const float * hin [[buffer(8)]], device const half * fn [[buffer(9)]], device float * mixo [[buffer(10)]], \
        device atomic_uint * scr [[buffer(11)]], device const float * scale [[buffer(12)]], device const float * base [[buffer(13)]], device float * split [[buffer(14)]], \
        threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], \
        ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    if (tgpig.x < p.nm) { llms_k2m_mix_tg4(p, hin, fn, mixo, scr, scale, base, split, (threadgroup float *) shmem, tgpig.x, tiisg, sgitg); return; } \
    const uint t = tgpig.x - p.nm; \
    if (t < p.ga) { llms_q4l_mv_rsg_impl<4, KC, 4>(aa, wa, src1, da, uint3(t, tgpig.y, tgpig.z), tiisg, sgitg); return; } \
    llms_q4l_mv_rsg_impl<4, KC, 4>(ab, wb, src1, db, uint3(t - p.ga, tgpig.y, tgpig.z), tiisg, sgitg); }
LLMS_D2M_RSG4(5)
LLMS_D2M_RSG4(6)
#undef LLMS_D2M_RSG4

#define STRIPE667(NAME,WIDTH,STRIP) \
kernel void NAME(constant ds4_metal_args_mul_mv & args, device const char * src0, \
                 device const char * src1,device char * dst, \
                 uint3 group [[threadgroup_position_in_grid]], \
                 ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]) { \
    const uint first=(group.x/(STRIP))*(WIDTH); \
    const uint out=group.y*(STRIP)+group.x%(STRIP); \
    llms_q4l_mv_rsg_impl<4,WIDTH,4>(args,src0,src1+first*6144u*2u,dst+first*25600u*4u,uint3(out,0,0),lane,sg); \
}
STRIPE667(m1_stripe667_3,8,16)
#undef STRIPE667

template<short NR0, short S>
static inline void llms_q4l_mv_rsg1_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                         uint3 tgpig, ushort tiisg, ushort sgitg) {
    const int K = args.ne00, N = args.ne01, nb = K / 32;
    const int r0 = ((int)tgpig.x * S + (int)sgitg) * NR0;
    device const float * y = (device const float *) src1;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, N - 1);
        device const char * rp = src0 + (ulong)r * args.nb01;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[NR0] = { 0.f };
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ib = ix; ib < nb; ib += 8) {
        const float4 ya = *((device const float4 *) (y + ib * 32 + il * 8));
        const float4 yb = *((device const float4 *) (y + ib * 32 + il * 8 + 4));
        FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[row] += llms_q4l_dot8(wq[row][ib * 4 + il], ya, yb) * (float) ws[row][ib];
    }
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[row]);
        if (tiisg == 0 && r0 + row < N) {
            uint bits = as_type<uint>(tot);
            if ((bits & 0x7f800000u) != 0x7f800000u) bits += LLMS_MVB16_CANARY ? 0u : (0x7fffu + ((bits >> 16u) & 1u));
            ((device float *) dst)[r0 + row] = as_type<float>(bits & 0xffff0000u);
        }
    }
}
#define LLMS_Q4RSG1(NR, S) \
[[host_name("kernel_llms_q4l_mv_b_rsg_r" #NR "_s" #S)]] \
kernel void kernel_llms_q4l_mv_b_rsg_r##NR##_s##S(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, \
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    llms_q4l_mv_rsg1_impl<NR, S>(args, src0, src1, dst, tgpig, tiisg, sgitg); }
LLMS_Q4RSG1(2, 4)
LLMS_Q4RSG1(4, 4)
#undef LLMS_Q4RSG1

template<short NR0, short KC, short S>
static inline void llms_q4l_mv_rsgf_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
                                        uint3 tgpig, ushort tiisg, ushort sgitg) {
    const int K = args.ne00, N = args.ne01, nb = K / 32;
    const int r0 = ((int)tgpig.x * S + (int)sgitg) * NR0;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, N - 1);
        device const char * rp = src0 + (ulong)r * args.nb01;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[KC][NR0];
    FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ib = ix; ib < nb; ib += 8) {
        float4 ya[KC], yb[KC];
        FOR_UNROLL (short c = 0; c < KC; ++c) {
            device const half * y = (device const half *) src1 + (ulong)c * (ulong)K;
            ya[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8)));
            yb[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8 + 4)));
        }
        float nxs[KC]; FOR_UNROLL (short c = 0; c < KC; ++c) nxs[c] = -1032.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const uint w = wq[row][ib * 4 + il];
            const float sc = (float) ws[row][ib];
            const half2 h0 = as_type<half2>(( w        & 0x000F000Fu) | 0x64006400u);
            const half2 h1 = as_type<half2>(((w >>  4) & 0x000F000Fu) | 0x64006400u);
            const half2 h2 = as_type<half2>(((w >>  8) & 0x000F000Fu) | 0x64006400u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u);
            FOR_UNROLL (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
        }
    }
    FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float tot = simd_sum(sumf[c][row]) + 0.0f;
        if (tiisg == 0 && r0 + row < N) {
            ((device float *) (dst + (ulong)c * (ulong)N * 4u))[r0 + row] = tot;
        }
    }
}
#define LLMS_Q4KRSGF(KCOL, S) \
[[host_name("kernel_llms_q4l_mv_k" #KCOL "_r4_fxh_rsg" #S)]] \
kernel void kernel_llms_q4l_mv_k##KCOL##_r4_fxh_rsg##S(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, \
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    llms_q4l_mv_rsgf_impl<4, KCOL, S>(args, src0, src1, dst, tgpig, tiisg, sgitg); }
LLMS_Q4KRSGF(2, 4)
LLMS_Q4KRSGF(2, 8)
LLMS_Q4KRSGF(3, 4)
LLMS_Q4KRSGF(3, 8)
LLMS_Q4KRSGF(4, 4)
LLMS_Q4KRSGF(4, 8)

#define LLMS_Q4KRSGFN(NR, KCOL, S) \
[[host_name("kernel_llms_q4l_mv_k" #KCOL "_r" #NR "_fxh_rsg" #S)]] \
kernel void kernel_llms_q4l_mv_k##KCOL##_r##NR##_fxh_rsg##S(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, \
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    llms_q4l_mv_rsgf_impl<NR, KCOL, S>(args, src0, src1, dst, tgpig, tiisg, sgitg); }
LLMS_Q4KRSGFN(1, 2, 4)
LLMS_Q4KRSGFN(1, 2, 8)
LLMS_Q4KRSGFN(1, 3, 4)
LLMS_Q4KRSGFN(1, 3, 8)
LLMS_Q4KRSGFN(1, 4, 4)
LLMS_Q4KRSGFN(1, 4, 8)
LLMS_Q4KRSGFN(2, 2, 4)
LLMS_Q4KRSGFN(2, 2, 8)
LLMS_Q4KRSGFN(2, 3, 4)
LLMS_Q4KRSGFN(2, 3, 8)
LLMS_Q4KRSGFN(2, 4, 4)
LLMS_Q4KRSGFN(2, 4, 8)
#undef LLMS_Q4KRSGFN
LLMS_Q4KRSGF(5, 4)
LLMS_Q4KRSGF(5, 8)
LLMS_Q4KRSGF(6, 4)
LLMS_Q4KRSGF(6, 8)
LLMS_Q4KRSGF(7, 4)
LLMS_Q4KRSGF(7, 8)
LLMS_Q4KRSGF(8, 4)
LLMS_Q4KRSGF(8, 8)
#undef LLMS_Q4KRSGF

template<short NR0, short KC, bool RB>
static inline void llms_q4l_mv_kgxh_h_impl(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, device half * dsth,
                                      threadgroup char * shmem, uint3 tgpig, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_nsg & 0xFF; const bool LEAN = (FC_mul_mv_nsg & 0x100) != 0;
    const int K = args.ne00, nb = K / 32, gz = (int)tgpig.z;
    const int r0 = tgpig.x * NR0;
    device const char * wg = src0 + (ulong)gz * args.nb02;
    device const uint * wq[NR0]; llms_q4s ws[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const int r = min(r0 + row, args.ne01 - 1);
        device const char * rp = wg + (ulong)r * args.nb01;
        wq[row] = (device const uint *) rp; ws[row] = llms_q4s{(device const uchar *) (rp + K / 2)};
    }
    float sumf[KC][NR0];
    FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    for (int ib = sgitg * 8 + ix; ib < nb; ib += NSG * 8) {
        float4 ya[KC], yb[KC];
        FOR_UNROLL (short c = 0; c < KC; ++c) {
            device const half * y = (device const half *) (src1 + (ulong)gz * args.nb11 + (ulong)c * args.nb12);
            ya[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8)));
            yb[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8 + 4)));
        }
        float nxs[KC]; FOR_UNROLL (short c = 0; c < KC; ++c) nxs[c] = -1032.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const uint w = wq[row][ib * 4 + il];
            const float sc = (float) ws[row][ib];
            const half2 h0 = as_type<half2>(( w        & 0x000F000Fu) | 0x64006400u);
            const half2 h1 = as_type<half2>(((w >>  4) & 0x000F000Fu) | 0x64006400u);
            const half2 h2 = as_type<half2>(((w >>  8) & 0x000F000Fu) | 0x64006400u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u);
            FOR_UNROLL (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
        }
    }
#ifndef LLMS_Q4L_LEAN2_OFF
    if (LEAN && NSG == 2) {
        threadgroup float * part = (threadgroup float *) shmem;
        FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const float v = simd_sum(sumf[c][row]);
            if (sgitg == 1 && tiisg == 0) part[c * NR0 + row] = v;
            sumf[c][row] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0 && tiisg == 0) FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) {
            if (r0 + row >= args.ne01) continue;
            float tot = (sumf[c][row] + part[c * NR0 + row]) + 0.0f;
            if (RB) { uint bits = as_type<uint>(tot); if ((bits & 0x7f800000u) != 0x7f800000u) bits += LLMS_MVB16_CANARY ? 0u : (0x7fffu + ((bits >> 16u) & 1u)); tot = as_type<float>(bits & 0xffff0000u); }
            ((device float *) (dst + (ulong)c * args.nb13) + (ulong)gz * args.ne01)[r0 + row] = tot; dsth[(ulong)c * (ulong)(8u * (uint)args.ne01) + (ulong)gz * args.ne01 + (ulong)(r0 + row)] = half(clamp(tot, -65504.0f, 65504.0f));
        }
        return;
    }
#endif
    FOR_UNROLL (short c = 0; c < KC; ++c) {
        if (c) threadgroup_barrier(mem_flags::mem_threadgroup);
        device float * dc = (device float *) (dst + (ulong)c * args.nb13) + (ulong)gz * args.ne01;
        if (RB) llms_mv_reduce_and_write_b<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
        else    helper_mv_reduce_and_write<NR0>(dc, sumf[c], r0, args.ne01, tiisg, sgitg, shmem);
    }
}
[[host_name("kernel_llms_q4l_mv_kgxh2_h")]]
kernel void kernel_llms_q4l_mv_kgxh2_h(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, device half * dsth,
    threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    llms_q4l_mv_kgxh_h_impl<4, 2, true>(args, src0, src1, dst, dsth, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_kgxh2_r8_h")]]
kernel void kernel_llms_q4l_mv_kgxh2_r8_h(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, device half * dsth,
    threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    llms_q4l_mv_kgxh_h_impl<8, 2, true>(args, src0, src1, dst, dsth, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_kgxh3_h")]]
kernel void kernel_llms_q4l_mv_kgxh3_h(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, device half * dsth,
    threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    llms_q4l_mv_kgxh_h_impl<4, 3, true>(args, src0, src1, dst, dsth, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_kgxh3_r8_h")]]
kernel void kernel_llms_q4l_mv_kgxh3_r8_h(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, device half * dsth,
    threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    llms_q4l_mv_kgxh_h_impl<8, 3, true>(args, src0, src1, dst, dsth, shmem, tgpig, tiisg, sgitg); }
[[host_name("kernel_llms_q4l_mv_kgxh4_h")]]
kernel void kernel_llms_q4l_mv_kgxh4_h(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, device half * dsth,
    threadgroup char * shmem [[threadgroup(0)]], uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    llms_q4l_mv_kgxh_h_impl<4, 4, true>(args, src0, src1, dst, dsth, shmem, tgpig, tiisg, sgitg); }

#define LLMS_Q4KRSG8(KCOL, S) \
[[host_name("kernel_llms_q4l_mv_k" #KCOL "_r8_bxh_rsg" #S)]] \
kernel void kernel_llms_q4l_mv_k##KCOL##_r8_bxh_rsg##S(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, \
    uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) { \
    llms_q4l_mv_rsg_impl<8, KCOL, S>(args, src0, src1, dst, tgpig, tiisg, sgitg); }
LLMS_Q4KRSG8(2, 2)
LLMS_Q4KRSG8(2, 4)
LLMS_Q4KRSG8(2, 8)
#undef LLMS_Q4KRSG8

struct llms_ao_ks_args { int K; int R; int C; int rb; int S; int ds; ulong wg; };
kernel void kernel_llms_ao_split2(constant llms_ao_ks_args & a [[buffer(0)]], device const char * src0 [[buffer(1)]], device float * dst [[buffer(3)]],
        device coherent(device) float * part [[buffer(4)]], device atomic_uint * cnt [[buffer(5)]], device const half * xt [[buffer(7)]], threadgroup float * sh [[threadgroup(0)]], uint3 tg [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const int g = (int)tg.z;
    src0 += (ulong)g * a.wg;
    dst += (ulong)g * a.R;
    xt += (ulong)g * a.K * 64u;
    part += (ulong)g * a.S * a.C * a.R;
    cnt += (ulong)g * ((a.R + 63) / 64);
    const int K = a.K, R = a.R, C = a.C, S = a.S, s = (int)tg.y, r0 = (int)tg.x * 64, nb = K / 32; const ulong rowb = (ulong)K / 2 + (ulong)nb * 1;
    const int b0 = (int)((long)nb * s / S), b1 = (int)((long)nb * (s + 1) / S);
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.f);
    const int wr = tid >> 1, wl0 = (tid & 1) * 2;
    device const char * rp = src0 + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    const int rq = sg >> 1, tq = sg & 1;
    const int xr = tid >> 2, xc = (tid & 3) * 16;
    const half2 bias = half2(1032.0h, 1032.0h);
    uint wn0 = 0u, wn1 = 0u; half scn = 0.0h;
    if (b0 < b1) { wn0 = wq[b0 * 4 + wl0]; wn1 = wq[b0 * 4 + wl0 + 1]; scn = ws[b0]; }
    for (int b = b0; b < b1; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl0 * 8; const half2 s2 = half2(scn, scn);
          const half2 v0 = (as_type<half2>((wn0 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v1 = (as_type<half2>(((wn0 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v2 = (as_type<half2>(((wn0 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v3 = (as_type<half2>(((wn0 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y);
          const half2 u0 = (as_type<half2>((wn1 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u1 = (as_type<half2>(((wn1 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u2 = (as_type<half2>(((wn1 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 u3 = (as_type<half2>(((wn1 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o + 8) = half4(u0.x, u1.x, u2.x, u3.x); *(threadgroup half4 *)(o + 12) = half4(u0.y, u1.y, u2.y, u3.y); }
        { device const half * src = xt + (ulong)(b * 32 + xr) * 64 + xc; threadgroup half * dstp = Xs + xr * 64 + xc;
          for (int i = 0; i < 16; i += 4) *(threadgroup half4 *)(dstp + i) = *(device const half4 *)(src + i); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < b1) { wn0 = wq[(b + 1) * 4 + wl0]; wn1 = wq[(b + 1) * 4 + wl0 + 1]; scn = ws[b + 1]; }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am[4], Bm[4];
            for (int i = 0; i < 4; i++) simdgroup_load(Am[i], Ws + (rq * 32 + i * 8) * 40 + kk * 8, 40);
            for (int j = 0; j < 4; j++) simdgroup_load(Bm[j], Xs + (kk * 8) * 64 + tq * 32 + j * 8, 64);
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], Am[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int p = 0; p < 2; p++) {
    if (tq == p) for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_store(acc[i][j], sh + (j * 8) * 64 + rq * 32 + i * 8, 64, ulong2(0, 0), true);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 32 * 64; i += 128) {
        const int c = p * 32 + (i >> 6), r = i & 63;
        if (c < C && r0 + r < R) part[((ulong)s * C + c) * R + r0 + r] = sh[(i >> 6) * 64 + r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    threadgroup uint * last = (threadgroup uint *)(sh);
    if (tid == 0) { atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                    const uint prev = atomic_fetch_add_explicit(cnt + tg.x, 1u, memory_order_relaxed); *last = prev == (uint)(S - 1);
                    if (*last) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device); }
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    if (!*last) return;
    if (tid == 0) atomic_store_explicit(cnt + tg.x, 0u, memory_order_relaxed);
    for (int i = tid; i < 64 * 64; i += 128) {
        const int c = i >> 6, r = i & 63;
        if (c < C && r0 + r < R) {
            float v = 0.f; for (int q = 0; q < S - ((a.rb >> 1) & 1); q++) v += part[((ulong)q * C + c) * R + r0 + r];
            if (a.rb & 1) { uint bits = as_type<uint>(v); if ((bits & 0x7f800000u) != 0x7f800000u) bits += 0x7fffu + ((bits >> 16u) & 1u); v = as_type<float>(bits & 0xffff0000u); }
            dst[(ulong)c * a.ds + r0 + r] = v;
        }
    }
}

template<short NR0, short KC, bool RB>
static inline void kernel_llms_ao_stripe2_body(constant ds4_metal_args_mul_mv & args, device const char * src0, device const char * src1, device char * dst, device half * dsth,
                                      uint3 tgpig, ushort tiisg, ushort sgitg) {

    const int K = 4096, nb = K / 32, gz = (int)tgpig.z;
    const int r0 = (tgpig.x*8u+(uint)sgitg)*NR0;
    device const char * wg = src0 + (ulong)gz * 2228224;
    float sumf[2][KC][NR0];
    FOR_UNROLL (short c = 0; c < KC; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) sumf[1][c][row] = sumf[0][c][row] = 0.f;
    const short ix = tiisg / 4, il = tiisg % 4;
    for(int stripe=ix;stripe<nb;stripe+=16) FOR_UNROLL(short p=0;p<2;p++){ int ib=stripe+8*p;
        float4 ya[KC], yb[KC];
        FOR_UNROLL (short c = 0; c < KC; ++c) {
            device const half * y = (device const half *) (src1 + (ulong)gz * 8192 + (ulong)c * 65536);
            ya[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8)));
            yb[c] = float4(*((device const half4 *) (y + ib * 32 + il * 8 + 4)));
        }
        float nxs[KC]; FOR_UNROLL (short c = 0; c < KC; ++c) nxs[c] = -4128.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            const device uchar *rp=(const device uchar*)wg+uint(r0+row)*2176u; const uint w=((device const uint*)rp)[ib*4+il];
            const uchar sc8=rp[K/2+ib];const float sc=(float)as_type<half>((ushort)((ushort(sc8)<<7)+(ushort(sc8&128u)<<7)));
            const half2 h0 = as_type<half2>(( w        & 0x000F000Fu) | 0x6c006c00u);
            const half2 h1 = as_type<half2>(((w >>  4) & 0x000F000Fu) | 0x6c006c00u);
            const half2 h2 = as_type<half2>(((w >>  8) & 0x000F000Fu) | 0x6c006c00u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x6c006c00u);
            FOR_UNROLL (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[p][c][row] = fma(d8, sc, sumf[p][c][row]);
            }
        }
    }
    FOR_UNROLL(short c=0;c<KC;c++) FOR_UNROLL(short row=0;row<NR0;++row) {
        float tot=(simd_sum(sumf[0][c][row])+simd_sum(sumf[1][c][row])) + 0.0f;
        if(!tiisg) {
            uint bits=as_type<uint>(tot);if((bits&0x7f800000u)!=0x7f800000u)bits+=0x7fffu+((bits>>16u)&1u);
            tot=as_type<float>(bits&0xffff0000u);
            dsth[c*8192+gz*1024+r0+row]=half(clamp(tot,-65504.0f,65504.0f));
        }
    }
}
kernel void kernel_llms_ao_stripe2(constant ds4_metal_args_mul_mv &args [[buffer(0)]],device const char *src0 [[buffer(1)]],
        device const char *src1 [[buffer(2)]],device char *dst [[buffer(3)]],device half *dsth [[buffer(4)]],uint3 tgpig [[threadgroup_position_in_grid]],ushort tiisg [[thread_index_in_simdgroup]],ushort sgitg [[simdgroup_index_in_threadgroup]]) {
        kernel_llms_ao_stripe2_body<4,2,true>(args,src0,src1,dst,dsth,tgpig,tiisg,sgitg);
}

template<short KC, short NR0, short S, bool A>
static inline void ds4_short_rows(device const char * w,device const half * x,device float * y,device half * dsth,
        threadgroup float * part, uint3 tg,ushort lane,ushort sg) {
    constexpr uint K=A?4096u:8192u;
    constexpr uint stride=A?2176u:4352u;
    constexpr uint count=A?8192u:5120u;
    const uint group=A?sg/2:sg;
    const uint row0=(tg.x*(A?S/2:S)+group)*NR0+(A?tg.z*1024u:0u);
    device const char *w0=w+row0*stride;
    const short ix=lane/4, il=lane%4;
    float sumf[KC][NR0];
    FOR_UNROLL(short c=0;c<KC;++c) FOR_UNROLL(short row=0;row<NR0;++row) sumf[c][row]=0.f;
    _Pragma("clang loop unroll(disable)")
    for (uint ib=(A?(sg&1)*8:0)+ix;ib<K/32;ib+=A?16:8) {
        float4 ya[KC],yb[KC];
        FOR_UNROLL(short c=0;c<KC;++c) {
            uint idx=ib*32+il*8+(A?c*32768u+tg.z*4096u:c*8192u);
            device const half4 *q=(device const half4 *)(x+idx);
            ya[c]=float4(q[0]);yb[c]=float4(q[1]);
        }
        float nxs[KC]; FOR_UNROLL (short c = 0; c < KC; ++c) nxs[c] = -1032.0f * (((ya[c].x + ya[c].y) + (ya[c].z + ya[c].w)) + ((yb[c].x + yb[c].y) + (yb[c].z + yb[c].w)));
        FOR_UNROLL (short row = 0; row < NR0; ++row) {
            device const char *wrow=w0+row*stride;
            const uint w=*((device const uint*)(wrow+ib*16+il*4));
            const float sc=(float)llms_q4s_dec(*((device const uchar*)(wrow+K/2+ib)));
            const half2 h0 = as_type<half2>(( w        & 0x000F000Fu) | 0x64006400u);
            const half2 h1 = as_type<half2>(((w >>  4) & 0x000F000Fu) | 0x64006400u);
            const half2 h2 = as_type<half2>(((w >>  8) & 0x000F000Fu) | 0x64006400u);
            const half2 h3 = as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u);
            FOR_UNROLL (short c = 0; c < KC; ++c) {
                const float4 a = ya[c], b = yb[c];
                const float d8 = fma((float)h3.y, b.w, fma((float)h2.y, b.z, fma((float)h1.y, b.y, fma((float)h0.y, b.x,
                                 fma((float)h3.x, a.w, fma((float)h2.x, a.z, fma((float)h1.x, a.y, fma((float)h0.x, a.x, nxs[c]))))))));
                sumf[c][row] = fma(d8, sc, sumf[c][row]);
            }
        }
    }

    FOR_UNROLL(short c=0;c<KC;++c) FOR_UNROLL(short row=0;row<NR0;++row) {
        float sum=simd_sum(sumf[c][row]);
        if (!lane) {
            if (A) part[sg*KC*NR0+c*NR0+row]=sum;
            else y[c*count+row0+row]=sum+0.f;
        }
    }
    if (A) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((sg&1)||lane>=KC*NR0) return;
        const uint i=sg*KC*NR0+lane;
        uint bits=as_type<uint>((part[i]+part[i+KC*NR0])+0.f);
        if ((bits & 0x7f800000u)!=0x7f800000u) bits+=LLMS_MVB16_CANARY ? 0u : (0x7fffu+((bits>>16)&1u));
        float v=as_type<float>(bits&0xffff0000u);
        const uint j=(lane/NR0)*count+row0+lane%NR0;
        if (KC!=2) y[j]=v;
        dsth[j]=half(clamp(v,-65504.f,65504.f));
    }
}
kernel void kernel_duplex_a(constant ds4_metal_args_mul_mv &args [[buffer(0)]], device const char *w [[buffer(1)]], device const half *x [[buffer(2)]], device float *y [[buffer(3)]], device half *h [[buffer(4)]], threadgroup float *tmp [[threadgroup(0)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    ds4_short_rows<4,8,8,true>(w,x,y,h,tmp,tg,lane,sg);
}
kernel void kernel_duplex_b(constant ds4_metal_args_mul_mv &args [[buffer(0)]], device const char *w [[buffer(1)]], device const half *x [[buffer(2)]], device float *y [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    ds4_short_rows<4,8,4,false>(w,x,y,(device half *)y,nullptr,tg,lane,sg);
}

kernel void kernel_duplex3_a(constant ds4_metal_args_mul_mv &args [[buffer(0)]], device const char *w [[buffer(1)]], device const half *x [[buffer(2)]], device float *y [[buffer(3)]], device half *h [[buffer(4)]], threadgroup float *tmp [[threadgroup(0)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    ds4_short_rows<3,8,4,true>(w,x,y,h,tmp,tg,lane,sg);
}

kernel void kernel_duplex3_b(constant ds4_metal_args_mul_mv &args [[buffer(0)]], device const char *w [[buffer(1)]], device const half *x [[buffer(2)]], device float *y [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    ds4_short_rows<3,8,4,false>(w,x,y,(device half *)y,nullptr,tg,lane,sg);
}

kernel void kernel_duplex5_a(constant ds4_metal_args_mul_mv &args [[buffer(0)]], device const char *w [[buffer(1)]], device const half *x [[buffer(2)]], device float *y [[buffer(3)]], device half *h [[buffer(4)]], threadgroup float *tmp [[threadgroup(0)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    ds4_short_rows<5,4,8,true>(w,x,y,h,tmp,tg,lane,sg);
}

kernel void kernel_duplex5_b(constant ds4_metal_args_mul_mv &args [[buffer(0)]], device const char *w [[buffer(1)]], device const half *x [[buffer(2)]], device float *y [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    ds4_short_rows<5,4,4,false>(w,x,y,(device half *)y,nullptr,tg,lane,sg);
}

kernel void kernel_duplex6_a(constant ds4_metal_args_mul_mv &args [[buffer(0)]], device const char *w [[buffer(1)]], device const half *x [[buffer(2)]], device float *y [[buffer(3)]], device half *h [[buffer(4)]], threadgroup float *tmp [[threadgroup(0)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    ds4_short_rows<6,4,8,true>(w,x,y,h,tmp,tg,lane,sg);
}

kernel void kernel_duplex6_b(constant ds4_metal_args_mul_mv &args [[buffer(0)]], device const char *w [[buffer(1)]], device const half *x [[buffer(2)]], device float *y [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    ds4_short_rows<6,4,4,false>(w,x,y,(device half *)y,nullptr,tg,lane,sg);
}

kernel void kernel_duplex2_a(constant ds4_metal_args_mul_mv &args [[buffer(0)]], device const char *w [[buffer(1)]], device const half *x [[buffer(2)]], device float *y [[buffer(3)]], device half *h [[buffer(4)]], threadgroup float *tmp [[threadgroup(0)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    ds4_short_rows<2,8,8,true>(w,x,y,h,tmp,tg,lane,sg);
}

kernel void kernel_duplex2_b(constant ds4_metal_args_mul_mv &args [[buffer(0)]], device const char *w [[buffer(1)]], device const half *x [[buffer(2)]], device float *y [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    ds4_short_rows<2,8,4,false>(w,x,y,(device half *)y,nullptr,tg,lane,sg);
}

kernel void llms_mix24(device const half *w [[buffer(0)]], device const float *x [[buffer(1)]], device float *part [[buffer(2)]], constant uint4 &a [[buffer(3)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint K=20480u, from=tg.x*1280u;
    uint row[4]; float s[4]; simdgroup_float8x8 C[3][4];
    #pragma clang loop unroll(full)
    for (short t=0;t<4;t++) { row[t]=min((tg.y*4u+t)*8u,a.x-8u); s[t]=0.f; }
    #pragma clang loop unroll(full)
    for (short i=0;i<12;i++) C[i/4][i%4]=make_filled_simdgroup_matrix<float,8>(0.f);
    for (uint k=from+sg*8u;k<from+1280u;k+=32u) {
        simdgroup_half8x8 A[3]; simdgroup_float8x8 B[4];
        #pragma clang loop unroll(full)
        for (short r=0;r<3;r++) simdgroup_load(A[r],w+(ulong)(r*8)*K+k,K);
        #pragma clang loop unroll(full)
        for (short t=0;t<4;t++) {
            simdgroup_load(B[t],x+(ulong)row[t]*K+k,K,ulong2(0,0),true);
            const float2 v=((device const float2 *)(x+(ulong)(row[t]+(lane>>2))*K+k))[lane&3]; s[t]+=dot(v,v);
        }
        #pragma clang loop unroll(full)
        for (short i=0;i<12;i++) simdgroup_multiply_accumulate(C[i/4][i%4],A[i/4],B[i%4],C[i/4][i%4]);
    }
    device float *o=part+((tg.x*4u+sg)*a.y+tg.y)*1024u;
    #pragma clang loop unroll(full)
    for (short i=0;i<12;i++) simdgroup_store(C[i/4][i%4],o+(i%4)*256+(i/4)*8,32,ulong2(0,0),true);
    #pragma clang loop unroll(full)
    for (short t=0;t<4;t++) { const float v=quad_sum(s[t]); if ((lane&3)==0) o[(t*8+(lane>>2))*32+24]=v; }
}

kernel void llms_mix24_sum(device const float *part [[buffer(0)]], device float *out [[buffer(1)]], constant uint4 &a [[buffer(3)]],
        uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint r=tg*8u+sg; if (r>=a.x) return;
    const uint b=(r>>3)*8u, q=b+(r-min(b,a.x-8u));
    device const float *p=part+(q>>5)*1024u+(q&31u)*32u+lane; float v=0.f;
    if (lane<25) for (uint s=0;s<a.w;s++) v+=p[s*a.y*1024u];
    const float n=1.f/sqrt(simd_broadcast(v,24)/20480.f+as_type<float>(a.z));
    if (lane<24) out[r*24u+lane]=v*n;
}

kernel void llms_minus_inf_tails(device float *s [[buffer(0)]], constant uint *own [[buffer(1)]], constant uint2 &a [[buffer(2)]], uint2 t [[thread_position_in_grid]]) {
    const uint k=a.y+t.x; if (k>=own[t.y] && k<a.x) s[(ulong)t.y*a.x+k]=-INFINITY;
}

kernel void kernel_llms_duo933_x(device const float * x [[buffer(2)]], device half * xt [[buffer(7)]], constant uint4 & kc [[buffer(8)]],
                               uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup half t[32 * 72];
    const uint K = kc.x, C = kc.y, stride = kc.z, g = tg.z;
    x += (ulong)g * kc.w + (ulong)tg.y * 64 * stride; xt += (ulong)tg.y * 32768 * 64; xt += (ulong)g * K * 64u;
    const uint k0 = tg.x * 32u;
    for (uint j = 0; j < 8u; j++) { const uint i = tid + 256u * j, c = i >> 5, k = i & 31u;
        t[k * 72u + c] = (c < C && k0 + k < K) ? (half)x[(ulong)c * stride + k0 + k] : (half)0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint k = tid >> 3, c8 = (tid & 7u) * 8u;
    if (k0 + k < K) {
        half4 a = half4(t[k * 72u + c8], t[k * 72u + c8 + 1], t[k * 72u + c8 + 2], t[k * 72u + c8 + 3]);
        half4 b = half4(t[k * 72u + c8 + 4], t[k * 72u + c8 + 5], t[k * 72u + c8 + 6], t[k * 72u + c8 + 7]);
        device half4 * o = (device half4 *)(xt + (ulong)(k0 + k) * 64u + c8); o[0] = a; o[1] = b;
    }
}
kernel void kernel_llms_duo933_a2(device const char * src0 [[buffer(1)]],
         device const half * xt [[buffer(2)]], device half * dst [[buffer(3)]],
         threadgroup float *sh [[threadgroup(0)]], uint3 tg [[threadgroup_position_in_grid]],
         ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int K=4096, R=1024;
    const int g=tg.z, panel=tg.y*2, first=0, end=128, r0=tg.x*64;
    src0+=g*2228224u;
    xt+=(panel*32768+g*K)*64;
    dst+=(panel*8192+g*R)*64;
    constexpr ulong rowb=K/2+K/32;
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl0 = (tid & 3);
    device const char * rp = src0 + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn0 = wq[first*4+wl0]; half scn = ws[first]; const half2 bias = half2(1032.0h, 1032.0h);
    const int rq = (sg >> 1)&1, tq = sg & 1, tile=sg>>2;
    const int xr = (tid&127) >> 2, xc = (tid & 3) * 16;
    for (int b = first; b < end; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl0 * 8; const half2 s2 = half2(scn, scn);
          const half2 v0 = (as_type<half2>((wn0 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v1 = (as_type<half2>(((wn0 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v2 = (as_type<half2>(((wn0 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v3 = (as_type<half2>(((wn0 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y);
        }
        { device const half * src = xt + (ulong)(tile*32768 + b * 32 + xr) * 64 + xc; threadgroup half * dst = Xs + (tile*32+xr) * 64 + xc;
          for (int i = 0; i < 16; i += 4) *(threadgroup half4 *)(dst + i) = *(device const half4 *)(src + i); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < end) { wn0 = wq[(b + 1) * 4 + wl0]; scn = ws[b + 1]; }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am[4], Bm[4];
            for (int i = 0; i < 4; i++) simdgroup_load(Am[i], Ws + (rq * 32 + i * 8) * 40 + kk * 8, 40);
            for (int j = 0; j < 4; j++) simdgroup_load(Bm[j], Xs + (tile*32+kk * 8) * 64 + tq * 32 + j * 8, 64);
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], Am[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(int i=0;i<4;i++) for(int j=0;j<4;j++){
        simdgroup_half8x8 y;
        for(int k=0;k<2;k++){
            uint z=as_type<uint>(acc[i][j].thread_elements()[k]);
            if((z&0x7f800000u)!=0x7f800000u)z+=0x7fffu+((z>>16)&1u);
            y.thread_elements()[k]=half(as_type<float>(z&0xffff0000u));
        }
        simdgroup_store(y,dst+((tile*8192+r0+rq*32+i*8)*64+tq*32+j*8),64);
    }
}
kernel void kernel_llms_duo933_s2(device const char * src0 [[buffer(1)]],
         device const half * xt [[buffer(2)]], device float * dst [[buffer(3)]],
         threadgroup float *sh [[threadgroup(0)]], uint3 tg [[threadgroup_position_in_grid]],
         ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int K=8192, R=5120;
    const int panel=tg.y*2, r0=tg.x*64;
    xt+=panel*K*64;
    const int first=int(tg.z)*64, end=first+64;
    dst+=(tg.z*128+panel*64)*R;
    constexpr ulong rowb=K/2+K/32;
    threadgroup half * Ws = (threadgroup half *)sh;
    threadgroup half * Xs = Ws + 64 * 40;
    simdgroup_float8x8 acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = simdgroup_float8x8(0.f);
    const int wr = tid >> 2, wl0 = (tid & 3);
    device const char * rp = src0 + (ulong)min(r0 + wr, R - 1) * rowb;
    device const uint * wq = (device const uint *)rp; const llms_q4s ws = llms_q4s{(device const uchar *)(rp + K / 2)};
    uint wn0 = wq[first*4+wl0]; half scn = ws[first]; const half2 bias = half2(1032.0h, 1032.0h);
    const int rq = (sg >> 1)&1, tq = sg & 1, tile=sg>>2;
    const int xr = (tid&127) >> 2, xc = (tid & 3) * 16;
    for (int b = first; b < end; b++) {
        { threadgroup half * o = Ws + wr * 40 + wl0 * 8; const half2 s2 = half2(scn, scn);
          const half2 v0 = (as_type<half2>((wn0 & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v1 = (as_type<half2>(((wn0 >> 4) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v2 = (as_type<half2>(((wn0 >> 8) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          const half2 v3 = (as_type<half2>(((wn0 >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * s2;
          *(threadgroup half4 *)(o) = half4(v0.x, v1.x, v2.x, v3.x); *(threadgroup half4 *)(o + 4) = half4(v0.y, v1.y, v2.y, v3.y);
        }
        { device const half * src = xt + (ulong)(tile*K + b * 32 + xr) * 64 + xc; threadgroup half * dst = Xs + (tile*32+xr) * 64 + xc;
          for (int i = 0; i < 16; i += 4) *(threadgroup half4 *)(dst + i) = *(device const half4 *)(src + i); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b + 1 < end) { wn0 = wq[(b + 1) * 4 + wl0]; scn = ws[b + 1]; }
        for (int kk = 0; kk < 4; kk++) {
            simdgroup_half8x8 Am[4], Bm[4];
            for (int i = 0; i < 4; i++) simdgroup_load(Am[i], Ws + (rq * 32 + i * 8) * 40 + kk * 8, 40);
            for (int j = 0; j < 4; j++) simdgroup_load(Bm[j], Xs + (tile*32+kk * 8) * 64 + tq * 32 + j * 8, 64);
            for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) simdgroup_multiply_accumulate(acc[i][j], Am[i], Bm[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for(int i=0;i<4;i++)for(int j=0;j<4;j++)
        simdgroup_store(acc[i][j],dst+(tile*64+tq*32+j*8)*R+r0+rq*32+i*8,R,ulong2(0,0),true);
}
kernel void kernel_llms_duo933_end(device const float4 *p [[buffer(2)]],device float4 *out [[buffer(3)]],
        uint id [[thread_position_in_grid]]) {
    constexpr uint step=5120*128/4;
    float4 total=float4(0.f);
    for(uint j=0;j<4;j++)total+=p[id+j*step];
    out[id]=total;
}
