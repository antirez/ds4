// Keep vision activations in F32, including the unclamped SwiGLU result.
template [[host_name("kernel_glm54_vision_mm")]]
kernel glm53_mul_mm_bf16_t kernel_mul_mm<
        float, float4x4, simdgroup_float8x8,
        float, float2x4, simdgroup_float8x8,
        glm53_bf16_block16, 1, glm53_dequantize_bf16,
        float, float4x4, float, float2x4>;

// RadixArk stores one FP32 scale per output channel. K-B and V-B share a matrix.
struct glm54_projection { uint rows, cols, mode, count; };

template<uint B>
kernel void kernel_glm54_project_impl(
        constant glm54_projection &a,
        device const uchar4 *w, device const float *scales,
        device const float4 *x, device float *out,
        uint index [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint R = B == 1 ? 1 : 2;
    const uint row = (index / 32) * R;
    // V-B skips the first 192 channels of each head in the combined matrix.
    const uint h = a.mode ? row / 256 : 0;
    const uint source = row + (a.mode ? 192 * (h + 1) : 0);
    const uint width = a.cols / 4, stride = a.mode ? 64 * 128 : width;
    float sum[R][B] = {};
    for (uint j = lane; j < width; j += 32) {
        float4 y[B];
        for (uint t = 0; t < B; t++) {
            if (B <= 2 || t < a.count) y[t] = x[t * stride + h * 128 + j];
        }
        for (uint r = 0; r < R; r++) {
            const uchar4 code = w[(source + r) * width + j];
            const float4 v = ds4_e4m3x4_div256(code) * (scales[source + r] * 256.0f);
            for (uint t = 0; t < B; t++) {
                if (B <= 2 || t < a.count) sum[r][t] += dot(v, y[t]);
            }
        }
    }
    const uint span = a.mode ? 64 * 256 : a.rows;
    for (uint t = 0; t < B; t++) {
        if (B > 2 && t >= a.count) break;
        for (uint r = 0; r < R; r++) {
            const float value = simd_sum(sum[r][t]);
            if (!lane) out[t * span + row + r] = value;
        }
    }
}

typedef decltype(kernel_glm54_project_impl<1>) glm54_project_fn;
template [[host_name("kernel_glm54_project")]] kernel glm54_project_fn kernel_glm54_project_impl<1>;
template [[host_name("kernel_glm54_project_pair")]] kernel glm54_project_fn kernel_glm54_project_impl<2>;
template [[host_name("kernel_glm54_project_batch")]] kernel glm54_project_fn kernel_glm54_project_impl<8>;

// K-B is transposed. Read four adjacent columns and keep the original channel scales.
template<uint B>
kernel void kernel_glm54_absorb_impl(
        constant glm54_projection &a,
        device const uchar4 *w, device const packed_float4 *scales,
        device const float4 *q, device float4 *out,
        uint index [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = index / 32, h = row / 128, r = row % 128;
    float4 sum[B] = {};
    for (uint j = lane; j < 192 / 4; j += 32) {
        const uint p = (h * 448 + 4 * j) * 128 + r;
        const uchar4 c0 = w[p], c1 = w[p+128], c2 = w[p+256], c3 = w[p+384];
        const float4 scale = float4(scales[h * 112 + j]) * 256.0f;
        float4 v[4];
        for (uint i = 0; i < 4; i++) {
            v[i] = ds4_e4m3x4_div256(uchar4(c0[i], c1[i], c2[i], c3[i])) * scale;
        }
        for (uint t = 0; t < B; t++) {
            if (B > 2 && t >= a.count) break;
            const float4 x = q[(t * 64 + h) * 64 + j];
            for (uint i = 0; i < 4; i++) sum[t][i] += dot(v[i], x);
        }
    }
    for (uint t = 0; t < B; t++) {
        if (B > 2 && t >= a.count) break;
        const float4 value = simd_sum(sum[t]);
        if (!lane) out[t * 64 * 128 + row] = value;
    }
}

typedef decltype(kernel_glm54_absorb_impl<1>) glm54_absorb_fn;
template [[host_name("kernel_glm54_absorb")]] kernel glm54_absorb_fn kernel_glm54_absorb_impl<1>;
template [[host_name("kernel_glm54_absorb_pair")]] kernel glm54_absorb_fn kernel_glm54_absorb_impl<2>;
template [[host_name("kernel_glm54_absorb_batch")]] kernel glm54_absorb_fn kernel_glm54_absorb_impl<8>;

// Each row has adjacent E2M1 pairs and a separate E8M0 scale for every 32 values.
template<bool paired>
static inline float4 glm54_dot_rows(device const ulong *matrix, device const float4 *x,
                                    device const float4 *y, uint row, uint width, ushort lane) {
    device const uchar4 *w = (device const uchar4 *)matrix[0] + row * (width / 8);
    device const uchar *s = (device const uchar *)matrix[1] + row * (width / 32);
    float4 sum = 0;
    for (uint j = lane; j < width / 8; j += 32) {
        const float4 x0 = x[2*j], x1 = x[2*j+1];
        float4 y0, y1;
        if (paired) { y0 = y[2*j]; y1 = y[2*j+1]; }
        for (uint r = 0; r < 2; r++) {
            const uchar4 b = w[j + r * (width / 8)];
            const float4 a = float4(ds4_metal_mxfp4_values[b.x & 15], ds4_metal_mxfp4_values[b.x >> 4],
                                    ds4_metal_mxfp4_values[b.y & 15], ds4_metal_mxfp4_values[b.y >> 4]);
            const float4 c = float4(ds4_metal_mxfp4_values[b.z & 15], ds4_metal_mxfp4_values[b.z >> 4],
                                    ds4_metal_mxfp4_values[b.w & 15], ds4_metal_mxfp4_values[b.w >> 4]);
            const float scale = ds4_metal_e8m0_to_f32(s[j / 4 + r * (width / 32)]);
            sum[r] += (dot(x0, a) + dot(x1, c)) * scale;
            if (paired) sum[r+2] += (dot(y0, a) + dot(y1, c)) * scale;
        }
    }
    return simd_sum(sum);
}

static inline float2 glm54_dot_pair(device const ulong *matrix, device const float4 *x,
                                    uint row, uint width, ushort lane) {
    return glm54_dot_rows<false>(matrix, x, x, row, width, lane).xy;
}

// Pair consecutive occurrences within this dispatch. Unused slots can hold IDs from the previous batch.
static inline bool glm54_expert_pair(device const uint *ids, uint slot, uint expert, uint count, ushort lane, thread uint &peer) {
    const uint a = lane < count && ids[lane] == expert ? uint(lane) : 64u;
    const uint b = lane + 32u < count && ids[lane + 32] == expert ? uint(lane + 32) : 64u;
    if (simd_sum(uint(a < slot) + uint(b < slot)) & 1u) return false;
    peer = simd_min(min(a > slot ? a : 64u, b > slot ? b : 64u));
    return true;
}

template<bool batch>
kernel void kernel_glm54_expert_up_impl(
        constant uint &layer, device const ulong *table, device const uint *ids,
        device const float4 *x, device float *mid, uint threads [[threads_per_grid]],
        uint index [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint i = (index / 32) * 2, slot = i / 2048, row = i % 2048;
    const uint expert = ids[slot];
    device const ulong *m = table + (layer * 256 + expert) * 6;
    device const float4 *input = x + slot / 8 * (6144 / 4);
    if (batch) {
        uint peer;
        const uint slots = (threads / 32) * 2 / 2048;
        if (!glm54_expert_pair(ids, slot, expert, slots, lane, peer)) return;
        if (peer < 64) {
            device const float4 *other = x + peer / 8 * (6144 / 4);
            const float4 gate = glm54_dot_rows<true>(m, input, other, row, 6144, lane);
            const float4 up = glm54_dot_rows<true>(m + 2, input, other, row, 6144, lane);
            if (!lane) {
                const float4 value = (gate / (1.0f + exp(-gate))) * up;
                for (uint r = 0; r < 2; r++) {
                    mid[i+r] = value[r];
                    mid[peer * 2048 + row + r] = value[r+2];
                }
            }
            return;
        }
    }
    const float2 gate = glm54_dot_pair(m, input, row, 6144, lane);
    const float2 up = glm54_dot_pair(m + 2, input, row, 6144, lane);
    if (!lane) {
        for (uint r = 0; r < 2; r++) mid[i+r] = (gate[r] / (1.0f + exp(-gate[r]))) * up[r];
    }
}

typedef decltype(kernel_glm54_expert_up_impl<false>) glm54_expert_up_fn;
template [[host_name("kernel_glm54_expert_up")]] kernel glm54_expert_up_fn kernel_glm54_expert_up_impl<false>;
template [[host_name("kernel_glm54_expert_up_batch")]] kernel glm54_expert_up_fn kernel_glm54_expert_up_impl<true>;

kernel void kernel_glm54_expert_down(
        constant uint &layer, device const ulong *table, device const uint *ids,
        device const float4 *mid, device const float *weights, device float *shared,
        uint index [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint row = (index / 32) * 2;
    float2 sum = 0;
    const uint base = (row / 6144) * 8;
    for (uint k = base; k < base + 8; k++) {
        device const ulong *m = table + (layer * 256 + ids[k]) * 6;
        sum += glm54_dot_pair(m + 4, mid + k * 512, row % 6144, 2048, lane) * weights[k];
    }
    if (!lane) {
        shared[row] += sum.x;
        shared[row+1] += sum.y;
    }
}

kernel void kernel_glm54_expert_down_batch(
        constant uint &layer, device const ulong *table, device const uint *ids,
        device const float4 *mid, device float2 *out, uint threads [[threads_per_grid]],
        uint index [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint i = index / 32, slot = i / 3072, row = i % 3072;
    const uint expert = ids[slot];
    uint peer;
    const uint slots = (threads / 32) / 3072;
    if (!glm54_expert_pair(ids, slot, expert, slots, lane, peer)) return;
    device const ulong *m = table + (layer * 256 + expert) * 6 + 4;
    device const float4 *x = mid + slot * 512;
    if (peer < 64) {
        const float4 v = glm54_dot_rows<true>(m, x, mid + peer * 512, row * 2, 2048, lane);
        if (!lane) {
            out[i] = v.xy;
            out[peer * 3072 + row] = v.zw;
        }
    } else {
        const float2 v = glm54_dot_pair(m, x, row * 2, 2048, lane);
        if (!lane) out[i] = v;
    }
}

// Keep the fused kernel's slot order even when two tokens share a projection.
kernel void kernel_glm54_combine(
        constant uint &width, device const float4 *rows, device const float *weights,
        device float4 *shared, uint i [[thread_position_in_grid]]) {
    const uint base = (i / width) * 8;
    float4 sum = 0;
    for (uint k = base; k < base + 8; k++) sum += rows[k * width + i % width] * weights[k];
    shared[i] += sum;
}

static inline float2 glm54_rotate(float2 v, float2 cs) {
    return v * cs.x + float2(-v.y, v.x) * cs.y;
}

kernel void kernel_glm54_store(
        constant uint &slot, device const float *kv, device const float2 *cs,
        device float *cache, uint tid [[thread_position_in_grid]]) {
    device float *row = cache + slot * 576;
    if (tid < 512) row[tid] = kv[tid];
    else if (tid < 544) {
        uint j = tid - 512;
        ((device float2 *)(row + 512))[j] = glm54_rotate(((device const float2 *)(kv + 512))[j], cs[j]);
    }
}

kernel void kernel_glm54_index(
        constant uint2 &args, device const float4 *x, device const float2 *cs,
        device const ushort *gain, device const ushort *bias, device float *out,
        uint h [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    float4 v = x[32 * h + lane];
    if (args.y) {
        float mean = simd_sum(dot(v, float4(1))) / 128;
        v -= mean;
        v *= rsqrt(simd_sum(dot(v, v)) / 128 + 1e-6f);
        for (uint i = 0; i < 4; i++) v[i] = v[i] * glm53_bf16_to_f32(gain[4*lane+i]) +
                glm53_bf16_to_f32(bias[4*lane+i]);
    }
    threadgroup float4 buf[32];
    buf[lane] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *row = (threadgroup float *)buf;
    float2 rot = glm54_rotate(float2(row[2*lane], row[2*lane+1]), cs[lane]);
    v = float4(rot, row[64+lane], row[96+lane]);
    for (ushort step = 1; step < 32; step <<= 1) {
        float4 peer = simd_shuffle_xor(v, step);
        v = (lane & step) ? peer - v : v + peer;
    }
    v = float4(v.x + v.y, v.x - v.y, v.z + v.w, v.z - v.w);
    v = float4(v.xy + v.zw, v.xy - v.zw) * rsqrt(128.0f);
    for (uint i = 0; i < 4; i++) out[(args.x + h) * 128 + 32 * i + lane] = v[i];
}

kernel void kernel_glm54_blend(
        constant uint2 &skip, device const float *start, device float *end,
        device const ushort *w, device const ushort *bias, ushort lane [[thread_index_in_simdgroup]],
        uint t [[threadgroup_position_in_grid]]) {
    start += t * 6144;
    end += t * 6144;
    float sq = 0, dotw = 0;
    for (uint i = lane; i < 6144; i += 32) {
        sq += start[i] * start[i];
        dotw += start[i] * glm53_bf16_to_f32(w[i + skip.x]);
    }
    const float z = simd_sum(dotw) * rsqrt(simd_sum(sq) / 6144 + 0x1p-23f) + glm53_bf16_to_f32(bias[skip.y]);
    const float beta = 1.0f / (1.0f + exp(-z));
    for (uint i = lane; i < 6144; i += 32) end[i] = start[i] + beta * (end[i] - start[i]);
}
