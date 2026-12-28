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
        device const uchar *w, device const float *scales,
        device const float4 *x, device float *out,
        uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint h = row / a.rows, r = row % a.rows;
    const uint source = a.mode == 1 ? h * 448 + 192 + r : row;
    const uint stride = a.mode == 2 ? 64 : a.cols / 4;
    const uint heads = a.mode ? 64 : 1;
    float sum[B] = {};
    for (uint j = lane; j < a.cols / 4; j += 32) {
        uchar4 code;
        float4 scale;
        if (a.mode == 2) {
            // Absorb K-B into Q. Its scales stay on the original output axis.
            uint p = (h * 448 + 4 * j) * 512 + r;
            code = uchar4(w[p], w[p+512], w[p+1024], w[p+1536]);
            scale = float4(*(device const packed_float4 *)(scales + h * 448 + 4 * j));
        } else {
            code = ((device const uchar4 *)w)[source * (a.cols / 4) + j];
            scale = float4(scales[source]);
        }
        float4 v = ds4_e4m3x4_div256(code) * (scale * 256.0f);
        for (uint t = 0; t < B; t++) {
            if (t < a.count) sum[t] += dot(v, x[(t * heads + h) * stride + j]);
        }
    }
    for (uint t = 0; t < B; t++) {
        if (t >= a.count) break;
        const float value = simd_sum(sum[t]);
        if (!lane) out[t * heads * a.rows + row] = value;
    }
}

typedef decltype(kernel_glm54_project_impl<1>) glm54_project_fn;
template [[host_name("kernel_glm54_project")]] kernel glm54_project_fn kernel_glm54_project_impl<1>;
template [[host_name("kernel_glm54_project_pair")]] kernel glm54_project_fn kernel_glm54_project_impl<2>;
template [[host_name("kernel_glm54_project_batch")]] kernel glm54_project_fn kernel_glm54_project_impl<8>;

// Each row has adjacent E2M1 pairs and a separate E8M0 scale for every 32 values.
static inline float glm54_dot(device const ulong *matrix, device const float4 *x,
                              uint row, uint width, ushort lane) {
    device const uchar4 *w = (device const uchar4 *)matrix[0] + row * (width / 8);
    device const uchar *s = (device const uchar *)matrix[1] + row * (width / 32);
    float sum = 0;
    for (uint j = lane; j < width / 8; j += 32) {
        const uchar4 b = w[j];
        const float4 a = float4(ds4_metal_mxfp4_values[b.x & 15], ds4_metal_mxfp4_values[b.x >> 4],
                                ds4_metal_mxfp4_values[b.y & 15], ds4_metal_mxfp4_values[b.y >> 4]);
        const float4 c = float4(ds4_metal_mxfp4_values[b.z & 15], ds4_metal_mxfp4_values[b.z >> 4],
                                ds4_metal_mxfp4_values[b.w & 15], ds4_metal_mxfp4_values[b.w >> 4]);
        sum += (dot(x[2*j], a) + dot(x[2*j+1], c)) * ds4_metal_e8m0_to_f32(s[j / 4]);
    }
    return simd_sum(sum);
}

kernel void kernel_glm54_expert_up(
        constant uint &layer, device const ulong *table, device const uint *ids,
        device const float4 *x, device float *mid,
        uint i [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    device const ulong *m = table + (layer * 256 + ids[i / 2048]) * 6;
    device const float4 *input = x + i / (8 * 2048) * (6144 / 4);
    const float gate = glm54_dot(m, input, i % 2048, 6144, lane);
    const float up = glm54_dot(m + 2, input, i % 2048, 6144, lane);
    if (!lane) mid[i] = (gate / (1.0f + exp(-gate))) * up;
}

kernel void kernel_glm54_expert_down(
        constant uint &layer, device const ulong *table, device const uint *ids,
        device const float4 *mid, device const float *weights, device float *shared,
        uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    float sum = 0;
    const uint base = (row / 6144) * 8;
    for (uint k = base; k < base + 8; k++) {
        device const ulong *m = table + (layer * 256 + ids[k]) * 6;
        sum += glm54_dot(m + 4, mid + k * 512, row % 6144, 2048, lane) * weights[k];
    }
    if (!lane) shared[row] += sum;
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

struct glm54_attention { uint pos, capacity, second; };

kernel void kernel_glm54_attention(
        constant glm54_attention &a, device const float *q, device const float4 *low,
        device const float2 *cs, device const float *cache, device const uint *ids, device float4 *out,
        uint h [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const float2 qr = glm54_rotate(((device const float2 *)(q + h * 256 + 192))[lane], cs[lane]);
    const uint first = min(a.pos + 1, 2048u), recent = a.second ? min(a.pos + 1, 128u) : 0;
    float4 acc[4] = {};
    float mx = -INFINITY, total = 0;
    // Both visits to an overlapping position contribute to the same softmax.
    for (uint i = 0; i < first + recent; i++) {
        const uint slot = i < first ? (a.pos < 2048 ? i : ids[i])
            : a.capacity + ((a.pos + 1 - recent + i - first) % 128);
        device const float *row = cache + slot * 576;
        float dotq = dot(qr, ((device const float2 *)(row + 512))[lane]);
        float4 v[4];
        for (uint j = 0; j < 4; j++) {
            v[j] = ((device const float4 *)row)[lane + 32 * j];
            dotq += dot(low[h * 128 + lane + 32 * j], v[j]);
        }
        const float z = simd_sum(dotq) * (1.0f / 16.0f), next = max(mx, z);
        const float prev = exp(mx - next), weight = exp(z - next);
        for (uint j = 0; j < 4; j++) acc[j] = acc[j] * prev + weight * v[j];
        total = total * prev + weight;
        mx = next;
    }
    for (uint j = 0; j < 4; j++) out[h * 128 + lane + 32 * j] = acc[j] / total;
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
