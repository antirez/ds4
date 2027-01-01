// Each row holds signed codes followed by one F32 scale per SIMD group of 32.
static inline void glm54_pack_q8(device uchar *row, uint width, uint i, float x) {
    const float scale = simd_max(abs(x)) * (1.0f / 127.0f);
    if ((i & 31) == 0) ((device float *)(row + width))[i / 32] = scale;
    ((device char *)row)[i] = scale == 0 ? 0 : char(clamp(rint(x / scale), -127.0f, 127.0f));
}

static inline float4 glm54_load_q8(device const uchar *row, uint width, uint j) {
    return float4(((device const char4 *)row)[j]) * ((device const float *)(row + width))[j / 8];
}

kernel void kernel_glm54_store_q8(
        constant uint &slot, device const float *kv, device const float2 *cs,
        device uchar *cache, uint tid [[thread_position_in_grid]]) {
    if (tid >= 576) return;
    float x;
    if (tid < 512) x = kv[tid];
    else {
        const uint j = (tid - 512) / 2;
        x = glm54_rotate(((device const float2 *)(kv + 512))[j], cs[j])[tid & 1];
    }
    glm54_pack_q8(cache + slot * 648, 576, tid, x);
}

kernel void kernel_glm54_index_store_q8(
        constant uint &slot, device const float *key, device uchar *cache,
        uint tid [[thread_position_in_grid]]) {
    glm54_pack_q8(cache + slot * 144, 128, tid, key[tid]);
}

// Four SIMD groups per threadgroup. Each reuses the query across four rows.
kernel void kernel_glm54_scores_q8(
        constant uint &visible, device const float *q, device const float *weights,
        device const uchar *cache, device float *scores,
        uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint start = tg * 16 + sg * 4;
    if (start >= visible) return;
    float4 k[4];
    for (uint j = 0; j < 4; j++) {
        const uint slot = min(start + j, visible - 1);
        k[j] = glm54_load_q8(cache + slot * 144, 128, lane);
    }
    float4 acc = 0;
    for (uint h = 0; h < 32; h++) {
        const float4 v = ((device const float4 *)q)[32 * h + lane];
        const float4 s = simd_sum(float4(dot(v, k[0]), dot(v, k[1]), dot(v, k[2]), dot(v, k[3])));
        if (!lane) {
#pragma clang fp contract(off)
            acc += max(s * (1.0f / 64.0f), 0.0f) * weights[h];
        }
    }
    if (!lane) {
        for (uint j = 0; j < 4 && start + j < visible; j++) scores[start + j] = acc[j];
    }
}

struct glm54_attention { uint pos, capacity, second, parts; };

template<bool Q8>
kernel void kernel_glm54_attend(
        constant glm54_attention &a, device const float *q, device const float4 *low,
        device const float2 *cs, device const uchar *cache, device const uint *ids, device float4 *out,
        uint group [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const uint h = group / a.parts, part = group % a.parts;
    const uint token = h / 64, pos = a.pos + token;
    const float2 qr = glm54_rotate(((device const float2 *)(q + h * 256 + 192))[lane], cs[token * 32 + lane]);
    const uint first = min(pos + 1, 2048u), recent = a.second ? min(pos + 1, 128u) : 0;
    float4 acc[4] = {};
    float mx = -INFINITY, total = 0;
    const uint begin = (first + recent) * part / a.parts;
    const uint end = (first + recent) * (part + 1) / a.parts;
    for (uint i = begin; i < end; i++) {
        // Keep both visits when a selected position also appears in the second bank.
        const uint slot = i < first ? (pos < 2048 ? i : ids[token * 2048 + i])
            : a.capacity + ((pos + 1 - recent + i - first) % 128);
        device const uchar *row = cache + slot * (Q8 ? 648 : 2304);
        const float2 rot = Q8 ? float2(((device const char2 *)(row + 512))[lane]) *
            ((device const float *)(row + 576))[16 + lane / 16] : ((device const float2 *)row)[256 + lane];
        float dotq = dot(qr, rot);
        float4 v[4];
        for (uint j = 0; j < 4; j++) {
            v[j] = Q8 ? glm54_load_q8(row, 576, lane + 32 * j) : ((device const float4 *)row)[lane + 32 * j];
            dotq += dot(low[h * 128 + lane + 32 * j], v[j]);
        }
        const float z = simd_sum(dotq) * (1.0f / 16.0f), next = max(mx, z);
        const float prev = exp(mx - next), weight = exp(z - next);
        for (uint j = 0; j < 4; j++) acc[j] = acc[j] * prev + weight * v[j];
        total = total * prev + weight;
        mx = next;
    }
    if (a.parts == 1) {
        for (uint j = 0; j < 4; j++) out[h * 128 + lane + 32 * j] = acc[j] / total;
    } else {
        for (uint j = 0; j < 4; j++) out[group * 129 + lane + 32 * j] = acc[j];
        if (!lane) out[group * 129 + 128] = float4(mx, total, 0, 0);
    }
}

typedef decltype(kernel_glm54_attend<false>) glm54_attend_fn;
template [[host_name("kernel_glm54_attention")]] kernel glm54_attend_fn kernel_glm54_attend<false>;
template [[host_name("kernel_glm54_attention_q8")]] kernel glm54_attend_fn kernel_glm54_attend<true>;

// Rescale each partial sum to the same maximum before normalizing the two banks together.
kernel void kernel_glm54_merge(
        constant uint &count, device const float4 *parts, device float4 *out,
        uint h [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    parts += h * count * 129;
    const float2 ms = parts[lane * 129 + 128].xy;
    const float scale = exp(ms.x - simd_max(ms.x));
    const float total = simd_sum(scale * ms.y);
    float4 acc = 0;
    for (ushort i = 0; i < count; i++) acc += parts[i * 129 + tid] * simd_broadcast(scale, i);
    out[h * 128 + tid] = acc / total;
}
