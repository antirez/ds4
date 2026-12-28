// DeepSeek V4.1 keeps the RoPE tail in the quantized KV vector. Unlike V4,
// indexer Q/K have no Hadamard transform, and compressed KV has E4M3 scales.
struct ds4_metal_args_dsv41_quantize {
    uint width;
    uint rows;
    uint mode;
};

static inline float dsv41_bf16(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7f800000u) != 0x7f800000u)
        bits += 0x7fffu + ((bits >> 16u) & 1u);
    return as_type<float>(bits & 0xffff0000u);
}

static inline float dsv41_pow2_ceil(float x) {
    const uint bits = as_type<uint>(x);
    return as_type<float>((bits & 0x7f800000u) +
                         ((bits & 0x7fffffu) ? 0x800000u : 0u));
}

kernel void kernel_dsv41_bf16_linear(
        constant ulong &count,
        device uint *x,
        uint gid [[thread_position_in_grid]]) {
    const ulong first = (ulong)gid * 4u;
    if (first + 4u <= count) {
        uint4 bits = *((device uint4 *)(x + first));
        const bool4 finite = (bits & 0x7f800000u) != 0x7f800000u;
        bits += select(uint4(0), uint4(0x7fffu) + ((bits >> 16u) & 1u), finite);
        *((device uint4 *)(x + first)) = bits & 0xffff0000u;
    } else {
        for (ulong i = first; i < count; i++) {
            uint bits = x[i];
            if ((bits & 0x7f800000u) != 0x7f800000u)
                bits += 0x7fffu + ((bits >> 16u) & 1u);
            x[i] = bits & 0xffff0000u;
        }
    }
}

struct ds4_metal_args_dsv41_rope {
    uint width, heads, rows, start, inverse, stride;
    float frequencies[32];
};

kernel void kernel_dsv41_rope(
        constant ds4_metal_args_dsv41_rope &args,
        device float *x,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const float theta = float(args.start + group.y * args.stride) * args.frequencies[lane];
    const float c = precise::cos(theta);
    const float s = args.inverse ? -precise::sin(theta) : precise::sin(theta);
    const ulong i = ((ulong)group.y * args.heads + group.x) * args.width +
                    args.width - 64u + 2u * lane;
    const float re = x[i], im = x[i + 1u];
    x[i] = dsv41_bf16(re * c - im * s);
    x[i + 1u] = dsv41_bf16(re * s + im * c);
}

kernel void kernel_dsv41_quantize(
        constant ds4_metal_args_dsv41_quantize &args,
        device float *x,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint block = args.mode == 3u ? 16u : 32u;
    const uint column = group.x * block + lane;
    const bool valid = lane < block && column < args.width;
    const ulong index = (ulong)group.y * args.width + column;
    const float value = valid ? dsv41_bf16(x[index]) : 0.0f;
    const float amax = simd_max(abs(value));
    float result = value;
    if (args.mode == 1u) {
        const float scale = dsv41_pow2_ceil(max(amax, 1.0e-4f) * (1.0f / 448.0f));
        result = copysign(dsv4_e4m3fn_dequant(abs(value) / scale), value) * scale;
    } else if (args.mode == 2u || args.mode == 3u) {
        const float scale = args.mode == 3u
            ? dsv4_e4m3fn_dequant(max(amax, 0.01171875f) / 6.0f)
            : dsv41_pow2_ceil(max(amax, 7.052966104933725e-38f) * (1.0f / 6.0f));
        result = copysign(dsv4_e2m1fn_dequant(abs(value) / scale), value) * scale;
    }
    if (valid) x[index] = dsv41_bf16(result);
}

kernel void kernel_llms_dsp_rowscale(
        constant uint &width,
        device float *x,
        device atomic_uint *stats,
        uint2 group [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint simd_id [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    const ulong base = (ulong)group.y * width;
    float m = 0.0f;
    for (uint i = tid; i < width; i += 256u) m = max(m, abs(x[base + i]));
    m = simd_max(m);
    if (lane == 0u) part[simd_id] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax = 0.0f;
    for (uint s = 0; s < 8u; s++) amax = max(amax, part[s]);
    if (tid == 0u) atomic_fetch_max_explicit(&stats[1], as_type<uint>(isfinite(amax) ? amax : 0.0f), memory_order_relaxed);
    if (!(amax > 32768.0f) || !isfinite(amax)) return;
    const float scale = exp2(-ceil(log2(amax * (1.0f / 32768.0f))));
    for (uint i = tid; i < width; i += 256u) x[base + i] *= scale;
    if (tid == 0u) atomic_fetch_add_explicit(&stats[0], 1u, memory_order_relaxed);
}

struct ds4_metal_args_dsv41_engram {
    uint width;
    uint rows;
    float eps;
    uint masked;
};

kernel void m1_parts669(device const half *weights,device const float *in,
        device float *out,constant uint2 &args,uint2 tile [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint row=4*tile.x+sg, first=4*tile.y;
    float acc[4]={0,0,0,0};
    for(uint j=lane*8;j<6144;j+=256) {
        const float4 w0=float4(*((device const half4*)(weights+row*6144+j)));
        const float4 w1=float4(*((device const half4*)(weights+row*6144+j+4)));
        for(ushort t=0;t<4;t++){
            const uint at=min(first+t,args.y-1u)*6144+j;
            const float4 x0=float4(half4(*((device const float4*)(in+at))));
            const float4 x1=float4(half4(*((device const float4*)(in+at+4))));
            acc[t]=fma(w1.w,x1.w,fma(w1.z,x1.z,fma(w1.y,x1.y,fma(w1.x,x1.x,
                   fma(w0.w,x0.w,fma(w0.z,x0.z,fma(w0.y,x0.y,fma(w0.x,x0.x,acc[t]))))))));
        }
    }
    for(ushort t=0;t<4;t++){
        float y=simd_sum(acc[t]);
        if(!lane && first+t<args.y)out[(first+t)*25600+args.x+row]=y;
    }
}

template<int D>
static inline float4 m1_x8_unpack(char4 v,int shift){
    if(D==0){
        ushort4 b=(ushort4(v)<<7u)&ushort4(0xbfff);
        return float4(as_type<half4>(b))*as_type<float>(uint(135+shift)<<23);
    }
    uint4 u=uint4(as_type<uchar4>(v)),a=u&127u;
    uint4 reg=(a+uint((120+shift)*8))<<20u;
    float4 small=float4(a)*as_type<float>(uint(118+shift)<<23);
    return as_type<float4>(select(as_type<uint4>(small),reg,a>=8u)|((u&128u)<<24u));
}

template<int C,int R,int D>
static inline void m1_x8_body(device const char4 *w,device const float4 *x,
        device float *out,uint rows,device const char *scale,
        uint2 tile,ushort lane,ushort sg){
    const uint first=(tile.x/16u)*C;
    const uint row=((tile.y*16u+tile.x%16u)*4u+sg)*R;
    float acc[R][C];
    #pragma clang loop unroll(full)
    for(short r=0;r<R;r++)for(short t=0;t<C;t++)acc[r][t]=0.f;
    for(uint j=lane*2u;j<1536u;j+=64u){
        float4 a[C],b[C];
        #pragma clang loop unroll(full)
        for(short t=0;t<C;t++){
            uint p=min(first+t,rows-1u)*1536u+j;
            a[t]=float4(half4(x[p]));
            b[t]=float4(half4(x[p+1]));
        }
        const int e=int(scale[(row>>5)*192u+(j>>3)]);
        #pragma clang loop unroll(full)
        for(short r=0;r<R;r++){
            const uint i=(row+r)*1536u+j;
            const float4 u=m1_x8_unpack<D>(w[i],e),v=m1_x8_unpack<D>(w[i+1],e);
            #pragma clang loop unroll(full)
            for(short t=0;t<C;t++){
                acc[r][t]=fma(v.w,b[t].w,fma(v.z,b[t].z,fma(v.y,b[t].y,fma(v.x,b[t].x,
                        fma(u.w,a[t].w,fma(u.z,a[t].z,fma(u.y,a[t].y,fma(u.x,a[t].x,acc[r][t]))))))));
            }
        }
    }
    for(short r=0;r<R;r++)for(short t=0;t<C;t++){
        const float y=simd_sum(acc[r][t]);
        if(lane==0 && first+t<rows)out[(first+t)*25600u+row+r]=y;
    }
}
#define LLMS_DS4_X8_KERNEL(NAME,C,R,D) \
kernel void NAME(device const char4 *w, device const float4 *x, device float *out, \
        constant uint &rows, device const char *scale,uint2 tile [[threadgroup_position_in_grid]],\
        ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]) {\
    m1_x8_body<C,R,D>(w,x,out,rows,scale,tile,lane,sg);\
}
LLMS_DS4_X8_KERNEL(m1_x8_c1r4,1,4,0)
LLMS_DS4_X8_KERNEL(m1_x8_c2r4,2,4,0)
LLMS_DS4_X8_KERNEL(m1_x8_c4r4,4,4,0)
LLMS_DS4_X8_KERNEL(m1_x8_c8r2,8,2,0)
LLMS_DS4_X8_KERNEL(m1_x8_c4r1,4,1,0)
LLMS_DS4_X8_KERNEL(m1_x8_c8r1,8,1,0)
LLMS_DS4_X8_KERNEL(m1_x8_f4r4,4,4,1)
LLMS_DS4_X8_KERNEL(m1_x8_f5r4,5,4,1)
LLMS_DS4_X8_KERNEL(m1_x8_f6r4,6,4,1)
#undef LLMS_DS4_X8_KERNEL

kernel void m1_x8_g64(device const uint4 *w [[buffer(0)]], device const half *xt [[buffer(1)]], device float *out [[buffer(2)]], constant uint &C [[buffer(3)]], device const char *scale [[buffer(4)]],
        threadgroup float *sh [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint r0=tg*64u;
    threadgroup half *Ws=(threadgroup half *)sh, *Xs=Ws+64*40;
    simdgroup_float8x8 acc[4][4];
    for (short i=0;i<4;i++) for (short j=0;j<4;j++) acc[i][j]=simdgroup_float8x8(0.f);
    const uint wr=tid>>1, wl=tid&1;
    device const uint4 *wq=w+(r0+wr)*384u+wl; device const char *sc=scale+((r0+wr)>>5)*192u;
    const short rq=sg>>1, tq=sg&1; const uint xr=tid>>2, xc=(tid&3)*16u;
    uint4 q=wq[0]; int e=int(sc[0]);
    for (uint b=0;b<192u;b++) {
        { threadgroup half4 *o=(threadgroup half4 *)(Ws+wr*40u+wl*16u);
          for (short k=0;k<4;k++) o[k]=half4(m1_x8_unpack<1>(as_type<char4>(q[k]),e)); }
        { device const half4 *s=(device const half4 *)(xt+(b*32u+xr)*64u+xc); threadgroup half4 *d=(threadgroup half4 *)(Xs+xr*64u+xc); for (short k=0;k<4;k++) d[k]=s[k]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (b+1u<192u) { q=wq[(b+1u)*2u]; e=int(sc[b+1u]); }
        for (short kk=0;kk<4;kk++) {
            simdgroup_half8x8 Am[4], Bm[4];
            for (short i=0;i<4;i++) simdgroup_load(Am[i],Ws+(rq*32+i*8)*40+kk*8,40);
            for (short j=0;j<4;j++) simdgroup_load(Bm[j],Xs+(kk*8)*64+tq*32+j*8,64);
            for (short i=0;i<4;i++) for (short j=0;j<4;j++) simdgroup_multiply_accumulate(acc[i][j],Am[i],Bm[j],acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (short p=0;p<2;p++) {
        if (tq==p) for (short i=0;i<4;i++) for (short j=0;j<4;j++) simdgroup_store(acc[i][j],sh+(j*8)*64+rq*32+i*8,64,ulong2(0,0),true);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=tid;i<32u*64u;i+=128u) { const uint c=p*32u+(i>>6), r=i&63u; if (c<C) out[c*25600u+r0+r]=sh[(i>>6)*64u+r]; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void llms_q8_short_add(device const uchar *w [[buffer(0)]], device const float4 *e [[buffer(1)]], device float *l [[buffer(2)]], device const int *ids [[buffer(3)]],
                              constant uint &n [[buffer(4)]], uint t [[thread_position_in_grid]]) {
    if (t >= n) return;
    device const uchar *r = w + (ulong)ids[t] * 272ul; float a = 0;
    for (uint b = 0; b < 8; b++) {
        device const uchar *p = r + b * 34; const float d = (float)as_type<half>(*(device const packed_uchar2 *)p); device const packed_char4 *q = (device const packed_char4 *)(p + 2); float s = 0;
        for (uint i = 0; i < 8; i++) s += dot(float4(char4(q[i])), e[b * 8 + i]);
        a += d * s;
    }
    l[ids[t]] += a;
}
kernel void kernel_dsv41_engram_add(
        constant ds4_metal_args_dsv41_engram &args,
        device float *residual,
        device const float *kv,
        device const float *q_weight,
        device const float *k_weight,
        device const uchar *mask,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    if (args.masked && !mask[group.x]) return;
    const ulong offset = ((ulong)group.x * 4u + group.y) * args.width;
    const ulong key_offset = ((ulong)group.x * 5u + group.y) * args.width;
    const ulong value_offset = ((ulong)group.x * 5u + 4u) * args.width;
    float h2 = 0.0f, k2 = 0.0f, dot = 0.0f;
    for (uint i = lane; i < args.width; i += 32u) {
        const float h = residual[offset + i];
        const float k = dsv41_bf16(kv[key_offset + i]);
        const uint wi = group.y * args.width + i;
        h2 += h * h;
        k2 += k * k;
        dot += h * (q_weight[wi] * k_weight[wi]) * k;
    }
    h2 = simd_sum(h2);
    k2 = simd_sum(k2);
    dot = simd_sum(dot) * rsqrt(h2 / args.width + args.eps) *
          rsqrt(k2 / args.width + args.eps) * rsqrt(float(args.width));
    const float gate = 1.0f / (1.0f + exp(-copysign(sqrt(max(abs(dot), 1.0e-6f)), dot)));
    for (uint i = lane; i < args.width; i += 32u)
        residual[offset + i] = dsv41_bf16(residual[offset + i] +
            gate * dsv41_bf16(kv[value_offset + i]));
}

struct ds4_metal_args_dsv41_pool {
    uint width;
    uint pairs;
    uint tail;
};

kernel void kernel_dsv41_pool2(
        constant ds4_metal_args_dsv41_pool &args,
        device float *out,
        device const float *kv,
        device const float *scores,
        device const float *previous_kv,
        device const float *previous_scores,
        uint2 index [[thread_position_in_grid]]) {
    if (index.x >= args.width || index.y >= args.pairs) return;
    const long a = (long)index.y * 2 - args.tail;
    const ulong b = (ulong)(a + 1) * args.width + index.x;
    const float ka = a < 0 ? previous_kv[index.x] : kv[(ulong)a * args.width + index.x];
    const float sa = a < 0 ? previous_scores[index.x] : scores[(ulong)a * args.width + index.x];
    const float sb = scores[b], peak = max(sa, sb);
    const float ea = exp(sa - peak), eb = exp(sb - peak);
    out[(ulong)index.y * args.width + index.x] = dsv41_bf16((ka * ea + kv[b] * eb) / (ea + eb));
}

struct ds4_metal_args_dsv41_candidates {
    uint width;
    uint rows;
    uint start;
    uint ratio;
};

kernel void kernel_dsv41_candidate_blocks(
        constant ds4_metal_args_dsv41_candidates &args,
        device const float *scores,
        device float *blocks,
        device const float *unused,
        uint2 index [[thread_position_in_grid]]) {
    (void)unused;
    const uint count = (args.width + 7u) / 8u;
    if (index.x >= count || index.y >= args.rows) return;
    const uint visible = min(args.width, (args.start + index.y + 1u) / args.ratio);
    float best = -INFINITY;
    for (uint i = index.x * 8u; i < min(visible, (index.x + 1u) * 8u); i++)
        best = max(best, scores[(ulong)index.y * args.width + i]);
    if (visible && index.x == (visible - 1u) / 8u) best = INFINITY;
    blocks[(ulong)index.y * count + index.x] = best;
}

kernel void kernel_dsv41_candidate_filter(
        constant ds4_metal_args_dsv41_candidates &args,
        device const float *scores,
        device float *out,
        device const float *block_mask,
        uint2 index [[thread_position_in_grid]]) {
    if (index.x >= args.width || index.y >= args.rows) return;
    const ulong offset = (ulong)index.y * args.width + index.x;
    const uint blocks = (args.width + 7u) / 8u;
    const uint visible = min(args.width, (args.start + index.y + 1u) / args.ratio);
    out[offset] = index.x < visible &&
        block_mask[(ulong)index.y * blocks + index.x / 8u] == 0.0f
        ? scores[offset] : -INFINITY;
}

struct ds4_metal_args_dsv41_carry {
    uint width, rows, words, format, pack;
};

kernel void kernel_dsv41_carry_copy(
        constant ds4_metal_args_dsv41_carry &args,
        device uint *packed, device float *plain,
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const uint col = group.x * 128u + tid;
    const ulong row = group.y;
    if (args.format == 0u) {
        if (col >= args.width) return;
        device ushort *p = (device ushort *)(packed + row * args.words);
        if (args.pack) p[col] = ushort(as_type<uint>(plain[row * args.width + col]) >> 16);
        else plain[row * args.width + col] = as_type<float>(uint(p[col]) << 16);
    } else {
        const uint word = col / 32u;
        if (args.pack) {
            const bool allowed = col < args.width && plain[row * args.width + col] == 0.0f;
            const uint bits = simd_sum(allowed ? 1u << lane : 0u);
            if (!lane && word < args.words) packed[row * args.words + word] = bits;
        } else if (col < args.width) {
            const uint bits = packed[row * args.words + word];
            plain[row * args.width + col] = bits & (1u << lane) ? 0.0f : -INFINITY;
        }
    }
}

#ifdef DS4_METAL_HAS_TENSOR
kernel void kernel_dsv41_indexer_pack(
        constant uint4 &args,
        device const float *q, device const float *keys,
        device uint *flags, device bfloat *packed_q, device bfloat *packed_keys,
        threadgroup uint *valid [[threadgroup(0)]],
        uint group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    const bool query = group < args.y;
    const uint count = query ? 32u * 128u : 64u * 128u;
    const ulong offset = query ? (ulong)group * count : (ulong)(group - args.y) * count;
    bool exact = true;
    for (uint i = tid; i < count; i += 128u) {
        const float value = query ? q[offset + i] :
            offset + i < (ulong)args.x * 128u ? keys[offset + i] : 0.0f;
        const bfloat converted = bfloat(value);
        if (query) packed_q[offset + i] = converted;
        else packed_keys[offset + i] = converted;
        exact = exact && float(converted) == value;
    }
    const bool same = simd_all(exact);
    if (!(tid % 32u)) valid[tid / 32u] = same;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) flags[group] = valid[0] && valid[1] && valid[2] && valid[3];
}

kernel void kernel_dsv41_indexer_scores_packed(
        constant uint4 &args, constant uint2 &range,
        device const float *q, device const float *weights,
        device const float *keys, device float *scores,
        device const uint *flags, device const bfloat *packed_q,
        device const bfloat *packed_keys,
        threadgroup float *scratch [[threadgroup(0)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int HEADS = 32, KEYS = 64, DIM = 128;
    const uint width = args.x, token = group.y, row0 = group.x * KEYS;
    const uint visible = (args.z + token + 1u) / args.w;
    if (row0 >= visible) {
        if (tid < KEYS && row0 + tid < width)
            scores[(ulong)token * width + row0 + tid] = -INFINITY;
        return;
    }
    matmul2d<matmul2d_descriptor(HEADS, KEYS, DIM, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto result = tensor(scratch, dextents<int32_t, 2>(KEYS, HEADS));
    if (flags[range.y + token] && flags[range.x + group.x]) {
        auto query = tensor((device bfloat *)packed_q + (ulong)(range.y + token) * HEADS * DIM,
                             dextents<int32_t, 2>(DIM, HEADS));
        auto key = tensor((device bfloat *)packed_keys + (ulong)row0 * DIM,
                           dextents<int32_t, 2>(DIM, KEYS));
        auto dots = mm.template get_destination_cooperative_tensor<decltype(query), decltype(key), float>();
        for (uint16_t i = 0; i < dots.get_capacity(); i++)
            if (dots.is_valid_element(i)) dots[i] = 0;
        mm.run(query, key, dots);
        dots.store(result);
    } else {
        auto query = tensor((device float *)q + (ulong)token * HEADS * DIM,
                             dextents<int32_t, 2>(DIM, HEADS));
        auto all_keys = tensor((device float *)keys, dextents<int32_t, 2>(DIM, int(width)));
        auto key = all_keys.slice(0, int(row0));
        auto dots = mm.template get_destination_cooperative_tensor<decltype(query), decltype(key), float>();
        for (uint16_t i = 0; i < dots.get_capacity(); i++)
            if (dots.is_valid_element(i)) dots[i] = 0;
        mm.run(query, key, dots);
        dots.store(result);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < KEYS && row0 + tid < width) {
        float sum = 0;
        for (uint h = 0; h < HEADS; h++)
            sum += max(scratch[h * KEYS + tid] * (1.0f / 64.0f), 0.0f) * weights[token * HEADS + h];
        scores[(ulong)token * width + row0 + tid] = row0 + tid < visible ? sum : -INFINITY;
    }
}
#endif

struct ds4_metal_args_llms_rope_table {
    uint start;
    float frequencies[32];
};

kernel void kernel_llms_rope_table(
        constant ds4_metal_args_llms_rope_table &args,
        device float *tab,
        uint lane [[thread_index_in_simdgroup]]) {
    const float theta = float(args.start) * args.frequencies[lane];
    tab[2u * lane] = precise::cos(theta);
    tab[2u * lane + 1u] = precise::sin(theta);
}

struct ds4_metal_args_llms_rope_tab {
    uint width;
    uint heads;
    uint inverse;
};

kernel void kernel_llms_dsv41_rope_tab(
        constant ds4_metal_args_llms_rope_tab &args,
        device float *x,
        device const float *tab,
        uint2 group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const float c = tab[2u * lane];
    const float s = args.inverse ? -tab[2u * lane + 1u] : tab[2u * lane + 1u];
    const ulong i = ((ulong)group.y * args.heads + group.x) * args.width +
                    args.width - 64u + 2u * lane;
    const float re = x[i], im = x[i + 1u];
    x[i] = dsv41_bf16(re * c - im * s);
    x[i + 1u] = dsv41_bf16(re * s + im * c);
}

struct llms_engpar_args { uint width; uint rows; float eps; uint masked; uint canary; };
kernel void kernel_llms_engram_add_par(
        constant llms_engpar_args &args,
        device float *residual,
        device const float *kv,
        device const float *q_weight,
        device const float *k_weight,
        device const uchar *mask,
        threadgroup float *tg [[threadgroup(0)]],
        uint2 group [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]]) {
    if (args.masked && !mask[group.x]) return;
    const uint lane = tid & 31u, sg = tid >> 5;
    const ulong offset = ((ulong)group.x * 4u + group.y) * args.width;
    const ulong key_offset = ((ulong)group.x * 5u + group.y) * args.width;
    const ulong value_offset = ((ulong)group.x * 5u + 4u) * args.width;
    threadgroup float *th = tg, *tk = tg + 1024, *tq = tg + 2048, *tw = tg + 3072, *tgate = tg + 4096;
    float h2 = 0.0f, k2 = 0.0f, dot = 0.0f;
    const uint nk = args.width / 32u;
    for (uint k0 = 0u; k0 < nk; k0 += 32u) {
        {
            const uint kk = k0 + sg;
            if (kk < nk) {
                const uint i = lane + 32u * kk;
                const uint wi = group.y * args.width + i;
                th[tid] = residual[offset + i];
                tk[tid] = dsv41_bf16(kv[key_offset + i]);
                tq[tid] = q_weight[wi];
                tw[tid] = k_weight[wi];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint kmax = min(32u, nk - k0);
            for (uint j = 0u; j < kmax; j++) {
                const float h = th[j * 32u + lane];
                const float k = tk[j * 32u + lane];
                h2 += h * h;
                k2 += k * k;
                dot += h * (tq[j * 32u + lane] * tw[j * 32u + lane]) * k;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg == 0u) {
        h2 = simd_sum(h2);
        k2 = simd_sum(k2);
        dot = simd_sum(dot) * rsqrt(h2 / args.width + args.eps) *
              rsqrt(k2 / args.width + args.eps) * rsqrt(float(args.width));
        float gate = 1.0f / (1.0f + exp(-copysign(sqrt(max(abs(dot), 1.0e-6f)), dot)));
        if (args.canary) gate *= 1.0009765625f;
        if (lane == 0u) tgate[0] = gate;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gate = tgate[0];
    for (uint i = tid; i < args.width; i += 1024u)
        residual[offset + i] = dsv41_bf16(residual[offset + i] +
            gate * dsv41_bf16(kv[value_offset + i]));
}

kernel void kernel_llms_once_out(constant uint &width [[buffer(0)]], device float *scores [[buffer(1)]], device const uint *gone [[buffer(2)]], uint2 i [[thread_position_in_grid]]) { const uint e = gone[i.x]; if (e < width) scores[(ulong)i.y * width + e] = -INFINITY; }
