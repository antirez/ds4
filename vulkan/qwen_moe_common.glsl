layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32Ref { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer I32Ref { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer F16Ref { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer U16CommonRef { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 1) buffer U8Ref { uint8_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer U64Ref { uint64_t v[]; };

layout(push_constant) uniform PC {
    uint64_t gate, up, shared_gate, shared_up;
    uint64_t x, y, selected, grid, signs;
    uint in_dim, out_dim, row_bytes, shared_row_bytes;
    uint weight_type, shared_type, n_slots, n_out;
    uint down;
    uint grouped, list_cap, n_expert;
    uint64_t lists, counts;
    uint expert, tokens;
    uint64_t work;
} pc;

float weight(uint64_t row, uint type, uint i) {
    if (type == 0u) return F32Ref(row).v[i];
    if (type == 1u) return float(F16Ref(row).v[i]);
    if (type == 30u) return uintBitsToFloat(uint(U16CommonRef(row).v[i]) << 16u);
    if (type == 2u) {
        uint64_t b = row + uint64_t(i / 32u) * 18ul;
        uint j = i % 32u;
        uint byte = uint(U8Ref(b + 2ul).v[j & 15u]);
        uint q = j < 16u ? (byte & 15u) : (byte >> 4u);
        return float(F16Ref(b).v[0]) * (float(q) - 8.0);
    }
    if (type == 8u) {
        uint64_t b = row + uint64_t(i / 32u) * 34ul;
        return float(F16Ref(b).v[0]) * float(int8_t(U8Ref(b + 2ul).v[i % 32u]));
    }
    if (type == 10u) {
        uint64_t b = row + uint64_t(i / 256u) * 84ul;
        uint e = i % 256u, g = e / 16u;
        uint sc = uint(U8Ref(b).v[g]);
        uint qidx = 16u + 32u * (g / 8u) + 16u * (g & 1u) + e % 16u;
        uint q = (uint(U8Ref(b).v[qidx]) >> (((g / 2u) & 3u) * 2u)) & 3u;
        return float(F16Ref(b + 80ul).v[0]) * float(sc & 15u) * float(q)
             - float(F16Ref(b + 82ul).v[0]) * float(sc >> 4);
    }
    if (type == 12u) {
        uint64_t b=row+uint64_t(i/256u)*144ul;
        uint e=i%256u,g=e/32u,j=e%32u;
        U8Ref sc=U8Ref(b+4ul);
        uint scale, mn;
        if(g<4u) { scale=uint(sc.v[g])&63u; mn=uint(sc.v[g+4u])&63u; }
        else {
            scale=(uint(sc.v[g+4u])&15u)|(((uint(sc.v[g-4u])>>6u)&3u)<<4u);
            mn=((uint(sc.v[g+4u])>>4u)&15u)|(((uint(sc.v[g])>>6u)&3u)<<4u);
        }
        uint q=uint(U8Ref(b+16ul).v[(g>>1u)*32u+j]);
        q=(g&1u)!=0u?q>>4u:q&15u;
        return float(F16Ref(b).v[0])*float(scale)*float(q)-float(F16Ref(b+2ul).v[0])*float(mn);
    }
    if (type == 39u) {
        uint64_t b=row+uint64_t(i/32u)*17ul;
        uint e=i%32u,q=uint(U8Ref(b+1ul).v[e&15u]);
        q=e<16u?q&15u:q>>4u;
        const float values[8]=float[8](0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0);
        return exp2(float(int(uint(U8Ref(b).v[0]))-127))*values[q&7u]*((q&8u)!=0u?-1.0:1.0);
    }
    uint64_t b = row + uint64_t(i / 256u) * 66ul;
    uint e = i % 256u, j = (e % 32u) / 8u, k = e % 8u;
    U8Ref q = U8Ref(b + 2ul + uint64_t(e / 32u) * 8ul);
    uint aux = uint(q.v[4]) | (uint(q.v[5]) << 8)
             | (uint(q.v[6]) << 16) | (uint(q.v[7]) << 24);
    uint64_t grid = U64Ref(pc.grid).v[uint(q.v[j])];
    uint signs = uint(U8Ref(pc.signs).v[(aux >> (7u * j)) & 127u]);
    float scale = float(F16Ref(b).v[0]) * (0.5 + float(aux >> 28)) * 0.25;
    return scale * float((grid >> (8u * k)) & 255ul)
         * (((signs >> k) & 1u) != 0u ? -1.0 : 1.0);
}
