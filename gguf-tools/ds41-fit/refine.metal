/* Mistral's routed input has a few dominant directions. Use the same
 * four as m5_refine_iq2() in quants.c. Squared weight error alone fails
 * badly on this model, even with a better codebook. One SIMD group owns
 * one row. Try single-symbol changes, keeping the cheapest improvement
 * in each round. Each change affects at most three adjacent weights. */

inline float pc_level(uint code, uint i) {
    if (!i) return lab_table[code&3];
    if (i>=16) return 0;
    uint a = i>1 ? (code>>(2*i-4))&3 : 0;
    uint b = (code>>(2*i-2))&3;
    return lab_table[4+16*a+4*b+((code>>(2*i))&3)];
}

inline float pc_mx(device const uchar *src, uint j) {
    device const uchar *b = src + j/32*17;
    return ldexp(lab_fp4[(b[1+j%16]>>(j&16 ? 4 : 0))&15],int(b[0])-127);
}

inline float pc_iq(device const ushort *b, uint j) {
    device const uchar *q = (device const uchar *)(b+1+4*(j/32));
    uint aux = uint(q[4]) | uint(q[5])<<8 | uint(q[6])<<16 | uint(q[7])<<24;
    uint g = (j/8)&3;
    uint signs = ds4_metal_ksigns_iq2xs[(aux>>(7*g))&127];
    float val = float((ds4_metal_iq2xxs_grid[q[g]]>>(8*(j%8)))&255);
    float d = float(as_type<half>(b[0]))*(float(aux>>28)+.5f)*.25f;
    return d*((signs>>(j%8))&1 ? -val : val);
}

kernel void refine_m5(device ushort *candidate, device const uchar *mx,
                      device const ushort *original, device const float4 *pc,
                      uint tid [[thread_position_in_grid]],
                      ushort lane [[thread_index_in_simdgroup]]) {
    constexpr uint tiles = LAB_DIM/16;
    constexpr uint stride = LAB_DIM/256*33;
    const uint row = tid/32;
    original += row*stride;
    candidate += row*stride;
    mx += row*(LAB_DIM/32*17);

    float4 proj=0, oldproj=0;
    float err=0, olderr=0;
    for (uint t=lane; t<tiles; t+=32) {
        uint off=t/16*33;
        device ushort *b=candidate+off;
        float d=-float(as_type<half>(b[0]));
        uint code=uint(b[1+t%16*2]) | (uint(b[2+t%16*2])<<16);
        for (uint j=0; j<16; j++) {
            uint i=t*16+j;
            float x=pc_mx(mx,i), iq=pc_iq(original+off,i%256);
            float r=(d>0 ? d*pc_level(code,j) : iq)-x;
            float u=iq-x;
            proj+=r*pc[i]; oldproj+=u*pc[i];
            err+=r*r; olderr+=u*u;
        }
    }
    proj=simd_sum(proj); oldproj=simd_sum(oldproj);
    err=simd_sum(err); olderr=simd_sum(olderr);
    for (uint first=0; first<tiles; first+=32) {
        uint t=min(first+lane,tiles-1);
        device ushort *b=candidate+t/16*33;
        device ushort *p=b+1+t%16*2;
        uint code=uint(p[0]) | (uint(p[1])<<16);
        float d=-float(as_type<half>(b[0]));
        bool valid=first+lane<tiles && d>0;
        for (int j=15; j>=0; j--) {
            float best=0, change=0;
            float4 step=0;
            uint selected=code;
            if (valid) {
                uint i=t*16+j;
                float3 y=d*float3(pc_level(code,j),pc_level(code,j+1),pc_level(code,j+2));
                float3 r=y-float3(pc_mx(mx,i),pc_mx(mx,min(i+1,LAB_DIM-1u)),
                                   pc_mx(mx,min(i+2,LAB_DIM-1u)));
                for (uint q=1; q<=3; q++) {
                    uint alt=code^(q<<(2*j));
                    float3 v=d*float3(pc_level(alt,j),pc_level(alt,j+1),pc_level(alt,j+2))-y;
                    float4 dp=v.x*pc[i]+v.y*pc[min(i+1,LAB_DIM-1u)]+v.z*pc[min(i+2,LAB_DIM-1u)];
                    float de=dot(v,2*r+v);
                    float cost=de+dot(dp,2*proj+dp);
                    if (cost<best) { best=cost; change=de; step=dp; selected=alt; }
                }
            }
            float win=simd_min(best);
            if (win<0) {
                ushort who=simd_min(ushort(win==best ? lane : 32));
                proj+=simd_shuffle(step,who);
                err+=simd_shuffle(change,who);
                if (lane==who) code=selected;
            }
        }
        if (valid) {p[0]=ushort(code);p[1]=ushort(code>>16);}
    }
    // A row that already has a good calibrated IQ2 encoding can keep it.
    simdgroup_barrier(mem_flags::mem_device);
    if (err+dot(proj,proj)>=olderr+dot(oldproj,oldproj))
        for (uint i=lane; i<stride; i+=32) candidate[i]=original[i];
}
