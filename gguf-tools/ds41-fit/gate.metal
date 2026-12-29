#ifndef LAB_DIM
#define LAB_DIM 5120
#define LAB_HIDDEN 2304
#endif
#include <metal_stdlib>
using namespace metal;
constant float lab_fp4[16] = {0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6};

inline float lab_sum16(float x) {
    x += simd_shuffle_xor(x,1);
    x += simd_shuffle_xor(x,2);
    x += simd_shuffle_xor(x,4);
    return x + simd_shuffle_xor(x,8);
}

// One lane encodes 16 weights. Each path is a little-endian 32-bit word.
// Keep only the lowest-cost prefix ending in each of 16 states, indexed
// by the last two symbols. No lookup can span a 16-weight tile.
kernel void lab_encode(device ushort *dst, device const uchar *src,
                       device const float *importance,
                       constant float &gain, uint i [[thread_position_in_grid]]) {
    device const uchar *p = src + (i/2)*17;
    float x[16], w[16], v=0;
    float scale = ldexp(1.f,int(*p)-127);
    for (uint j=0; j<16; j++) {
        x[j] = scale*lab_fp4[(p[j+1]>>(4*(i%2)))&15];
        uint off=i*16+j;
        w[j] = importance[(off/(LAB_HIDDEN*LAB_DIM))*LAB_DIM+off%LAB_DIM];
        v += x[j]*x[j];
    }
    const float rms = sqrt(lab_sum16(v)*(1.0f/256.f)+1.e-20f);
    float4 init = float4(lab_table[0],lab_table[1],lab_table[2],lab_table[3]);
    float4 diff = x[0]-rms*init;
    float4 cost[4] = {diff*diff*w[0],float4(1e30f),float4(1e30f),float4(1e30f)};
    const uint4 ids = uint4(0,1,2,3);
    uint4 paths[4] = {ids,ids,ids,ids};
    for (uint j=1; j<16; j++) {
        float4 next[4];
        uint4 chosen[4];
        #pragma unroll
        for (uint h=0; h<4; h++) {
            float4 best = 1.e30f;
            uint4 which = 0;
            #pragma unroll
            for (uint s=0; s<4; s++) {
                uint b = 4+4*(4*s+h);
                float4 value = float4(lab_table[b],lab_table[b+1],lab_table[b+2],lab_table[b+3]);
                float4 residual = x[j]-rms*value;
                float4 trial = cost[s][h]+w[j]*residual*residual;
                which = select(which,uint4(paths[s][h]),trial<best);
                best = min(best,trial);
            }
            next[h] = best;
            chosen[h] = which | (ids << (2*j));
        }
        for (uint s=0; s<4; s++) {
            cost[s]=next[s]; paths[s]=chosen[s];
        }
    }
    uint path=0,base=0;
    float best=1.e30f;
    for (uint s=0; s<4; s++) for (uint k=0;k<4;k++) {
        if (cost[s][k]<best) { best=cost[s][k]; path=paths[s][k]; }
    }
    float xx=0,yy=0,xy=0,iqerr=0;
    device ushort *block = dst + (i/16)*33;
#ifdef LAB_MIXED
    device uchar *iq = (device uchar *)block;
    float orig = float(as_type<half>(block[0]));
    iq += 2+(i/2%8)*8;
    uint aux = uint(iq[4]) | (uint(iq[5])<<8) | (uint(iq[6])<<16) | (uint(iq[7])<<24);
    float scale2 = orig*(float(aux>>28)+.5f)*.25f;
    for (uint j=0; j<16; j++) {
        uint g=2*(i%2)+j/8;
        uint sg=ds4_metal_ksigns_iq2xs[(aux>>(7*g))&127];
        float v=float((ds4_metal_iq2xxs_grid[iq[g]]>>(8*(j%8)))&255);
        float err=x[j]-scale2*((sg>>(j%8))&1 ? -v : v);
        iqerr+=w[j]*err*err;
    }
#endif
    for (uint j=0; j<16; j++) {
        uint sym=(path>>(2*j))&3;
        float y=lab_table[base+sym];
        xx+=w[j]*x[j]*x[j];
        yy+=w[j]*y*y;
        xy+=w[j]*x[j]*y;
        base=4+4*((j==0 ? 0 : (base-4)%16)+sym);
    }
    // Preserve weighted energy, not the shrunken least-squares amplitude.
    float d=gain*sqrt(lab_sum16(xx)/max(lab_sum16(yy),1.e-20f));
#ifdef LAB_MIXED
    float newerr = lab_sum16(xx) + d*d*lab_sum16(yy) - (2*d)*lab_sum16(xy);
    // A nonzero float can round to zero in the stored half. Never
    // write trellis codes without a representable negative marker.
    ushort magnitude = as_type<ushort>(half(d));
    if (newerr>=lab_sum16(iqerr) || !magnitude || magnitude>=0x7c00u) return;
#endif
    if (i%16==0) block[0]=as_type<ushort>(half(-d));
    block[1+(i%16)*2]=ushort(path);
    block[2+(i%16)*2]=ushort(path>>16);
}
