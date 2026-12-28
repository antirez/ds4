// Decode the frozen GGUF codes for calibration. The lab supplies the
// production level tables, IQ2 patterns and sign table to this shader.
constant float fp4[16] = {0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6};

kernel void native_weights(device const uchar *src, device half *dst,
                           uint i [[thread_position_in_grid]]) {
    device const uchar *p = src + (i/16)*17;
    uint q = p[1+i%16], j = (i/16)*32 + i%16;
    float d = ldexp(1.f, int(*p)-127);
    dst[j] = half(d*fp4[q&15]);
    dst[j+16] = half(d*fp4[q>>4]);
}

kernel void up_weights(device const ushort *src, device half *dst,
                       uint i [[thread_position_in_grid]]) {
    device const ushort *b = src + (i/16)*33;
    float d = float(as_type<half>(*b));
    uint tile = i%16;
    dst += i*16;
    if (d<0) {
        uint code = uint(b[1+2*tile]) | uint(b[2+2*tile])<<16;
        for (uint j=0; j<16; j++) dst[j] = half(-d*ds4_tq2[ds4_tq2_index(code,j)]);
    } else {
        device const uchar *p = (device const uchar *)(b+1+4*(tile/2));
        uint aux = uint(p[4]) | uint(p[5])<<8 | uint(p[6])<<16 | uint(p[7])<<24;
        d *= (float(aux>>28)+.5f)*.25f;
        for (uint k=0; k<2; k++) {
            uint g = (tile&1)*2+k;
            uint signs = ds4_metal_ksigns_iq2xs[(aux>>(7*g))&127];
            ulong vals = ds4_metal_iq2xxs_grid[p[g]];
            for (uint j=0; j<8; j++)
                dst[k*8+j] = half(((signs>>j)&1 ? -d : d)*float((vals>>(8*j))&255));
        }
    }
}

kernel void down_weights(device const uchar *src, device half *dst,
                         uint i [[thread_position_in_grid]]) {
    device const uchar *b = src + (i/16)*84;
    device const half *scale = (device const half *)(b+80);
    uint tile=i%16;
    dst += i*16;
    if (scale[0]<0) {
        device const uchar *p = b + tile*5;
        uint lo = uint(p[0]) | uint(p[1])<<8 | uint(p[2])<<16 | uint(p[3])<<24;
        float d = -float(scale[tile/8]);
        for (uint j=0; j<16; j++) dst[j] = half(d*ds4_tq25[ds4_tq25_index(lo,p[4],j)]);
    } else {
        device const uchar *p = b+16+32*(tile>>3)+16*(tile&1);
        float d = float(scale[0])*(b[tile]&15), m = float(scale[1])*(b[tile]>>4);
        for (uint j=0; j<16; j++) dst[j] = half(d*((p[j]>>(tile&6))&3)-m);
    }
}

// With the codes frozen, multiplying every block scale in one output
// row is linear in that row's contribution to the routed sum.
kernel void scaled_sum(device const float *pred, device const int *ids,
                       device const float *gain, device const uint *shape,
                       device float *out, uint i [[thread_position_in_grid]]) {
    uint d=shape[0], k=shape[1], r=i%d, first=(i/d)*k;
    float sum=0;
    for (uint j=first; j<first+k; j++) sum+=pred[j*d+r]*gain[ids[j]*d+r];
    out[i]=sum;
}

// Transpose of scaled_sum. Each thread owns one expert and output row.
// Only training pairs are in the inverted index. No atomic adds.
kernel void scale_gradient(device const float *pred, device const float *error,
                           device const int *order, device const int *offset,
                           device const uint *shape, device float *grad,
                           uint i [[thread_position_in_grid]]) {
    uint d=shape[0], k=shape[1], r=i%d, e=i/d;
    float sum=0;
    for (int j=offset[e]; j<offset[e+1]; j++) {
        uint p=order[j];
        sum+=pred[p*d+r]*error[(p/k)*d+r];
    }
    grad[i]=sum;
}
