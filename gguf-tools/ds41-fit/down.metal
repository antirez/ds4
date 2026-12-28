// Same 84 bytes as Q2_K. Each 128-weight half gets its own scale.
// A path of 16 weights uses 40 bits, alternating 2- and 3-bit symbols.
inline float sum8(float x) {
    x += simd_shuffle_xor(x,1);
    x += simd_shuffle_xor(x,2);
    return x + simd_shuffle_xor(x,4);
}

kernel void lab_down(device uchar *dst, device const uchar *src,
                     device const float *importance,
                     constant float &gain, uint i [[thread_position_in_grid]]) {
    device const uchar *p = src + (i/2)*17;
    device uchar *block = dst + (i/16)*84;
    device half *d = (device half *)(block+80);
    uint sc = block[i%16];
    float step = float(d[0])*(sc&15), bias = float(d[1])*(sc>>4);
    float x[16], w[16], v=0, olderr=0;
    float scale = ldexp(1.f,int(*p)-127);
    for (uint j=0; j<16; j++) {
        x[j] = scale*lab_fp4[(p[j+1]>>(4*(i%2)))&15];
        uint off=i*16+j;
        w[j] = importance[(off/(LAB_HIDDEN*LAB_DIM))*LAB_HIDDEN+off%LAB_HIDDEN];
        v += x[j]*x[j];
        uint bits=block[16+(off/128%2)*32+off%32];
        float residual=x[j]-(float((bits>>((off/32%4)*2))&3)*step-bias);
        olderr+=w[j]*residual*residual;
    }
    const float rms = sqrt(sum8(v)*(1.0f/128.f)+1.e-20f);
    float4 init = float4(down_table[0],down_table[1],down_table[2],down_table[3]);
    float4 diff = x[0]-rms*init;
    float4 cost[2] = {diff*diff*w[0],float4(1e30f)};
    const uint4 ids = uint4(0,1,2,3);
    uint4 paths[2] = {ids,ids}, tops[2] = {uint4(0),uint4(0)};
    uint pos=2;
    for (uint j=1; j<16; j++) {
        float4 next[2];
        uint4 chosen[2], high[2];
        uint n=(j&1)?2:1, prev=(j&1)?4:8;
        for (uint h=0;h<n;h++) {
            float4 best = 1.e30f;
            uint4 which = 0, upper=0;
            for (uint s=0; s<prev; s++) {
                uint b=(j&1?4:36)+4*(s*n+h);
                float4 value=float4(down_table[b],down_table[b+1],down_table[b+2],down_table[b+3]);
                float4 r=x[j]-rms*value;
                float4 trial=cost[s/4][s%4]+w[j]*r*r;
                which=select(which,uint4(paths[s/4][s%4]),trial<best);
                upper=select(upper,uint4(tops[s/4][s%4]),trial<best);
                best=min(best,trial);
            }
            next[h]=best;
            uint4 sym=ids+4*h;
            // Exactly 32 bits precede symbol 13.
            chosen[h]=pos<32 ? which|(sym<<pos) : which;
            high[h]=pos<32 ? upper : upper|(sym<<(pos-32));
        }
        pos += (j&1)?3:2;
        for (uint h=0;h<n;h++) {
            cost[h]=next[h]; paths[h]=chosen[h]; tops[h]=high[h];
        }
    }
    uint path=0,top=0,prev=0;
    float best=1.e30f;
    for (uint s=0;s<8;s++) {
        if (cost[s/4][s%4]<best) {
            best=cost[s/4][s%4];path=paths[s/4][s%4];top=tops[s/4][s%4];
        }
    }
    uint word=path;
    float xx=0,yy=0,xy=0;
    for (uint j=0;j<16;j++) {
        if (j==13) word=top;
        uint state=word&(j&1?7:3);
        float y=down_table[(j==0?0:j&1?4+8*prev:36+4*prev)+state];
        xx+=w[j]*x[j]*x[j];
        yy+=w[j]*y*y;
        xy+=w[j]*x[j]*y;
        word>>=(j&1)?3:2;
        prev=state;
    }
    float mag=gain*sqrt(sum8(xx)/max(sum8(yy),1.e-20f));
    float e=xx+mag*mag*yy-2.f*mag*xy;
    // Both halves must be representable. The first scale selects the
    // interpretation of the entire 256-weight block.
    ushort magnitude=as_type<ushort>(half(mag));
    if (lab_sum16(e)>=lab_sum16(olderr) ||
        lab_sum16(float(!magnitude || magnitude>=0x7c00u))>0) return;
    if (i%8==0) d[i/8%2]=half(-mag);
    device uchar *ptr=block+(i%16)*5;
    for (uint k=0;k<4;k++) ptr[k]=uchar(path>>(8*k));
    ptr[4]=uchar(top);
}
