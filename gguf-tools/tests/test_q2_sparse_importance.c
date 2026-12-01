/* Q2_K's 16-value fit must produce an unsigned, finite scale even when
 * ReLU² leaves only one effective input. These two groups were reduced
 * from the released Ergo experts and their calibration second moments. */
#include "../quants.c"

int main(void) {
    float x[2][16] = {
        {[0]=-0.0078125f, [3]=-0.0625f, [7]=-0.0078125f, [11]=-0.015625f},
        {[2]=-0.00390625f, [4]=-0.00390625f, [7]=-0.0234375f, [8]=0.01171875f,
         [11]=0.00390625f, [12]=0.0234375f, [13]=-0.03125f}
    };
    float weights[2][16] = {
        {[4]=0.00191368803f, [7]=0.000427828316f, [15]=555.440308f},
        {[7]=0.168005481f * sqrtf(0.000242292881f + 0.0234375f * 0.0234375f)}
    };
    for (unsigned i=0; i<2; i++) {
        float minimum;
        uint8_t codes[16], scratch[16];
        float scale=ds4q_make_qkx3_quants(16,3,x[i],weights[i],codes,&minimum,scratch,-0.9f,0.05f,36,false);
        if (!isfinite(scale) || scale<0 || scale>0.1f || !isfinite(minimum) || minimum<0) return 1;
        for (unsigned j=0; j<16; j++) if (codes[j]>3) return 1;
    }
    return 0;
}
