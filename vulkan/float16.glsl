/* Match the half operands of the Metal/CUDA grouped kernels. Vulkan's
 * default f32->f16 rounding is implementation-dependent; round ties to even
 * explicitly, including half subnormals, before the exact widening. */
float half_rte(float x) {
    uint bits=floatBitsToUint(x), sign=bits&0x80000000u, a=bits&0x7fffffffu;
    if(a>=0x7f800000u) return x;
    if(a>=0x38800000u) {
        a=(a+0xfffu+((a>>13u)&1u))&0xffffe000u;
        if(a>=0x47800000u) a=0x7f800000u;
        return uintBitsToFloat(sign|a);
    }
    if(a<0x33000000u) return uintBitsToFloat(sign);
    uint shift=126u-(a>>23u), mantissa=(a&0x7fffffu)|0x800000u;
    uint h=(mantissa+((1u<<(shift-1u))-1u)+((mantissa>>shift)&1u))>>shift;
    float v=float(h)*5.960464477539063e-8;
    return sign!=0u?-v:v;
}
