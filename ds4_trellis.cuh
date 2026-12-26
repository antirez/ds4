/* Mixed trellis/IQ2_XXS and trellis/Q2_K expert matrices. Never materialize
 * a layer of unpacked weights. A lane owns one independently coded group of
 * 16, both for a single vector and when filling a matrix multiply tile. */
#include "metal/trellis.h"

namespace ds4_tq {
#ifdef __HIP_PLATFORM_AMD__
namespace mma = rocwmma;
#else
namespace mma = nvcuda::wmma;
#endif
using byte = unsigned char;

struct Table {
    uint64_t grid[256];
    byte signs[128];
    float levels[68];
};

template<bool down>
__device__ static inline void init(Table &t) {
    for (unsigned i=threadIdx.x; i<68; i+=blockDim.x)
        t.levels[i] = down ? ds4_tq25[i] : ds4_tq2[i];
    if (!down) {
        for (unsigned i=threadIdx.x; i<256; i+=blockDim.x) t.grid[i] = cuda_iq2xxs_grid[i];
        for (unsigned i=threadIdx.x; i<128; i+=blockDim.x) t.signs[i] = cuda_ksigns_iq2xs[i];
    }
    __syncthreads();
}

__device__ static inline unsigned word(const byte *p) {
    const unsigned short *s = (const unsigned short *)p;
    return s[0] | (unsigned(s[1]) << 16);
}

template<bool down>
__device__ static __forceinline__ void unpack(const byte *b, unsigned i, float *v,
                                               const Table &t) {
    const float d = __half2float(*(const half *)(b + (down ? 80 : 0)));
    if (d < 0) {
        if (down) {
            // The five-byte group always fits within these two aligned
            // words, including the last group in the block.
            const unsigned *p = (const unsigned *)b + (i*5)/4;
            const unsigned long long bits = ((unsigned long long)p[1]<<32)|p[0];
            const unsigned long long code = bits >> ((i&3)*8);
            const float scale = i<8 ? -d : -__half2float(*(const half *)(b+82));
#pragma unroll
            for (int j=0; j<16; j++) v[j] = scale*t.levels[ds4_tq25_index(unsigned(code),unsigned(code>>32),j)];
        } else {
            const unsigned bits = word(b+2+i*4);
#pragma unroll
            for (int j=0; j<16; j++) v[j] = -d*t.levels[ds4_tq2_index(bits,j)];
        }
    } else if (down) {
        const float scale = d * (b[i]&15);
        const float offset = __half2float(*(const half *)(b+82)) * (b[i]>>4);
        const byte *q = b+16+32*(i>>3)+16*(i&1);
#pragma unroll
        for (int j=0; j<16; j++) v[j] = scale*((q[j]>>(i&6))&3) - offset;
    } else {
        const byte *p = b+2+(i>>1)*8;
        const unsigned aux = word(p+4);
        const float scale = d * (0.5f+(aux>>28)) * 0.25f;
#pragma unroll
        for (int k=0; k<2; k++) {
            const int z = (i&1)*2+k;
            const uint64_t pattern = t.grid[p[z]];
            const unsigned signs = t.signs[(aux>>(7*z))&127];
#pragma unroll
            for (int j=0; j<8; j++)
                v[8*k+j] = ((pattern >> (8*j))&255) * ((signs>>j)&1 ? -scale : scale);
        }
    }
}

/* A cached layer may consist of disjoint slots. Indirect them once per
 * matrix, rather than copying all the experts into a contiguous tensor. */
struct Matrix {
    const char *base;
    const char *const *ptrs;
    const int *slots;
    uint64_t stride;

    __device__ const byte *at(int e) const {
        return (const byte *)(ptrs ? ptrs[e] : base + stride*(slots ? slots[e] : e));
    }
};

__device__ static inline float activate(float g, float u, float w, float clamp) {
    if (clamp > 1e-6f) {
        g = fminf(g,clamp);
        u = fminf(fmaxf(u,-clamp),clamp);
    }
    return (g/(1.0f+expf(-g))) * u * w;
}

template<bool down>
__device__ static __forceinline__ float dot(const byte *row, const float *x,
                                            int cols, const Table &t) {
    float sum = 0;
    for (int k=(threadIdx.x&31)*16; k<cols; k+=512) {
        float v[16];
        unpack<down>(row+(k>>8)*(down?84:66),(k>>4)&15,v,t);
#pragma unroll
        for (int j=0; j<16; j+=4) {
            const float4 a = *(const float4 *)(x+k+j);
            sum += a.x*v[j]+a.y*v[j+1]+a.z*v[j+2]+a.w*v[j+3];
        }
    }
#pragma unroll
    for (int i=16; i; i>>=1) {
#ifdef __HIP_PLATFORM_AMD__
        sum += __shfl_down(sum,i,32);
#else
        sum += __shfl_down_sync(0xffffffff,sum,i,32);
#endif
    }
    return sum;
}

__device__ static inline float sqrelu(float z, float clamp) {
    if (clamp > 0) z = clamp * tanhf(z/clamp);
    return z > 0 ? z*z : 0;
}

/* Gate and up share x. In the down pass reduce the six rows in registers
 * so decode needs only two launches and no intermediate down buffer. */
template<bool down, bool mistral=false>
__global__ static void mv(float *dst, Matrix a, Matrix b, const float *x, const int *ids,
                          const float *weights, int cols, int rows, int top, float clamp) {
    __shared__ Table tab;
    init<down>(tab);
    const int row = blockIdx.x*(blockDim.x/32) + threadIdx.x/32;
    if (row >= rows) return;
    const int z = blockIdx.y;
    const int step = cols/256 * (down?84:66);
    float y = 0;
    if (down) {
        for (int s=0; s<top; s++) {
            int p = z*top+s;
            if (mistral && ids[p]<0) continue;
            const float v = dot<true>(a.at(ids[p])+row*step,x+p*cols,cols,tab);
            y += mistral && weights ? v*weights[p] : v;
        }
    } else if (mistral) {
        if (ids[z]<0) return;
        y = sqrelu(dot<false>(a.at(ids[z])+row*step,x+(z/top)*cols,cols,tab),clamp);
    } else {
        const float *v = x+(z/top)*cols;
        float g = dot<false>(a.at(ids[z])+row*step,v,cols,tab);
        float u = dot<false>(b.at(ids[z])+row*step,v,cols,tab);
        y = activate(g,u,weights[z],clamp);
    }
    if (!(threadIdx.x&31)) dst[z*rows+row] = y;
}

/* Allow repeated selections even in the hash-routed layers. The up
 * scratch buffer has room for n*top indices per expert. */
__global__ static void group(int *counts, int *pairs, const int *ids, int n, int top) {
    int p = blockIdx.x*blockDim.x+threadIdx.x;
    if (p >= n*top) return;
    const int e = ids[p];
    pairs[e*n*top+atomicAdd(counts+e,1)] = p;
}

__global__ static void sum_slots(float *dst, const float *parts, int n, int rows, int top) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n*rows) return;
    const float *a = parts+(i/rows)*top*rows+i%rows;
    float sum = 0;
    for (int j=0; j<top; ++j) sum += a[j*rows];
    dst[i] = sum;
}

/* Four waves each own 16 output rows. Reuse unpacked columns across
 * a tile of routed tokens and accumulate in float, including on RDNA. */
enum Pass { Gate, Up, Down, SqUp };
template<Pass pass, int N>
__global__ static void mm(float *dst, Matrix w, const float *x, const float *gate,
                          const float *weights, const int *counts, const int *pairs,
                          int pitch, int cols, int rows, int top, float clamp, const int *pool_ids) {
    constexpr bool down = pass == Down;
    // A wider tile saves two barriers per 64 columns on Spark. On
    // Strix Halo the smaller tile wins by allowing more concurrent waves.
#ifdef __HIP_PLATFORM_AMD__
    constexpr int K = 32;
#else
    constexpr int K = 64;
#endif
    constexpr int stride = K+8, lanes = K/16;
    const int tid = threadIdx.x, e = blockIdx.y;
    const int first = blockIdx.z*N, count = counts[e];
    if (first >= count) return;
    __shared__ Table tab;
    __shared__ __align__(32) half a[64][stride], b[N][stride];
    __shared__ __align__(32) float result[64][N];
    init<down>(tab);
    const int row0 = blockIdx.x*64;
    const int step = cols/256 * (down?84:66);
    // Mistral lists group by logical expert, while its SSD pool
    // provides the physical slot for each (token, expert) pair.
    const int slot = pool_ids ? pool_ids[pairs[e*pitch]] : e;
    const byte *row = w.at(slot)+(row0+tid/lanes)*step;
    using A = mma::fragment<mma::matrix_a,16,16,16,half,mma::row_major>;
    using B = mma::fragment<mma::matrix_b,16,16,16,half,mma::col_major>;
    using C = mma::fragment<mma::accumulator,16,16,16,float>;
    for (int off=first; off<count; off+=gridDim.z*N) {
        const int *list = pairs+e*pitch+off;
        // A 128-thread block covers the 64 rows in one pass on CUDA
        // and RDNA. A wave64 target has only two waves, so take two passes.
        for (int wave=tid/warpSize; wave<4; wave+=128/warpSize) {
            C acc[N/16];
#pragma unroll
            for (int j=0; j<N/16; j++) mma::fill_fragment(acc[j],0.f);
            for (int k=0; k<cols; k+=K) {
#pragma unroll
                for (int z=0; z<K/32; z++) {
                    float v[16];
                    unpack<down>(row+z*32*step+(k>>8)*(down?84:66),((k>>4)&15)+tid%lanes,v,tab);
#pragma unroll
                    for (int j=0; j<16; j+=2)
                        *(half2 *)&a[z*32+tid/lanes][(tid%lanes)*16+j] = __floats2half2_rn(v[j],v[j+1]);
                }
#pragma unroll
                for (int j=tid/(K/4); j<N; j+=512/K) {
                    int p = off+j<count ? list[j] : list[0];
                    const int c = (tid%(K/4))*4;
                    float4 f = *(const float4 *)(x+(down?p:p/top)*cols+k+c);
                    *(half2 *)&b[j][c]   = __floats2half2_rn(f.x,f.y);
                    *(half2 *)&b[j][c+2] = __floats2half2_rn(f.z,f.w);
                }
                __syncthreads();
#pragma unroll
                for (int q=0; q<K; q+=16) {
                    A ma;
                    mma::load_matrix_sync(ma,&a[wave*16][q],stride);
#pragma unroll
                    for (int j=0; j<N/16; j++) {
                        B mb;
                        mma::load_matrix_sync(mb,&b[j*16][q],stride);
                        mma::mma_sync(acc[j],ma,mb,acc[j]);
                    }
                }
                __syncthreads();
            }
#pragma unroll
            for (int j=0; j<N/16; j++)
                mma::store_matrix_sync(&result[wave*16][j*16],acc[j],N,mma::mem_row_major);
        }
        __syncthreads();
        for (int j=tid/64; j<N && off+j<count; j+=2) {
            const int p = list[j], idx = p*rows+row0+(tid&63);
            float f = result[tid&63][j];
            if (pass==Up) f = activate(gate[idx],f,weights[p],clamp);
            if (pass==SqUp) f = sqrelu(f,clamp);
            dst[idx] = f;
        }
        __syncthreads();
    }
}

template<int N>
static void batch(float *mid, float *gate, float *parts,
                  Matrix g, Matrix u, Matrix d, const float *x, const float *weights,
                  const int *counts, const int *pairs, unsigned n, unsigned experts,
                  unsigned in, unsigned width, unsigned out, unsigned top, float clamp,
                  cudaStream_t stream) {
    unsigned tiles = n>=4096 ? 4 : n>=2048 ? 2 : 1;
    dim3 up(width/64,experts,tiles), down(out/64,experts,tiles);
    mm<Gate,N><<<up,128,0,stream>>>(gate,g,x,nullptr,weights,counts,pairs,n*top,in,width,top,clamp,nullptr);
    mm<Up,N><<<up,128,0,stream>>>(mid,u,x,gate,weights,counts,pairs,n*top,in,width,top,clamp,nullptr);
    mm<Down,N><<<down,128,0,stream>>>(parts,d,mid,nullptr,weights,counts,pairs,n*top,width,out,top,clamp,nullptr);
}

static int run(ds4_gpu_tensor *out, ds4_gpu_tensor *gate, ds4_gpu_tensor *scratch,
               ds4_gpu_tensor *mid, ds4_gpu_tensor *down, const ds4_gpu_tensor *x,
               const int *ids, const ds4_gpu_tensor *weights, Matrix g, Matrix u, Matrix d,
               unsigned n, unsigned experts, unsigned top, unsigned in, unsigned width,
               unsigned rows, float clamp, cudaStream_t stream) {
    if (rows%64 || in%256 || width%256 ||
        g.stride != uint64_t(in/256)*66*width || d.stride != uint64_t(width/256)*84*rows)
        return 0;
    const float *w = (const float *)weights->ptr, *src = (const float *)x->ptr;
    float *dst = (float *)out->ptr, *m = (float *)mid->ptr;
    if (n <= 8 || g_quality_mode) {
        /* --quality keeps weights and inputs in float, even on prefill.
         * Limit the number of pairs per launch to fit grid.y. */
        if (!top || top > 65535) return 0;
        unsigned limit = 65535/top;
        for (unsigned i=0; i<n; i+=limit) {
            unsigned count = n-i < limit ? n-i : limit;
            size_t p = size_t(i)*top;
            mv<false><<<dim3(width/8,count*top),256,0,stream>>>(
                m+p*width,g,u,src+size_t(i)*in,ids+p,w+p,in,width,top,clamp);
            mv<true><<<dim3(rows/4,count),128,0,stream>>>(
                dst+size_t(i)*rows,d,d,m+p*width,ids+p,w+p,width,rows,top,clamp);
        }
    } else {
        /* Reuse the otherwise idle up output. Its tail may hold compact
         * IDs and a cache slot map supplied by the CUDA streaming path. */
        const uint64_t need = uint64_t(experts)*(n*top+1) + (g.slots ? n*top+experts : 0);
        if (need > scratch->bytes/sizeof(int)) return 0;
        int *counts = (int *)scratch->ptr, *pairs = counts+experts;
        if (!cuda_ok(cudaMemsetAsync(counts,0,experts*sizeof(int),stream),"trellis counts")) return 0;
        group<<<(n*top+255)/256,256,0,stream>>>(counts,pairs,ids,n,top);
        float *a = (float *)gate->ptr, *parts = (float *)down->ptr;
        if (n>=2048)
            batch<32>(m,a,parts,g,u,d,src,w,counts,pairs,n,experts,in,width,rows,top,clamp,stream);
        else
            batch<16>(m,a,parts,g,u,d,src,w,counts,pairs,n,experts,in,width,rows,top,clamp,stream);
        sum_slots<<<(n*rows+255)/256,256,0,stream>>>(dst,parts,n,rows,top);
    }
    return cuda_ok(cudaGetLastError(),"trellis experts");
}
} // namespace ds4_tq
