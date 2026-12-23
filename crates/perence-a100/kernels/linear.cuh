#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cfloat>

namespace a100_dense {

__device__ __forceinline__ float block_peak(float value) {
    __shared__ unsigned peaks[8];
    unsigned bits = __reduce_max_sync(0xffffffffu, __float_as_uint(value));
    unsigned lane = threadIdx.x & 31u;
    if (!lane) peaks[threadIdx.x >> 5] = bits;
    __syncthreads();
    return __uint_as_float(__reduce_max_sync(0xffffffffu, lane < (blockDim.x >> 5) ? peaks[lane] : 0u));
}

__device__ __forceinline__ float peak_scale(float peak) {
    return peak == 0 ? 1.f : fmaxf(__fdiv_rn(peak, 127.f), FLT_MIN);
}

__device__ __forceinline__ int8_t quant_byte(float v, float inv) {
    return static_cast<int8_t>(__float2int_rn(v * inv));
}

__global__ void quant_generic(const float *__restrict__ x, int8_t *__restrict__ q,
                              float *__restrict__ xs, int k) {
    size_t base = size_t(blockIdx.x) * k;
    float peak = 0.f;
    for (int j = threadIdx.x; j < k; j += blockDim.x)
        peak = fmaxf(peak, fabsf(x[base+j]));
    float scale = peak_scale(block_peak(peak));
    if (!threadIdx.x) xs[blockIdx.x] = scale;
    float inv = __frcp_rn(scale);
    for (int j = threadIdx.x; j < k; j += blockDim.x)
        q[base+j] = quant_byte(x[base+j], inv);
}

template<int Items>
__global__ void quant_vec(const float4 *__restrict__ x, char4 *__restrict__ q,
                          float *__restrict__ xs, int vectors) {
    size_t base = size_t(blockIdx.x) * vectors + threadIdx.x;
    float peak = 0.f;
    float4 v[Items];
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        float4 t = x[base+i*blockDim.x];
        v[i] = t;
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(t.x), fabsf(t.y)), fmaxf(fabsf(t.z), fabsf(t.w))));
    }
    float scale = peak_scale(block_peak(peak));
    if (!threadIdx.x) xs[blockIdx.x] = scale;
    float inv = __frcp_rn(scale);
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        float4 t = v[i];
        q[base+i*blockDim.x] = make_char4(quant_byte(t.x, inv), quant_byte(t.y, inv),
                                          quant_byte(t.z, inv), quant_byte(t.w, inv));
    }
}

__device__ __forceinline__ void output(int v, int row, int col, int n,
                                      const float *xs, const float *ws, float *y, int32_t *acc) {
    size_t index = size_t(row) * n + col;
    if (acc) acc[index] = v;
    y[index] = float(v) * (xs[row] * ws[col]);
}

__global__ void scalar(const int8_t *__restrict__ x, const float *__restrict__ xs,
                       const int8_t *__restrict__ w, const float *__restrict__ ws,
                       float *__restrict__ y, int n, int k, int32_t *__restrict__ acc) {
    int col = blockIdx.x * 4 + (threadIdx.x >> 5);
    int row = blockIdx.y;
    int sum = 0;
    for (int j = threadIdx.x & 31; j < k; j += 32)
        sum += int(x[size_t(row)*k+j]) * int(w[size_t(col)*k+j]);
    sum = __reduce_add_sync(0xffffffffu, sum);
    if (!(threadIdx.x & 31)) output(sum, row, col, n, xs, ws, y, acc);
}

template<int Rows, int Parts, int Steps>
__global__ void fixed(const int4 *__restrict__ x, const float *__restrict__ xs,
                      const int4 *__restrict__ w, const float *__restrict__ ws,
                      float *__restrict__ y, int m, int n, int k, int32_t *__restrict__ acc) {
    constexpr int span = 32*Parts;
    const int vectors = Steps ? Steps*span : k/16;
    const int first = blockIdx.x * (4/Parts);
    const int col = first + threadIdx.x/span;
    const int row = Steps ? 0 : blockIdx.y * Rows;
    const int offset = threadIdx.x%span;
    int sums[Rows] = {};
    #pragma unroll
    for (int s=0; Steps ? s<Steps : offset+s*span < vectors; ++s) {
        int j=offset+s*span;
        int4 t = __ldcs(w + size_t(col)*vectors+j);
        #pragma unroll
        for (int i=0; i<Rows; ++i) {
            if (!Steps && row+i >= m) continue;
            int4 a = __ldg(x + size_t(row+i)*vectors+j);
            int p = __dp4a(a.x,t.x,0);
            p = __dp4a(a.y,t.y,p);
            p = __dp4a(a.z,t.z,p);
            sums[i] += __dp4a(a.w,t.w,p);
        }
    }
    #pragma unroll
    for (int i=0; i<Rows; ++i)
        sums[i] = __reduce_add_sync(0xffffffffu,sums[i]);
    if constexpr (Parts == 1) {
        if (!offset) {
            #pragma unroll
            for (int i=0; i<Rows; ++i)
                if (Steps || row+i<m) output(sums[i],row+i,col,n,xs,ws,y,acc);
        }
    } else {
        __shared__ int tile[4][Rows];
        if (!(offset & 31)) {
            #pragma unroll
            for (int i=0; i<Rows; ++i) tile[threadIdx.x>>5][i] = sums[i];
        }
        __syncthreads();
        int j = threadIdx.x;
        if (j < Rows*(4/Parts)) {
            int r = j%Rows, c = j/Rows;
            int v = 0;
            #pragma unroll
            for (int p=0; p<Parts; ++p) v += tile[c*Parts+p][r];
            output(v,r,first+c,n,xs,ws,y,acc);
        }
    }
}

template<int Rows>
inline void tiny(cudaStream_t stream, const int8_t *x, const float *xs,
                 const int8_t *w, const float *ws, float *y, int n, int k, int32_t *acc) {
    auto a = reinterpret_cast<const int4 *>(x);
    auto b = reinterpret_cast<const int4 *>(w);
    if (k == 4096 && n == 2048 && Rows == 1) fixed<Rows,1,8><<<n/4,128,0,stream>>>(a,xs,b,ws,y,Rows,n,k,acc);
    else if (k == 2048 && n >= 2048) fixed<Rows,1,4><<<n/4,128,0,stream>>>(a,xs,b,ws,y,Rows,n,k,acc);
    else if (k == 4096) fixed<Rows,2,4><<<n/2,128,0,stream>>>(a,xs,b,ws,y,Rows,n,k,acc);
    else if (k == 8192) fixed<Rows,4,4><<<n,128,0,stream>>>(a,xs,b,ws,y,Rows,n,k,acc);
    else if (k == 2048) fixed<Rows,4,1><<<n,128,0,stream>>>(a,xs,b,ws,y,Rows,n,k,acc);
    else if (k == 512) fixed<Rows,1,1><<<n/4,128,0,stream>>>(a,xs,b,ws,y,Rows,n,k,acc);
    else fixed<Rows,1,0><<<n/4,128,0,stream>>>(a,xs,b,ws,y,Rows,n,k,acc);
}

__device__ __forceinline__ void mma(int4 &d, int a0, int a1, int a2, int a3, int b0, int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void pair(int a, int b, int row, int col, int n,
                                    const float *xs, const float *ws, float *y, int32_t *acc) {
    const size_t i = size_t(row) * n + col;
    const float2 s = *reinterpret_cast<const float2 *>(ws+col);
    const float scale = xs[row];
    if (acc) *reinterpret_cast<int2 *>(acc+i) = make_int2(a,b);
    *reinterpret_cast<float2 *>(y+i) = make_float2(float(a) * (scale * s.x), float(b) * (scale * s.y));
}

template<int Parts>
__global__ void split(const int4 *__restrict__ x, const float *__restrict__ xs,
                      const int4 *__restrict__ w, const float *__restrict__ ws,
                      float *__restrict__ y, int m, int n, int vectors, int32_t *__restrict__ acc) {
    const int lane = threadIdx.x & 31;
    const int warp = Parts == 1 ? 0 : threadIdx.x >> 5;
    const int group = lane >> 2;
    const int col = Parts == 1 ? blockIdx.x*32+(threadIdx.x>>5)*8 : blockIdx.x*8;
    if (col >= n) return;
    const int row = blockIdx.y * 16 + group;
    const int4 *w0 = w + size_t(col+group) * vectors;
    const int4 *x0 = x + size_t(row < m ? row : 0) * vectors;
    const int4 *x1 = x + size_t(row+8 < m ? row+8 : 0) * vectors;
    int4 d = {};
    #pragma unroll 4
    for (int j=warp*4+(lane & 3); j<vectors; j+=Parts*4) {
        int4 a = __ldg(x0+j);
        int4 b = row+8 < m ? __ldg(x1+j) : make_int4(0,0,0,0);
        int4 t = __ldcs(w0+j);
        mma(d, a.x,b.x,a.y,b.y,t.x,t.y);
        mma(d, a.z,b.z,a.w,b.w,t.z,t.w);
    }
    if constexpr (Parts > 1) {
        __shared__ int4 partial[Parts-1][32];
        if (warp > 0) partial[warp-1][lane] = d;
        __syncthreads();
        if (warp) return;
        #pragma unroll
        for (int i=0; i<Parts-1; ++i) {
            int4 s = partial[i][lane];
            d.x += s.x;
            d.y += s.y;
            d.z += s.z;
            d.w += s.w;
        }
    }
    const int c = col+2*(lane&3);
    if (row<m) pair(d.x,d.y,row,c,n,xs,ws,y,acc);
    if (row+8<m) pair(d.z,d.w,row+8,c,n,xs,ws,y,acc);
}

template<int Parts, int Fragments>
__device__ __forceinline__ bool combine(int4 (&d)[Fragments], int part, int lane) {
    __shared__ int4 scratch[Parts-1][Fragments][32];
    if (part) {
        #pragma unroll
        for (int r=0;r<Fragments;++r) scratch[part-1][r][lane]=d[r];
    }
    __syncthreads();
    if (part) return false;
    #pragma unroll
    for (int r=0;r<Fragments;++r) {
        #pragma unroll
        for (int p=0;p<Parts-1;++p) {
            int4 t=scratch[p][r][lane];
            d[r].x+=t.x;
            d[r].y+=t.y;
            d[r].z+=t.z;
            d[r].w+=t.w;
        }
    }
    return true;
}

__global__ void panel(const int4 *__restrict__ x, const float *__restrict__ xs,
                      const int4 *__restrict__ w, const float *__restrict__ ws,
                      float *__restrict__ y, int m, int n, int32_t *__restrict__ acc) {
    constexpr int Vec=2048/16;
    const int lane=threadIdx.x&31, part=threadIdx.x/32;
    const int group=lane>>2, offset=part*4+(lane&3);
    const int col=blockIdx.x*32;
    const int4 *w0=w+size_t(col+group)*Vec+offset;
    const int4 *x0[4];
    #pragma unroll
    for (int i=0;i<4;++i) {
        int r=group+i*8;
        x0[i]=x+(r<m?r:0)*Vec+offset;
    }
    int4 d[8]={};
    #pragma unroll 4
    for (int j=0;j<Vec;j+=16) {
        int4 t[4];
        #pragma unroll
        for (int c=0;c<4;++c) t[c]=__ldcs(w0+c*8*Vec+j);
        #pragma unroll
        for (int i=0;i<2;++i) {
            int4 a=__ldg(x0[i*2]+j), b=__ldg(x0[i*2+1]+j);
            #pragma unroll
            for (int c=0;c<4;++c) {
                mma(d[i*4+c],a.x,b.x,a.y,b.y,t[c].x,t[c].y);
                mma(d[i*4+c],a.z,b.z,a.w,b.w,t[c].z,t[c].w);
            }
        }
    }
    if (!combine<4>(d,part,lane)) return;
    #pragma unroll
    for (int i=0;i<8;++i) {
        int c=col+8*(i%4)+2*(lane&3), r=group+(i/4)*16;
        if (r<m) pair(d[i].x,d[i].y,r,c,n,xs,ws,y,acc);
        if (r+8<m) pair(d[i].z,d[i].w,r+8,c,n,xs,ws,y,acc);
    }
}

template<int Rows, int Parts, int K>
__global__ void sweep(const int4 *__restrict__ x, const float *__restrict__ xs,
                      const int4 *__restrict__ w, const float *__restrict__ ws,
                      float *__restrict__ y, int m, int n, int32_t *__restrict__ acc) {
    constexpr int Vec=K/16, Fragments=Rows/8;
    constexpr bool scalar_reduce=Parts>=8;
    static_assert((Vec&(Vec-1))==0 && Vec%(4*Parts)==0 && Fragments<=Parts);
    static_assert(!scalar_reduce || Rows*16<=Parts*32);
    const int lane=threadIdx.x%32, part=threadIdx.x/32;
    const int col=blockIdx.x*16+lane/4;
    const int offset=part*4+lane%4;
    const unsigned group=K==4096 && Rows<32?blockIdx.x/4:blockIdx.x;
    const int skew=(group*4*Parts)&(Vec-1);
    const int4 *w0=w+size_t(col)*Vec+offset;
    const int4 *x0[Fragments];
    int4 d[Fragments]={};
    #pragma unroll
    for (int r=0;r<Fragments;++r) {
        int row=r*8+lane/4;
        x0[r]=x+(row<m?row:0)*Vec+offset;
    }
    #pragma unroll 4
    for (int k=0;k<Vec;k+=4*Parts) {
        int j=k^skew;
        int4 a=__ldcs(w0+j), b=__ldcs(w0+j+8*Vec);
        #pragma unroll
        for (int r=0;r<Fragments;++r) {
            int4 v=__ldg(x0[r]+j);
            mma(d[r],a.x,b.x,a.y,b.y,v.x,v.y);
            mma(d[r],a.z,b.z,a.w,b.w,v.z,v.w);
        }
    }
    __shared__ int4 sums[Parts][Fragments][32];
    #pragma unroll
    for (int r=0;r<Fragments;++r) sums[part][r][scalar_reduce?lane^(lane>>3):lane]=d[r];
    __syncthreads();
    if constexpr (scalar_reduce) {
        const int row=threadIdx.x/16,c=threadIdx.x%16;
        if (row>=m) return;
        int l=(c%8)*4+(row%8)/2;
        int index=(row/8)*128+(l^(l>>3))*4+(c/8)*2+row%2;
        int dot=0;
        #pragma unroll
        for (int p=0;p<Parts;++p)
            dot+=reinterpret_cast<const int *>(sums[p])[index];
        output(dot,row,blockIdx.x*16+c,n,xs,ws,y,acc);
    } else {
        int row=part*8+(lane%4)*2;
        if (row>=m) return;
        int4 v={};
        #pragma unroll
        for (int p=0;p<Parts;++p) {
            int4 s=sums[p][part][lane];
            v.x+=s.x;
            v.y+=s.y;
            v.z+=s.z;
            v.w+=s.w;
        }
        output(v.x,row,col,n,xs,ws,y,acc);
        output(v.z,row,col+8,n,xs,ws,y,acc);
        if (row+1<m) {
            output(v.y,row+1,col,n,xs,ws,y,acc);
            output(v.w,row+1,col+8,n,xs,ws,y,acc);
        }
    }
}

template<int Depth>
__device__ __forceinline__ unsigned address(int row, int segment) {
    return row*Depth + ((segment ^ (Depth==64?((row>>1)&3):(row&7))) << 4);
}

template<int Rows, int Depth, bool Full>
__device__ __forceinline__ void stage(unsigned dest, const int8_t *src, int index, int bound,
                                     int k, int offset) {
    const int row=threadIdx.x/(Depth/16), segment=threadIdx.x%(Depth/16);
    const unsigned addr=dest+address<Depth>(row,segment);
    if constexpr (Full) {
        const auto base=src+size_t(index+row)*k+segment*16;
        #pragma unroll
        for (int i=0; i<Rows; i+=2048/Depth)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(addr+i*Depth), "l"(base+offset+i*k) : "memory");
    } else {
        #pragma unroll
        for (int i=0; i<Rows; i+=2048/Depth) {
            int r=index+row+i;
            auto line=src+size_t(r<bound?r:0)*k+offset+segment*16;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(addr+i*Depth), "l"(line), "r"(r<bound?16:0) : "memory");
        }
    }
}

__device__ __forceinline__ int4 matrix(unsigned a) {
    int4 x;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w) : "r"(a) : "memory");
    return x;
}

template<int Bytes>
__device__ __forceinline__ unsigned tile_start() {
    if constexpr (Bytes>49152) {
        extern __shared__ __align__(16) int8_t dynamic_tile[];
        return static_cast<unsigned>(__cvta_generic_to_shared(dynamic_tile));
    } else {
        __shared__ __align__(16) int8_t tile[Bytes];
        return static_cast<unsigned>(__cvta_generic_to_shared(tile));
    }
}

template<int BM, int BN, int Depth=128, int Stages=3, bool Wide=true, bool Full=false, int K=0, bool Greedy=false>
__global__ __launch_bounds__(128, BM*BN>8192?2:3)
void tiled(const int8_t *__restrict__ x, const float *__restrict__ xs,
           const int8_t *__restrict__ w, const float *__restrict__ ws,
           float *__restrict__ y, int m, int n, int stride, int32_t *__restrict__ acc) {
    const int k=K?K:stride;
    constexpr int Size = (BM + BN) * Depth;
    constexpr int Height = BM / 32, Width = BN / 32;
    const unsigned start = tile_start<Stages*Size>();
    const int tid = threadIdx.x, lane = tid & 31;
    const int xbase = (Wide?blockIdx.x:blockIdx.y) * BM, wbase = (Wide?blockIdx.y:blockIdx.x) * BN;
    const int mr = (tid >> 6) * (Height*16);
    const int nr = ((tid >> 5) & 1) * (BN/2);
    int4 d[Height][Width][2] = {};
    #pragma unroll
    for (int i=0; i<Stages-1; ++i) {
        if (Full || i*Depth < k) {
            stage<BM,Depth,Full>(start+i*Size,x,xbase,m,k,i*Depth);
            stage<BN,Depth,Full>(start+i*Size+BM*Depth,w,wbase,n,k,i*Depth);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    int read = 0, write = Size*(Stages-1);
    #pragma unroll 1
    for (int p=0; p<k; p+=Depth) {
        asm volatile("cp.async.wait_group %0;" ::"n"(Stages-2): "memory");
        __syncthreads();
        if (p+Depth*(Stages-1) < k) {
            stage<BM,Depth,Full>(start+write,x,xbase,m,k,p+Depth*(Stages-1));
            stage<BN,Depth,Full>(start+write+BM*Depth,w,wbase,n,k,p+Depth*(Stages-1));
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        #pragma unroll
        for (int s=0; s<Depth/16; s+=2) {
            int4 a[Height], b[Width];
            int segment = s+(lane>>4);
            int segment_b=s+((lane>>3)&1), row_b=(lane&7)+(lane/16)*8;
            #pragma unroll
            for (int i=0; i<Height; ++i)
                a[i] = matrix(start+read+address<Depth>(mr+(lane&15),segment)+i*16*Depth);
            #pragma unroll
            for (int j=0; j<Width; ++j)
                b[j] = matrix(start+read+BM*Depth+address<Depth>(nr+row_b,segment_b)+j*16*Depth);
            #pragma unroll
            for (int i=0; i<Height; ++i) {
                #pragma unroll
                for (int j=0; j<Width; ++j) {
                    mma(d[i][j][0], a[i].x,a[i].y,a[i].z,a[i].w,b[j].x,b[j].y);
                    mma(d[i][j][1], a[i].x,a[i].y,a[i].z,a[i].w,b[j].z,b[j].w);
                }
            }
        }
        write = read;
        read = read == (Stages-1)*Size ? 0 : read+Size;
    }
    const int row0=xbase+mr+(lane>>2), col0=wbase+nr+(lane&3)*2;
    float2 scales[2*Width];
    #pragma unroll
    for (int j=0;j<2*Width;++j) {
        int c=col0+8*j;
        scales[j]=*reinterpret_cast<const float2 *>(ws+((Full || c<n)?c:0));
    }
    if constexpr (Greedy) {
        #pragma unroll
        for (int i=0;i<2*Height;++i) {
            int r=row0+i*8;
            if (!Full && r>=m) continue;
            float s=xs[r], best=-FLT_MAX;
            int id=col0;
            bool finite=true;
            #pragma unroll
            for (int j=0;j<2*Width;++j) {
                int4 v=d[i/2][j/2][j%2];
                float a=float(i%2?v.z:v.x)*(s*scales[j].x);
                float b=float(i%2?v.w:v.y)*(s*scales[j].y);
                finite=finite && isfinite(a) && isfinite(b);
                if (a>best) id=col0+8*j;
                best=fmaxf(best,a);
                if (b>best) id=col0+8*j+1;
                best=fmaxf(best,b);
            }
            int q=((wbase+nr)/(BN/2))*4+(lane&3);
            int stride=n/(BN/8);
            reinterpret_cast<int2 *>(y)[r*stride+q]=make_int2(__float_as_int(best),finite?id:-1);
        }
    } else {
        #pragma unroll
        for (int i=0;i<2*Height;++i) {
            int r=row0+i*8;
            if (!Full && r>=m) continue;
            float s=xs[r];
            size_t base=size_t(r)*n;
            #pragma unroll
            for (int j=0;j<2*Width;++j) {
                int c=col0+8*j;
                int4 v=d[i/2][j/2][j%2];
                float a=float(i%2?v.z:v.x), b=float(i%2?v.w:v.y);
                if (Full || c<n) *reinterpret_cast<float2 *>(y+base+c)=make_float2(a*(s*scales[j].x),b*(s*scales[j].y));
            }
        }
        if (!acc) return;
        #pragma unroll
        for (int i=0;i<2*Height;++i) {
            int r=row0+i*8;
            if (!Full && r>=m) continue;
            size_t base=size_t(r)*n;
            #pragma unroll
            for (int j=0;j<2*Width;++j) {
                int c=col0+8*j;
                int4 v=d[i/2][j/2][j%2];
                if (Full || c<n) *reinterpret_cast<int2 *>(acc+base+c)=i%2?make_int2(v.z,v.w):make_int2(v.x,v.y);
            }
        }
    }
}

__global__ void finish_greedy(const int2 *__restrict__ choices,int *__restrict__ tokens,int n) {
    __shared__ int2 partial[16];
    const int t=threadIdx.x,lane=t&31;
    unsigned best=0;
    int id=248320;
    for (int j=t;j<n;j+=blockDim.x) {
        int2 v=choices[blockIdx.x*n+j];
        unsigned bits=(unsigned(v.x)<<1)?unsigned(v.x):0u;
        unsigned score=v.y<0?~0u:bits^((bits>>31)?~0u:0x80000000u);
        if (score>best || (score==best && v.y<id)) id=v.y;
        best=max(score,best);
    }
    unsigned high=__reduce_max_sync(0xffffffffu,best);
    int token=__reduce_min_sync(0xffffffffu,best==high?id:248320);
    if (!lane) partial[t>>5]=make_int2(int(high),token);
    __syncthreads();
    if (t<32) {
        int2 v=t<int(blockDim.x>>5)?partial[t]:make_int2(0,248320);
        high=__reduce_max_sync(0xffffffffu,unsigned(v.x));
        token=__reduce_min_sync(0xffffffffu,unsigned(v.x)==high?v.y:248320);
        if (!t) tokens[blockIdx.x]=token;
    }
}

template<int BM,int BN,int Depth,int Stages,bool Full=false>
inline cudaError_t greedy(cudaStream_t stream,const int8_t *x,const float *xs,const int8_t *w,
                          const float *ws,float *y,int *tokens,int m) {
    constexpr int n=248320,k=2048;
    static_assert(n%BN==0);
    tiled<BM,BN,Depth,Stages,true,Full,k,true><<<dim3((m+BM-1)/BM,n/BN),128,0,stream>>>(x,xs,w,ws,y,m,n,k,nullptr);
    auto rc=cudaGetLastError();
    if (rc!=cudaSuccess) return rc;
    finish_greedy<<<m,512,0,stream>>>(reinterpret_cast<const int2 *>(y),tokens,n/(BN/8));
    return cudaGetLastError();
}

inline bool valid(int m, int k) {
    return m > 0 && m <= 65535 && k > 0 && k <= 131072 && k % 8 == 0;
}

}

inline cudaError_t a100_greedy_q(cudaStream_t stream,const int8_t *xq,const float *xs,
                                const int8_t *w,const float *ws,float *scratch,int *tokens,int m) {
    if (!xq || !xs || !w || !ws || !scratch || !tokens || m<1 || m>65535 ||
        ((uintptr_t(xq)|uintptr_t(w))&15) || ((uintptr_t(ws)|uintptr_t(scratch))&7))
        return cudaErrorInvalidValue;
    if (m<=32) return a100_dense::greedy<32,160,128,2>(stream,xq,xs,w,ws,scratch,tokens,m);
    if (m>192 && (m-1)%128>=64) {
        if (m%128==0) return a100_dense::greedy<128,128,64,3,true>(stream,xq,xs,w,ws,scratch,tokens,m);
        return a100_dense::greedy<128,128,64,3>(stream,xq,xs,w,ws,scratch,tokens,m);
    }
    if (m%64==0) return a100_dense::greedy<64,128,128,2,true>(stream,xq,xs,w,ws,scratch,tokens,m);
    return a100_dense::greedy<64,128,128,2>(stream,xq,xs,w,ws,scratch,tokens,m);
}

inline cudaError_t a100_quantize(cudaStream_t stream, const float *x, int8_t *xq,
                                 float *xs, int m, int k) {
    if (!x || !xq || !xs || !a100_dense::valid(m,k)) return cudaErrorInvalidValue;
    auto a = reinterpret_cast<const float4 *>(x);
    auto q = reinterpret_cast<char4 *>(xq);
    bool aligned = ((uintptr_t(x) & 15) | (uintptr_t(xq) & 3)) == 0;
    if (aligned && k%128 == 0 && k <= 1024)
        a100_dense::quant_vec<1><<<m,k/4,0,stream>>>(a,q,xs,k/4);
    else if (aligned && k == 2048)
        a100_dense::quant_vec<2><<<m,256,0,stream>>>(a,q,xs,k/4);
    else if (aligned && k == 4096)
        a100_dense::quant_vec<4><<<m,256,0,stream>>>(a,q,xs,k/4);
    else if (aligned && k == 8192)
        a100_dense::quant_vec<8><<<m,256,0,stream>>>(a,q,xs,k/4);
    else
        a100_dense::quant_generic<<<m,256,0,stream>>>(x,xq,xs,k);
    return cudaGetLastError();
}

inline cudaError_t a100_linear_q(cudaStream_t stream, const int8_t *xq, const float *xs,
                                 const int8_t *w, const float *ws, float *y,
                                 int m, int n, int k, int32_t *acc) {
    if (!xq || !xs || !w || !ws || !y || !a100_dense::valid(m,k) || n <= 0 || n%8)
        return cudaErrorInvalidValue;
    auto a=reinterpret_cast<const int4 *>(xq);
    auto b=reinterpret_cast<const int4 *>(w);
    const size_t elements=size_t(m)*n;
    const bool paired=((uintptr_t(y) | uintptr_t(acc) | uintptr_t(ws)) & 7)==0;
    if (k%16 || ((uintptr_t(xq) | uintptr_t(w)) & 15))
        a100_dense::scalar<<<dim3(n/4,m),128,0,stream>>>(xq,xs,w,ws,y,n,k,acc);
    else if (m<=32 && k==2048 && n>=8192 && n%16==0 && (m>1 || n<32768)) {
        if (m<=8 && n>=32768) a100_dense::sweep<8,8,2048><<<n/16,256,0,stream>>>(a,xs,b,ws,y,m,n,acc);
        else if (m<=8) a100_dense::sweep<8,4,2048><<<n/16,128,0,stream>>>(a,xs,b,ws,y,m,n,acc);
        else if (m<=16) a100_dense::sweep<16,4,2048><<<n/16,128,0,stream>>>(a,xs,b,ws,y,m,n,acc);
        else if (paired && n%32==0 && n!=32768) a100_dense::panel<<<n/32,128,0,stream>>>(a,xs,b,ws,y,m,n,acc);
        else a100_dense::sweep<32,4,2048><<<n/16,128,0,stream>>>(a,xs,b,ws,y,m,n,acc);
    }
    else if (m == 1) a100_dense::tiny<1>(stream,xq,xs,w,ws,y,n,k,acc);
    else if (m == 2) a100_dense::tiny<2>(stream,xq,xs,w,ws,y,n,k,acc);
    else if (m == 3) a100_dense::tiny<3>(stream,xq,xs,w,ws,y,n,k,acc);
    else if (m == 4) a100_dense::tiny<4>(stream,xq,xs,w,ws,y,n,k,acc);
    else if (k%64 || !paired)
        a100_dense::fixed<8,1,0><<<dim3(n/4,(m+7)/8),128,0,stream>>>(a,xs,b,ws,y,m,n,k,acc);
    else if (m<=32 && n==2048 && k==4096) {
        if (m<=8) a100_dense::sweep<8,16,4096><<<n/16,512,0,stream>>>(a,xs,b,ws,y,m,n,acc);
        else if (m<=16) a100_dense::sweep<16,16,4096><<<n/16,512,0,stream>>>(a,xs,b,ws,y,m,n,acc);
        else a100_dense::sweep<32,16,4096><<<n/16,512,0,stream>>>(a,xs,b,ws,y,m,n,acc);
    }
    else if (m>32 && elements>32768 && n>=256 && n<=65535*32 && k%128==0) {
        if (n<=2048 && elements<262144)
            a100_dense::tiled<32,32><<<dim3((m+31)/32,(n+31)/32),128,0,stream>>>(xq,xs,w,ws,y,m,n,k,acc);
        else if (m>64 && m<=96 && ((n>9216 && n<=16384) || n>=65536))
            a100_dense::tiled<96,64,128,2><<<dim3(1,(n+63)/64),128,0,stream>>>(xq,xs,w,ws,y,m,n,k,acc);
        else if (m<=64 || (m<=128 && n<=9216) || (n<=2048 && elements<=1048576)) {
            if (m%64==0 && n%64==0 && k>=256)
                a100_dense::tiled<64,64,128,3,true,true><<<dim3(m/64,n/64),128,0,stream>>>(xq,xs,w,ws,y,m,n,k,acc);
            else
                a100_dense::tiled<64,64><<<dim3((m+63)/64,(n+63)/64),128,0,stream>>>(xq,xs,w,ws,y,m,n,k,acc);
        }
        else if (m>=4096 && m%128==0 && n>=2048 && n%128==0 && k>=2048) {
            constexpr int bytes=2*(128+128)*128;
            auto rc=cudaFuncSetAttribute(a100_dense::tiled<128,128,128,2,true,true>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
            if (rc!=cudaSuccess) return rc;
            a100_dense::tiled<128,128,128,2,true,true><<<dim3(m/128,n/128),128,bytes,stream>>>(xq,xs,w,ws,y,m,n,k,acc);
        }
        else if (m>=512 && elements>=6*1024*1024 && m%128==0 && n%128==0)
            a100_dense::tiled<128,128,64,3,true,true><<<dim3(m/128,n/128),128,0,stream>>>(xq,xs,w,ws,y,m,n,k,acc);
        else if (n<=2048 && k>=2048 && elements>=4*1024*1024 && m%64==0 && n%128==0)
            a100_dense::tiled<64,128,64,4,true,true><<<dim3(m/64,n/128),128,0,stream>>>(xq,xs,w,ws,y,m,n,k,acc);
        else if (k==512 && m%64==0 && n%128==0)
            a100_dense::tiled<64,128,128,2,true,true,512><<<dim3(m/64,n/128),128,0,stream>>>(xq,xs,w,ws,y,m,n,k,acc);
        else if (m%64==0 && n%128==0)
            a100_dense::tiled<64,128,128,2,true,true><<<dim3(m/64,n/128),128,0,stream>>>(xq,xs,w,ws,y,m,n,k,acc);
        else
            a100_dense::tiled<64,128,128,2><<<dim3((m+63)/64,(n+127)/128),128,0,stream>>>(xq,xs,w,ws,y,m,n,k,acc);
    }
    else if ((n<=512 && m<=128) || (n<=2048 && (m<=32 || (m<=64 && k>=2048))))
        a100_dense::split<8><<<dim3(n/8,(m+15)/16),256,0,stream>>>(a,xs,b,ws,y,m,n,k/16,acc);
    else if (n<=16384 && m<32)
        a100_dense::split<4><<<dim3(n/8,(m+15)/16),128,0,stream>>>(a,xs,b,ws,y,m,n,k/16,acc);
    else if (m<=16 || n<64)
        a100_dense::split<1><<<dim3((n-1)/32+1,(m+15)/16),128,0,stream>>>(a,xs,b,ws,y,m,n,k/16,acc);
    else
        a100_dense::tiled<32,64,64,3,false><<<dim3((n-1)/64+1,(m+31)/32),128,0,stream>>>(xq,xs,w,ws,y,m,n,k,acc);
    return cudaGetLastError();
}

inline cudaError_t a100_linear(cudaStream_t stream, const float *x, const int8_t *w,
                               const float *ws, float *y, int m, int n, int k,
                               int8_t *xq, float *xs, int32_t *acc) {
    if (!w || !ws || !y || n <= 0 || n%8) return cudaErrorInvalidValue;
    cudaError_t rc = a100_quantize(stream,x,xq,xs,m,k);
    return rc == cudaSuccess ? a100_linear_q(stream,xq,xs,w,ws,y,m,n,k,acc) : rc;
}
