#pragma once
#include "block.cuh"
#include "target.cuh"
#ifdef PERENCE_HOPPER
#include "../../perence-h100/kernels/links.cuh"
#endif
#include <cuda_pipeline.h>
#include <stdexcept>
#include <type_traits>

namespace hc80 {

__device__ __forceinline__ BF gate(float x) {
    float v=x*.25f;
    return BF(v*sigmoid(v));
}

__device__ __forceinline__ unsigned pair(float x,float y) {
    auto p=__floats2bfloat162_rn(x,y);
    return *reinterpret_cast<unsigned*>(&p);
}

__device__ __forceinline__ uint4 vec(const BF *p) {
    return *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ uint4 vec(const float *p) {
    auto a=load4(p),b=load4(p+4);
    return {pair(a.x,a.y),pair(a.z,a.w),pair(b.x,b.y),pair(b.z,b.w)};
}

__device__ __forceinline__ void mma(float4 &d,uint4 a,unsigned x,unsigned y) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        :"+f"(d.x),"+f"(d.y),"+f"(d.z),"+f"(d.w)
        :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x),"r"(y));
}

template<int K,int W,bool Double=false,class T>
__device__ __forceinline__ float4 dot(const T *x,const BF *w,const T *extra=nullptr) {
    float4 d{};
    #pragma unroll
    for(int i=0;i<K/W/32;i++) {
        int q=32*i*W;
        auto a=vec(x+q),b=vec(w+q);
        uint4 c{};
        if constexpr(Double) c=vec(extra+q);
        mma(d,{a.x,c.x,a.y,c.y},b.x,b.y);
        mma(d,{a.z,c.z,a.w,c.w},b.z,b.w);
    }
    return d;
}

template<int W,bool Double=false>
__device__ __forceinline__ float4 reduce(float4 d,int lane,int warp) {
    __shared__ float2 lo[W][32];
    lo[warp][lane]={d.x,d.y};
    if constexpr(Double) {
        __shared__ float2 hi[W][32];
        hi[warp][lane]={d.z,d.w};
        __syncthreads();
        if(!warp) {
            #pragma unroll
            for(int i=1;i<W;i++) {
                d.z+=hi[i][lane].x;
                d.w+=hi[i][lane].y;
            }
        }
    } else __syncthreads();
    if(!warp) {
        #pragma unroll
        for(int i=1;i<W;i++){
            d.x+=lo[i][lane].x;
            d.y+=lo[i][lane].y;
        }
    }
    return d;
}

template<int K,int W,bool Double,class T>
__global__ void project(const T *__restrict__ x,const BF *__restrict__ w,float *__restrict__ y,int m,int n) {
    int warp=threadIdx.x/32,lane=threadIdx.x%32,group=lane/4;
    int k=warp*32+(lane%4)*8,j=blockIdx.y*(Double?16:8)+group,r=blockIdx.x*8;
    auto *a=x+min(j,m-1)*K+k;
    auto *b=w+(r+group)*K+k;
    auto *c=x+min(j+8,m-1)*K+k;
    auto d=reduce<W,Double>(dot<K,W,Double>(a,b,c),lane,warp);
    int col=r+2*(lane%4);
    if(!warp && j<m) *reinterpret_cast<float2*>(y+j*n+col)={d.x,d.y};
    if constexpr(Double) if(!warp && j+8<m) *reinterpret_cast<float2*>(y+(j+8)*n+col)={d.z,d.w};
}

template<int N,bool Down=false,class T,int Warps=Down?4:16>
__global__ __launch_bounds__(Warps*32) void panel(const T *__restrict__ x,const BF *__restrict__ w,
                                                     float *__restrict__ out,int m,int n,const BF *__restrict__ inject=nullptr) {
    constexpr int K=Down?8192:2048,H=Warps==16?1:2,W=N/8,P=H*N*8,warps=Warps;
    __shared__ float2 scratch[warps][P];
    int t=threadIdx.x,warp=t/32,lane=t%32,group=lane/4;
    int row=(Down?blockIdx.z:blockIdx.y)*16*H,col=blockIdx.x*N;
    int start=Down?blockIdx.y*512:0;
    x+=start;
    if(Down && col==256) {
        int k=warp*32+(lane%4)*8;
        #pragma unroll
        for(int i=0;i<H;i++) {
            int r=row+i*16+group;
            auto d=dot<512,4,true>(x+min(m-1,r)*K+k,inject+(group%4)*K+start+k,x+min(m-1,r+8)*K+k);
            scratch[warp][64*i+lane]={d.x,d.y};
            scratch[warp][64*i+lane+32]={d.z,d.w};
        }
    } else {
        auto *base=w+(col+group)*K+start;
        float4 d[H][W]={};
        #pragma unroll
        for(int g=0;g<(Down?512:K)/(32*warps);g++) {
            int k=(g*warps+warp)*32+(lane%4)*8;
            uint4 a[H],b[H];
            #pragma unroll
            for(int i=0;i<H;i++) {
                int r=row+i*16+group;
                a[i]=vec(x+(r<m?r:0)*K+k);
                b[i]=vec(x+(r+8<m?r+8:0)*K+k);
            }
            #pragma unroll
            for(int j=0;j<W;j++) {
                auto z=vec(base+j*8*K+k);
                #pragma unroll
                for(int i=0;i<H;i++) {
                    mma(d[i][j],{a[i].x,b[i].x,a[i].y,b[i].y},z.x,z.y);
                    mma(d[i][j],{a[i].z,b[i].z,a[i].w,b[i].w},z.z,z.w);
                }
            }
        }
        #pragma unroll
        for(int i=0;i<H;i++) {
            #pragma unroll
            for(int j=0;j<W;j++) {
                int q=64*(j*H+i)+lane;
                scratch[warp][q]={d[i][j].x,d[i][j].y};
                scratch[warp][q+32]={d[i][j].z,d[i][j].w};
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for(int u=0;u<P;u+=warps*32) {
        int pos=u+t,r=row+(pos/4)%(16*H),c=col+(pos/(64*H))*8+(pos%4)*2;
        if(pos<P && r<m && (!Down || c<264)) {
            auto v=scratch[0][pos];
            #pragma unroll
            for(int i=1;i<warps;i++) {
                auto p=scratch[i][pos];
                v.x+=p.x;v.y+=p.y;
            }
            int index=Down?(r*16+blockIdx.y)*264:r*n;
            *reinterpret_cast<float2*>(out+index+c)=v;
        }
    }
}

template<class T>
inline bool narrow(cudaStream_t s,const T *x,const BF *w,float *y,int m,int n) {
    if constexpr(std::is_same_v<T,BF>) {
        if(m<=32) {
            if(n!=640 || m<16) return false;
        } else if(m>1024 || m*n<=6144) return false;
        else if(n==8192) {
            panel<32,false,BF,8><<<dim3(256,(m+31)/32),256,0,s>>>(x,w,y,m,n);
            return true;
        } else if(n!=64 && n!=128 && n!=256 && n!=640 && n!=2048) return false;
    } else if(!((n==640 && m>=16 && m<=64) || (m>32 && (n==64 || n==128 || n==256) && m<=32768/n))) return false;
    int tiles=(m+15)/16;
    if(m<=32 || m*n<=16384) panel<16><<<dim3(n/16,tiles),512,0,s>>>(x,w,y,m,n);
    else panel<32><<<dim3(n/32,tiles),512,0,s>>>(x,w,y,m,n);
    return true;
}

template<int K,int W,class T>
inline void run(cudaStream_t s,const T *x,const BF *w,float *y,int m,int n) {
    if(m<=8) project<K,W,false><<<n/8,W*32,0,s>>>(x,w,y,m,n);
    else project<K,W,true><<<dim3(n/8,(m+15)/16),W*32,0,s>>>(x,w,y,m,n);
}

__device__ __forceinline__ void quantize_row(const float *x,int8_t *q,float *xs,BF *tap,int row) {
    int t=threadIdx.x;
    auto f=__ldcg(reinterpret_cast<const float4*>(x)+row*512+t);
    float peak=fmaxf(fmaxf(fabsf(f.x),fabsf(f.y)),fmaxf(fabsf(f.z),fabsf(f.w)));
    if(tap) *reinterpret_cast<uint2*>(tap+row*10240+4*t)={pair(f.x,f.y),pair(f.z,f.w)};
    unsigned bits=__reduce_max_sync(0xffffffff,__float_as_uint(fmaxf(peak,0.f)));
    __shared__ unsigned peaks[16];
    if(!(t%32)) peaks[t/32]=bits;
    __syncthreads();
    bits=__reduce_max_sync(0xffffffff,t%32<16?peaks[t%32]:0u);
    float scale=q4::dense::peak_scale(__uint_as_float(bits));
    if(!t) xs[row]=scale;
    float inv=__frcp_rn(scale);
#ifdef PERENCE_HOPPER
    reinterpret_cast<int*>(q)[row*512+t]=q4::dense::pack4(f,inv);
#else
    using q4::dense::quant_byte;
    reinterpret_cast<char4*>(q)[row*512+t]=make_char4(quant_byte(f.x,inv),quant_byte(f.y,inv),
                                                     quant_byte(f.z,inv),quant_byte(f.w,inv));
#endif
}

template<bool Double,int Width=1>
__global__ void side_quant(const BF *__restrict__ x,const BF *__restrict__ w,float *__restrict__ y,int m,int n,
                           const float *raw,int8_t *q,float *xs,BF *tap) {
#ifdef PERENCE_HOPPER
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    constexpr int K=2048,W=16;
    if(blockIdx.x>=n/(8*Width)) {
        int row=blockIdx.y*(Double?16:8)+blockIdx.x-n/(8*Width);
        if(row<m) quantize_row(raw,q,xs,tap,row);
        return;
    }
    int warp=threadIdx.x/32,lane=threadIdx.x%32,group=lane/4;
    int k=warp*32+(lane%4)*8,j=blockIdx.y*(Double?16:8)+group,r=blockIdx.x*(8*Width);
    auto *a=x+min(j,m-1)*K+k;
    auto *b=w+(r+group)*K+k;
    auto *c=x+min(j+8,m-1)*K+k;
    constexpr int rows=Double?16:8;
    __shared__ float2 scratch[W][rows*4*Width];
    #pragma unroll
    for(int i=0;i<Width;i++) {
        auto d=dot<K,W,Double>(a,b+8*K*i,c);
        scratch[warp][i*rows*4+lane]={d.x,d.y};
        if constexpr(Double) scratch[warp][i*rows*4+lane+32]={d.z,d.w};
    }
    __syncthreads();
    int t=threadIdx.x;
    int row=blockIdx.y*rows+(t/8)%rows;
    if(t>=rows*8*Width || row>=m) return;
    float v=reinterpret_cast<float*>(scratch[0])[t];
    #pragma unroll
    for(int i=1;i<W;i++) v+=reinterpret_cast<float*>(scratch[i])[t];
    y[row*n+r+(t/(rows*8))*8+t%8]=v;
}

inline bool combined_projection(int m,int width) {
#ifdef PERENCE_HOPPER
    return m<=128 || (m<=256 && width<=128) || (m<=512 && width==64);
#else
    return m<=32;
#endif
}

inline void project_quant(cudaStream_t s,const float *raw,const BF *packed,const BF *w,float *y,
                          int8_t *q,float *xs,BF *tap,int m,int n) {
    if(m<=8) side_quant<false><<<n/8+m,512,0,s>>>(packed,w,y,m,n,raw,q,xs,tap);
    else if(m>64 || (n==640 && m>=16)) side_quant<true,2><<<dim3(n/16+16,(m+15)/16),512,0,s>>>(packed,w,y,m,n,raw,q,xs,tap);
    else side_quant<true><<<dim3(n/8+(m<16?m:16),(m+15)/16),512,0,s>>>(packed,w,y,m,n,raw,q,xs,tap);
}

template<bool Add,bool Stats=false,int Groups=0,bool Packed=false>
__global__ void norm(float *__restrict__ x,const BF *__restrict__ w,float *__restrict__ out,
                     BF *__restrict__ rounded,const float *__restrict__ prev,const float *__restrict__ inj,
                     q4::experts::Reduction reduced={}) {
#ifdef PERENCE_HOPPER
    if constexpr(!Stats && Groups<=1) cudaTriggerProgrammaticLaunchCompletion();
#endif
    constexpr int count=Groups?Groups:1;
    int t=threadIdx.x,b=blockIdx.y,head=blockIdx.x*count;
    if constexpr(Groups==4) b=gridDim.y-1-b;
    __shared__ float sums[count][16];
    float4 rows[count],previous{};
    if constexpr(Groups!=0) previous=reduced.sum_at<Packed>(b,t,gridDim.y);
    else if constexpr(Add) previous=load4(prev+b*2048+4*t);
    #pragma unroll
    for(int j=0;j<count;j++) {
        int k=head+j,base=b*8192+k*2048+4*t;
        auto h=load4(x+base);
        if constexpr(Add) {
            h=accum(h,previous,2.f*sigmoid(.25f*inj[b*4+k]));
            auto dst=reinterpret_cast<float4*>(x+base);
            if constexpr(Groups==4) __stcs(dst,h);
            else *dst=h;
        }
        rows[j]=h;
        float total=warp_sum(dot4(h,h));
        if(!(t&31)) sums[j][t/32]=total;
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<count;j++) {
        int k=head+j,ch=k*2048+4*t,base=b*8192+ch;
        auto h=rows[j],weight=unpack4(w+ch);
        float v=sums[j][t%16];
        #pragma unroll
        for(int r=8;r>0;r/=2) v+=__shfl_xor_sync(0xffffffff,v,r);
        float inv;
        asm("rsqrt.approx.ftz.f32 %0,%1;" : "=f"(inv) : "f"(v/2048.f+1.e-6f));
        float4 z={h.x*inv*(1.f+weight.x),h.y*inv*(1.f+weight.y),
                  h.z*inv*(1.f+weight.z),h.w*inv*(1.f+weight.w)};
        if constexpr(Stats) {
            if(!t) out[b*4+k]=inv;
        } else *reinterpret_cast<float4*>(out+base)=z;
        auto dst=reinterpret_cast<uint2*>(rounded+base);
        uint2 bits={pair(z.x,z.y),pair(z.z,z.w)};
        if constexpr(Groups==4) __stcs(dst,bits);
        else *dst=bits;
    }
}

inline void apply_experts(cudaStream_t s,float *res,const BF *w,float *aux,BF *packed,
                          const float *inj,q4::experts::Reduction r,int m) {
    if(m<=20) norm<true,false,1><<<dim3(4,m),512,0,s>>>(res,w,aux,packed,nullptr,inj,r);
    else if(m<=32) norm<true,false,2><<<dim3(2,m),512,0,s>>>(res,w,aux,packed,nullptr,inj,r);
    else if(m<=48) norm<true,true,2><<<dim3(2,m),512,0,s>>>(res,w,aux,packed,nullptr,inj,r);
#ifndef PERENCE_HOPPER
    else if(r.packed.ids) norm<true,true,4,true><<<dim3(1,m),512,0,s>>>(res,w,aux,packed,nullptr,inj,r);
#endif
    else norm<true,true,4><<<dim3(1,m),512,0,s>>>(res,w,aux,packed,nullptr,inj,r);
}

template<bool Double>
__global__ void down(const BF *__restrict__ x,const BF *__restrict__ w,const BF *__restrict__ inject,
                     float *__restrict__ partial,int m) {
#ifdef PERENCE_HOPPER
    if constexpr(!Double) cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
#endif
    int warp=threadIdx.x/32,lane=threadIdx.x%32,group=lane/4;
    int row=8*blockIdx.x+group,col=blockIdx.y*512+warp*32+(lane%4)*8;
    int j=blockIdx.z*(Double?16:8)+group;
    auto *a=(row<256?w+row*8192:inject+(group%4)*8192)+col;
    auto *p=x+min(j,m-1)*8192+col;
    auto *q=x+min(j+8,m-1)*8192+col;
    auto d=reduce<4,Double>(dot<512,4,Double>(p,a,q),lane,warp);
    if(!warp && j<m) {
        int offset=(j*16+blockIdx.y)*264+8*blockIdx.x+2*(lane%4);
        *reinterpret_cast<float2*>(partial+offset)={d.x,d.y};
        if constexpr(Double) if(j+8<m) *reinterpret_cast<float2*>(partial+offset+8*16*264)={d.z,d.w};
    }
}

__device__ __forceinline__ float sum16(const float *p) {
    float v=0;
    #pragma unroll
    for(int i=0;i<16;i++) v+=p[i*264];
    return v;
}

__device__ __forceinline__ void finish_row(const float *partial,BF *low,float *inj) {
    int c=blockIdx.x*64+threadIdx.x,b=blockIdx.y;
    if(c>=260 || (c>=256 && !inj)) return;
    float v=sum16(partial+b*16*264+c);
    if(c<256) low[b*256+c]=gate(v);
    else inj[b*4+c-256]=v;
}

__global__ void finish(const float *partial,BF *low,float *inj) {
    finish_row(partial,low,inj);
}

#ifdef PERENCE_HOPPER
__global__ void join(const float *partial,BF *low,float *inj) {
    cudaGridDependencySynchronize();
    cudaTriggerProgrammaticLaunchCompletion();
    finish_row(partial,low,inj);
}
#endif

template<bool Double,bool Fuse=false,bool Packed=false>
__global__ void up(const float *__restrict__ normalized,const BF *__restrict__ low,const BF *__restrict__ w,
                   float *__restrict__ out,int m,BF *__restrict__ packed=nullptr,const float *partial=nullptr,float *inj=nullptr) {
    if constexpr(Fuse) m=1;
    int warp=threadIdx.x/32,lane=threadIdx.x%32,group=lane/4,strand=warp/2,part=warp%2;
    int k=part*32+(lane%4)*8,j=blockIdx.y*(Double?16:8)+group,r=8*blockIdx.x+2*(lane%4);
    int b=min(j,m-1),b2=min(j+8,m-1);
    const BF *input=low;
    if constexpr(Fuse) {
        __shared__ __align__(16) BF tile[256];
        int t=threadIdx.x;
        tile[t]=gate(sum16(partial+t));
        if(!blockIdx.x && t<4 && inj) inj[t]=sum16(partial+256+t);
        __syncthreads();
        input=tile;
    }
    const BF *weights=w+(strand*2048+blockIdx.x*8+group)*256+k;
    float4 d{};
#ifdef PERENCE_HOPPER
    if constexpr(!Double && !Fuse) {
        uint4 values[4];
        #pragma unroll
        for(int i=0;i<4;i++) values[i]=vec(weights+i*64);
        cudaGridDependencySynchronize();
        #pragma unroll
        for(int i=0;i<4;i++) {
            auto a=vec(input+b*256+k+i*64),v=values[i];
            mma(d,{a.x,0,a.y,0},v.x,v.y);
            mma(d,{a.z,0,a.w,0},v.z,v.w);
        }
    } else
#endif
    {
#ifdef PERENCE_HOPPER
        if constexpr(!Fuse) cudaGridDependencySynchronize();
#endif
        d=dot<256,2,Double>(input+b*256+k,weights,input+b2*256+k);
    }
    __shared__ float2 buf[Double?16:8][32];
    if(part) {
        buf[warp][lane]={d.x,d.y};
        if constexpr(Double) buf[warp+8][lane]={d.z,d.w};
    }
    __syncthreads();
    if(!part){
        #pragma unroll
        for(int i=0;i<(Double?2:1);i++){
            float2 v=*reinterpret_cast<const float2*>(normalized+(i?b2:b)*8192+strand*2048+r);
            float2 p=buf[warp+8*i+1][lane];
            float x=(i?d.z:d.x)+p.x,y=(i?d.w:d.y)+p.y;
            buf[warp+8*i][lane]={v.x*sigmoid(x),v.y*sigmoid(y)};
        }
    }
    __syncthreads();
    if(!warp) {
        #pragma unroll
        for(int t=0;t<(Double?2:1);t++){
            if(j+8*t>=m) continue;
            float2 x=buf[t*8][lane];
            #pragma unroll
            for(int i=1;i<4;i++){
                x.x+=buf[t*8+i*2][lane].x;
                x.y+=buf[t*8+i*2][lane].y;
            }
            int at=(j+8*t)*2048+r;
            *reinterpret_cast<float2*>(out+at)={x.x*.25f,x.y*.25f};
            if constexpr(Packed) *reinterpret_cast<unsigned*>(packed+at)=pair(x.x*.25f,x.y*.25f);
        }
    }
}

inline void tiled_down(cudaStream_t s,const BF *x,const BF *w,const BF *inject,float *buf,int m) {
#ifdef PERENCE_HOPPER
    hopper::project_links(s,x,w,inject,buf,m);
#else
    panel<32,true><<<dim3(inject?9:8,16,(m+31)/32),128,0,s>>>(x,w,buf,m,264,inject);
#endif
}

template<bool Double,bool Panel=false>
inline void apply(cudaStream_t s,const BF *down_w,const BF *up_w,const BF *inject,
                  float *aux,float *buf,float *inj,float *out,int m,BF *scratch) {
    constexpr int rows=Double?16:8;
    int tiles=(m+rows-1)/rows;
    if constexpr(Panel) tiled_down(s,scratch,down_w,inject,buf,m);
#ifdef PERENCE_HOPPER
    else if constexpr(!Double) {
        auto status=hopper::dependent(s,dim3(inject?33:32,16,tiles),128,0,down<Double>,scratch,down_w,inject,buf,m);
        if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    }
#endif
    else down<Double><<<dim3(inject?33:32,16,tiles),128,0,s>>>(scratch,down_w,inject,buf,m);
    if constexpr(!Double) {
        if(m==1) {
            up<false,true,true><<<256,256,0,s>>>(aux,nullptr,up_w,out,m,scratch+256*m,buf,inject?inj:nullptr);
            return;
        }
    }
#ifdef PERENCE_HOPPER
    auto status=hopper::dependent(s,dim3(inject?5:4,m),64,0,join,buf,scratch,inject?inj:nullptr);
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    status=hopper::dependent(s,dim3(256,tiles),256,0,up<Double,false,true>,aux,scratch,up_w,out,m,
                             scratch+256*m,static_cast<const float*>(nullptr),static_cast<float*>(nullptr));
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
#else
    finish<<<dim3(inject?5:4,m),64,0,s>>>(buf,scratch,inject?inj:nullptr);
    up<Double,false,true><<<dim3(256,tiles),256,0,s>>>(aux,scratch,up_w,out,m,scratch+256*m);
#endif
}

}

inline bool a100_mix(cudaStream_t s,float *res,const BF *w,const BF *down,const BF *up,
                     const BF *inject,float *aux,float *,float *buf,float *inj,float *out,int m,
                     BF *scratch,const float *previous=nullptr,q4::experts::Reduction reduced={}) {
    if(m<1 || m>32) return false;
    if(reduced.terms) hc80::apply_experts(s,res,w,aux,scratch,inj,reduced,m);
    else if(previous) hc80::norm<true><<<dim3(4,m),512,0,s>>>(res,w,aux,scratch,previous,inj);
    else hc80::norm<false><<<dim3(4,m),512,0,s>>>(res,w,aux,scratch,nullptr,nullptr);
    if(m<=8) hc80::apply<false>(s,down,up,inject,aux,buf,inj,out,m,scratch);
    else if(m<24) hc80::apply<true>(s,down,up,inject,aux,buf,inj,out,m,scratch);
    else hc80::apply<true,true>(s,down,up,inject,aux,buf,inj,out,m,scratch);
    return true;
}

inline bool a100_bf_packed(cudaStream_t s,const BF *x,const BF *w,float *y,int m,int n,int k) {
    if(m<1 || m>1024 || n<=0 || n%8) return false;
    if(m>32 && k==2048 && hc80::narrow(s,x,w,y,m,n)) return true;
    if(k==2048 && n>=8192) hc80::run<2048,8>(s,x,w,y,m,n);
    else if(k==2048) hc80::run<2048,16>(s,x,w,y,m,n);
    else if(k==6144) hc80::run<6144,16>(s,x,w,y,m,n);
    else if(k==10240) hc80::run<10240,16>(s,x,w,y,m,n);
    else return false;
    return true;
}

inline bool a100_bf_small(cudaStream_t s,const float *x,const BF *w,float *y,int m,int n,int k,BF *scratch) {
    if(k==2048 && hc80::narrow(s,x,w,y,m,n)) return true;
    if(m<1 || m>32 || n<=0 || n%8 || (k!=2048 && k!=6144 && k!=10240)) return false;
    if(n<=2560 && k==2048) {
        hc80::run<2048,16>(s,x,w,y,m,n);
        return true;
    }
    to_bf16<<<m*k/1024,256,0,s>>>(x,scratch,m*k);
    return a100_bf_packed(s,scratch,w,y,m,n,k);
}

namespace hc80 {

__device__ __forceinline__ uint4 shared16(const BF *x) {
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(x));
    uint4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                 :"=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w):"r"(addr));
    return v;
}

__device__ __forceinline__ int row_offset(int row,int col) {
    return row*32+(col^((row&6)*4));
}

template<int T,bool Split>
__device__ __forceinline__ void load_rows(BF *tile,const BF *low,const BF *up,int m,int k) {
    constexpr int rows=Split?T/4:T/2;
    int t=threadIdx.x/4,y=(threadIdx.x%4)*8;
    #pragma unroll
    for(int i=0;i<128;i+=T/4) {
        int r=i+t,offset=row_offset(r,y);
        if(i<rows) {
            int token=blockIdx.y*rows+r;
            if(token>=m) token=Split?token%32:token-128;
            __pipeline_memcpy_async(tile+offset,low+token*256+k+y,16);
        }
        int c=(r/32)*2048+blockIdx.x*32+(r&17)+((r&6)<<1)+((r&8)>>2);
        __pipeline_memcpy_async(tile+rows*32+offset,up+c*256+k+y,16);
    }
}

template<int T,bool Split>
__global__ __launch_bounds__(T,512/T) void mix_rows(const float *__restrict__ x,const BF *__restrict__ low,
                                                    const BF *__restrict__ up,float *__restrict__ out,int m,
                                                    const BF *__restrict__ weight,const float *__restrict__ stats,
                                                    BF *__restrict__ packed) {
    constexpr int rows=Split?T/4:T/2;
    static_assert(T==256 || (Split && T==128));
    __shared__ __align__(16) BF tile[3][(rows+128)*32];
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int row=blockIdx.y*rows+(warp/2)*16,col=blockIdx.x*32+(warp%2)*16+4*(lane%4);
    float4 d[2][4][2]={};
    #pragma unroll
    for(int i=0;i<2;i++) {
        load_rows<T,Split>(tile[i],low,up,m,32*i);
        __pipeline_commit();
    }
    #pragma unroll
    for(int t=0;t<8;t++) {
        __pipeline_wait_prior(1);
        __syncthreads();
        const BF *base=tile[t%3];
        if constexpr(Split) {
            int z=8*(lane%4);
            auto a=vec(base+row_offset((warp/2)*16+lane/4,z));
            auto b=vec(base+row_offset((warp/2)*16+lane/4+8,z));
            #pragma unroll
            for(int i=0;i<4;i++) {
                #pragma unroll
                for(int g=0;g<2;g++) {
                    auto w=vec(base+row_offset(rows+32*i+16*(warp%2)+8*g+lane/4,z));
                    auto &f=d[t&1][i][g];
                    mma(f,{a.x,b.x,a.y,b.y},w.x,w.y);
                    mma(f,{a.z,b.z,a.w,b.w},w.z,w.w);
                }
                if(i==T/128-1) {
                    if(t<6) load_rows<T,Split>(tile[(t+2)%3],low,up,m,(t+2)*32);
                    __pipeline_commit();
                }
            }
        } else {
            #pragma unroll
            for(int h=0;h<32;h+=16) {
                uint4 a[2];
                #pragma unroll
                for(int j=0;j<2;j++)
                    a[j]=shared16(base+row_offset((warp/2)*16+j*64+lane%16,h+(lane/16)*8));
                #pragma unroll
                for(int i=0;i<4;i++) {
                    int r=rows+32*i+16*(warp%2)+8*(lane/16)+lane%8;
                    auto b=shared16(base+row_offset(r,h+8*((lane/8)%2)));
                    #pragma unroll
                    for(int j=0;j<2;j++) {
                        mma(d[j][i][0],a[j],b.x,b.y);
                        mma(d[j][i][1],a[j],b.z,b.w);
                    }
                }
                if(!h) {
                    if(t<6) load_rows<T,Split>(tile[(t+2)%3],low,up,m,(t+2)*32);
                    __pipeline_commit();
                }
            }
        }
    }
    float4 scales[4];
    #pragma unroll
    for(int i=0;i<4;i++) scales[i]=unpack4(weight+i*2048+col);
    #pragma unroll
    for(int part=0;part<(Split?2:4);part++) {
        int p=part/2,j=part%2;
        int r=row+lane/4+j*8+p*64,token=r<m?r:(Split?r%32:r-128);
        auto inv=load4(stats+4*token);
        float4 result{};
        #pragma unroll
        for(int i=0;i<4;i++) {
            auto a=load4(x+token*8192+i*2048+col),w=scales[i];
            float s=i==0?inv.x:i==1?inv.y:i==2?inv.z:inv.w;
            auto f=d[p][i][0],e=d[p][i][1];
            if constexpr(Split) {
                auto g=d[1][i][0],h=d[1][i][1];
                result.x+=__fmul_rn(a.x*s*(1.f+w.x),sigmoid(j?f.z+g.z:f.x+g.x));
                result.y+=__fmul_rn(a.y*s*(1.f+w.y),sigmoid(j?f.w+g.w:f.y+g.y));
                result.z+=__fmul_rn(a.z*s*(1.f+w.z),sigmoid(j?e.z+h.z:e.x+h.x));
                result.w+=__fmul_rn(a.w*s*(1.f+w.w),sigmoid(j?e.w+h.w:e.y+h.y));
            } else {
                result.x=fmaf(a.x*s*(1.f+w.x),sigmoid(j?f.z:f.x),result.x);
                result.y=fmaf(a.y*s*(1.f+w.y),sigmoid(j?f.w:f.y),result.y);
                result.z=fmaf(a.z*s*(1.f+w.z),sigmoid(j?e.z:e.x),result.z);
                result.w=fmaf(a.w*s*(1.f+w.w),sigmoid(j?e.w:e.y),result.w);
            }
        }
        if(r<m) {
            auto v=scaled(result,.25f);
            auto *dst=reinterpret_cast<float4*>(out+r*2048+col);
#ifdef PERENCE_HOPPER
            if constexpr(!Split) __stcs(dst,v);
            else
#endif
                *dst=v;
            *reinterpret_cast<uint2*>(packed+r*2048+col)={pair(v.x,v.y),pair(v.z,v.w)};
        }
    }
}

template<int T,bool Split>
inline void prompt_up(cudaStream_t s,const float *res,BF *low,const BF *up,float *out,int m,
                      const BF *norm,const float *stats) {
    constexpr int rows=Split?T/4:T/2;
    mix_rows<T,Split><<<dim3(64,(m+rows-1)/rows),T,0,s>>>(res,low,up,out,m,norm,stats,low+256*m);
}

__global__ void activate(const float *scores,BF *y,float *inj,int stride) {
    int i=blockIdx.x,t=threadIdx.x;
    auto p=scores+i*stride;
    if(inj && t<4) inj[4*i+t]=p[t];
    y[i*256+t]=gate(p[t+(stride>256?5:0)]);
}

inline int compression_parts(int m) {
    if(m>1792 && m<=2304) return 4;
    if(m>3072 && m<=4608) return 2;
    return m>=7424 && m<=8192;
}

#if !defined(PERENCE_HOPPER) || defined(PERENCE_REFERENCE)
constexpr int compression_scratch=3*352*64*sizeof(BF);

__device__ __forceinline__ int compression_offset(int row,int col) {
    return row*64+(col^((row&7)*8));
}

__global__ __launch_bounds__(256) void compress_rows(const BF *__restrict__ x,const BF *__restrict__ w,
                                                    float *__restrict__ partial,BF *__restrict__ low,
                                                    float *__restrict__ inj,int m,int tiles) {
    extern __shared__ __align__(16) unsigned char scratch[];
    constexpr int size=352*64;
    auto tile=reinterpret_cast<BF*>(scratch);
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int row=blockIdx.y*256,col=blockIdx.x*96;
    int q=threadIdx.x/8,y=(threadIdx.x%8)*8;
    int offset=compression_offset(q,y),start=blockIdx.z*tiles*64+y;
    const BF *source[11];
    #pragma unroll
    for(int i=0;i<11;i++) {
        if(i<8) {
            int r=row+q+i*32;
            if(r>=m) r-=256;
            source[i]=x+r*8192+start;
        } else {
            int c=col+q+32*(i-8);
            source[i]=w+(c<256?c+5:c-256)*8192+start;
        }
    }
    float4 d[4][3][2]={};
    #pragma unroll
    for(int k=0;k<2;k++) {
        #pragma unroll
        for(int i=0;i<11;i++) __pipeline_memcpy_async(tile+k*size+offset+i*2048,source[i]+64*k,16);
        __pipeline_commit();
    }
    #pragma unroll 1
    for(int t=0;t<tiles;t+=3) {
        #pragma unroll
        for(int j=0;j<3;j++) {
            if(t+j>=tiles) break;
            __pipeline_wait_prior(1);
            __syncthreads();
            auto base=tile+j*size;
            int next=t+j+2;
            #pragma unroll
            for(int h=0;h<4;h++) {
                if(next<tiles) {
                    #pragma unroll
                    for(int i=0;i<11;i++) {
                        if((i/3+1)%4==h)
                            __pipeline_memcpy_async(tile+((j+2)%3)*size+offset+i*2048,source[i]+next*64,16);
                    }
                }
                if(h==3) __pipeline_commit();
                uint4 a[4];
                #pragma unroll
                for(int i=0;i<4;i++)
                    a[i]=shared16(base+compression_offset((warp/2)*64+i*16+lane%16,h*16+(lane/16)*8));
                #pragma unroll
                for(int g=0;g<3;g++) {
                    int r=256+(warp%2)*48+16*g+8*(lane/16)+lane%8;
                    auto b=shared16(base+compression_offset(r,h*16+8*((lane/8)%2)));
                    #pragma unroll
                    for(int i=0;i<4;i++) {
                        mma(d[i][g][0],a[i],b.x,b.y);
                        mma(d[i][g][1],a[i],b.z,b.w);
                    }
                }
            }
        }
    }
    #pragma unroll
    for(int i=0;i<4;i++) {
        int r=row+(warp/2)*64+i*16+lane/4;
        #pragma unroll
        for(int g=0;g<6;g++) {
            int c=col+(warp%2)*48+8*g+(lane%4)*2;
            if(c>=260 || r>=m) continue;
            auto f=d[i][g/2][g%2];
            if(gridDim.z>1) {
                auto dst=partial+(r*gridDim.z+blockIdx.z)*264+c;
                *reinterpret_cast<float2*>(dst)={f.x,f.y};
                if(r+8<m) *reinterpret_cast<float2*>(dst+8*gridDim.z*264)={f.z,f.w};
            } else if(c<256) {
                auto dst=reinterpret_cast<__nv_bfloat162*>(low+r*256+c);
                dst[0]=__halves2bfloat162(gate(f.x),gate(f.y));
                if(r+8<m) dst[1024]=__halves2bfloat162(gate(f.z),gate(f.w));
            } else {
                *reinterpret_cast<float2*>(inj+r*4+c-256)={f.x,f.y};
                if(r+8<m) *reinterpret_cast<float2*>(inj+(r+8)*4+c-256)={f.z,f.w};
            }
        }
    }
}
#endif

__global__ void sum_scores(const float *x,BF *low,float *inj,int parts) {
    int r=blockIdx.x,c=threadIdx.x;
    auto a=x+r*264*parts;
    float v=a[c];
    for(int i=1;i<parts;i++) v+=a[i*264+c];
    low[r*256+c]=gate(v);
    if(c<4) {
        v=a[c+256];
        for(int i=1;i<parts;i++) v+=a[i*264+c+256];
        inj[r*4+c]=v;
    }
}

inline bool contiguous(const BF *down,const BF *inject,const BF *up) {
    return inject && inject+5*8192==down && down+256*8192==up;
}

template<class D>
inline void compress(D &d,const BF *down,const BF *inject,const BF *up,float *scores,float *inj,int m) {
    if(contiguous(down,inject,up)) {
        d.gemm_bf(d.bf_input,inject,scores,m,264,8192);
        activate<<<m,256,0,d.stream>>>(scores,d.bf_input,inj,264);
    } else {
        d.gemm_bf(d.bf_input,down,scores,m,256,8192);
        if(inject) d.gemm_bf(d.bf_input,inject,inj,m,4,8192);
        activate<<<m,256,0,d.stream>>>(scores,d.bf_input,nullptr,256);
    }
}

}

#ifdef PERENCE_HOPPER
#include "../../perence-h100/kernels/compress.cuh"
#endif

template<class D>
inline void a100_mix_prompt(D &d,float *res,const BF *norm,const BF *down,const BF *up,const BF *inject,
                            float *aux,float *,float *buf,float *inj,float *out,int m,const float *previous,
                            q4::experts::Reduction reduced={}) {
    int parts=hc80::contiguous(down,inject,up)?hc80::compression_parts(m):0;
    auto normalized=d.bf_input+(parts?m*256:0);
    if(reduced.terms) hc80::apply_experts(d.stream,res,norm,aux,normalized,inj,reduced,m);
    else if(previous) hc80::norm<true,true><<<dim3(4,m),512,0,d.stream>>>(res,norm,aux,normalized,previous,inj);
    else hc80::norm<false,true><<<dim3(4,m),512,0,d.stream>>>(res,norm,aux,normalized,nullptr,nullptr);
    if(m<=1024) {
        hc80::tiled_down(d.stream,d.bf_input,down,inject,buf,m);
        hc80::finish<<<dim3(inject?5:4,m),64,0,d.stream>>>(buf,d.bf_input,inject?inj:nullptr);
    } else if(parts) {
#ifdef PERENCE_HOPPER
        auto status=hopper::launch_compress(d.stream,normalized,down,inject,buf,d.bf_input,inj,m,parts);
        if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
#else
        static const auto setup=cudaFuncSetAttribute(hc80::compress_rows,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                     hc80::compression_scratch);
        if(setup!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(setup));
        hc80::compress_rows<<<dim3(3,(m+255)/256,parts),256,hc80::compression_scratch,d.stream>>>(
            normalized,inject,buf,d.bf_input,inj,m,128/parts);
#endif
        if(parts>1) hc80::sum_scores<<<m,256,0,d.stream>>>(buf,d.bf_input,inj,parts);
    } else hc80::compress(d,down,inject,up,buf,inj,m);
    if(m<=128) hc80::prompt_up<128,true>(d.stream,res,d.bf_input,up,out,m,norm,aux);
    else if(m<=1024) hc80::prompt_up<256,true>(d.stream,res,d.bf_input,up,out,m,norm,aux);
    else hc80::prompt_up<256,false>(d.stream,res,d.bf_input,up,out,m,norm,aux);
}

template<class D>
inline void a100_project(D &d,const float *x,const BF *w,float *y,int m,int n) {
    if(m<4) {
        d.gemm(x,w,y,m,n,2048);
        return;
    }
    auto *packed=d.bf_input+256*m;
    if(hc80::narrow(d.stream,packed,w,y,m,n)) return;
    if(m<=1024) hc80::run<2048,16>(d.stream,packed,w,y,m,n);
    else d.gemm_bf(packed,w,y,m,n,2048);
}
