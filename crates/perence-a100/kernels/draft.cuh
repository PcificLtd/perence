#pragma once
#include "block.cuh"
#include "attention.cuh"
#include "target.cuh"
#include "hyper.cuh"
#include <algorithm>
#include <climits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace draft80 {

constexpr int vocabulary = 248320;
constexpr int unary_count = 32;
constexpr int partitions = (vocabulary+2047)/2048;
constexpr size_t kv_plane = 2048*256;
constexpr size_t slot_size = 10*kv_plane;
static_assert(vocabulary%128==0);
static_assert(7*vocabulary>=32*128*130);
static_assert(8*12288>=32*5*512);

struct Pointers { const BF *p[5]; };

__device__ __forceinline__ float rounded(float x) {
    return float(__float2bfloat16_rn(x));
}

template<bool Input>
__global__ void entry(const float *__restrict__ x,const BF *__restrict__ weight,
                      BF *__restrict__ out,BF *__restrict__ residual,
                      const Row *__restrict__ rows,const BF *__restrict__ embed,
                      float2 *__restrict__ phase,int count) {
    if(Input ? threadIdx.x<64 : blockIdx.x>=count) {
        int token=Input?blockIdx.x:(blockIdx.x-count)*4+threadIdx.x/64;
        if(token>=count) return;
        int j=threadIdx.x%64,i=blockIdx.y*count+token;
        int pos=Input?rows[blockIdx.y].pos+token:rows[i].pos;
        constexpr double tau=6.283185307179586476925286766559;
        double a=double(pos)*exp2((-23.253496664211536/64.)*j);
        float angle=float(fma(-nearbyint(a*(1./tau)),tau,a));
        float s,c;
        __sincosf(angle,&s,&c);
        phase[i*64+j]={c,s};
        if constexpr(!Input) return;
    }
    const int r=blockIdx.x+blockIdx.y*count;
    __shared__ float scratch[8];
    float values[8], square=0;
    #pragma unroll
    for(int i=0;i<8;++i) {
        int j=threadIdx.x+i*256,at=r*2048+j;
        float z;
        if constexpr(Input) {
            int id=blockIdx.x ? 248077 : rows[blockIdx.y].token;
            z=float(embed[size_t(id)*2048+j]);
            residual[at]=z;
        } else z=rounded(x[at]);
        values[i]=z;
        square=fmaf(z,z,square);
    }
    float inv=rsqrtf(block_total(square,scratch)*(1.f/2048.f)+1.e-6f);
    #pragma unroll
    for(int i=0;i<8;++i) {
        int j=threadIdx.x+i*256;
        out[r*2048+j]=values[i]*inv*float(weight[j]);
    }
}

__device__ __forceinline__ float2 bf2(float x,float y) {
    return __bfloat1622float2(__floats2bfloat162_rn(x,y));
}

__device__ __forceinline__ float2 pair_at(const BF *p) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
}

template<int Threads,class Out>
__global__ void post_pair(const float *__restrict__ src,const BF *__restrict__ norm,
                          BF *__restrict__ res,const float *__restrict__ c,
                          const BF *__restrict__ w,Out *__restrict__ y,int length) {
    constexpr bool Tail=std::is_same_v<Out,float>;
    __shared__ float scratch[Threads/32];
    __shared__ __align__(8) float packed[2048];
    int t=threadIdx.x,row=blockIdx.y*gridDim.x+blockIdx.x;
    int r=Tail?blockIdx.y*length+blockIdx.x+1:row;
    bool previous=Tail || blockIdx.x;
    auto *x=src+r*2048+2*t;
    auto *p=src+(r-int(previous))*2048+2*t;
    c+=r*512+256+unsigned(t)/8;
    w+=4096+2*t;
    res+=r*2048+2*t;
    norm+=2*t;
    y+=row*2048+2*t;
    constexpr int parts=1024/Threads;
    float2 values[parts];
    #pragma unroll
    for(int i=0;i<parts;i++) {
        int j=i*2*Threads;
        auto z=bf2(x[j],x[j+1]);
        auto u=bf2(p[j],p[j+1]);
        auto b=bf2(c[j/16],c[j/16+128]);
        auto w0=pair_at(w+j),w1=pair_at(w+j+2048);
        auto a=pair_at(res+j);
        float q=(w0.x+b.x)*z.x, v=(w0.y+b.x)*z.y;
        float s=fmaf(w1.x+b.y,u.x,q),h=fmaf(w1.y+b.y,u.y,v);
        auto b2=bf2(previous?s:q,previous?h:v);
        values[i]={b2.x+a.x,b2.y+a.y};
        if constexpr(!Tail) *reinterpret_cast<unsigned*>(res+j)=hc80::pair(values[i].x,values[i].y);
        *reinterpret_cast<float2*>(packed+j+2*t)=values[i];
    }
    __syncthreads();
    float square=0;
    if(t<256) {
        #pragma unroll
        for(int i=0;i<8;i++) {
            float a=packed[t+256*i];
            square=fmaf(a,a,square);
        }
    }
    float inv=rsqrtf(block_total(square,scratch)*(1.f/2048.f)+1.e-6f);
    #pragma unroll
    for(int i=0;i<parts;i++) {
        int j=i*2*Threads;
        auto a=pair_at(norm+j);
        float q=values[i].x*inv*a.x,v=values[i].y*inv*a.y;
        if constexpr(Tail) *reinterpret_cast<float2*>(y+j)=bf2(q,v);
        else *reinterpret_cast<unsigned*>(y+j)=hc80::pair(q,v);
    }
}

template<class Out>
inline void post_norm(cudaStream_t s,dim3 grid,const float *x,const BF *norm,BF *res,
                      const float *coeff,const BF *kernel,Out *out,int steps=0) {
    int length=grid.x;
    if constexpr(std::is_same_v<Out,float>) grid.x=steps?steps:length-1;
    if(grid.x*grid.y>256) post_pair<256><<<grid,256,0,s>>>(x,norm,res,coeff,kernel,out,length);
    else post_pair<512><<<grid,512,0,s>>>(x,norm,res,coeff,kernel,out,length);
}

__device__ __forceinline__ void pack4(BF *p,float4 v) {
    auto *t=reinterpret_cast<__nv_bfloat162 *>(p);
    t[0]=__floats2bfloat162_rn(v.x,v.y);
    t[1]=__floats2bfloat162_rn(v.z,v.w);
}

__device__ __forceinline__ void convolve4(const BF *x,const BF *kernel,BF *y,float2 c,bool previous) {
    auto w0=unpack4(kernel),w1=unpack4(kernel+2048);
    auto a=unpack4(x);
    float4 val={(w0.x+c.x)*a.x,(w0.y+c.x)*a.y,(w0.z+c.x)*a.z,(w0.w+c.x)*a.w};
    if(previous) {
        auto b=unpack4(x-2048);
        val={fmaf(w1.x+c.y,b.x,val.x),fmaf(w1.y+c.y,b.y,val.y),
             fmaf(w1.z+c.y,b.z,val.z),fmaf(w1.w+c.y,b.w,val.w)};
    }
    pack4(y,val);
}

__global__ void convolve(const BF *__restrict__ x,const float *__restrict__ coeff,
                         const BF *__restrict__ kernel,BF *__restrict__ out) {
    int j=(blockIdx.x*128+threadIdx.x)*4,r=blockIdx.y+blockIdx.z*gridDim.y;
    int base=r*512+j/16,at=r*2048+j;
    float2 c=bf2(coeff[base],coeff[base+128]);
    convolve4(x+at,kernel+j,out+at,c,blockIdx.y!=0);
}

template<bool Ingest>
__global__ void rotate(const Row *rows,const float2 *phase,const float *input,
                       const BF *qn,const __grid_constant__ Pointers kn,
                       BF *dest,int count,int layer) {
    constexpr int heads=Ingest?2:18;
    int p=blockIdx.x*4+threadIdx.x/32, lane=threadIdx.x%32;
    int r=p/heads, h=p%heads;
    if (r>=count) return;
    int j=lane*4, index=r*(Ingest?512:2560)+h*128+j;
    if constexpr (Ingest) {
        layer+=blockIdx.y;
        index+=blockIdx.y*count*512;
    }
    float4 x=load4(input+index);
    x={rounded(x.x),rounded(x.y),rounded(x.z),rounded(x.w)};
    float inv=rsqrtf(warp_sum(dot4(x,x))*(1.f/128.f)+1.e-6f);
    float4 w=unpack4((!Ingest && h<16?qn:kn.p[layer])+j);
    float y[4]={x.x*inv*w.x,x.y*inv*w.y,x.z*inv*w.z,x.w*inv*w.w};
    #pragma unroll
    for (int i=0;i<4;++i) {
        float2 a=phase[r*64+(j%64)+i];
        float other=__shfl_xor_sync(0xffffffffu,y[i],16);
        y[i]=fmaf(y[i],a.x,(lane>=16?other:-other)*a.y);
    }
    float4 rot={y[0],y[1],y[2],y[3]};
    if constexpr (Ingest) {
        const Row meta=rows[r];
        BF *target=dest+size_t(meta.slot)*slot_size+layer*2*kv_plane+(meta.pos&2047)*256+h*128+j;
        pack4(target,rot);
        pack4(target+kv_plane,load4(input+index+256));
    } else {
        pack4(dest+index,rot);
        if (h>=16) pack4(dest+index+256,load4(input+index+256));
    }
}

inline size_t attention_space(int batch) {
    return size_t(std::max({32,std::min(64,batch*8),batch*2}))*128*130;
}

template<int Warps,bool History=false>
__device__ __forceinline__ void stage(BF *dst,const BF *past,const BF *fresh,int begin,int prefix,int last) {
    int offset=threadIdx.x%16,row=threadIdx.x/16;
    #pragma unroll
    for(int j=0;j<16;j+=2*Warps) {
        int index=row+j,pos=History?begin+index:min(begin+index,last);
        bool old=History || pos<prefix;
        const BF *k=old?past+(pos&2047)*256:fresh+(pos-prefix)*2560;
        BF *target=dst+index*256+((index%8)^offset)*8;
        __pipeline_memcpy_async(target,k+offset*8,16);
        __pipeline_memcpy_async(target+128,k+(old?kv_plane:256)+offset*8,16);
    }
    __pipeline_commit();
}

template<int Warps>
__global__ void attend(const Row *__restrict__ anchors,const BF *__restrict__ qkv,const BF *__restrict__ ring,
                       int layer,float *__restrict__ partial,int block) {
    __shared__ __align__(16) BF tile[2][16*256];
    int batch=blockIdx.z,kv=blockIdx.x%2,split=blockIdx.y;
    int lane=threadIdx.x%32,g=lane/4,t=lane%4;
    int token=(blockIdx.x/2)*Warps+threadIdx.x/32;
    Row meta=anchors[batch];
    int prefix=meta.pos,position=prefix+min(token,block-1);
    int parts=min(int(gridDim.y),1+prefix/32);
    if(split>=parts) return;
    int begin=max(0,prefix-2047)+16*split,last=prefix+block-1;
    const BF *past=ring+size_t(meta.slot)*slot_size+layer*2*kv_plane+kv*128;
    const BF *base=qkv+batch*block*2560;
    const BF *fresh=base+2048+kv*128;
    const BF *q=base+min(token,block-1)*2560+(kv*8+g)*128+t*2;
    stage<Warps>(tile[0],past,fresh,begin,prefix,last);
    uint2 query[8];
    float4 result[8]={};
    #pragma unroll
    for(int j=0;j<8;j++){
        query[j].x=*reinterpret_cast<const unsigned*>(q+j*16);
        query[j].y=*reinterpret_cast<const unsigned*>(q+j*16+8);
    }
    float z0=0.f,z1=0.f,p0=-CUDART_INF_F,p1=-CUDART_INF_F;
    int step=16*parts;
    for(int i=begin,turn=0;i<=last;i+=step,turn^=1){
        __pipeline_wait_prior(0);
        __syncthreads();
        if(i+step+16<=prefix) stage<Warps,true>(tile[turn^1],past,fresh,i+step,prefix,last);
        else if(i+step<=last) stage<Warps>(tile[turn^1],past,fresh,i+step,prefix,last);
        float4 score{};
        #pragma unroll
        for(int j=0;j<8;j++){
            uint4 k=sparse80::load16<false>(tile[turn],j);
            sparse80::mma(score,k,query[j].x,query[j].y);
        }
        score=scaled(score,.08838834764831845f);
        if(unsigned(position-i-g)>=2048) score.x=score.y=-CUDART_INF_F;
        if(unsigned(position-i-g-8)>=2048) score.z=score.w=-CUDART_INF_F;
        float m0=fmaxf(p0,fmaxf(score.x,score.z));
        float m1=fmaxf(p1,fmaxf(score.y,score.w));
        #pragma unroll
        for(int d=16;d>=4;d/=2){
            m0=fmaxf(m0,__shfl_xor_sync(0xffffffffu,m0,d));
            m1=fmaxf(m1,__shfl_xor_sync(0xffffffffu,m1,d));
        }
        float f0=__expf(p0-m0),f1=__expf(p1-m1);
        float a=__expf(score.x-m0),b=__expf(score.y-m1);
        float c=__expf(score.z-m0),d=__expf(score.w-m1);
        z0=fmaf(z0,f0,a+c);
        z1=fmaf(z1,f1,b+d);
        p0=m0;
        p1=m1;
        uint2 lo=sparse80::packed(a,b),hi=sparse80::packed(c,d);
        uint4 weights={sparse80::transpose8(lo.x),sparse80::transpose8(hi.x),
                       sparse80::transpose8(lo.y),sparse80::transpose8(hi.y)};
        #pragma unroll
        for(int j=0;j<8;j++){
            uint4 v=sparse80::load16<true>(tile[turn]+128,j);
            auto &o=result[j];
            o.x*=f0;
            o.y*=f1;
            o.z*=f0;
            o.w*=f1;
            sparse80::mma(o,v,weights.x,weights.y);
            sparse80::mma(o,v,weights.z,weights.w);
        }
    }
    if(token>=block) return;
    #pragma unroll
    for(int d=16;d>=4;d/=2){
        z0+=__shfl_xor_sync(0xffffffffu,z0,d);
        z1+=__shfl_xor_sync(0xffffffffu,z1,d);
    }
    int head=(batch*block+token)*16+kv*8+2*t;
    int stride=gridDim.y*128;
    float *dst=partial+head*stride+split*128;
    if(g==0){
        auto *states=reinterpret_cast<float2*>(partial+gridDim.z*block*16*stride);
        states[head*gridDim.y+split]={p0,z0};
        states[(head+1)*gridDim.y+split]={p1,z1};
    }
    #pragma unroll
    for(int j=0;j<8;j++) {
        float4 v=result[j];
        int k=j*16+g;
        dst[k]=v.x;
        dst[k+8]=v.z;
        dst[k+stride]=v.y;
        dst[k+stride+8]=v.w;
    }
}

__global__ void combine(const Row *anchors,const float *partial,BF *out,int capacity,int block) {
    int head=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    int parts=min(capacity,1+anchors[head/(16*block)].pos/32);
    const float *src=partial+head*capacity*128;
    auto *states=reinterpret_cast<const float2*>(partial+gridDim.x*4*capacity*128);
    float2 state=lane<parts?states[head*capacity+lane]:make_float2(-CUDART_INF_F,0.f);
    float peak=state.x;
    #pragma unroll
    for (int j=16;j>0;j/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,j));
    float a=__expf(state.x-peak);
    float denom=warp_sum(a*state.y);
    float4 v={};
    #pragma unroll 8
    for (int i=0;i<parts;++i) v=accum(v,load4(src+i*128+lane*4),__shfl_sync(0xffffffffu,a,i));
    pack4(out+head*128+lane*4,scaled(v,1.f/denom));
}

template<int Warps>
inline void attention_group(cudaStream_t s,const Row *anchors,const BF *qkv,const BF *ring,
                            int layer,BF *out,float *partial,int batch,int block,int capacity) {
    dim3 grid(2*((block+Warps-1)/Warps),capacity,batch);
    attend<Warps><<<grid,Warps*32,0,s>>>(anchors,qkv,ring,layer,partial,block);
    combine<<<batch*block*4,128,0,s>>>(anchors,partial,out,capacity,block);
}

inline void attention(cudaStream_t s,const Row *anchors,const BF *qkv,const BF *ring,
                      int layer,BF *out,float *partial,int batch,int block=8) {
    int capacity=batch<8?std::max(8,32/batch):std::max(2,64/batch);
    if(batch==1 && block<=4) attention_group<2>(s,anchors,qkv,ring,layer,out,partial,batch,block,capacity);
    else attention_group<4>(s,anchors,qkv,ring,layer,out,partial,batch,block,capacity);
}

template<bool Double>
__global__ void map_kv(const BF *__restrict__ x,const __grid_constant__ Pointers weights,float *__restrict__ y,int m) {
    int warp=threadIdx.x/32,lane=threadIdx.x%32,group=lane/4;
    int k=warp*32+(lane%4)*8,j=blockIdx.y*(Double?16:8)+group,r=blockIdx.x*8;
    auto *a=x+min(j,m-1)*2048+k;
    auto *b=weights.p[blockIdx.z]+(r+group)*2048+k;
    auto *c=x+min(j+8,m-1)*2048+k;
    auto d=hc80::reduce<16,Double>(hc80::dot<2048,16,Double>(a,b,c),lane,warp);
    int col=r+2*(lane%4),row=blockIdx.z*m+j;
    if(!warp && j<m) *reinterpret_cast<float2*>(y+row*512+col)={d.x,d.y};
    if constexpr(Double) if(!warp && j+8<m) *reinterpret_cast<float2*>(y+(row+8)*512+col)={d.z,d.w};
}

inline void history(cudaStream_t s,const BF *x,Pointers weights,float *out,int m) {
    if(m<=8) map_kv<false><<<dim3(64,1,5),512,0,s>>>(x,weights,out,m);
    else map_kv<true><<<dim3(64,(m+15)/16,5),512,0,s>>>(x,weights,out,m);
}

__global__
#ifdef PERENCE_HOPPER
__launch_bounds__(256,6)
#endif
void gate(const BF *__restrict__ x,const BF *__restrict__ w,BF *__restrict__ y,int m) {
    int warp=threadIdx.x/32,lane=threadIdx.x%32,group=lane/4;
    int k=warp*32+(lane%4)*8,j=blockIdx.y*8+group,r=blockIdx.x*8;
    const BF *a=w+j*2048+k,*b=x+min(r+group,m-1)*2048+k;
    auto d=hc80::reduce<8,true>(hc80::dot<2048,8,true>(a,b,a+6144*2048),lane,warp);
    int t=r+2*(lane%4);
    if(!warp && t<m) y[t*6144+j]=swish(rounded(d.x))*rounded(d.z);
    if(!warp && t+1<m) y[(t+1)*6144+j]=swish(rounded(d.y))*rounded(d.w);
}

template<int K,int Groups>
__device__ __forceinline__ void project_groups(const BF *__restrict__ x,const BF *__restrict__ w,
                             std::conditional_t<K==2048,BF,float> *__restrict__ out,int m) {
    constexpr bool Gate=K==2048;
    constexpr int Warps=Gate?8:16;
    int t=threadIdx.x,warp=t/32,lane=t%32,group=lane/4;
    int col=blockIdx.x*(Gate?8:16)+group;
    float4 d[Groups]={};
    #pragma unroll
    for(int i=0;i<K/(Warps*32);i++) {
        int k=(warp+i*Warps)*32+(lane%4)*8;
        auto a=hc80::vec(w+col*K+k),b=hc80::vec(w+(col+(Gate?6144:8))*K+k);
        #pragma unroll
        for(int j=0;j<Groups;j++) {
            auto u=hc80::vec(x+min(j*8+group,m-1)*K+k);
            hc80::mma(d[j],{a.x,b.x,a.y,b.y},u.x,u.y);
            hc80::mma(d[j],{a.z,b.z,a.w,b.w},u.z,u.w);
        }
    }
    __shared__ float4 partial[Warps][Groups*32];
    #pragma unroll
    for(int j=0;j<Groups;++j) partial[warp][lane+32*j]=d[j];
    __syncthreads();
    int row=warp*8+2*(lane%4);
    if(warp>=Groups || row>=m) return;
    float4 v=partial[0][t];
    #pragma unroll
    for(int i=1;i<Warps;i++) {
        auto r=partial[i][t];
        v.x+=r.x;
        v.y+=r.y;
        v.z+=r.z;
        v.w+=r.w;
    }
    if constexpr(Gate) {
        BF *p=out+row*6144+col;
        float a=rounded(v.x),b=rounded(v.y);
        p[0]=(a*hc80::sigmoid(a))*rounded(v.z);
        if(row+1<m) p[6144]=(b*hc80::sigmoid(b))*rounded(v.w);
    } else {
        float *p=out+row*2048+col;
        p[0]=v.x;
        p[8]=v.z;
        if(row+1<m) {
            p[2048]=v.y;
            p[2056]=v.w;
        }
    }
}

template<int Groups>
__global__
#ifdef PERENCE_HOPPER
__launch_bounds__(256,Groups==2?6:3)
#endif
void wide_gate(const BF *__restrict__ x,const BF *__restrict__ w,BF *__restrict__ out,int m) {
    project_groups<2048,Groups>(x,w,out,m);
}

template<int K,int Groups>
__global__ void wide(const BF *__restrict__ x,const BF *__restrict__ w,float *__restrict__ out,int m) {
    project_groups<K,Groups>(x,w,out,m);
}

inline void feed_gate(cudaStream_t s,const BF *x,const BF *w,BF *out,int m) {
    if(m<=8) gate<<<dim3(1,768),256,0,s>>>(x,w,out,m);
    else if(m<=16) wide_gate<2><<<768,256,0,s>>>(x,w,out,m);
    else if(m<=24) wide_gate<3><<<768,256,0,s>>>(x,w,out,m);
    else wide_gate<4><<<768,256,0,s>>>(x,w,out,m);
}

template<int K>
inline void project_wide(cudaStream_t s,const BF *x,const BF *w,float *out,int m) {
    if(m<=16) wide<K,2><<<128,512,0,s>>>(x,w,out,m);
    else wide<K,4><<<128,512,0,s>>>(x,w,out,m);
}

__global__ void activation(const float *__restrict__ gu,BF *__restrict__ mid) {
    int j=(blockIdx.x*256+threadIdx.x)*2,r=blockIdx.y;
    const float *v=gu+r*12288+j;
    float2 a=bf2(v[0],v[1]),b=bf2(v[6144],v[6145]);
    *reinterpret_cast<unsigned*>(mid+r*6144+j)=hc80::pair(swish(a.x)*b.x,swish(a.y)*b.y);
}

template<class D>
inline void project(D &d,const BF *x,const BF *w,float *out,int m,int n,int k) {
    if(m>8 && m<=32 && n==2048 && k==6144) project_wide<6144>(d.stream,x,w,out,m);
    else if(m>8 && m<=32 && n==2048 && k==10240) project_wide<10240>(d.stream,x,w,out,m);
    else if(m>32 || !a100_bf_packed(d.stream,x,w,out,m,n,k)) d.gemm_bf(x,w,out,m,n,k);
}

__global__ void project_conv(const BF *__restrict__ x,const BF *__restrict__ weight,
                             const BF *__restrict__ kernel,float *__restrict__ coeff,
                             BF *__restrict__ y,int m,int n) {
    int t=threadIdx.x,warp=t/32,lane=t%32,g=lane/4;
    int start=blockIdx.y*8,base=(blockIdx.x%16)*8;
    bool post=blockIdx.x>=16;
    int col=base+g+post*256,k=warp*32+lane%4*8;
    auto *w=weight+col*2048+k;
    auto *v=x+min(start+g,m-1)*2048+k;
    auto p=hc80::dot<2048,16,true>(w,v,w+128*2048);
    __shared__ float4 part[16][32];
    __shared__ float2 projected[64];
    part[warp][lane]=p;
    __syncthreads();
    if(!warp) {
        #pragma unroll
        for(int i=1;i<16;++i) {
            auto q=part[i][lane];
            p.x+=q.x; p.y+=q.y; p.z+=q.z; p.w+=q.w;
        }
        int row=2*(lane%4);
        if(post) {
            int j=(start+row)*512+col;
            if(start+row<m) {
                coeff[j]=p.x;
                coeff[j+128]=p.z;
            }
            if(start+row+1<m) {
                coeff[j+512]=p.y;
                coeff[j+640]=p.w;
            }
        } else {
            projected[row*8+g]={rounded(p.x),rounded(p.z)};
            projected[row*8+g+8]={rounded(p.y),rounded(p.w)};
        }
    }
    if(post) return;
    __syncthreads();
    int row=start+warp;
    if(warp>=8 || row>=m) return;
    int j=base*16+lane*4,at=row*2048+j;
    convolve4(x+at,kernel+j,y+at,projected[warp*8+g],row%n!=0);
}

template<class D>
inline void prepare(D &d,const BF *x,const BF *weight,const BF *kernel,float *coeff,BF *y,int m,int length) {
    if(m<=32) project_conv<<<dim3(32,(m+7)/8),512,0,d.stream>>>(x,weight,kernel,coeff,y,m,length);
    else {
        d.gemm_bf(x,weight,coeff,m,512,2048);
        convolve<<<dim3(4,length,m/length),128,0,d.stream>>>(x,coeff,kernel,y);
    }
}

__global__ void copy_head(const int *ids,int count,const int8_t *w,const float *ws,
                          int8_t *dest,float *scales) {
    const int j=threadIdx.x,r=blockIdx.x;
    int id=r<count ? ids[r] : 0;
    reinterpret_cast<int4 *>(dest)[r*128+j]=reinterpret_cast<const int4 *>(w)[id*128+j];
    if (!j) scales[r]=ws[id];
}

using Key=unsigned long long;

__device__ __forceinline__ void order(Key &a,Key &b) {
    Key hi=max(a,b);
    b=min(a,b);
    a=hi;
}

__device__ __forceinline__ Key top32(Key (&a)[8],int lane) {
    order(a[0],a[2]); order(a[1],a[3]); order(a[4],a[6]); order(a[5],a[7]);
    order(a[0],a[4]); order(a[1],a[5]); order(a[2],a[6]); order(a[3],a[7]);
    order(a[0],a[1]); order(a[2],a[3]); order(a[4],a[5]); order(a[6],a[7]);
    order(a[2],a[4]); order(a[3],a[5]); order(a[1],a[4]); order(a[3],a[6]);
    order(a[1],a[2]); order(a[3],a[4]); order(a[5],a[6]);
    Key selected=0;
    #pragma unroll 1
    for (int k=0;k<32;++k) {
        unsigned score=a[0]>>32;
        unsigned best=__reduce_max_sync(0xffffffffu,score);
        unsigned token=__reduce_max_sync(0xffffffffu,score==best ? unsigned(a[0]) : 0u);
        Key winner=(Key(best)<<32)|token;
        if (lane==k) selected=winner;
        if (a[0]==winner) {
            #pragma unroll
            for (int j=0;j<7;++j) a[j]=a[j+1];
            a[7]=0;
        }
    }
    return selected;
}

__device__ __forceinline__ Key merge(Key a,Key b,int lane) {
    a=max(a,b);
    #pragma unroll
    for (int i=16;i>0;i/=2) {
        b=__shfl_xor_sync(0xffffffffu,a,i);
        a=(lane&i) ? min(a,b) : max(a,b);
    }
    return a;
}

template<int Warps>
__device__ __forceinline__ Key reduce(Key a,int warp,int lane) {
    __shared__ Key scratch[Warps][32];
    #pragma unroll
    for (int i=Warps/2;i>0;i/=2) {
        if (warp>=i && warp<2*i) scratch[warp][31-lane]=a;
        __syncthreads();
        if (warp<i) a=merge(a,scratch[warp+i][lane],lane);
    }
    return a;
}

__device__ __forceinline__ Key sort32(Key a,int lane) {
    #pragma unroll
    for(int n=2;n<=32;n*=2) {
        #pragma unroll
        for(int k=n/2;k>0;k/=2) {
            Key b=__shfl_xor_sync(0xffffffffu,a,k);
            bool keep_min=bool(lane&n)!=bool(lane&k);
            if((a<b)!=keep_min) a=b;
        }
    }
    return a;
}

__device__ __forceinline__ Key key(float x,unsigned id) {
    unsigned bits=__float_as_uint(x==0.f?0.f:x);
    bits^=(bits>>31)?0xffffffffu:0x80000000u;
    return isnan(x)?0:(Key(bits)<<32)|~id;
}

__device__ __forceinline__ Key minimum(Key a) {
    unsigned score=__reduce_min_sync(0xffffffffu,unsigned(a>>32));
    unsigned id=__reduce_min_sync(0xffffffffu,unsigned(a>>32)==score?unsigned(a):0xffffffffu);
    return (Key(score)<<32)|id;
}

__device__ __forceinline__ Key limit(Key local,int warp,int lane) {
    __shared__ Key cut[8];
    unsigned code=(unsigned(local>>32)&~31u)|(31-lane);
    bool marked=false;
    #pragma unroll
    for(int j=0;j<4;j++) {
        unsigned top=__reduce_max_sync(0xffffffffu,code);
        if(top==code) {
            marked=true;
            code=0;
        }
    }
    Key value=minimum(marked?local:~Key(0));
    if(!lane) cut[warp]=value;
    __syncthreads();
    return minimum(cut[lane%8]);
}

struct Projection {
    int first;
    const int8_t *x,*w;
    const float *xs,*ws;
};

template<bool Indexed>
__global__ void bounds(float *__restrict__ logits,const int *__restrict__ ids,Key *floor,int stride,int n,
                       int rows=0,int blocks=0,Projection p={}) {
    if constexpr(Indexed) {
        if(blockIdx.x>=rows) {
            int idx=blockIdx.x-rows;
            int row=(idx/blocks)*16+threadIdx.x%32/4,base=p.first+(idx%blocks)*8;
            int lane=threadIdx.x%32,warp=threadIdx.x/32,c=base+lane/4;
            int id=c<n?ids[c]:0;
            auto *x=reinterpret_cast<const int4*>(p.x),*w=reinterpret_cast<const int4*>(p.w);
            q4::Fragment d[1]={};
            #pragma unroll
            for(int k=0;k<128;k+=32) {
                int j=k+warp*4+lane%4;
                int4 a=__ldg(x+min(row,rows-1)*128+j);
                int4 b=__ldg(x+min(row+8,rows-1)*128+j);
                int4 v=__ldg(w+id*128+j);
                q4::dense::mma(d[0],a.x,b.x,a.y,b.y,v.x,v.y);
                q4::dense::mma(d[0],a.z,b.z,a.w,b.w,v.z,v.w);
            }
            if(!q4::dense::combine<8,1>(d,warp,lane)) return;
            float scale=p.ws[id];
            float u=__shfl_sync(0xffffffffu,scale,(lane%4)*8);
            float v=__shfl_sync(0xffffffffu,scale,(lane%4)*8+4);
            int col=base+2*(lane%4);
            if(row<rows) *reinterpret_cast<float2*>(logits+row*stride+col)={float(d[0].x)*(p.xs[row]*u),float(d[0].y)*(p.xs[row]*v)};
            if(row+8<rows) *reinterpret_cast<float2*>(logits+(row+8)*stride+col)={float(d[0].z)*(p.xs[row+8]*u),float(d[0].w)*(p.xs[row+8]*v)};
            return;
        }
        ids=nullptr;
        n=p.first;
    }
    int t=threadIdx.x,warp=t/32,lane=t%32;
    constexpr int Samples=8;
    int step=((n-1024)/4)/(Samples-1)*4;
    Key best=0;
    #pragma unroll 4
    for(int i=0;i<Samples;++i) {
        int j=i*step+t*4;
        float4 x=load4(logits+blockIdx.x*stride+j);
        int4 m=ids?*reinterpret_cast<const int4*>(ids+j):make_int4(j,j+1,j+2,j+3);
        best=max(best,key(x.x,m.x));
        best=max(best,key(x.y,m.y));
        best=max(best,key(x.z,m.z));
        best=max(best,key(x.w,m.w));
    }
    best=limit(best,warp,lane);
    if(!t) floor[blockIdx.x]=best;
}

template<int Warps=8>
__device__ __forceinline__ Key select_block(Key (&a)[8],int warp,int lane,const Key *cutoff=nullptr) {
    __shared__ Key active[256];
    __shared__ unsigned count;
    if(!threadIdx.x) count=0;
    Key floor;
    if constexpr(Warps==8) {
        Key best=0;
        #pragma unroll
        for(int i=0;i<8;i++) best=max(best,a[i]);
        floor=limit(best,warp,lane);
    } else {
        floor=cutoff[blockIdx.y];
        __syncthreads();
    }
    unsigned size=0;
    #pragma unroll
    for(int i=0;i<8;i++) size+=a[i] && a[i]>=floor;
    int offset=size?atomicAdd(&count,size):0;
    __syncthreads();
    if(count>256) return reduce<Warps>(top32(a,lane),warp,lane);
    #pragma unroll
    for(int i=0;i<8;i++) if(a[i] && a[i]>=floor) active[offset++]=a[i];
    __syncthreads();
    Key best=0;
    if(warp*32<count) best=sort32(threadIdx.x<count?active[threadIdx.x]:0,lane);
    if(count>128) return reduce<8>(best,warp,lane);
    if(count>64) return reduce<4>(best,warp,lane);
    if(count>32) return reduce<2>(best,warp,lane);
    return best;
}

template<int Warps=8>
__global__ void rank(const float *logits,const int *map,Key *partial,int stride,int count,
                     const Key *cutoff=nullptr,int prefix=0) {
    if constexpr(Warps==16) if((blockIdx.x+1)*Warps*256<=prefix) map=nullptr;
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int start=blockIdx.x*Warps*256+threadIdx.x;
    Key a[8];
    #pragma unroll
    for(int i=0;i<8;++i) {
        int col=start+i*Warps*32;
        a[i]=col<count?key(logits[blockIdx.y*stride+col],map?map[col]:col):0;
    }
    Key best=select_block<Warps>(a,warp,lane,cutoff);
    if(!warp) partial[(blockIdx.y*gridDim.x+blockIdx.x)*32+lane]=best;
}

template<int Warps>
__global__ void finish(const Key *partial,float *out,int *ids,int parts) {
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    const Key *row=partial+blockIdx.x*parts*32;
    Key a=warp<parts ? row[warp*32+lane] : 0;
    for (int p=warp+Warps;p<parts;p+=Warps) a=merge(a,row[p*32+31-lane],lane);
    a=reduce<Warps>(a,warp,lane);
    if (!warp) {
        unsigned bits=a>>32;
        float x=a ? __uint_as_float(bits^((bits>>31)?0x80000000u:0xffffffffu)) : -CUDART_INF_F;
        float p=__expf(x-__shfl_sync(0xffffffffu,x,0));
        p/=warp_sum(p);
        p/=warp_sum(p);
        if (lane<16) {
            int j=blockIdx.x*16+lane;
            ids[j]=a ? ~unsigned(a) : 0;
            out[j]=a && p>=0.f ? __logf(fmaxf(p,1.e-30f)) : -CUDART_INF_F;
        }
    }
}

inline void select(cudaStream_t s,float *logits,const int *map,Key *partial,
                   float *values,int *ids,int rows,int stride,int count,Projection p={}) {
    int parts=(count+2047)/2048;
    if(count>=65536 && !(stride%4)) {
        parts=(count+4095)/4096;
        auto *cutoff=reinterpret_cast<Key*>(values);
        if(p.first) {
            int blocks=(count-p.first+7)/8;
            bounds<true><<<rows+blocks*((rows+15)/16),256,0,s>>>(logits,map,cutoff,stride,count,rows,blocks,p);
        } else bounds<false><<<rows,256,0,s>>>(logits,map,cutoff,stride,count);
        rank<16><<<dim3(parts,rows),512,0,s>>>(logits,map,partial,stride,count,cutoff,p.first);
    } else rank<<<dim3(parts,rows),256,0,s>>>(logits,map,partial,stride,count);
    if (parts<=16) finish<8><<<rows,256,0,s>>>(partial,values,ids,parts);
    else finish<16><<<rows,512,0,s>>>(partial,values,ids,parts);
}

__global__ void choose(const Row *__restrict__ anchors,const float *__restrict__ projected,
                       const BF *__restrict__ pred,const BF *__restrict__ succ,
                       const float *__restrict__ scores,const int *__restrict__ ids,
                       const float *temps,const float *samples,int *__restrict__ tokens,
                       float *__restrict__ probs,int steps) {
    __shared__ float features[32*9],adjusted[16];
    __shared__ int selected;
    const int slot=blockIdx.x,t=threadIdx.x,lane=t%32,warp=t/32;
    const float temperature=temps ? temps[slot] : 0.f;
    int previous=anchors[slot].token;
    for (int i=0;i<steps;++i) {
        int r=slot*steps+i,base=r*16+warp;
        const BF *a=succ+size_t(ids[base])*256+lane*8;
        const BF *b=succ+size_t(ids[base+8])*256+lane*8;
        auto a0=unpack4(a),a1=unpack4(a+4),b0=unpack4(b),b1=unpack4(b+4);
        float av[]={a0.x,a0.y,a0.z,a0.w,a1.x,a1.y,a1.z,a1.w};
        float bv[]={b0.x,b0.y,b0.z,b0.w,b1.x,b1.y,b1.z,b1.w};
        features[t/8*9+t%8]=float(pred[size_t(previous)*256+t])*rounded(projected[r*256+t]);
        __syncthreads();
        float x=0.f,y=0.f;
        #pragma unroll
        for (int k=0;k<8;++k) {
            float f=features[lane*9+k];
            x=fmaf(f,av[k],x);
            y=fmaf(f,bv[k],y);
        }
        x=warp_sum(x);
        y=warp_sum(y);
        if (!lane) {
            adjusted[warp]=scores[base]+x;
            adjusted[warp+8]=scores[base+8]+y;
        }
        __syncthreads();
        if (!warp) {
            float v=lane<16 ? adjusted[lane] : -CUDART_INF_F;
            float best=v;
            int pick=lane;
            winner(best,pick);
            float prob=float(lane==pick);
            if (temperature>0.f) {
                float inv=1.f/temperature;
                float e=__expf(__fmul_rn(v,inv)-__fmul_rn(best,inv));
                prob=e/warp_sum(e);
                float cum=prob;
                #pragma unroll
                for (int j=1;j<16;j*=2) {
                    float left=__shfl_up_sync(0xffffffffu,cum,j);
                    if (lane>=j) cum+=left;
                }
                unsigned hits=__ballot_sync(0xffffffffu,lane<16 && samples[r]<cum);
                pick=hits ? __ffs(hits)-1 : 15;
            }
            if (lane<16) probs[r*16+lane]=prob;
            if (!lane) selected=tokens[r]=ids[r*16+pick];
        }
        __syncthreads();
        previous=selected;
    }
}

}

struct A100Draft {
    static constexpr size_t slot_values=draft80::slot_size;
    struct Layer {
        const BF *input_norm,*post_norm,*attn_proj,*attn_conv,*mlp_proj,*mlp_conv;
        const BF *qn,*qkv,*out,*gate_up,*down;
    } layers[5];
    draft80::Pointers k_norm,kv;
    const BF *embed,*fc,*hidden_norm,*final_norm,*projection,*pred,*succ;
    const int8_t *head;
    const float *head_scales;
    BF *ring,*block,*norm,*residual;
    float2 *phase;
    float *work,*coeff,*logits,*values;
    draft80::Key *partial;
    int8_t *quant;
    float *scales;
    int *ids,*tokens;
    float *probs;
    int max_ingest,max_batch;
    int *subset=nullptr;
    int8_t *subset_head=nullptr;
    float *subset_scales=nullptr;
    int subset_size=0,subset_prefix=0;

    template<class D>
    void init(D &d,const BF *embeddings,const int8_t *lm_head,const float *lm_scales,
              BF *history,float *scores=nullptr,draft80::Key *parts=nullptr,int limit=0) {
        if (!history || !embeddings || !lm_head || !lm_scales || d.slots<=0 || d.chunk<8)
            throw std::runtime_error("invalid DFlash2 capacity or projection");
        max_ingest=std::min(d.chunk,2048);
        max_batch=std::min({d.slots,d.chunk/8,64});
        size_t m=size_t(max_batch)*8,rows=std::max(size_t(max_ingest),m);
        size_t proposals=size_t(max_batch)*7;
        if(bool(scores)!=bool(parts) || (scores && limit<max_batch*7))
            throw std::runtime_error("insufficient shared DFlash2 score storage");
        embed=embeddings;
        head=lm_head;
        head_scales=lm_scales;
        fc=d.bf("draft.fc.weight",2048*10240);
        hidden_norm=d.bf("draft.hidden_norm.weight",2048);
        final_norm=d.bf("draft.norm.weight",2048);
        projection=d.bf("draft.candidate_selector.hidden_projection.weight",256*2048);
        pred=d.bf("draft.candidate_selector.predecessor_codebook",draft80::vocabulary*256);
        succ=d.bf("draft.candidate_selector.successor_codebook",draft80::vocabulary*256);
        for (int i=0;i<5;++i) {
            auto &l=layers[i];
            std::string p="draft.layers."+std::to_string(i)+".";
            l.input_norm=d.bf(p+"input_layernorm.weight",2048);
            l.post_norm=d.bf(p+"post_attention_layernorm.weight",2048);
            l.attn_proj=d.bf(p+"attention_conv.kernel_projection.weight",512*2048);
            l.attn_conv=d.bf(p+"attention_conv.base_kernel",4*2048);
            l.mlp_proj=d.bf(p+"mlp_conv.kernel_projection.weight",512*2048);
            l.mlp_conv=d.bf(p+"mlp_conv.base_kernel",4*2048);
            l.qn=d.bf(p+"self_attn.q_norm.weight",128);
            k_norm.p[i]=d.bf(p+"self_attn.k_norm.weight",128);
            l.qkv=d.bf(p+"self_attn.q_proj.weight",2048*2048);
            l.out=d.bf(p+"self_attn.o_proj.weight",2048*2048);
            l.gate_up=d.bf(p+"mlp.gate_proj.weight",6144*2048);
            l.down=d.bf(p+"mlp.down_proj.weight",2048*6144);
            kv.p[i]=d.bf(p+"self_attn.k_proj.weight",256*2048);
            if (l.qkv+2048*2048!=kv.p[i] ||
                l.qkv+2304*2048!=d.bf(p+"self_attn.v_proj.weight",256*2048) ||
                l.gate_up+6144*2048!=d.bf(p+"mlp.up_proj.weight",6144*2048))
                throw std::runtime_error("noncontiguous DFlash2 projections");
        }
        ring=history;
        block=d.template alloc<BF>(m*2560);
        phase=d.template alloc<float2>(rows*64);
        size_t temporary=std::max(rows*2048,m*12288);
#ifdef PERENCE_HOPPER
        temporary=std::max(temporary,std::min(rows,size_t(hopper::history_limit))*2560);
#endif
        logits=scores?scores:d.template alloc<float>(std::max(temporary,proposals*draft80::vocabulary));
        work=scores && size_t(limit)*draft80::vocabulary<temporary ? d.template alloc<float>(temporary) : logits;
        norm=d.template alloc<BF>(std::max(rows*2048,m*6144));
        residual=d.template alloc<BF>(m*2048);
        coeff=d.template alloc<float>(m*512);
        quant=d.template alloc<int8_t>(proposals*2048);
        scales=d.template alloc<float>(proposals);
        partial=parts?parts:d.template alloc<draft80::Key>(proposals*draft80::partitions*draft80::unary_count);
        values=d.template alloc<float>(proposals*16);
        ids=d.template alloc<int>(proposals*16);
        probs=d.template alloc<float>(proposals*16);
        tokens=d.template alloc<int>(proposals);
    }

    template<class D>
    cudaError_t set_shortlist(D &d,const int *host_ids,int count) {
        if (!host_ids || subset || count<32 || count>draft80::vocabulary) return cudaErrorInvalidValue;
        std::vector<uint8_t> seen(draft80::vocabulary);
        for (int i=0;i<count;++i) {
            int id=host_ids[i];
            if (unsigned(id)>=draft80::vocabulary || seen[id]) return cudaErrorInvalidValue;
            seen[id]=1;
        }
        int first=0;
        while(first<count && host_ids[first]==first) ++first;
        first&=~7;
        if(first>=65536 && count-first<=512) subset_prefix=first;
        subset=d.template alloc<int>(count);
        auto rc=cudaMemcpyAsync(subset,host_ids,count*sizeof(int),cudaMemcpyHostToDevice,d.stream);
        if (rc!=cudaSuccess) return rc;
        if(!subset_prefix) {
            int width=(count+7)&~7;
            subset_head=d.template alloc<int8_t>(width*2048);
            subset_scales=d.template alloc<float>(width);
            draft80::copy_head<<<width,128,0,d.stream>>>(subset,count,head,head_scales,subset_head,subset_scales);
            rc=cudaGetLastError();
            if (rc!=cudaSuccess) return rc;
        }
        rc=cudaStreamSynchronize(d.stream);
        if (rc==cudaSuccess) subset_size=count;
        return rc;
    }

    template<class D>
    cudaError_t ingest(D &d,const Row *rows,const BF *taps,int count) {
        if (!rows || !taps || count<=0 || count>max_ingest) return cudaErrorInvalidValue;
        auto s=d.stream;
        draft80::project(d,taps,fc,work,count,2048,10240);
        draft80::entry<false><<<count+(count+3)/4,256,0,s>>>(work,hidden_norm,norm,nullptr,rows,nullptr,phase,count);
#ifdef PERENCE_HOPPER
        if(count<=hopper::history_limit) {
            if(count>32) hopper::map_history(s,norm,kv,work,count);
            else draft80::history(s,norm,kv,work,count);
#else
        if(count<=32) {
            draft80::history(s,norm,kv,work,count);
#endif
            draft80::rotate<true><<<dim3((count+1)/2,5),128,0,s>>>(rows,phase,work,nullptr,k_norm,ring,count,0);
        } else for (int i=0;i<5;++i) {
            d.gemm_bf(norm,kv.p[i],work,count,512,2048);
            draft80::rotate<true><<<(count+1)/2,128,0,s>>>(rows,phase,work,nullptr,k_norm,ring,count,i);
        }
        return cudaGetLastError();
    }

    template<class D>
    cudaError_t propose(D &d,const Row *anchors,int batch,int steps,
                        const float *temperatures=nullptr,const float *uniforms=nullptr,bool use_shortlist=false) {
        if (!anchors || batch<=0 || batch>max_batch || steps<1 || steps>7 ||
            (temperatures && !uniforms) || (use_shortlist && !subset_size))
            return cudaErrorInvalidValue;
        auto s=d.stream;
        constexpr int length=8;
        int m=batch*length,rows=batch*steps;
        dim3 groups(length,batch);
        float *tail=work+m*2048;
        BF *conv=block,*mid=norm;
        draft80::entry<true><<<groups,256,0,s>>>(nullptr,layers[0].input_norm,norm,residual,anchors,embed,phase,length);
        for (int i=0;i<5;++i) {
            auto &l=layers[i];
            draft80::prepare(d,norm,l.attn_proj,l.attn_conv,coeff,conv,m,length);
            draft80::project(d,conv,l.qkv,work,m,2560,2048);
            draft80::rotate<false><<<(m*18+3)/4,128,0,s>>>(nullptr,phase,work,l.qn,k_norm,block,m,i);
            draft80::attention(s,anchors,block,ring,i,conv,logits,batch,length);
            draft80::project(d,conv,l.out,work,m,2048,2048);
            draft80::post_norm(s,groups,work,l.post_norm,residual,coeff,l.attn_conv,norm);
            draft80::prepare(d,norm,l.mlp_proj,l.mlp_conv,coeff,conv,m,length);
            if (m<=32) draft80::feed_gate(s,conv,l.gate_up,mid,m);
            else {
                d.gemm_bf(conv,l.gate_up,work,m,12288,2048);
                draft80::activation<<<dim3(12,m),256,0,s>>>(work,mid);
            }
            draft80::project(d,mid,l.down,work,m,2048,6144);
            if(i==4) draft80::post_norm(s,groups,work,final_norm,residual,coeff,l.mlp_conv,tail,steps);
            else draft80::post_norm(s,groups,work,layers[i+1].input_norm,residual,coeff,l.mlp_conv,norm);
        }
        d.gemm(tail,projection,coeff,rows,256,2048);
        int valid=use_shortlist ? subset_size : draft80::vocabulary;
        int prefix=use_shortlist?subset_prefix:0;
        int width=prefix?((valid+127)&~127):((valid+7)&~7);
        bool copied=use_shortlist && !prefix;
        const int8_t *w=copied?subset_head:head;
        const float *ws=copied?subset_scales:head_scales;
        auto rc=q4::quantize(s,tail,quant,scales,rows,2048);
        if (rc!=cudaSuccess) return rc;
        rc=q4::linear_q(s,quant,scales,w,ws,logits,rows,width,2048);
        if (rc!=cudaSuccess) return rc;
        draft80::select(s,logits,use_shortlist?subset:nullptr,partial,values,ids,rows,width,valid,
                        {prefix,quant,head,scales,head_scales});
        draft80::choose<<<batch,256,0,s>>>(anchors,coeff,pred,succ,values,ids,temperatures,uniforms,
                                           tokens,probs,steps);
        return cudaGetLastError();
    }
};
