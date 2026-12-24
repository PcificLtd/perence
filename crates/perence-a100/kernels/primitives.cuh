#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cstdint>

using BF = __nv_bfloat16;
struct Row {
    int slot, pos, rope, token, prev, prev2, vision, reserved;
};

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int i=16;i;i/=2) x+=__shfl_xor_sync(0xffffffff,x,i);
    return x;
}

__device__ __forceinline__ float logistic(float x) {
    return 1.f/(1.f+__expf(-x));
}

__device__ __forceinline__ float swish(float x) {
    return x*logistic(x);
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return fmaf(a.x,b.x,fmaf(a.y,b.y,fmaf(a.z,b.z,a.w*b.w)));
}

__device__ __forceinline__ float4 scaled(float4 v, float a) {
    return {v.x*a,v.y*a,v.z*a,v.w*a};
}

__device__ __forceinline__ float4 accum(float4 a, float4 b, float s) {
    return {fmaf(b.x,s,a.x),fmaf(b.y,s,a.y),fmaf(b.z,s,a.z),fmaf(b.w,s,a.w)};
}

__device__ __forceinline__ float4 load4(const float *x) {
    return *reinterpret_cast<const float4*>(x);
}

__device__ __forceinline__ float4 unpack4(const BF *x) {
    const uint2 v=*reinterpret_cast<const uint2*>(x);
    float2 a=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
    float2 b=__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
    return {a.x,a.y,b.x,b.y};
}

template<bool Packed=false>
__global__ void conv_gate(const Row *rows,int len,const float *x,const BF *kernel,float *history,float *y,float *trace=nullptr,const int2 *spans=nullptr) {
    int ch=blockIdx.x*256+threadIdx.x,base=blockIdx.y*len;
    if(Packed) {base=spans[blockIdx.y].x;len=spans[blockIdx.y].y;}
    float4 w=unpack4(kernel+ch*4);
    float *p=history+size_t(rows[base].slot)*3*8192+ch;
    float a=p[0],b=p[8192],c=p[16384];
    for (int i=base;i<base+len;i++) {
        float v=x[i*12288+ch];
        y[i*8192+ch]=swish(fmaf(a,w.x,fmaf(b,w.y,fmaf(c,w.z,v*w.w))));
        if(trace) trace[i*8192+ch]=v;
        a=b; b=c; c=v;
    }
    if(!trace){p[0]=a; p[8192]=b; p[16384]=c;}
}

inline void launch_conv(cudaStream_t stream,const Row* rows,int batch,int len,const float* x,
                        const BF* kernel,float* history,float *y) {
    conv_gate<<<dim3(32,batch),256,0,stream>>>(rows,len,x,kernel,history,y);
}

constexpr int transition_words=32*260;

template<int V,bool Record=false,int Layers=1>
__global__ void delta(const Row *rows,int len,const float *qkv,const float *ab,const BF *a_log,
                      const BF *bias,float *state,float *out,float *trace=nullptr) {
    const int head=blockIdx.y,base=blockIdx.z*len, lane=threadIdx.x%32;
    const int value=(blockIdx.x*4+threadIdx.x/32)*V;
    float *p=state+((size_t(rows[base].slot)*Layers*32+head)*128+value)*128+lane*4;
    float4 h[V];
    #pragma unroll
    for(int v=0;v<V;v++) h[v]=load4(p+128*v);
    float a=-__expf(float(a_log[head])),d=float(bias[head]);
    for(int i=base;i<base+len;i++) {
        const float *t=qkv+i*8192;
        const float *qk=t+(head/2)*128+lane*4;
        float4 q=load4(qk),k=load4(qk+2048);
        float z=ab[64*i+head]+d;
        float g=__expf(a*(fmaxf(z,0.f)+log1pf(__expf(-fabsf(z)))));
        float beta=logistic(ab[64*i+32+head]);
        q=scaled(q,rsqrtf(warp_sum(dot4(q,q))+1e-6f)*0.08838834764831845f);
        k=scaled(k,rsqrtf(warp_sum(dot4(k,k))+1e-6f));
        if constexpr(Record) {
            float *r=trace+i*transition_words+head*260;
            if(!value) {
                *reinterpret_cast<float4*>(r+lane*4)=k;
                if(!lane) r[256]=g;
            }
        }
        #pragma unroll
        for(int v=0;v<V;v++) {
            float pred=warp_sum(dot4(h[v],k));
            float err=(t[4096+head*128+value+v]-g*pred)*beta;
            if constexpr(Record) if(!lane) trace[i*transition_words+head*260+128+value+v]=err;
            h[v]=accum(scaled(h[v],g),k,err);
            float result=warp_sum(dot4(h[v],q));
            if(lane==0) out[i*4096+head*128+value+v]=result;
        }
    }
    if constexpr(!Record) {
        #pragma unroll
        for(int v=0;v<V;v++) *reinterpret_cast<float4*>(p+128*v)=h[v];
    }
}

template<int Layers=1>
inline void launch_delta(cudaStream_t stream,const Row* rows,int batch,int len,const float* qkv,
                         const float* ab,const BF *a_log,const BF *bias,float* state,float *y) {
    if(batch==1 && len<8) delta<1,false,Layers><<<dim3(32,32,batch),128,0,stream>>>(rows,len,qkv,ab,a_log,bias,state,y);
    else delta<4,false,Layers><<<dim3(8,32,batch),128,0,stream>>>(rows,len,qkv,ab,a_log,bias,state,y);
}

__device__ __forceinline__ float4 delta_values(const float *raw,const float *x,const BF *norm,int row,int offset) {
    auto f=load4(raw+row*4096+offset),z=load4(x+row*12288+8192+offset),w=unpack4(norm+offset%128);
    f=scaled(f,rsqrtf(warp_sum(dot4(f,f))/128.f+1e-6f));
    return {f.x*w.x*logistic(z.x),f.y*w.y*logistic(z.y),f.z*w.z*logistic(z.z),f.w*w.w*logistic(z.w)};
}

__global__ void delta_norm(const float *raw,const float *x,const BF *norm,float *y) {
    int row=blockIdx.y,t=blockIdx.x*128+threadIdx.x;
    reinterpret_cast<float4*>(y)[row*1024+t]=delta_values(raw,x,norm,row,4*t);
}

__device__ __forceinline__ void winner(float &value,int &id) {
    #pragma unroll
    for(int shift=16;shift;shift/=2) {
        float other=__shfl_xor_sync(0xffffffff,value,shift);
        int idx=__shfl_xor_sync(0xffffffff,id,shift);
        if(other>value || (other==value && idx<id)) { value=other; id=idx; }
    }
}
