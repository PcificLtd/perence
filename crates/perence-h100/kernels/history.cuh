#pragma once
#include "fp8.cuh"
#include <cuda_bf16.h>

namespace hopper {

struct History {
    int8_t *bytes;
    float *scales;

    __host__ __device__ History operator+(size_t offset) const {
        return {bytes+offset,scales+offset/256};
    }

    __device__ void store(int id,int head,int c,float k0,float k1,float v0,float v1) const {
        float ks=peak_scale(block_peak(fmaxf(fabsf(k0),fabsf(k1))));
        __syncthreads();
        float vs=peak_scale(block_peak(fmaxf(fabsf(v0),fabsf(v1))));
        float ik=__frcp_rn(ks),iv=__frcp_rn(vs);
        int8_t *base=bytes+size_t(id)*1024+head*256+c;
        base[0]=quant_byte(k0,ik);
        base[128]=quant_byte(k1,ik);
        base[512]=quant_byte(v0,iv);
        base[640]=quant_byte(v1,iv);
        if(!c) {
            scales[id*4+head]=ks;
            scales[id*4+head+2]=vs;
        }
    }

    __device__ void copy(__nv_bfloat16 *dst,int token,int lane) const {
        auto raw=*reinterpret_cast<const uint2*>(bytes+size_t(token)*1024+lane*8);
        float s=scales[token*4];
        uint4 out;
        #pragma unroll
        for(int i=0;i<4;i++) {
            unsigned short pair=static_cast<unsigned short>((i<2?raw.x:raw.y)>>((i%2)*16));
            __half2 h=__nv_cvt_fp8x2_to_halfraw2(pair,__NV_E4M3);
            float2 f=__half22float2(h);
            auto v=__floats2bfloat162_rn(f.x*s,f.y*s);
            reinterpret_cast<unsigned*>(&out)[i]=*reinterpret_cast<unsigned*>(&v);
        }
        *reinterpret_cast<uint4*>(dst)=out;
    }

    template<bool Contiguous>
    __device__ __forceinline__ float2 stage(int8_t *tile,int id,int valid) const {
        int lane=threadIdx.x%32;
        int pos=Contiguous?id:__shfl_sync(0xffffffff,id,(lane%16)/4);
        if(lane%16<valid) pos+=Contiguous?lane%16:lane%4;
        auto s=scales+pos*4;
        float v=s[2];
        float k=s[0];
        unsigned dst=unsigned(__cvta_generic_to_shared(tile));
        #pragma unroll
        for(int i=0;i<16;i++) {
            int src=Contiguous?id+(i<valid?i:0):__shfl_sync(0xffffffff,pos,i);
            unsigned offset=i*256+((lane%16)^(i%8))*16+(lane/16)*4096;
            auto x=bytes+size_t(src)*1024+(lane/16)*512+(lane%16)*16;
            asm volatile("cp.async.cg.shared.global [%0],[%1],16;" ::"r"(dst+offset),"l"(x):"memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        return {k,v};
    }

    __device__ __forceinline__ static unsigned dequant(unsigned short raw,float x,float y) {
        __half2 a=__nv_cvt_fp8x2_to_halfraw2(raw,__NV_E4M3);
        float2 f=__half22float2(a);
        auto b=__floats2bfloat162_rn(f.x*x,f.y*y);
        return *reinterpret_cast<unsigned*>(&b);
    }

    __device__ __forceinline__ static uint4 get_key(int8_t *tile,int j,float lo,float hi) {
        int g=threadIdx.x%32/4,x=threadIdx.x%4;
        auto p=reinterpret_cast<unsigned short*>(tile+256*g+(j^g)*16)+x;
        return {dequant(p[0],lo,lo),dequant(p[1024],hi,hi),dequant(p[4],lo,lo),dequant(p[1028],hi,hi)};
    }

    __device__ __forceinline__ static uint4 get_value(int8_t *tile,int j,float a,float b,float c,float d) {
        int row=threadIdx.x%16;
        unsigned p=unsigned(__cvta_generic_to_shared(tile+4096+row*256+(j^(row%8))*16));
        unsigned h,l;
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];" : "=r"(h),"=r"(l):"r"(p));
        unsigned u=__byte_perm(h,l,0x6420),v=__byte_perm(h,l,0x7531);
        return {dequant(u,a,b),dequant(v,a,b),dequant(u>>16,c,d),dequant(v>>16,c,d)};
    }
};

}
