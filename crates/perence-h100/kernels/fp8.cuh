#pragma once

#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cfloat>
#include <cstdint>

namespace hopper {

template<class Function,class... Args>
inline cudaError_t dependent(cudaStream_t stream,dim3 grid,dim3 threads,size_t bytes,Function kernel,Args... args) {
    cudaLaunchAttribute attr{};
    attr.id=cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed=1;
    cudaLaunchConfig_t config{};
    config.stream=stream;
    config.attrs=&attr;
    config.numAttrs=1;
    config.gridDim=grid;
    config.blockDim=threads;
    config.dynamicSmemBytes=bytes;
    return cudaLaunchKernelEx(&config,kernel,args...);
}

template<int Threads=256>
__device__ __forceinline__ float block_peak(float v) {
    __shared__ unsigned peaks[Threads/32];
    unsigned lane=threadIdx.x&31;
    unsigned peak=__reduce_max_sync(0xffffffff,__float_as_uint(v));
    if(!lane) peaks[threadIdx.x>>5]=peak;
    __syncthreads();
    return __uint_as_float(__reduce_max_sync(0xffffffff,lane<(blockDim.x>>5)?peaks[lane]:0u));
}

__device__ __forceinline__ float peak_scale(float peak) {
    return peak==0.f?1.f:fmaxf(__fdiv_rn(peak,448.f),FLT_MIN);
}

__device__ __forceinline__ int8_t quant_byte(float v,float inv) {
    return static_cast<int8_t>(__nv_cvt_float_to_fp8(v*inv,__NV_SATFINITE,__NV_E4M3));
}

__device__ __forceinline__ int pack4(float4 v,float inv) {
    auto lo=__nv_cvt_float2_to_fp8x2({v.x*inv,v.y*inv},__NV_SATFINITE,__NV_E4M3);
    auto hi=__nv_cvt_float2_to_fp8x2({v.z*inv,v.w*inv},__NV_SATFINITE,__NV_E4M3);
    return int(unsigned(lo)|(unsigned(hi)<<16));
}

__device__ __forceinline__ float peak4(float4 v) {
    return fmaxf(fmaxf(fabsf(v.x),fabsf(v.y)),fmaxf(fabsf(v.z),fabsf(v.w)));
}

template<int Items,bool Linked=false>
__global__ void quant_vec(const float4 *__restrict__ x,int *__restrict__ q,float *__restrict__ xs) {
    if constexpr(Linked) cudaGridDependencySynchronize();
    if constexpr(Items>1 || Linked) cudaTriggerProgrammaticLaunchCompletion();
    size_t first=size_t(blockIdx.x)*blockDim.x*Items+threadIdx.x;
    float4 v[Items];
    float peak=0.f;
    #pragma unroll
    for(int i=0;i<Items;++i) {
        v[i]=x[first+i*blockDim.x];
        peak=fmaxf(peak,peak4(v[i]));
    }
    float s=peak_scale(block_peak(peak));
    if(!threadIdx.x) xs[blockIdx.x]=s;
    float inv=__frcp_rn(s);
    #pragma unroll
    for(int i=0;i<Items;++i) q[first+i*blockDim.x]=pack4(v[i],inv);
}

inline cudaError_t quantize(cudaStream_t stream,const float *x,int8_t *q,float *xs,int m,int k) {
    if(!x || !q || !xs || m<=0 || ((uintptr_t(x)&15)|(uintptr_t(q)&3))) return cudaErrorInvalidValue;
    auto src=reinterpret_cast<const float4*>(x);
    auto dst=reinterpret_cast<int*>(q);
    switch(k) {
        case 512: quant_vec<1><<<m,128,0,stream>>>(src,dst,xs); break;
        case 2048: quant_vec<2><<<m,256,0,stream>>>(src,dst,xs); break;
        case 4096: quant_vec<4><<<m,256,0,stream>>>(src,dst,xs); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

__device__ __forceinline__ void mma(float4 &d,int a0,int a1,int a2,int a3,int b0,int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(d.x),"+f"(d.y),"+f"(d.z),"+f"(d.w)
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}

template<int Parts,int Fragments>
__device__ __forceinline__ bool combine(float4 (&d)[Fragments],int part,int lane) {
    __shared__ float4 scratch[Parts-1][Fragments][32];
    if(part) {
        #pragma unroll
        for(int r=0;r<Fragments;++r) scratch[part-1][r][lane]=d[r];
    }
    __syncthreads();
    if(part) return false;
    #pragma unroll
    for(int r=0;r<Fragments;++r) {
        #pragma unroll
        for(int p=0;p<Parts-1;++p) {
            float4 v=scratch[p][r][lane];
            d[r].x+=v.x;
            d[r].y+=v.y;
            d[r].z+=v.z;
            d[r].w+=v.w;
        }
    }
    return true;
}

__device__ __forceinline__ uint64_t descriptor(unsigned address) {
    return (address>>4)|(1ull<<16)|(64ull<<32)|(1ull<<62);
}

__device__ __forceinline__ void multiply64(float (&d)[32],uint64_t a,uint64_t b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32,%33,1,1,1;"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
        : "l"(a),"l"(b) : "memory");
}

__device__ __forceinline__ void multiply64(float (&d)[4],uint64_t a,uint64_t b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3}, %4,%5,1,1,1;"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
        : "l"(a),"l"(b) : "memory");
}

__device__ __forceinline__ void multiply64(float (&d)[8],uint64_t a,uint64_t b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, %8,%9,1,1,1;"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7])
        : "l"(a),"l"(b) : "memory");
}

__device__ __forceinline__ void multiply64(float (&d)[16],uint64_t a,uint64_t b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16,%17,1,1,1;"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
        : "l"(a),"l"(b) : "memory");
}

__device__ __forceinline__ void multiply64(float (&d)[64],uint64_t a,uint64_t b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,"
        "%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,"
        "%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,"
        "%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,"
        "%56,%57,%58,%59,%60,%61,%62,%63}, %64,%65,1,1,1;"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
          "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
          "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
          "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
          "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
        : "l"(a),"l"(b) : "memory");
}

__device__ __forceinline__ void multiply64(float (&d)[48],uint64_t a,uint64_t b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n96k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,"
        "%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,"
        "%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,"
        "%40,%41,%42,%43,%44,%45,%46,%47}, %48,%49,1,1,1;"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
          "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
          "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47])
        : "l"(a),"l"(b) : "memory");
}

__device__ __forceinline__ void multiply64(float (&d)[24],uint64_t a,uint64_t b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n48k32.f32.e4m3.e4m3 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,"
        "%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23}, %24,%25,1,1,1;"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23])
        : "l"(a),"l"(b) : "memory");
}

template<int Elements>
__device__ __forceinline__ void multiply_tile(float (&d)[Elements],unsigned a,unsigned b) {
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll
    for(int i=0;i<4;++i) multiply64(d,descriptor(a+i*32),descriptor(b+i*32));
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
}

__device__ __forceinline__ void copy16(unsigned dst,const int8_t *src,bool valid) {
    asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" :: "r"(dst),"l"(src),"r"(valid?16:0) : "memory");
}

__device__ __forceinline__ unsigned swizzle(int row,int segment) {
    return row*128+(segment^(row&7))*16;
}

}
