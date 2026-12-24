#pragma once
#include "links.cuh"

namespace hopper {
__device__ __forceinline__ void bfmma(float (&d)[68],uint64_t a,uint64_t b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n136k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
        "%64,%65,%66,%67}, %68,%69,1,1,1,0,0;"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
          "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
          "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
          "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
          "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
          "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
          "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
          "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67])
        : "l"(a),"l"(b) : "memory");
}

constexpr int contraction_bytes=(64+128+8)*128;
constexpr int contraction_stages=4;

__global__ __launch_bounds__(128)
void contract(const __grid_constant__ CUtensorMap x,const __grid_constant__ CUtensorMap w,
              const __grid_constant__ CUtensorMap extra,float *__restrict__ partial,
              BF *__restrict__ low,float *__restrict__ inj,int m,int steps) {
    extern __shared__ __align__(1024) int8_t storage[];
    __shared__ uint64_t ready[contraction_stages];
    int t=threadIdx.x,start=blockIdx.z*steps;
    int row=blockIdx.x*64,col=blockIdx.y*128;
    unsigned base=unsigned(__cvta_generic_to_shared(storage)),bar=unsigned(__cvta_generic_to_shared(ready));
    auto load=[&](int slot,int index) {
        unsigned dst=base+slot*contraction_bytes,addr=bar+slot*8;
        int k=(start+index)*128;
        expect(addr,contraction_bytes);
        tile_fetch(dst,&x,k,row,addr);
        tile_fetch(dst+8192,&w,k,col,addr);
        tile_fetch(dst+8192+16384,&extra,k,0,addr);
    };
    if(!t) {
        #pragma unroll
        for(int i=0;i<contraction_stages;i++) asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bar+i*8):"memory");
        asm volatile("fence.proxy.async.shared::cta;" :::"memory");
        #pragma unroll
        for(int i=0;i<contraction_stages;i++) load(i,i);
    }
    float d[68]={};
    __syncthreads();
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    unsigned slot=0,phase=0;
    #pragma unroll 1
    for(int i=0;i<steps;i++) {
        await_tile(bar+slot*8,phase);
        unsigned src=base+slot*contraction_bytes;
        #pragma unroll
        for(int k=0;k<4;k++) {
            auto a=descriptor(src+32*k);
            bfmma(d,a,descriptor(src+8192+32*k));
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
        __syncthreads();
        int next=i+contraction_stages-1;
        if(!t && i>0 && next<steps)load((slot+contraction_stages-1)%contraction_stages,next);
        if(++slot==contraction_stages) {phase^=1;slot=0;}
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    int r0=row+(t/32)*16+t%32/4;
    int c0=col+(t%4)*2;
    #pragma unroll
    for(int j=0;j<2;j++) {
        int r=r0+8*j;
        if(r>=m) continue;
        if(gridDim.z>1) {
            auto p=partial+(r*gridDim.z+blockIdx.z)*264+c0;
            #pragma unroll
            for(int i=0;i<16;i++)
                *reinterpret_cast<float2*>(p+8*i)={d[i*4+2*j],d[i*4+2*j+1]};
            if(c0<4) *reinterpret_cast<float2*>(p+256)={d[64+j*2],d[64+j*2+1]};
        } else {
            #pragma unroll
            for(int i=0;i<16;i++) {
                auto p=low+r*256+c0+8*i;
                *reinterpret_cast<__nv_bfloat162*>(p)=__halves2bfloat162(hc80::gate(d[i*4+2*j]),hc80::gate(d[i*4+2*j+1]));
            }
            if(c0<4) *reinterpret_cast<float2*>(inj+r*4+c0)={d[64+j*2],d[64+j*2+1]};
        }
    }
}

inline cudaError_t launch_compress(cudaStream_t stream,const BF *x,const BF *w,const BF *extra,float *partial,
                                   BF *low,float *inj,int m,int parts) {
    constexpr int bytes=contraction_bytes*contraction_stages;
    static const auto setup=cudaFuncSetAttribute(contract,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(setup!=cudaSuccess)return setup;
    CUtensorMap a,b,c;
    if(describe(a,reinterpret_cast<const int8_t*>(x),m,16384,64)!=CUDA_SUCCESS ||
       describe(b,reinterpret_cast<const int8_t*>(w),256,16384,128)!=CUDA_SUCCESS ||
       describe(c,reinterpret_cast<const int8_t*>(extra),4,16384,8)!=CUDA_SUCCESS) return cudaErrorInvalidValue;
    contract<<<dim3((m+63)/64,2,parts),128,bytes,stream>>>(a,b,c,partial,low,inj,m,128/parts);
    return cudaGetLastError();
}
}
