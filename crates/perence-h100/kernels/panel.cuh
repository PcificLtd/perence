#pragma once
#include <cuda.h>

namespace hopper {

__device__ __forceinline__ void expect(unsigned bar,int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar),"r"(bytes):"memory");
}

__device__ __forceinline__ void tile_fetch(unsigned dst,const CUtensorMap *desc,int p,int row,unsigned bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1,{%2,%3}], [%4];"
        ::"r"(dst),"l"(desc),"r"(p),"r"(row),"r"(bar):"memory");
}

__device__ __forceinline__ void await_tile(unsigned bar,unsigned parity) {
    asm volatile("{ .reg .pred done; retry: mbarrier.try_wait.parity.shared::cta.b64 done,[%0],%1; @!done bra retry; }"
        ::"r"(bar),"r"(parity):"memory");
}

constexpr int panel_depth=3;
constexpr int panel_bytes=(128+64)*128;

__global__ __launch_bounds__(128)
void project_panel(const __grid_constant__ CUtensorMap a,const __grid_constant__ CUtensorMap b,
                   const float *__restrict__ xs,const float *__restrict__ ws,float *__restrict__ y,int m,int n,int k) {
    constexpr int N=128,rows=64,bytes=panel_bytes,Stages=panel_depth;
    extern __shared__ __align__(1024) int8_t data[];
    __shared__ uint64_t ready[Stages];
    unsigned base=unsigned(__cvta_generic_to_shared(data));
    unsigned bar=unsigned(__cvta_generic_to_shared(ready));
    int first=blockIdx.x*rows,col=blockIdx.y*N;
    auto load=[&](unsigned slot,int p) {
        unsigned dst=base+bytes*slot;
        unsigned addr=bar+slot*8;
        expect(addr,bytes);
        tile_fetch(dst,&a,p,first,addr);
        tile_fetch(dst+rows*128,&b,p,col,addr);
    };
    if(!threadIdx.x) {
        #pragma unroll
        for(int i=0;i<Stages;i++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" ::"r"(bar+i*8):"memory");
        asm volatile("fence.proxy.async.shared::cta;" :::"memory");
        #pragma unroll
        for(int i=0;i<Stages-1;i++) load(i,128*i);
    }
    __syncthreads();
    unsigned phase=0;
    unsigned read=0,write=Stages-1;
    float d[N/2]={};
    #pragma unroll 1
    for(int p=0;p<k;p+=128) {
        if(p+(Stages-1)*128<k && !threadIdx.x) load(write,p+(Stages-1)*128);
        await_tile(bar+read*8,phase);
        unsigned dst=base+bytes*read;
        float product[N/2]={};
        multiply_tile(product,dst,dst+rows*128);
        __syncthreads();
        #pragma unroll
        for(int i=0;i<N/2;i++) d[i]+=product[i];
        write=read;
        if(++read==Stages) {read=0;phase^=1;}
    }
    int r0=first+(threadIdx.x/32)*16+(threadIdx.x%32)/4,c0=col+(threadIdx.x&3)*2;
    if(r0>=m) return;
    float sa=xs[r0],sb=r0+8<m?xs[r0+8]:0.f;
    #pragma unroll
    for(int i=0;i<N/8;i++) {
        int c=c0+i*8;
        float2 t=*reinterpret_cast<const float2*>(ws+c);
        *reinterpret_cast<float2*>(y+size_t(r0)*n+c)={d[4*i]*(sa*t.x),d[4*i+1]*(sa*t.y)};
        if(r0+8<m) *reinterpret_cast<float2*>(y+size_t(r0+8)*n+c)={d[4*i+2]*(sb*t.x),d[4*i+3]*(sb*t.y)};
    }
}

inline CUresult describe(CUtensorMap &view,const int8_t *ptr,int rows,int k,unsigned box) {
    cuuint64_t shape[2]={cuuint64_t(k),cuuint64_t(rows)},pitch=cuuint64_t(k);
    cuuint32_t tile[2]={128,box},step[2]={1,1};
    return cuTensorMapEncodeTiled(&view,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,const_cast<int8_t*>(ptr),
        shape,&pitch,tile,step,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

inline cudaError_t wide_product(cudaStream_t stream,const int8_t *x,const float *xs,const int8_t *w,
                                const float *ws,float *y,int m,int n,int k) {
    constexpr int bytes=panel_bytes*panel_depth;
    static const auto status=cudaFuncSetAttribute(project_panel,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes);
    if(status!=cudaSuccess)return status;
    CUtensorMap a,b;
    if(describe(a,x,m,k,64)!=CUDA_SUCCESS || describe(b,w,n,k,128)!=CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    project_panel<<<dim3((m+63)/64,n/128),128,bytes,stream>>>(a,b,xs,ws,y,m,n,k);
    return cudaGetLastError();
}


}
