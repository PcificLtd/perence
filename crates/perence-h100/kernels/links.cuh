#pragma once
#include "linear.cuh"
#include <cuda_bf16.h>

namespace hopper {
__device__ __forceinline__ void bfmma(float (&d)[4],uint64_t a,uint64_t b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3}, %4,%5,1,1,1,0,0;"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
        : "l"(a),"l"(b) : "memory");
}

__device__ __forceinline__ void bfmma(float (&d)[16],uint64_t a,uint64_t b) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16,%17,1,1,1,0,0;"
        : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
          "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15])
        : "l"(a),"l"(b) : "memory");
}

template<int Width>
__device__ __forceinline__ void load_link(unsigned dest,const __nv_bfloat16 *x,const __nv_bfloat16 *w,int m,int p) {
    int row=threadIdx.x/16,seg=threadIdx.x%16;
    int offset=p+(seg/8)*32+(seg%4)*8+(seg%8/4)*4;
    #pragma unroll
    for(int i=0;i<64;i+=8) {
        int a=blockIdx.x*64+row+i;
        unsigned slot=dest+swizzle(row+i,seg/2)+(seg%2)*8;
        asm volatile("cp.async.ca.shared.global [%0],[%1],8,%2;" ::
                     "r"(slot),"l"(x+(a<m?a:0)*8192+offset),"r"(a<m?8:0) : "memory");
        if(i<Width) {
            int c=Width==8?row%4:row+i;
            asm volatile("cp.async.ca.shared.global [%0],[%1],8;" ::
                         "r"(slot+8192),"l"(w+c*8192+offset) : "memory");
        }
    }
}

template<int Width>
__device__ __forceinline__ void link_block(const __nv_bfloat16 *x,const __nv_bfloat16 *w,int m,float *out,int col,unsigned base) {
    constexpr int stride=(64+Width)*128;
    float v[4][Width/2]={};
    int k=blockIdx.z*512;
    #pragma unroll
    for(int i=0;i<2;i++) {
        load_link<Width>(base+i*stride,x,w,m,k+i*64);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    #pragma unroll
    for(int p=0;p<8;p++) {
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();
        if(p<6) load_link<Width>(base+(p+2)%3*stride,x,w,m,k+(p+2)*64);
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll
        for(int i=0;i<4;i++) {
            unsigned addr=base+p%3*stride+i*32;
            bfmma(v[(p%2)*2+i/2],descriptor(addr),descriptor(addr+8192));
        }
        asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
        asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    }
    int r0=blockIdx.x*64+(threadIdx.x/32)*16+(threadIdx.x%32)/4;
    #pragma unroll
    for(int c=0;c<Width/8;c++) {
        #pragma unroll
        for(int j=0;j<2;j++) {
            int r=r0+8*j;
            if(r>=m)continue;
            int q=c*4+j*2;
            float2 d={v[0][q],v[0][q+1]};
            #pragma unroll
            for(int i=1;i<4;i++) {
                d.x+=v[i][q];
                d.y+=v[i][q+1];
            }
            *reinterpret_cast<float2*>(out+(r*16+blockIdx.z)*264+col+c*8+threadIdx.x%4*2)=d;
        }
    }
}
template<int Width>
__global__ __launch_bounds__(128)
void link_project(const __nv_bfloat16 *x,const __nv_bfloat16 *w,const __nv_bfloat16 *inj,float *out,int m) {
    __shared__ __align__(1024) int8_t tiles[3][(64+Width)*128];
    unsigned base=static_cast<unsigned>(__cvta_generic_to_shared(tiles));
    int col=blockIdx.y*Width;
    if(col==256)link_block<8>(x,inj,m,out,col,base);
    else link_block<Width>(x,w+col*8192,m,out,col,base);
}

inline void project_links(cudaStream_t s,const __nv_bfloat16 *x,const __nv_bfloat16 *w,const __nv_bfloat16 *inj,float *buf,int m) {
    int rows=(m+63)/64;
    if(m<=128) link_project<32><<<dim3(rows,inj?9:8,16),128,0,s>>>(x,w,inj,buf,m);
    else link_project<64><<<dim3(rows,inj?5:4,16),128,0,s>>>(x,w,inj,buf,m);
}
}
