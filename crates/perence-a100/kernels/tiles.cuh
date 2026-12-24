#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace q4_tiles {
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

}
