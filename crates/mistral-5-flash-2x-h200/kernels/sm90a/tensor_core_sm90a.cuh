#pragma once

#include "common_sm90a.cuh"
#include "h200_engine_api.h"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#define H200_WGMMA_D16_REGISTERS \
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}"
#define H200_WGMMA_D16_INOUT \
    "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), \
    "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), \
    "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), \
    "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15])
#define H200_WGMMA_D16_OUT \
    "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3]), \
    "=f"(acc[4]), "=f"(acc[5]), "=f"(acc[6]), "=f"(acc[7]), \
    "=f"(acc[8]), "=f"(acc[9]), "=f"(acc[10]), "=f"(acc[11]), \
    "=f"(acc[12]), "=f"(acc[13]), "=f"(acc[14]), "=f"(acc[15])
#define H200_WGMMA_D_REGISTERS "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
#define H200_WGMMA_D_INOUT \
    "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), \
    "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), \
    "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), \
    "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), \
    "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), \
    "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), \
    "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), \
    "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31])
#define H200_WGMMA_D_OUT \
    "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3]), \
    "=f"(acc[4]), "=f"(acc[5]), "=f"(acc[6]), "=f"(acc[7]), \
    "=f"(acc[8]), "=f"(acc[9]), "=f"(acc[10]), "=f"(acc[11]), \
    "=f"(acc[12]), "=f"(acc[13]), "=f"(acc[14]), "=f"(acc[15]), \
    "=f"(acc[16]), "=f"(acc[17]), "=f"(acc[18]), "=f"(acc[19]), \
    "=f"(acc[20]), "=f"(acc[21]), "=f"(acc[22]), "=f"(acc[23]), \
    "=f"(acc[24]), "=f"(acc[25]), "=f"(acc[26]), "=f"(acc[27]), \
    "=f"(acc[28]), "=f"(acc[29]), "=f"(acc[30]), "=f"(acc[31])
#define H200_WGMMA_D64_REGISTERS \
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15," \
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31," \
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47," \
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}"
#define H200_WGMMA_D64_INOUT \
    "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3]), \
    "+f"(acc[4]), "+f"(acc[5]), "+f"(acc[6]), "+f"(acc[7]), \
    "+f"(acc[8]), "+f"(acc[9]), "+f"(acc[10]), "+f"(acc[11]), \
    "+f"(acc[12]), "+f"(acc[13]), "+f"(acc[14]), "+f"(acc[15]), \
    "+f"(acc[16]), "+f"(acc[17]), "+f"(acc[18]), "+f"(acc[19]), \
    "+f"(acc[20]), "+f"(acc[21]), "+f"(acc[22]), "+f"(acc[23]), \
    "+f"(acc[24]), "+f"(acc[25]), "+f"(acc[26]), "+f"(acc[27]), \
    "+f"(acc[28]), "+f"(acc[29]), "+f"(acc[30]), "+f"(acc[31]), \
    "+f"(acc[32]), "+f"(acc[33]), "+f"(acc[34]), "+f"(acc[35]), \
    "+f"(acc[36]), "+f"(acc[37]), "+f"(acc[38]), "+f"(acc[39]), \
    "+f"(acc[40]), "+f"(acc[41]), "+f"(acc[42]), "+f"(acc[43]), \
    "+f"(acc[44]), "+f"(acc[45]), "+f"(acc[46]), "+f"(acc[47]), \
    "+f"(acc[48]), "+f"(acc[49]), "+f"(acc[50]), "+f"(acc[51]), \
    "+f"(acc[52]), "+f"(acc[53]), "+f"(acc[54]), "+f"(acc[55]), \
    "+f"(acc[56]), "+f"(acc[57]), "+f"(acc[58]), "+f"(acc[59]), \
    "+f"(acc[60]), "+f"(acc[61]), "+f"(acc[62]), "+f"(acc[63])
#define H200_WGMMA_D64_OUT \
    "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3]), \
    "=f"(acc[4]), "=f"(acc[5]), "=f"(acc[6]), "=f"(acc[7]), \
    "=f"(acc[8]), "=f"(acc[9]), "=f"(acc[10]), "=f"(acc[11]), \
    "=f"(acc[12]), "=f"(acc[13]), "=f"(acc[14]), "=f"(acc[15]), \
    "=f"(acc[16]), "=f"(acc[17]), "=f"(acc[18]), "=f"(acc[19]), \
    "=f"(acc[20]), "=f"(acc[21]), "=f"(acc[22]), "=f"(acc[23]), \
    "=f"(acc[24]), "=f"(acc[25]), "=f"(acc[26]), "=f"(acc[27]), \
    "=f"(acc[28]), "=f"(acc[29]), "=f"(acc[30]), "=f"(acc[31]), \
    "=f"(acc[32]), "=f"(acc[33]), "=f"(acc[34]), "=f"(acc[35]), \
    "=f"(acc[36]), "=f"(acc[37]), "=f"(acc[38]), "=f"(acc[39]), \
    "=f"(acc[40]), "=f"(acc[41]), "=f"(acc[42]), "=f"(acc[43]), \
    "=f"(acc[44]), "=f"(acc[45]), "=f"(acc[46]), "=f"(acc[47]), \
    "=f"(acc[48]), "=f"(acc[49]), "=f"(acc[50]), "=f"(acc[51]), \
    "=f"(acc[52]), "=f"(acc[53]), "=f"(acc[54]), "=f"(acc[55]), \
    "=f"(acc[56]), "=f"(acc[57]), "=f"(acc[58]), "=f"(acc[59]), \
    "=f"(acc[60]), "=f"(acc[61]), "=f"(acc[62]), "=f"(acc[63])

namespace h200_tensor {

__device__ __forceinline__ uint64_t descriptor_sw128(
    const void* pointer, uint32_t leading_bytes, uint32_t stride_bytes
) {
    const uint64_t address = static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
    return ((address & 0x3ffffu) >> 4) |
        ((static_cast<uint64_t>((leading_bytes >> 4) & 0x3fffu)) << 16) |
        ((static_cast<uint64_t>((stride_bytes >> 4) & 0x3fffu)) << 32) |
        (1ull << 62);
}

inline H200Status encode_tma_2d(
    CUtensorMap* map,
    CUtensorMapDataType dtype,
    const void* ptr,
    uint64_t dim0,
    uint64_t dim1,
    uint64_t stride0_bytes,
    uint32_t box0,
    uint32_t box1,
    CUtensorMapSwizzle swizzle
) {
    if (map == nullptr || ptr == nullptr || dim0 == 0 || dim1 == 0 ||
        box0 == 0 || box1 == 0 || (stride0_bytes & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(ptr) & 15u) != 0) {
        return H200_ERR_INVALID;
    }
    const cuuint64_t global_dim[2] = {dim0, dim1};
    const cuuint64_t global_strides[1] = {stride0_bytes};
    const cuuint32_t box_dim[2] = {box0, box1};
    const cuuint32_t elem_strides[2] = {1u, 1u};
    const CUresult result = cuTensorMapEncodeTiled(
        map,
        dtype,
        2u,
        const_cast<void*>(ptr),
        global_dim,
        global_strides,
        box_dim,
        elem_strides,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        swizzle,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
    );
    return result == CUDA_SUCCESS ? H200_OK : H200_ERR_CUDA;
}

__device__ __forceinline__ void proxy_fence() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void fence() {
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void commit() {
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wait() {
    static_assert(N >= 0, "negative wait group");
    asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
}

template <int BarId>
__device__ __forceinline__ void wg_bar_sync() {
    static_assert(BarId >= 1 && BarId <= 15, "invalid named barrier");
    asm volatile("bar.sync %0, 128;" :: "n"(BarId) : "memory");
}

__device__ __forceinline__ void pipeline_init_barriers(
    uint64_t* full_bars, uint64_t* empty_bars, int stages,
    uint32_t full_arrivals, uint32_t empty_arrivals
) {
    if (threadIdx.x == 0u) {
        for (int s = 0; s < stages; ++s) {
            h200_mbarrier_init(&full_bars[s], full_arrivals);
            h200_mbarrier_init(&empty_bars[s], empty_arrivals);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
}

__device__ __forceinline__ void pipeline_inval_barriers(
    uint64_t* full_bars, uint64_t* empty_bars, int stages
) {
    if (threadIdx.x == 0u) {
        for (int s = 0; s < stages; ++s) {
            h200_mbarrier_inval(&full_bars[s]);
            h200_mbarrier_inval(&empty_bars[s]);
        }
    }
}

__device__ __forceinline__ void pipeline_producer_acquire(
    uint64_t* empty_bars, int stage, int iter, int stages
) {
    if (iter >= stages) {
        const uint32_t phase = static_cast<uint32_t>((iter / stages - 1) & 1);
        h200_mbarrier_wait(&empty_bars[stage], phase);
    }
}

__device__ __forceinline__ void pipeline_consumer_wait(
    uint64_t* full_bars, int stage, int iter, int stages
) {
    const uint32_t phase = static_cast<uint32_t>((iter / stages) & 1);
    h200_mbarrier_wait(&full_bars[stage], phase);
}

__device__ __forceinline__ void pipeline_consumer_release(uint64_t* empty_bars, int stage) {
    h200_mbarrier_arrive(&empty_bars[stage]);
}

template <int ScaleD>
__device__ __forceinline__ void mma_fp8_m64n32k32_ss(
    float (&acc)[16], uint64_t a_descriptor, uint64_t b_descriptor
) {
    static_assert(ScaleD == 0 || ScaleD == 1, "invalid scale_d");
    if constexpr (ScaleD == 0) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
            H200_WGMMA_D16_REGISTERS ", %16, %17, 0, 1, 1;"
            : H200_WGMMA_D16_OUT
            : "l"(a_descriptor), "l"(b_descriptor)
            : "memory"
        );
    } else {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
            H200_WGMMA_D16_REGISTERS ", %16, %17, 1, 1, 1;"
            : H200_WGMMA_D16_INOUT
            : "l"(a_descriptor), "l"(b_descriptor)
            : "memory"
        );
    }
}

template <int ScaleD>
__device__ __forceinline__ void mma_fp8_m64n64k32_ss(
    float (&acc)[32], uint64_t a_descriptor, uint64_t b_descriptor
) {
    static_assert(ScaleD == 0 || ScaleD == 1, "invalid scale_d");
    if constexpr (ScaleD == 0) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
            H200_WGMMA_D_REGISTERS ", %32, %33, 0, 1, 1;"
            : H200_WGMMA_D_OUT
            : "l"(a_descriptor), "l"(b_descriptor)
            : "memory"
        );
    } else {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
            H200_WGMMA_D_REGISTERS ", %32, %33, 1, 1, 1;"
            : H200_WGMMA_D_INOUT
            : "l"(a_descriptor), "l"(b_descriptor)
            : "memory"
        );
    }
}

template <int ScaleD>
__device__ __forceinline__ void mma_fp8_m64n8k32_rs(
    float (&acc)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint64_t b_descriptor
) {
    static_assert(ScaleD == 0 || ScaleD == 1, "invalid scale_d");
    if constexpr (ScaleD == 0) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 0, 1, 1;"
            : "=f"(acc[0]), "=f"(acc[1]), "=f"(acc[2]), "=f"(acc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b_descriptor)
            : "memory"
        );
    } else {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, 1, 1, 1;"
            : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b_descriptor)
            : "memory"
        );
    }
}

template <int ScaleD>
__device__ __forceinline__ void mma_fp8_m64n32k32_rs(
    float (&acc)[16], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint64_t b_descriptor
) {
    static_assert(ScaleD == 0 || ScaleD == 1, "invalid scale_d");
    if constexpr (ScaleD == 0) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
            H200_WGMMA_D16_REGISTERS ", {%16,%17,%18,%19}, %20, 0, 1, 1;"
            : H200_WGMMA_D16_OUT
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b_descriptor)
            : "memory"
        );
    } else {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
            H200_WGMMA_D16_REGISTERS ", {%16,%17,%18,%19}, %20, 1, 1, 1;"
            : H200_WGMMA_D16_INOUT
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(b_descriptor)
            : "memory"
        );
    }
}

template <int ScaleD>
__device__ __forceinline__ void mma_bf16_m64n64k16_ss(
    float (&acc)[32], uint64_t a_descriptor, uint64_t b_descriptor
) {
    static_assert(ScaleD == 0 || ScaleD == 1, "invalid scale_d");
    if constexpr (ScaleD == 0) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
            H200_WGMMA_D_REGISTERS ", %32, %33, 0, 1, 1, 0, 0;"
            : H200_WGMMA_D_OUT
            : "l"(a_descriptor), "l"(b_descriptor)
            : "memory"
        );
    } else {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
            H200_WGMMA_D_REGISTERS ", %32, %33, 1, 1, 1, 0, 0;"
            : H200_WGMMA_D_INOUT
            : "l"(a_descriptor), "l"(b_descriptor)
            : "memory"
        );
    }
}

template <int ScaleD>
__device__ __forceinline__ void mma_fp8_m64n128k32_ss(
    float (&acc)[64], uint64_t a_descriptor, uint64_t b_descriptor
) {
    static_assert(ScaleD == 0 || ScaleD == 1, "invalid scale_d");
    if constexpr (ScaleD == 0) {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
            H200_WGMMA_D64_REGISTERS ", %64, %65, 0, 1, 1;"
            : H200_WGMMA_D64_OUT
            : "l"(a_descriptor), "l"(b_descriptor)
            : "memory"
        );
    } else {
        asm volatile(
            "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
            H200_WGMMA_D64_REGISTERS ", %64, %65, 1, 1, 1;"
            : H200_WGMMA_D64_INOUT
            : "l"(a_descriptor), "l"(b_descriptor)
            : "memory"
        );
    }
}

__device__ __forceinline__ void mma_bf16_m64n128k16_ss(
    float (&acc)[64], uint64_t a_descriptor, uint64_t b_descriptor
) {
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        H200_WGMMA_D64_REGISTERS ", %64, %65, 1, 1, 1, 0, 0;"
        : H200_WGMMA_D64_INOUT
        : "l"(a_descriptor), "l"(b_descriptor)
        : "memory"
    );
}

}

#undef H200_WGMMA_D64_OUT
#undef H200_WGMMA_D64_INOUT
#undef H200_WGMMA_D64_REGISTERS
#undef H200_WGMMA_D_OUT
#undef H200_WGMMA_D_INOUT
#undef H200_WGMMA_D_REGISTERS
#undef H200_WGMMA_D16_OUT
#undef H200_WGMMA_D16_INOUT
#undef H200_WGMMA_D16_REGISTERS
