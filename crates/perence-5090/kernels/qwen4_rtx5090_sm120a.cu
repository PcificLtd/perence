#include <cstdint>
#define QWEN4_WIDE_L2_SM120A 1
#ifndef QWEN4_PRO6000_SM120A
#define QWEN4_L2_96MB_STREAM_EXPERTS 1
#endif
#define QWEN4_LD_L2_256B_DEFINED 1
__device__ __forceinline__ uint4 ld_l2_256b_u4_sm120(const uint4* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
#else
    v = __ldg(ptr);
#endif
    return v;
}

__device__ __forceinline__ uint4 ld_cs_u4_pol_5090(const uint4* ptr, uint64_t pol) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol)
    );
#else
    v = __ldg(ptr);
#endif
    return v;
}

__device__ __forceinline__ void cp_async_cg_16b_evict_first_5090(
    void* smem_ptr, const void* gmem_ptr, uint64_t pol
) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && (__CUDA_ARCH__ != 1210)
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
        : : "r"(saddr), "l"(gmem_ptr), "l"(pol) : "memory"
    );
#else
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        : : "r"(saddr), "l"(gmem_ptr) : "memory"
    );
#endif
}

__device__ __forceinline__ void cp_async_ca_8b_5090(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8;\n"
        : : "r"(saddr), "l"(gmem_ptr) : "memory"
    );
}

#include "../../qwen4-kernels/kernels/qwen4_sm120.cu"

#include "wide_sm120a.cuh"
#include "grouped_fp16.cuh"
