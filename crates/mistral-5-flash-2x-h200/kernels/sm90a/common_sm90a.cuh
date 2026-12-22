#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ != 900 || !defined(__CUDA_ARCH_FEAT_SM90_ALL))
#error "common_sm90a.cuh requires sm_90a"
#endif

__host__ __device__ constexpr uint32_t h200_expert_tile_rows(uint32_t routes) {
    return routes > 20480u ? 64u : routes > 10240u ? 48u : 32u;
}

__device__ __forceinline__ uint4 h200_load_u4(const void* ptr) {
    return *reinterpret_cast<const uint4*>(ptr);
}

__device__ __forceinline__ float4 h200_load_f4(const float* ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

__device__ __forceinline__ void h200_store_u4(void* ptr, uint4 value) {
    *reinterpret_cast<uint4*>(ptr) = value;
}

__device__ __forceinline__ void h200_store_f4(float* ptr, float4 value) {
    *reinterpret_cast<float4*>(ptr) = value;
}

__device__ __forceinline__ uint4 h200_ld_l2_256b_evict_first_u4(const void* ptr) {
    uint4 value;
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 0f3F800000;" : "=l"(policy));
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
        : "l"(ptr), "l"(policy)
    );
    return value;
}

__device__ __forceinline__ uint32_t h200_ld_l2_256b_evict_first_u32(const void* ptr) {
    uint32_t value;
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 0f3F800000;" : "=l"(policy));
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(value)
        : "l"(ptr), "l"(policy)
    );
    return value;
}

__device__ __forceinline__ void h200_red_add_v2_f32(float* ptr, float x, float y) {
    asm volatile(
        "red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};"
        :: "l"(ptr), "f"(x), "f"(y)
        : "memory"
    );
}

__device__ __forceinline__ float2 h200_fp8x2_to_f32x2(uint16_t packed) {
    const __half2 value = __half2(__nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(packed), __NV_E4M3));
    return __half22float2(value);
}

__device__ __forceinline__ uint16_t h200_f32x2_to_fp8x2(float x, float y, float scale) {
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(
        make_float2(x * scale, y * scale), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ __nv_bfloat162 h200_f32x2_to_bf16x2(float x, float y) {
    return __floats2bfloat162_rn(x, y);
}

__device__ __forceinline__ float2 h200_bf16x2_to_f32x2(__nv_bfloat162 value) {
    return __bfloat1622float2(value);
}

__device__ __forceinline__ float h200_warp_reduce_sum(float value) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ __forceinline__ uint32_t h200_warp_reduce_add_u32(uint32_t value) {
    uint32_t result;
    asm volatile(
        "redux.sync.add.u32 %0, %1, 0xffffffff;"
        : "=r"(result)
        : "r"(value)
    );
    return result;
}

__device__ __forceinline__ void h200_cp_async_cg_16(void* shared_dst, const void* global_src) {
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(shared_dst));
    asm volatile(
        "cp.async.cg.shared.global.L2::256B [%0], [%1], 16;"
        :: "r"(dst), "l"(global_src)
        : "memory"
    );
}

__device__ __forceinline__ void h200_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void h200_cp_async_wait() {
    static_assert(N >= 0, "negative wait group");
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ void h200_mbarrier_init(uint64_t* barrier, uint32_t arrivals) {
    const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    asm volatile(
        "mbarrier.init.shared::cta.b64 [%0], %1;"
        :: "r"(address), "r"(arrivals)
        : "memory"
    );
}

__device__ __forceinline__ void h200_mbarrier_inval(uint64_t* barrier) {
    const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    asm volatile(
        "mbarrier.inval.shared::cta.b64 [%0];"
        :: "r"(address)
        : "memory"
    );
}

__device__ __forceinline__ void h200_mbarrier_expect_tx(uint64_t* barrier, uint32_t bytes) {
    const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    asm volatile(
        "{\n"
        ".reg .b64 state;\n"
        "mbarrier.arrive.expect_tx.shared::cta.b64 state, [%0], %1;\n"
        "}"
        :: "r"(address), "r"(bytes)
        : "memory"
    );
}

__device__ __forceinline__ void h200_mbarrier_arrive(uint64_t* barrier) {
    const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    asm volatile(
        "{\n"
        ".reg .b64 state;\n"
        "mbarrier.arrive.shared::cta.b64 state, [%0];\n"
        "}"
        :: "r"(address)
        : "memory"
    );
}

__device__ __forceinline__ void h200_mbarrier_wait(uint64_t* barrier, uint32_t phase) {
    const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "H200_MBARRIER_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra H200_MBARRIER_WAIT_%=;\n"
        "}"
        :: "r"(address), "r"(phase)
        : "memory"
    );
}

__device__ __forceinline__ void h200_tma_tensor_2d(
    void* shared_dst, const CUtensorMap* tensor_map,
    uint32_t x, uint32_t y, uint64_t* barrier
) {
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(shared_dst));
    const uint32_t bar = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];"
        :: "r"(dst), "l"(tensor_map), "r"(x), "r"(y), "r"(bar)
        : "memory"
    );
}

__device__ __forceinline__ uint32_t h200_cluster_rank_x() {
    uint32_t rank;
    asm volatile("mov.u32 %0, %%cluster_ctaid.x;" : "=r"(rank));
    return rank;
}

__device__ __forceinline__ void h200_cluster_sync() {
    asm volatile(
        "barrier.cluster.arrive.aligned;\n"
        "barrier.cluster.wait.aligned;"
        ::: "memory"
    );
}

__device__ __forceinline__ void h200_mbarrier_arrive_cluster(
    uint64_t* barrier, uint32_t target_cta
) {
    const uint32_t local = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    uint32_t remote = 0u;
    asm volatile(
        "mapa.shared::cluster.u32 %0, %1, %2;"
        : "=r"(remote)
        : "r"(local), "r"(target_cta)
    );
    asm volatile(
        "mbarrier.arrive.shared::cluster.b64 _, [%0];"
        :: "r"(remote)
        : "memory"
    );
}

__device__ __forceinline__ void h200_tma_tensor_2d_mcast(
    void* shared_dst, const CUtensorMap* tensor_map,
    uint32_t x, uint32_t y, uint64_t* barrier, uint16_t cta_mask
) {
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(shared_dst));
    const uint32_t bar = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.multicast::cluster "
        "[%0], [%1, {%2, %3}], [%4], %5;"
        :: "r"(dst), "l"(tensor_map), "r"(x), "r"(y), "r"(bar), "h"(cta_mask)
        : "memory"
    );
}

template <uint32_t N>
__device__ __forceinline__ void h200_setmaxnreg_inc() {
    static_assert(N >= 24 && N <= 256 && (N & 7u) == 0, "invalid register count");
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(N) : "memory");
}

template <uint32_t N>
__device__ __forceinline__ void h200_setmaxnreg_dec() {
    static_assert(N >= 24 && N <= 256 && (N & 7u) == 0, "invalid register count");
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ void h200_pdl_wait() {
    cudaGridDependencySynchronize();
}

__device__ __forceinline__ void h200_pdl_trigger() {
    cudaTriggerProgrammaticLaunchCompletion();
}
