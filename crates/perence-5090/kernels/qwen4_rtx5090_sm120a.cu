// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd
//
// RTX 5090 (`sm_120a`, 170 SMs, 96 MiB L2 / 60 MiB persisting, 1.73 TB/s GDDR7) kernel overlay.
// Layers cleanly on top of `crates/qwen4-kernels/kernels/qwen4_sm120.cu` so Spark GB10 (`sm_121a`)
// stays untouched while `perence-5090` gets wide-L2 1-strip and 2-strip persistent TMA MoE
// down-reduce kernels with register-pipelined `ld_cs_u4_sm120` (L2 evict_first) and PDL.

// Enable 256B L2 prefetching on wide-L2 discrete Blackwell GPUs (96 MiB RTX 5090, 128 MiB PRO 6000)
// while keeping GB10 (`sm_121a`, 24 MiB L2) on its proven `ld_cs_u4_sm120` evict-first path.
#define QWEN4_WIDE_L2_SM120A 1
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

#include "../../qwen4-kernels/kernels/qwen4_sm120.cu"

#include "wide_sm120a.cuh"
