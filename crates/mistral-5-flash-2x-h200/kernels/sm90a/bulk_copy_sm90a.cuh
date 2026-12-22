#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

__device__ __forceinline__ void h200_bulk_to_shared(
    void* dst, const void* src, uint32_t bytes, uint64_t* barrier
) {
    const uint32_t shared = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    const uint32_t address = static_cast<uint32_t>(__cvta_generic_to_shared(barrier));
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1], %2, [%3];"
                 :: "r"(shared), "l"(src), "r"(bytes), "r"(address) : "memory");
}
