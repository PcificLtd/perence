#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

struct KvFp8PrivatePages {
    uint64_t layers[10][4];
    uint32_t pages[256];
};

static_assert(sizeof(KvFp8PrivatePages) == 1344);

extern "C" __global__ __launch_bounds__(256) void kv_fp8_scrub_private_pages_sm120(
    const __grid_constant__ KvFp8PrivatePages plan) {
    const uint64_t page = plan.pages[blockIdx.x];
    const uint64_t row = page * 512 + threadIdx.x;
    uint4* k = reinterpret_cast<uint4*>(plan.layers[blockIdx.y][0]);
    uint4* v = reinterpret_cast<uint4*>(plan.layers[blockIdx.y][1]);
    const uint4 zero = make_uint4(0, 0, 0, 0);
    k[row] = zero;
    v[row] = zero;
    k[row + 256] = zero;
    v[row + 256] = zero;
    if (threadIdx.x < 8) {
        const uint64_t scale = page * 8 + threadIdx.x;
        reinterpret_cast<uint4*>(plan.layers[blockIdx.y][2])[scale] = zero;
        reinterpret_cast<uint4*>(plan.layers[blockIdx.y][3])[scale] = zero;
    }
}
