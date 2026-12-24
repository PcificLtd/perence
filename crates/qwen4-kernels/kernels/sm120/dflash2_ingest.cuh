#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

struct DFlash2TapGather {
    const uint4* src;
    uint4* dst;
    int32_t* positions;
    int32_t* slots;
    int32_t rows[256][3];
};

static_assert(sizeof(DFlash2TapGather) == 3104);

extern "C" __global__ __launch_bounds__(256) void dflash2_gather_ingest_sm120(
    const __grid_constant__ DFlash2TapGather plan) {
    const uint32_t row = blockIdx.y;
    const uint32_t column = blockIdx.x * 256 + threadIdx.x;
    const uint64_t source = plan.rows[row][0];
    plan.dst[row * 1280 + column] = plan.src[source * 1280 + column];
    if (column == 0) {
        plan.positions[row] = plan.rows[row][1];
        plan.slots[row] = plan.rows[row][2];
    }
}
