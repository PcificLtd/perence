#pragma once
#include <cuda_runtime.h>

namespace q4_plan {

constexpr int experts=256;
constexpr unsigned full_warp=0xffffffffu;

template <int Rows> constexpr int partitions = Rows == 8 ? 1 : Rows >= 64 ? 32 : Rows / 2;
template <int Rows> constexpr int workers = Rows == 8 ? experts : partitions<Rows> * 32;

template <int Rows>
static __global__ void plan(const int *__restrict__ ids, int *__restrict__ sorted, int4 *__restrict__ tiles,
                            int slots) {
    constexpr int parts = partitions<Rows>;
    constexpr int threads = workers<Rows>;
    __shared__ int hist[parts][experts];
    __shared__ int2 prefixes[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int part = parts == 1 ? 0 : blockIdx.x;
    int *counts = hist[parts == 1 ? 0 : warp];
    if constexpr (parts == 1) {
        counts[tid] = 0;
        __syncthreads();
    } else {
        for (int i = lane; i < experts; i += 32)
            counts[i] = 0;
        __syncwarp();
    }
#pragma unroll 4
    for (int i = tid; i < slots; i += threads)
        atomicAdd(&counts[ids[i] & 255], 1);
    __syncthreads();
    int count = 0, before = 0, n = 0, a = 0, b = 0;
    if (tid < experts) {
#pragma unroll
        for (int j = 0; j < parts; ++j) {
            int v = hist[j][tid];
            count += v;
            if (j < part) before += v;
        }
        n = (count + Rows - 1) / Rows;
        a = count;
        b = n;
#pragma unroll
        for (int step = 1; step < 32; step *= 2) {
            int l = __shfl_up_sync(full_warp, a, step);
            int r = __shfl_up_sync(full_warp, b, step);
            if (lane >= step) {
                a += l;
                b += r;
            }
        }
        if (lane == 31) prefixes[warp] = {a, b};
    }
    __syncthreads();
    if (tid < experts) {
#pragma unroll
        for (int j = 0; j < 7; ++j) {
            if (j < warp) {
                a += prefixes[j].x;
                b += prefixes[j].y;
            }
        }
        hist[0][tid] = a - count + before;
        if (!part) {
            if (tid == experts - 1) tiles[0] = make_int4(b, 0, 0, 0);
            for (int r = 0; r < n; ++r) {
                int rest = count - r * Rows;
                tiles[1 + b - n + r] = make_int4(tid, a - rest, rest < Rows ? rest : Rows, rest > Rows);
            }
        }
    }
    __syncthreads();
#pragma unroll 4
    for (int i = (warp * parts + part) * 32 + lane; i < slots; i += threads * parts)
        sorted[atomicAdd(&hist[0][ids[i] & 255], 1)] = i;
}

}
