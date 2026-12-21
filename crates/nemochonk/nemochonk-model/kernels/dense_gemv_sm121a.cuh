#pragma once

#include "common_sm121a.cuh"

template <int MAX_B, int SMEM_STRIDE>
__device__ __forceinline__ void nc_nvfp4_accum32_smem(
    const uint4& raw,
    uint16_t sc_raw,
    const uint4 (&s_x)[MAX_B][SMEM_STRIDE],
    int chunk_in_tile,
    int M,
    float (&acc)[MAX_B]
) {
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(sc_raw);
    const int idx0 = smem_x_swiz_u4(chunk_in_tile, 0);
    const int idx1 = smem_x_swiz_u4(chunk_in_tile, 1);
    const int idx2 = smem_x_swiz_u4(chunk_in_tile, 2);
    const int idx3 = smem_x_swiz_u4(chunk_in_tile, 3);

    {
        const __half2 w0 = decode_fp4x2_to_h2(bytes[0]);
        const __half2 w1 = decode_fp4x2_to_h2(bytes[1]);
        const __half2 w2 = decode_fp4x2_to_h2(bytes[2]);
        const __half2 w3 = decode_fp4x2_to_h2(bytes[3]);
        const __half2 w4 = decode_fp4x2_to_h2(bytes[4]);
        const __half2 w5 = decode_fp4x2_to_h2(bytes[5]);
        const __half2 w6 = decode_fp4x2_to_h2(bytes[6]);
        const __half2 w7 = decode_fp4x2_to_h2(bytes[7]);

        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < M) {
                const uint4 xr0 = s_x[b][idx0];
                const uint4 xr1 = s_x[b][idx1];
                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                __half2 a0 = __hmul2(w0, x0[0]);
                a0 = __hfma2(w1, x0[1], a0);
                a0 = __hfma2(w2, x0[2], a0);
                a0 = __hfma2(w3, x0[3], a0);
                a0 = __hfma2(w4, x1[0], a0);
                a0 = __hfma2(w5, x1[1], a0);
                a0 = __hfma2(w6, x1[2], a0);
                a0 = __hfma2(w7, x1[3], a0);
                const float2 f0 = __half22float2(a0);
                acc[b] = fmaf(f0.x + f0.y, sc.x, acc[b]);
            }
        }
    }

    {
        const __half2 w0 = decode_fp4x2_to_h2(bytes[8]);
        const __half2 w1 = decode_fp4x2_to_h2(bytes[9]);
        const __half2 w2 = decode_fp4x2_to_h2(bytes[10]);
        const __half2 w3 = decode_fp4x2_to_h2(bytes[11]);
        const __half2 w4 = decode_fp4x2_to_h2(bytes[12]);
        const __half2 w5 = decode_fp4x2_to_h2(bytes[13]);
        const __half2 w6 = decode_fp4x2_to_h2(bytes[14]);
        const __half2 w7 = decode_fp4x2_to_h2(bytes[15]);

        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < M) {
                const uint4 xr2 = s_x[b][idx2];
                const uint4 xr3 = s_x[b][idx3];
                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                __half2 a1 = __hmul2(w0, x2[0]);
                a1 = __hfma2(w1, x2[1], a1);
                a1 = __hfma2(w2, x2[2], a1);
                a1 = __hfma2(w3, x2[3], a1);
                a1 = __hfma2(w4, x3[0], a1);
                a1 = __hfma2(w5, x3[1], a1);
                a1 = __hfma2(w6, x3[2], a1);
                a1 = __hfma2(w7, x3[3], a1);
                const float2 f1 = __half22float2(a1);
                acc[b] = fmaf(f1.x + f1.y, sc.y, acc[b]);
            }
        }
    }
}

template <int MAX_B, int LANES_PER_ROW, int TILE_K, bool OUT_F32, bool FUSE_RELU2, int CTA_THREADS = 128, int STATIC_K = 0>
__device__ __forceinline__ void nc_gemv_nvfp4_subwarp_core(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_sc,
    float tensor_scale,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y_void,
    int N, int K, int M
) {
    constexpr int ROWS_PER_CTA = CTA_THREADS / LANES_PER_ROW;
    constexpr int TILE_U4 = TILE_K >> 3;
    constexpr int SMEM_STRIDE = TILE_U4 + (TILE_U4 >> 3) + 1;

    if (blockIdx.x * ROWS_PER_CTA >= N) return;
    __shared__ __align__(16) uint4 s_x[MAX_B][SMEM_STRIDE];

    const int tid = threadIdx.x;
    const int sub_row = tid / LANES_PER_ROW;
    const int sub_lane = tid & (LANES_PER_ROW - 1);
    const int row = blockIdx.x * ROWS_PER_CTA + sub_row;

    const int k_eff = (STATIC_K > 0) ? STATIC_K : K;
    const int scales_per_row = k_eff >> 4;
    const uint4* w_row = (row < N) ? reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (k_eff >> 1)) : nullptr;
    const uint32_t* s_row_u32 = (row < N) ? reinterpret_cast<const uint32_t*>(W_sc + (size_t)row * scales_per_row) : nullptr;

    float acc[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

    if constexpr (STATIC_K > 0) {
        constexpr int VEC2_TOTAL = STATIC_K >> 6;
        constexpr int ITERS = VEC2_TOTAL / LANES_PER_ROW;
        uint4x2_nc raw_cur;
        uint32_t sc_cur = 0u;
        if constexpr (MAX_B <= 4) {
            if (row < N) {
                raw_cur = ld_cs_u8_v8(w_row + (sub_lane << 1));
                sc_cur = ld_cs_u32(s_row_u32 + sub_lane);
            }
        }
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < M) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(X + (size_t)b * STATIC_K);
                for (int u = tid; u < TILE_U4; u += CTA_THREADS) {
                    s_x[b][smem_pad_u4(u)] = bf16x8_to_fp16x8(ld_hot_u4(x_u4 + u));
                }
            }
        }
        __syncthreads();

        if (row < N) {
            if constexpr (MAX_B > 4) {
                raw_cur = ld_cs_u8_v8(w_row + (sub_lane << 1));
                sc_cur = ld_cs_u32(s_row_u32 + sub_lane);
            }
            #pragma unroll
            for (int p = 0; p < ITERS; ++p) {
                const int c2 = p * LANES_PER_ROW + sub_lane;
                uint4x2_nc raw_next;
                uint32_t sc_next = 0u;
                if (p + 1 < ITERS) {
                    const int nc2 = (p + 1) * LANES_PER_ROW + sub_lane;
                    raw_next = ld_cs_u8_v8(w_row + (nc2 << 1));
                    sc_next = ld_cs_u32(s_row_u32 + nc2);
                }
                nc_nvfp4_accum32_smem<MAX_B, SMEM_STRIDE>(
                    raw_cur.lo, static_cast<uint16_t>(sc_cur & 0xFFFFu), s_x, c2 << 1, M, acc);
                nc_nvfp4_accum32_smem<MAX_B, SMEM_STRIDE>(
                    raw_cur.hi, static_cast<uint16_t>(sc_cur >> 16), s_x, (c2 << 1) + 1, M, acc);
                if (p + 1 < ITERS) {
                    raw_cur = raw_next;
                    sc_cur = sc_next;
                }
            }
        }
    } else {
        for (int k0 = 0; k0 < K; k0 += TILE_K) {
            const int cur_k = min(TILE_K, K - k0);
            const int cur_u4 = cur_k >> 3;
            const int cur_vec2 = cur_k >> 6;
            const int vec2_base = k0 >> 6;

            #pragma unroll
            for (int b = 0; b < MAX_B; ++b) {
                if (b < M) {
                    const uint4* x_u4 = reinterpret_cast<const uint4*>(X + (size_t)b * K + k0);
                    for (int u = tid; u < cur_u4; u += CTA_THREADS) {
                        s_x[b][smem_pad_u4(u)] = bf16x8_to_fp16x8(ld_hot_u4(x_u4 + u));
                    }
                }
            }
            __syncthreads();

            if (row < N && sub_lane < cur_vec2) {
                int c2 = sub_lane;
                uint4x2_nc raw_cur = ld_cs_u8_v8(w_row + ((vec2_base + c2) << 1));
                uint32_t sc_cur = ld_cs_u32(s_row_u32 + vec2_base + c2);
                #pragma unroll 1
                while (c2 < cur_vec2) {
                    const int next_c2 = c2 + LANES_PER_ROW;
                    uint4x2_nc raw_next;
                    uint32_t sc_next = 0u;
                    if (next_c2 < cur_vec2) {
                        raw_next = ld_cs_u8_v8(w_row + ((vec2_base + next_c2) << 1));
                        sc_next = ld_cs_u32(s_row_u32 + vec2_base + next_c2);
                    }
                    nc_nvfp4_accum32_smem<MAX_B, SMEM_STRIDE>(
                        raw_cur.lo, static_cast<uint16_t>(sc_cur & 0xFFFFu), s_x, c2 << 1, M, acc);
                    nc_nvfp4_accum32_smem<MAX_B, SMEM_STRIDE>(
                        raw_cur.hi, static_cast<uint16_t>(sc_cur >> 16), s_x, (c2 << 1) + 1, M, acc);
                    raw_cur = raw_next;
                    sc_cur = sc_next;
                    c2 = next_c2;
                }
            }
            if (k0 + TILE_K < K) __syncthreads();
        }
    }

    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < M) {
            float sum = acc[b];
            if constexpr (LANES_PER_ROW >= 32) sum += __shfl_down_sync(0xffffffffu, sum, 16);
            if constexpr (LANES_PER_ROW >= 16) sum += __shfl_down_sync(0xffffffffu, sum, 8);
            if constexpr (LANES_PER_ROW >= 8)  sum += __shfl_down_sync(0xffffffffu, sum, 4);
            if constexpr (LANES_PER_ROW >= 4)  sum += __shfl_down_sync(0xffffffffu, sum, 2);
            sum += __shfl_down_sync(0xffffffffu, sum, 1);
            if (row < N && sub_lane == 0) {
                sum *= tensor_scale;
                if constexpr (FUSE_RELU2) {
                    sum = clamped_relu2_f(sum);
                }
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(Y_void)[(size_t)b * N + row] = sum;
                } else {
                    reinterpret_cast<__nv_bfloat16*>(Y_void)[(size_t)b * N + row] = f32_to_bf16(sum);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_bf16_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 32, 2048, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_bf16_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 32, 2048, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_bf16_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 32, 2048, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 4) void nc_gemv_nvfp4_bf16_b5(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<5, 32, 2048, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_bf16_b6(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<6, 32, 2048, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_bf16_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<8, 32, 2048, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k4096_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 32, 4096, false, false, 128, 4096>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 4) void nc_gemv_nvfp4_k4096_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 32, 4096, false, false, 128, 4096>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 2) void nc_gemv_nvfp4_k4096_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 32, 4096, false, false, 128, 4096>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 2) void nc_gemv_nvfp4_k4096_b5(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<5, 32, 2048, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 2) void nc_gemv_nvfp4_k4096_b6(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<6, 32, 2048, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k3072_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 16, 3072, false, false, 128, 3072>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k3072_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 16, 3072, false, false, 128, 3072>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k3072_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 16, 3072, false, false, 128, 3072>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 2) void nc_gemv_nvfp4_k3072_b5(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<5, 16, 3072, false, false, 128, 3072>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 2) void nc_gemv_nvfp4_k3072_b6(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<6, 16, 3072, false, false, 128, 3072>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k3072_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<8, 16, 1536, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(64, 12) void nc_gemv_nvfp4_k3072_r4_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 16, 3072, false, false, 64, 3072>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(64, 6) void nc_gemv_nvfp4_k3072_r4_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 16, 3072, false, false, 64, 3072>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(64, 3) void nc_gemv_nvfp4_k3072_r4_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 16, 3072, false, false, 64, 3072>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k3072_relu2_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 16, 3072, false, true, 128, 3072>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k3072_relu2_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 16, 3072, false, true, 128, 3072>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k3072_relu2_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 16, 3072, false, true, 128, 3072>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 2) void nc_gemv_nvfp4_k3072_relu2_b5(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<5, 16, 3072, false, true, 128, 3072>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 2) void nc_gemv_nvfp4_k3072_relu2_b6(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<6, 16, 3072, false, true, 128, 3072>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k3072_relu2_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<8, 16, 1536, false, true>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k2048_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 16, 2048, false, false, 128, 2048>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k2048_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 16, 2048, false, false, 128, 2048>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 4) void nc_gemv_nvfp4_k2048_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 16, 2048, false, false, 128, 2048>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k2048_b5(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<5, 16, 2048, false, false, 128, 2048>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 2) void nc_gemv_nvfp4_k2048_b6(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<6, 16, 2048, false, false, 128, 2048>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k2048_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<8, 16, 2048, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k1536_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 8, 1536, false, false, 128, 1536>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k1536_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 8, 1536, false, false, 128, 1536>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k1536_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 8, 1536, false, false, 128, 1536>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 4) void nc_gemv_nvfp4_k1536_b5(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<5, 8, 1536, false, false, 128, 1536>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k1536_b6(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<6, 8, 1536, false, false, 128, 1536>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k1536_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<8, 8, 1536, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(64, 12) void nc_gemv_nvfp4_k1536_r8_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 8, 1536, false, false, 64, 1536>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(64, 8) void nc_gemv_nvfp4_k1536_r8_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 8, 1536, false, false, 64, 1536>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(64, 6) void nc_gemv_nvfp4_k1536_r8_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 8, 1536, false, false, 64, 1536>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(32, 16) void nc_gemv_nvfp4_k384_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 2, 384, false, false, 32, 384>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(32, 16) void nc_gemv_nvfp4_k384_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 2, 384, false, false, 32, 384>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(32, 12) void nc_gemv_nvfp4_k384_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 2, 384, false, false, 32, 384>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(32, 8) void nc_gemv_nvfp4_k384_b5(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<5, 2, 384, false, false, 32, 384>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(32, 6) void nc_gemv_nvfp4_k384_b6(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<6, 2, 384, false, false, 32, 384>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(32, 4) void nc_gemv_nvfp4_k384_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<8, 2, 384, false, false, 32, 384>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k768_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 4, 768, false, false, 128, 768>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k768_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 4, 768, false, false, 128, 768>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k768_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 4, 768, false, false, 128, 768>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k768_b5(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<5, 4, 768, false, false, 128, 768>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k768_b6(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<6, 4, 768, false, false, 128, 768>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k768_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<8, 4, 768, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(32, 16) void nc_gemv_nvfp4_k768_r8_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 4, 768, false, false, 32, 768>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(32, 16) void nc_gemv_nvfp4_k768_r8_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 4, 768, false, false, 32, 768>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(32, 12) void nc_gemv_nvfp4_k768_r8_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 4, 768, false, false, 32, 768>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_f32_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 16, 3072, true, false, 128, 3072>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_f32_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 16, 3072, true, false, 128, 3072>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 2) void nc_gemv_nvfp4_f32_b5(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<5, 16, 3072, true, false, 128, 3072>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 2) void nc_gemv_nvfp4_f32_b6(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<6, 16, 3072, true, false, 128, 3072>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_f32_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 16, 3072, true, false, 128, 3072>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_f32_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<8, 16, 1536, true, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

// K-generic FP32-output NVFP4 GEMV family (TILE_K=2048). Same tiling and batch bins as
// nc_gemv_nvfp4_bf16_b*, but writes float [M, N] output. Works for any K multiple of 64
// (covers dense.w2 K=6144/12288, latent_up K=768, and any other non-specialized K).
extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_f32_any_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 32, 2048, true, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_f32_any_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 32, 2048, true, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_f32_any_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 32, 2048, true, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 4) void nc_gemv_nvfp4_f32_any_b5(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<5, 32, 2048, true, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_f32_any_b6(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<6, 32, 2048, true, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_f32_any_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<8, 32, 2048, true, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

// K=768 FP32-output NVFP4 GEMV family (TP2 GDP wo K = NC_GDP_OUT_DIM = 768).
extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k768_f32_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 4, 768, true, false, 128, 768>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k768_f32_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 4, 768, true, false, 128, 768>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k768_f32_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 4, 768, true, false, 128, 768>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k768_f32_b5(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<5, 4, 768, true, false, 128, 768>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k768_f32_b6(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<6, 4, 768, true, false, 128, 768>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k768_f32_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<8, 4, 768, true, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(32, 16) void nc_gemv_nvfp4_k768_f32_r8_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 4, 768, true, false, 32, 768>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(32, 16) void nc_gemv_nvfp4_k768_f32_r8_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 4, 768, true, false, 32, 768>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(32, 12) void nc_gemv_nvfp4_k768_f32_r8_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 4, 768, true, false, 32, 768>(W_u8, W_sc, ts, X, Y, N, K, M); }

// K=1536 FP32-output NVFP4 GEMV family (TP1 GDP wo K = NC_GDP_OUT_DIM = 1536).
extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k1536_f32_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 8, 1536, true, false, 128, 1536>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k1536_f32_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 8, 1536, true, false, 128, 1536>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k1536_f32_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 8, 1536, true, false, 128, 1536>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 4) void nc_gemv_nvfp4_k1536_f32_b5(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<5, 8, 1536, true, false, 128, 1536>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k1536_f32_b6(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<6, 8, 1536, true, false, 128, 1536>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k1536_f32_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<8, 8, 1536, true, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(64, 12) void nc_gemv_nvfp4_k1536_f32_r8_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 8, 1536, true, false, 64, 1536>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(64, 8) void nc_gemv_nvfp4_k1536_f32_r8_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 8, 1536, true, false, 64, 1536>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(64, 6) void nc_gemv_nvfp4_k1536_f32_r8_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 8, 1536, true, false, 64, 1536>(W_u8, W_sc, ts, X, Y, N, K, M); }

// K=2048 FP32-output NVFP4 GEMV family (TP2 DSA wo and MoE shared_w2 K = 2048).
extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k2048_f32_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 16, 2048, true, false, 128, 2048>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k2048_f32_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 16, 2048, true, false, 128, 2048>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 4) void nc_gemv_nvfp4_k2048_f32_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 16, 2048, true, false, 128, 2048>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k2048_f32_b5(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<5, 16, 2048, true, false, 128, 2048>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 2) void nc_gemv_nvfp4_k2048_f32_b6(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<6, 16, 2048, true, false, 128, 2048>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k2048_f32_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<8, 16, 2048, true, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

// K=4096 FP32-output NVFP4 GEMV family (TP1 DSA wo and MoE shared_w2 K = 4096).
extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k4096_f32_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 32, 4096, true, false, 128, 4096>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 4) void nc_gemv_nvfp4_k4096_f32_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 32, 4096, true, false, 128, 4096>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 2) void nc_gemv_nvfp4_k4096_f32_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 32, 4096, true, false, 128, 4096>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 2) void nc_gemv_nvfp4_k4096_f32_b5(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<5, 32, 2048, true, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 2) void nc_gemv_nvfp4_k4096_f32_b6(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<6, 32, 2048, true, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k4096_f32_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<8, 32, 2048, true, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

// K=6144 NVFP4 GEMV family (mtp.linear [3072, 6144] and TP2 dense.w2 [3072, 6144]).
// Launch params: rows_per_cta = 4, block_threads = 128 (768 CTAs = 16 exact waves on 48 SMs).
template <int MAX_B, bool OUT_F32>
__device__ __forceinline__ void nc_gemv_nvfp4_k6144_tiled_core(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_sc,
    float tensor_scale,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y_void,
    int N, int K, int M
) {
    (void)K;
    constexpr int TILE_K = 2048;
    constexpr int TILE_U4 = TILE_K >> 3;
    constexpr int SMEM_STRIDE = TILE_U4 + (TILE_U4 >> 3) + 1;
    if (blockIdx.x * 4 >= N) return;
    __shared__ __align__(16) uint4 s_x[MAX_B][SMEM_STRIDE];

    const int tid = threadIdx.x;
    const int sub_row = tid >> 5;
    const int sub_lane = tid & 31;
    const int row = blockIdx.x * 4 + sub_row;
    const uint4* w_row = (row < N) ? reinterpret_cast<const uint4*>(W_u8 + (size_t)row * 3072) : nullptr;
    const uint32_t* s_row_u32 = (row < N) ? reinterpret_cast<const uint32_t*>(W_sc + (size_t)row * 384) : nullptr;

    float acc[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

    #pragma unroll
    for (int tile = 0; tile < 3; ++tile) {
        const int vec2_idx = (tile << 5) + sub_lane;
        uint4x2_nc raw_cur;
        uint32_t sc_cur = 0u;
        if constexpr (MAX_B <= 4) {
            if (row < N) {
                raw_cur = ld_cs_u8_v8(w_row + (vec2_idx << 1));
                sc_cur = ld_cs_u32(s_row_u32 + vec2_idx);
            }
        }
        const int k0 = tile * TILE_K;
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < M) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(X + (size_t)b * 6144 + k0);
                s_x[b][smem_pad_u4(tid)] = bf16x8_to_fp16x8(ld_hot_u4(x_u4 + tid));
                s_x[b][smem_pad_u4(tid + 128)] = bf16x8_to_fp16x8(ld_hot_u4(x_u4 + tid + 128));
            }
        }
        __syncthreads();

        if (row < N) {
            if constexpr (MAX_B > 4) {
                raw_cur = ld_cs_u8_v8(w_row + (vec2_idx << 1));
                sc_cur = ld_cs_u32(s_row_u32 + vec2_idx);
            }
            nc_nvfp4_accum32_smem<MAX_B, SMEM_STRIDE>(
                raw_cur.lo, static_cast<uint16_t>(sc_cur & 0xFFFFu), s_x, sub_lane << 1, M, acc);
            nc_nvfp4_accum32_smem<MAX_B, SMEM_STRIDE>(
                raw_cur.hi, static_cast<uint16_t>(sc_cur >> 16), s_x, (sub_lane << 1) + 1, M, acc);
        }
        if (tile < 2) __syncthreads();
    }

    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < M) {
            float sum = acc[b];
            sum += __shfl_down_sync(0xffffffffu, sum, 16);
            sum += __shfl_down_sync(0xffffffffu, sum, 8);
            sum += __shfl_down_sync(0xffffffffu, sum, 4);
            sum += __shfl_down_sync(0xffffffffu, sum, 2);
            sum += __shfl_down_sync(0xffffffffu, sum, 1);
            if (row < N && sub_lane == 0) {
                sum *= tensor_scale;
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(Y_void)[(size_t)b * N + row] = sum;
                } else {
                    reinterpret_cast<__nv_bfloat16*>(Y_void)[(size_t)b * N + row] = f32_to_bf16(sum);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k6144_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 32, 6144, false, false, 128, 6144>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k6144_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_k6144_tiled_core<2, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 4) void nc_gemv_nvfp4_k6144_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_k6144_tiled_core<4, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k6144_b5(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_k6144_tiled_core<5, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k6144_b6(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_k6144_tiled_core<6, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 2) void nc_gemv_nvfp4_k6144_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_k6144_tiled_core<8, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k6144_f32_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 32, 6144, true, false, 128, 6144>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k6144_f32_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_k6144_tiled_core<2, true>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 4) void nc_gemv_nvfp4_k6144_f32_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_k6144_tiled_core<4, true>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k6144_f32_b5(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_k6144_tiled_core<5, true>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k6144_f32_b6(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_k6144_tiled_core<6, true>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 2) void nc_gemv_nvfp4_k6144_f32_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_k6144_tiled_core<8, true>(W_u8, W_sc, ts, X, Y, N, K, M); }

template <int MAX_B>
__device__ __forceinline__ void nc_bf16_accum16(
    const uint4x2_nc& raw,
    const __nv_bfloat16* __restrict__ X,
    int K, int k_base, int M,
    float (&acc)[MAX_B]
) {
    const __nv_bfloat162* wa = reinterpret_cast<const __nv_bfloat162*>(&raw.lo);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&raw.hi);
    const float2 w0 = bf162_to_f2(wa[0]), w1 = bf162_to_f2(wa[1]);
    const float2 w2 = bf162_to_f2(wa[2]), w3 = bf162_to_f2(wa[3]);
    const float2 w4 = bf162_to_f2(wb[0]), w5 = bf162_to_f2(wb[1]);
    const float2 w6 = bf162_to_f2(wb[2]), w7 = bf162_to_f2(wb[3]);
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < M) {
            const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)b * K + k_base);
            const uint4 xa = ld_hot_u4(xp);
            const uint4 xb = ld_hot_u4(xp + 1);
            const __nv_bfloat162* x2a = reinterpret_cast<const __nv_bfloat162*>(&xa);
            const __nv_bfloat162* x2b = reinterpret_cast<const __nv_bfloat162*>(&xb);
            const float2 f0 = bf162_to_f2(x2a[0]), f1 = bf162_to_f2(x2a[1]);
            const float2 f2 = bf162_to_f2(x2a[2]), f3 = bf162_to_f2(x2a[3]);
            const float2 f4 = bf162_to_f2(x2b[0]), f5 = bf162_to_f2(x2b[1]);
            const float2 f6 = bf162_to_f2(x2b[2]), f7 = bf162_to_f2(x2b[3]);
            float s = fmaf(w0.x, f0.x, fmaf(w0.y, f0.y,
                      fmaf(w1.x, f1.x, fmaf(w1.y, f1.y,
                      fmaf(w2.x, f2.x, fmaf(w2.y, f2.y,
                      fmaf(w3.x, f3.x, w3.y * f3.y)))))));
            s = fmaf(w4.x, f4.x, fmaf(w4.y, f4.y,
                fmaf(w5.x, f5.x, fmaf(w5.y, f5.y,
                fmaf(w6.x, f6.x, fmaf(w6.y, f6.y,
                fmaf(w7.x, f7.x, fmaf(w7.y, f7.y, s))))))));
            acc[b] += s;
        }
    }
}

template <int MAX_B, bool OUT_F32>
__device__ __forceinline__ void nc_gemv_bf16_core(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y_void,
    int N, int K, int M
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const int k_v8 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    float acc[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

    if (lane < k_v8) {
        int i = lane;
        uint4x2_nc raw_cur = ld_cs_u8_v8(w_row + (i << 1));
        #pragma unroll 1
        while (i < k_v8) {
            const int ni = i + 32;
            uint4x2_nc raw_next;
            if (ni < k_v8) {
                raw_next = ld_cs_u8_v8(w_row + (ni << 1));
            }
            nc_bf16_accum16<MAX_B>(raw_cur, X, K, i << 4, M, acc);
            raw_cur = raw_next;
            i = ni;
        }
    }
    if ((K & 8) != 0 && lane == 0) {
        const int k_tail = k_v8 << 4;
        const uint4 raw = ld_cs_u4(w_row + (k_v8 << 1));
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 wf0 = bf162_to_f2(w2[0]), wf1 = bf162_to_f2(w2[1]);
        const float2 wf2 = bf162_to_f2(w2[2]), wf3 = bf162_to_f2(w2[3]);
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < M) {
                const uint4 xr = ld_hot_u4(reinterpret_cast<const uint4*>(X + (size_t)b * K + k_tail));
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
                const float2 xf0 = bf162_to_f2(x2[0]), xf1 = bf162_to_f2(x2[1]);
                const float2 xf2 = bf162_to_f2(x2[2]), xf3 = bf162_to_f2(x2[3]);
                acc[b] = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y,
                         fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y,
                         fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y,
                         fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, acc[b]))))))));
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < M) {
            float sum = warp_reduce_sum(acc[b]);
            if (lane == 0) {
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(Y_void)[(size_t)b * N + row] = sum;
                } else {
                    reinterpret_cast<__nv_bfloat16*>(Y_void)[(size_t)b * N + row] = f32_to_bf16(sum);
                }
            }
        }
    }
}

template <int MAX_B, bool OUT_F32>
__device__ __forceinline__ void nc_gemv_bf16_r1_core(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y_void,
    int N, int K, int M
) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

    if constexpr (MAX_B == 1) {
        if (K == NC_D) {
            const uint4x2_nc r0 = ld_cs_u8_v8(w_row + (tid << 1));
            const uint4x2_nc r1 = ld_cs_u8_v8(w_row + ((tid + 64) << 1));
            const uint4x2_nc r2 = ld_cs_u8_v8(w_row + ((tid + 128) << 1));
            nc_bf16_accum16<1>(r0, X, NC_D, tid << 4, 1, acc);
            nc_bf16_accum16<1>(r1, X, NC_D, (tid + 64) << 4, 1, acc);
            nc_bf16_accum16<1>(r2, X, NC_D, (tid + 128) << 4, 1, acc);
        } else {
            const int k_v8 = K >> 4;
            if (tid < k_v8) {
                int i = tid;
                uint4x2_nc raw_cur = ld_cs_u8_v8(w_row + (i << 1));
                #pragma unroll 1
                while (i < k_v8) {
                    const int ni = i + 64;
                    uint4x2_nc raw_next;
                    if (ni < k_v8) raw_next = ld_cs_u8_v8(w_row + (ni << 1));
                    nc_bf16_accum16<1>(raw_cur, X, K, i << 4, 1, acc);
                    raw_cur = raw_next;
                    i = ni;
                }
            }
            if ((K & 8) != 0 && tid == 0) {
                const int k_tail = k_v8 << 4;
                const uint4 raw = ld_cs_u4(w_row + (k_v8 << 1));
                const uint4 xr = ld_hot_u4(reinterpret_cast<const uint4*>(X + k_tail));
                const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const float2 wf = bf162_to_f2(w2[e]);
                    const float2 xf = bf162_to_f2(x2[e]);
                    acc[0] = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc[0]));
                }
            }
        }
    } else {
        const int k_v8 = K >> 4;
        if (tid < k_v8) {
            int i = tid;
            uint4x2_nc raw_cur = ld_cs_u8_v8(w_row + (i << 1));
            #pragma unroll 1
            while (i < k_v8) {
                const int ni = i + 64;
                uint4x2_nc raw_next;
                if (ni < k_v8) raw_next = ld_cs_u8_v8(w_row + (ni << 1));
                nc_bf16_accum16<MAX_B>(raw_cur, X, K, i << 4, M, acc);
                raw_cur = raw_next;
                i = ni;
            }
        }
        if ((K & 8) != 0 && tid == 0) {
            const int k_tail = k_v8 << 4;
            const uint4 raw = ld_cs_u4(w_row + (k_v8 << 1));
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            #pragma unroll
            for (int b = 0; b < MAX_B; ++b) {
                if (b < M) {
                    const uint4 xr = ld_hot_u4(reinterpret_cast<const uint4*>(X + (size_t)b * K + k_tail));
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 wf = bf162_to_f2(w2[e]);
                        const float2 xf = bf162_to_f2(x2[e]);
                        acc[b] = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc[b]));
                    }
                }
            }
        }
    }

    __shared__ float s_red[MAX_B][2];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < M) {
            const float ws = warp_reduce_sum(acc[b]);
            if (lane == 0) s_red[b][warp] = ws;
        }
    }
    __syncthreads();
    if (tid == 0) {
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < M) {
                const float sum = s_red[b][0] + s_red[b][1];
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(Y_void)[(size_t)b * N + row] = sum;
                } else {
                    reinterpret_cast<__nv_bfloat16*>(Y_void)[(size_t)b * N + row] = f32_to_bf16(sum);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_gemv_bf16_to_bf16(
    const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y, int N, int K, int M
) {
    if (M <= 1)      nc_gemv_bf16_core<1, false>(W, X, Y, N, K, M);
    else if (M == 2) nc_gemv_bf16_core<2, false>(W, X, Y, N, K, M);
    else if (M <= 4) nc_gemv_bf16_core<4, false>(W, X, Y, N, K, M);
    else             nc_gemv_bf16_core<8, false>(W, X, Y, N, K, M);
}

extern "C" __global__ __launch_bounds__(256) void nc_gemv_bf16_to_f32(
    const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y, int N, int K, int M
) {
    if (M <= 1)      nc_gemv_bf16_core<1, true>(W, X, Y, N, K, M);
    else if (M == 2) nc_gemv_bf16_core<2, true>(W, X, Y, N, K, M);
    else if (M <= 4) nc_gemv_bf16_core<4, true>(W, X, Y, N, K, M);
    else             nc_gemv_bf16_core<8, true>(W, X, Y, N, K, M);
}

extern "C" __global__ __launch_bounds__(64, 8) void nc_gemv_bf16_r1_to_bf16(
    const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y, int N, int K, int M
) {
    if (M <= 1)      nc_gemv_bf16_r1_core<1, false>(W, X, Y, N, K, M);
    else if (M == 2) nc_gemv_bf16_r1_core<2, false>(W, X, Y, N, K, M);
    else if (M <= 4) nc_gemv_bf16_r1_core<4, false>(W, X, Y, N, K, M);
    else             nc_gemv_bf16_r1_core<8, false>(W, X, Y, N, K, M);
}

extern "C" __global__ __launch_bounds__(64, 8) void nc_gemv_bf16_r1_to_f32(
    const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y, int N, int K, int M
) {
    if (M <= 1)      nc_gemv_bf16_r1_core<1, true>(W, X, Y, N, K, M);
    else if (M == 2) nc_gemv_bf16_r1_core<2, true>(W, X, Y, N, K, M);
    else if (M <= 4) nc_gemv_bf16_r1_core<4, true>(W, X, Y, N, K, M);
    else             nc_gemv_bf16_r1_core<8, true>(W, X, Y, N, K, M);
}

template <int MAX_B, int TILE_K = 3072>
__device__ __forceinline__ void nc_lm_head_fp8_core(
    const uint8_t* __restrict__ W_u8,
    const float* __restrict__ W_sc,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int M
) {
    if (blockIdx.x * 8 >= N) return;
    constexpr int TILE_U4 = TILE_K >> 3;
    constexpr int SMEM_STRIDE = TILE_U4 + (TILE_U4 >> 3) + 1;
    __shared__ __align__(16) uint4 s_x[MAX_B][SMEM_STRIDE];

    const int tid = threadIdx.x;
    const int sub_row = tid >> 4;
    const int sub_lane = tid & 15;
    const int row = blockIdx.x * 8 + sub_row;

    const int n_blk32 = K >> 5;
    const uint4* w_row = (row < N) ? reinterpret_cast<const uint4*>(W_u8 + (size_t)row * K) : nullptr;
    const float* s_row = (row < N) ? (W_sc + (size_t)row * n_blk32) : nullptr;

    float acc[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += TILE_K) {
        const int cur_k = min(TILE_K, K - k0);
        const int cur_u4 = cur_k >> 3;
        const int cur_blk = cur_k >> 5;
        const int blk_base = k0 >> 5;

        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < M) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(X + (size_t)b * K + k0);
                for (int u = tid; u < cur_u4; u += 128) {
                    const uint4 raw_x = ld_hot_u4(x_u4 + u);
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw_x);
                    uint4 out_h;
                    __half2* h2 = reinterpret_cast<__half2*>(&out_h);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f = __bfloat1622float2(b2[j]);
                        h2[j] = __floats2half2_rn(f.x * 0.0625f, f.y * 0.0625f);
                    }
                    s_x[b][smem_pad_u4(u)] = out_h;
                }
            }
        }
        __syncthreads();

        if (row < N && sub_lane < cur_blk) {
            int c = sub_lane;
            uint4x2_nc raw_cur = ld_cs_u8_v8(w_row + ((blk_base + c) << 1));
            float sc16_cur = ld_cs_f32(s_row + blk_base + c) * 16.0f;
            #pragma unroll 1
            while (c < cur_blk) {
                const int next_c = c + 16;
                uint4x2_nc raw_next;
                float sc16_next = 0.0f;
                if (next_c < cur_blk) {
                    raw_next = ld_cs_u8_v8(w_row + ((blk_base + next_c) << 1));
                    sc16_next = ld_cs_f32(s_row + blk_base + next_c) * 16.0f;
                }
                const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&raw_cur.lo);
                const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&raw_cur.hi);
                const int idx0 = smem_x_swiz_u4(c, 0);
                const int idx1 = smem_x_swiz_u4(c, 1);
                const int idx2 = smem_x_swiz_u4(c, 2);
                const int idx3 = smem_x_swiz_u4(c, 3);

                float dot[MAX_B];
                {
                    const __half2 w0 = decode_fp8x2_to_h2(p0[0]), w1 = decode_fp8x2_to_h2(p0[1]);
                    const __half2 w2 = decode_fp8x2_to_h2(p0[2]), w3 = decode_fp8x2_to_h2(p0[3]);
                    const __half2 w4 = decode_fp8x2_to_h2(p0[4]), w5 = decode_fp8x2_to_h2(p0[5]);
                    const __half2 w6 = decode_fp8x2_to_h2(p0[6]), w7 = decode_fp8x2_to_h2(p0[7]);
                    #pragma unroll
                    for (int b = 0; b < MAX_B; ++b) {
                        if (b < M) {
                            const uint4 xr0 = s_x[b][idx0], xr1 = s_x[b][idx1];
                            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                            __half2 a0 = __hmul2(w0, x0[0]);
                            a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                            a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0); a0 = __hfma2(w7, x1[3], a0);
                            const float2 f0 = __half22float2(a0);
                            dot[b] = f0.x + f0.y;
                        } else {
                            dot[b] = 0.0f;
                        }
                    }
                }
                {
                    const __half2 w0 = decode_fp8x2_to_h2(p1[0]), w1 = decode_fp8x2_to_h2(p1[1]);
                    const __half2 w2 = decode_fp8x2_to_h2(p1[2]), w3 = decode_fp8x2_to_h2(p1[3]);
                    const __half2 w4 = decode_fp8x2_to_h2(p1[4]), w5 = decode_fp8x2_to_h2(p1[5]);
                    const __half2 w6 = decode_fp8x2_to_h2(p1[6]), w7 = decode_fp8x2_to_h2(p1[7]);
                    #pragma unroll
                    for (int b = 0; b < MAX_B; ++b) {
                        if (b < M) {
                            const uint4 xr2 = s_x[b][idx2], xr3 = s_x[b][idx3];
                            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                            __half2 a1 = __hmul2(w0, x2[0]);
                            a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                            a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1); a1 = __hfma2(w7, x3[3], a1);
                            const float2 f1 = __half22float2(a1);
                            acc[b] = fmaf(dot[b] + f1.x + f1.y, sc16_cur, acc[b]);
                        }
                    }
                }
                raw_cur = raw_next;
                sc16_cur = sc16_next;
                c = next_c;
            }
        }
        if (k0 + TILE_K < K) __syncthreads();
    }

    if (row < N) {
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < M) {
                float sum = acc[b];
                sum += __shfl_down_sync(0xffffffffu, sum, 8);
                sum += __shfl_down_sync(0xffffffffu, sum, 4);
                sum += __shfl_down_sync(0xffffffffu, sum, 2);
                sum += __shfl_down_sync(0xffffffffu, sum, 1);
                if (sub_lane == 0) Y[(size_t)b * N + row] = sum;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void nc_lm_head_fp8_b1(
    const uint8_t* __restrict__ W_u8, const float* __restrict__ W_sc,
    const __nv_bfloat16* __restrict__ X, float* __restrict__ Y, int N, int K, int M
) { nc_lm_head_fp8_core<1, 3072>(W_u8, W_sc, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_lm_head_fp8_b2(
    const uint8_t* __restrict__ W_u8, const float* __restrict__ W_sc,
    const __nv_bfloat16* __restrict__ X, float* __restrict__ Y, int N, int K, int M
) { nc_lm_head_fp8_core<2, 3072>(W_u8, W_sc, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_lm_head_fp8_b4(
    const uint8_t* __restrict__ W_u8, const float* __restrict__ W_sc,
    const __nv_bfloat16* __restrict__ X, float* __restrict__ Y, int N, int K, int M
) { nc_lm_head_fp8_core<4, 3072>(W_u8, W_sc, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_lm_head_fp8_b8(
    const uint8_t* __restrict__ W_u8, const float* __restrict__ W_sc,
    const __nv_bfloat16* __restrict__ X, float* __restrict__ Y, int N, int K, int M
) { nc_lm_head_fp8_core<8, 1536>(W_u8, W_sc, X, Y, N, K, M); }

template <int M_TILES>
__device__ __forceinline__ void nc_lm_head_fp8_tc_load_x_qmma(
    const __nv_bfloat16* __restrict__ X,
    uint32_t (&s_x)[M_TILES * 16][68],
    float (&s_x_sc)[M_TILES * 16][8],
    int k0, int K, int M
) {
    constexpr int SX_ROWS = M_TILES * 16;
    constexpr int TOTAL_BLKS = SX_ROWS * 8;
    const int tid = threadIdx.x;
    const int grp = tid >> 3;
    const int sl = tid & 7;
    for (int bid = grp; bid < TOTAL_BLKS; bid += 32) {
        const int r = bid >> 3;
        const int blk = bid & 7;
        const int k_col = k0 + (blk << 5) + (sl << 2);
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (r < M && k_col < K) {
            const uint2 raw = *reinterpret_cast<const uint2*>(X + (size_t)r * K + k_col);
            const __nv_bfloat162_raw b0 = { (unsigned short)(raw.x & 0xFFFFu), (unsigned short)(raw.x >> 16) };
            const __nv_bfloat162_raw b1 = { (unsigned short)(raw.y & 0xFFFFu), (unsigned short)(raw.y >> 16) };
            const float2 f0 = __bfloat1622float2(__nv_bfloat162(b0));
            const float2 f1 = __bfloat1622float2(__nv_bfloat162(b1));
            v0 = f0.x; v1 = f0.y; v2 = f1.x; v3 = f1.y;
        }
        float a = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
        const float sc = (a == 0.0f) ? 0.0f : (a * (1.0f / 448.0f));
        const float inv = (a == 0.0f) ? 0.0f : (448.0f / a);
        const uint32_t q0 = (uint32_t)f32_to_fp8_e4m3(v0 * inv);
        const uint32_t q1 = (uint32_t)f32_to_fp8_e4m3(v1 * inv);
        const uint32_t q2 = (uint32_t)f32_to_fp8_e4m3(v2 * inv);
        const uint32_t q3 = (uint32_t)f32_to_fp8_e4m3(v3 * inv);
        s_x[r][(blk << 3) + sl] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (sl == 0) s_x_sc[r][blk] = sc;
    }
}

template <int M_TILES>
__device__ __forceinline__ void nc_lm_head_fp8_tc_core(
    const uint8_t* __restrict__ W_u8,
    const float* __restrict__ W_sc,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int M
) {
    constexpr int TILE_K = 256;
    constexpr int TILE_BLKS = TILE_K >> 5;
    constexpr int SX_ROWS = M_TILES * 16;
    const int n_tile_base = blockIdx.x * 64;
    if (n_tile_base >= N) return;

    __shared__ __align__(16) uint32_t s_x[SX_ROWS][68];
    __shared__ float s_x_sc[SX_ROWS][8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_base = n_tile_base + warp * 8;
    const int n_row = n_base + g;
    const int n_blk32 = K >> 5;
    const bool row_valid = (n_row < N);

    const uint8_t* w_row = row_valid ? (W_u8 + (size_t)n_row * K) : nullptr;
    const float* s_row = row_valid ? (W_sc + (size_t)n_row * n_blk32) : nullptr;

    float acc[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    #pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += TILE_K) {
        const int blk0 = k0 >> 5;
        const int cur_blks = min(TILE_BLKS, n_blk32 - blk0);

        nc_lm_head_fp8_tc_load_x_qmma<M_TILES>(X, s_x, s_x_sc, k0, K, M);
        __syncthreads();

        if (cur_blks > 0) {
            const uint2 sc_raw = (row_valid && cur_blks == TILE_BLKS)
                ? ld_cs_u2(reinterpret_cast<const uint2*>(s_row + blk0 + (t << 1)))
                : make_uint2(
                    (row_valid && (t << 1) < cur_blks) ? __float_as_uint(ld_cs_f32(s_row + blk0 + (t << 1))) : 0u,
                    (row_valid && (t << 1) + 1 < cur_blks) ? __float_as_uint(ld_cs_f32(s_row + blk0 + (t << 1) + 1)) : 0u);
            const float sc_lo = __uint_as_float(sc_raw.x);
            const float sc_hi = __uint_as_float(sc_raw.y);
            uint2 w8_cur = row_valid
                ? ld_cs_u2(reinterpret_cast<const uint2*>(w_row + (blk0 << 5) + (t << 3)))
                : make_uint2(0u, 0u);

            #pragma unroll 1
            for (int blk = 0; blk < TILE_BLKS; ++blk) {
                if (blk < cur_blks) {
                    uint2 w8_next = make_uint2(0u, 0u);
                    if (blk + 1 < cur_blks && row_valid) {
                        const int ngb = blk0 + blk + 1;
                        w8_next = ld_cs_u2(reinterpret_cast<const uint2*>(w_row + (ngb << 5) + (t << 3)));
                    }
                    const float my_sc = (blk & 1) ? sc_hi : sc_lo;
                    const int bl_t = blk >> 1;
                    const float sc_even = __shfl_sync(0xffffffffu, my_sc, (t << 3) + bl_t);
                    const float sc_odd = __shfl_sync(0xffffffffu, my_sc, (t << 3) + 4 + bl_t);
                    const int ku = (blk << 3) + (t << 1);

                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const int r0 = mt * 16 + g;
                        const int r1 = r0 + 8;
                        const uint2 a02 = *reinterpret_cast<const uint2*>(&s_x[r0][ku]);
                        const uint2 a13 = *reinterpret_cast<const uint2*>(&s_x[r1][ku]);
                        const float xsc0 = s_x_sc[r0][blk];
                        const float xsc1 = s_x_sc[r1][blk];
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        mma_m16n8k32_e4m3_f32(
                            d0, d1, d2, d3,
                            a02.x, a13.x, a02.y, a13.y,
                            w8_cur.x, w8_cur.y,
                            0.0f, 0.0f, 0.0f, 0.0f);
                        acc[mt][0] = fmaf(d0, xsc0 * sc_even, acc[mt][0]);
                        acc[mt][1] = fmaf(d1, xsc0 * sc_odd, acc[mt][1]);
                        acc[mt][2] = fmaf(d2, xsc1 * sc_even, acc[mt][2]);
                        acc[mt][3] = fmaf(d3, xsc1 * sc_odd, acc[mt][3]);
                    }
                    w8_cur = w8_next;
                }
            }
        }
        if (k0 + TILE_K < K) __syncthreads();
    }

    const int n_col = n_base + (t << 1);
    if (n_col + 1 < N) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int r0 = mt * 16 + g;
            const int r1 = r0 + 8;
            if (r0 < M) {
                *reinterpret_cast<float2*>(Y + (size_t)r0 * N + n_col) = make_float2(acc[mt][0], acc[mt][1]);
            }
            if (r1 < M) {
                *reinterpret_cast<float2*>(Y + (size_t)r1 * N + n_col) = make_float2(acc[mt][2], acc[mt][3]);
            }
        }
    } else if (n_col < N) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int r0 = mt * 16 + g;
            const int r1 = r0 + 8;
            if (r0 < M) Y[(size_t)r0 * N + n_col] = acc[mt][0];
            if (r1 < M) Y[(size_t)r1 * N + n_col] = acc[mt][2];
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void nc_lm_head_fp8_tc_m16(
    const uint8_t* __restrict__ W_u8, const float* __restrict__ W_sc,
    const __nv_bfloat16* __restrict__ X, float* __restrict__ Y, int N, int K, int M
) { nc_lm_head_fp8_tc_core<1>(W_u8, W_sc, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(256, 4) void nc_lm_head_fp8_tc_m32(
    const uint8_t* __restrict__ W_u8, const float* __restrict__ W_sc,
    const __nv_bfloat16* __restrict__ X, float* __restrict__ Y, int N, int K, int M
) { nc_lm_head_fp8_tc_core<2>(W_u8, W_sc, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(256, 3) void nc_lm_head_fp8_tc_m64(
    const uint8_t* __restrict__ W_u8, const float* __restrict__ W_sc,
    const __nv_bfloat16* __restrict__ X, float* __restrict__ Y, int N, int K, int M
) { nc_lm_head_fp8_tc_core<4>(W_u8, W_sc, X, Y, N, K, M); }

template <int K_TOP>
__device__ __forceinline__ void nc_topk_insert_smem(
    float* arr_v, int32_t* arr_i, float v, int32_t idx
) {
    if (v > arr_v[K_TOP - 1] || (v == arr_v[K_TOP - 1] && idx < arr_i[K_TOP - 1])) {
        int pos = K_TOP - 1;
        while (pos > 0 && (v > arr_v[pos - 1] || (v == arr_v[pos - 1] && idx < arr_i[pos - 1]))) {
            arr_v[pos] = arr_v[pos - 1];
            arr_i[pos] = arr_i[pos - 1];
            --pos;
        }
        arr_v[pos] = v;
        arr_i[pos] = idx;
    }
}

template <int M_TILES, int K_TOP>
__device__ __forceinline__ void nc_lm_head_fp8_tc_fused_core(
    const uint8_t* __restrict__ W_u8,
    const float* __restrict__ W_sc,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ out_cand_v,
    int32_t* __restrict__ out_cand_i,
    int N, int K, int M
) {
    constexpr int TILE_K = 256;
    constexpr int TILE_BLKS = TILE_K >> 5;
    constexpr int SX_ROWS = M_TILES * 16;

    __shared__ __align__(16) uint32_t s_x[SX_ROWS][68];
    __shared__ float s_x_sc[SX_ROWS][8];
    __shared__ float s_top_v[SX_ROWS][K_TOP];
    __shared__ int32_t s_top_i[SX_ROWS][K_TOP];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_blk32 = K >> 5;

    for (int idx = tid; idx < SX_ROWS * K_TOP; idx += 256) {
        s_top_v[idx / K_TOP][idx % K_TOP] = -3.402823466e+38f;
        s_top_i[idx / K_TOP][idx % K_TOP] = 0x7FFFFFFF;
    }
    __syncthreads();

    const int tile_stride = gridDim.x * 64;
    for (int n_tile_base = blockIdx.x * 64; n_tile_base < N; n_tile_base += tile_stride) {
        const int n_base = n_tile_base + warp * 8;
        const int n_row = n_base + g;
        const bool row_valid = (n_row < N);
        const uint8_t* w_row = row_valid ? (W_u8 + (size_t)n_row * K) : nullptr;
        const float* s_row = row_valid ? (W_sc + (size_t)n_row * n_blk32) : nullptr;

        float acc[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            acc[mt][0] = 0.0f;
            acc[mt][1] = 0.0f;
            acc[mt][2] = 0.0f;
            acc[mt][3] = 0.0f;
        }

        #pragma unroll 1
        for (int k0 = 0; k0 < K; k0 += TILE_K) {
            const int blk0 = k0 >> 5;
            const int cur_blks = min(TILE_BLKS, n_blk32 - blk0);

            nc_lm_head_fp8_tc_load_x_qmma<M_TILES>(X, s_x, s_x_sc, k0, K, M);
            __syncthreads();

            if (cur_blks > 0) {
                const uint2 sc_raw = (row_valid && cur_blks == TILE_BLKS)
                    ? ld_cs_u2(reinterpret_cast<const uint2*>(s_row + blk0 + (t << 1)))
                    : make_uint2(
                        (row_valid && (t << 1) < cur_blks) ? __float_as_uint(ld_cs_f32(s_row + blk0 + (t << 1))) : 0u,
                        (row_valid && (t << 1) + 1 < cur_blks) ? __float_as_uint(ld_cs_f32(s_row + blk0 + (t << 1) + 1)) : 0u);
                const float sc_lo = __uint_as_float(sc_raw.x);
                const float sc_hi = __uint_as_float(sc_raw.y);
                uint2 w8_cur = row_valid
                    ? ld_cs_u2(reinterpret_cast<const uint2*>(w_row + (blk0 << 5) + (t << 3)))
                    : make_uint2(0u, 0u);

                #pragma unroll 1
                for (int blk = 0; blk < TILE_BLKS; ++blk) {
                    if (blk < cur_blks) {
                        uint2 w8_next = make_uint2(0u, 0u);
                        if (blk + 1 < cur_blks && row_valid) {
                            const int ngb = blk0 + blk + 1;
                            w8_next = ld_cs_u2(reinterpret_cast<const uint2*>(w_row + (ngb << 5) + (t << 3)));
                        }
                        const float my_sc = (blk & 1) ? sc_hi : sc_lo;
                        const int bl_t = blk >> 1;
                        const float sc_even = __shfl_sync(0xffffffffu, my_sc, (t << 3) + bl_t);
                        const float sc_odd = __shfl_sync(0xffffffffu, my_sc, (t << 3) + 4 + bl_t);
                        const int ku = (blk << 3) + (t << 1);

                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) {
                            const int r0 = mt * 16 + g;
                            const int r1 = r0 + 8;
                            const uint2 a02 = *reinterpret_cast<const uint2*>(&s_x[r0][ku]);
                            const uint2 a13 = *reinterpret_cast<const uint2*>(&s_x[r1][ku]);
                            const float xsc0 = s_x_sc[r0][blk];
                            const float xsc1 = s_x_sc[r1][blk];
                            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                            mma_m16n8k32_e4m3_f32(
                                d0, d1, d2, d3,
                                a02.x, a13.x, a02.y, a13.y,
                                w8_cur.x, w8_cur.y,
                                0.0f, 0.0f, 0.0f, 0.0f);
                            acc[mt][0] = fmaf(d0, xsc0 * sc_even, acc[mt][0]);
                            acc[mt][1] = fmaf(d1, xsc0 * sc_odd, acc[mt][1]);
                            acc[mt][2] = fmaf(d2, xsc1 * sc_even, acc[mt][2]);
                            acc[mt][3] = fmaf(d3, xsc1 * sc_odd, acc[mt][3]);
                        }
                        w8_cur = w8_next;
                    }
                }
            }
            if (k0 + TILE_K < K) __syncthreads();
        }

        const int n_col = n_base + (t << 1);
        const bool c0_ok = (n_col < N);
        const bool c1_ok = (n_col + 1 < N);
        bool beat = false;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int r0 = mt * 16 + g;
            const int r1 = r0 + 8;
            if (r0 < M) {
                const float th0 = s_top_v[r0][K_TOP - 1];
                if ((c0_ok && acc[mt][0] >= th0) || (c1_ok && acc[mt][1] >= th0)) beat = true;
            }
            if (r1 < M) {
                const float th1 = s_top_v[r1][K_TOP - 1];
                if ((c0_ok && acc[mt][2] >= th1) || (c1_ok && acc[mt][3] >= th1)) beat = true;
            }
        }
        if (__syncthreads_or(beat)) {
            for (int w = 0; w < 8; ++w) {
                if (warp == w) {
                    for (int tt = 0; tt < 4; ++tt) {
                        if (t == tt) {
                            #pragma unroll
                            for (int mt = 0; mt < M_TILES; ++mt) {
                                const int r0 = mt * 16 + g;
                                const int r1 = r0 + 8;
                                if (r0 < M) {
                                    if (c0_ok) nc_topk_insert_smem<K_TOP>(s_top_v[r0], s_top_i[r0], acc[mt][0], n_col);
                                    if (c1_ok) nc_topk_insert_smem<K_TOP>(s_top_v[r0], s_top_i[r0], acc[mt][1], n_col + 1);
                                }
                                if (r1 < M) {
                                    if (c0_ok) nc_topk_insert_smem<K_TOP>(s_top_v[r1], s_top_i[r1], acc[mt][2], n_col);
                                    if (c1_ok) nc_topk_insert_smem<K_TOP>(s_top_v[r1], s_top_i[r1], acc[mt][3], n_col + 1);
                                }
                            }
                        }
                        __syncwarp();
                    }
                }
                __syncthreads();
            }
        }
    }

    const int stride_out = gridDim.x * K_TOP;
    for (int r = tid; r < M; r += 256) {
        #pragma unroll
        for (int k = 0; k < K_TOP; ++k) {
            out_cand_v[(size_t)r * stride_out + blockIdx.x * K_TOP + k] = s_top_v[r][k];
            out_cand_i[(size_t)r * stride_out + blockIdx.x * K_TOP + k] = s_top_i[r][k];
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void nc_lm_head_fp8_tc_m16_argmax(
    const uint8_t* __restrict__ W_u8, const float* __restrict__ W_sc,
    const __nv_bfloat16* __restrict__ X, float* __restrict__ partial_v, int32_t* __restrict__ partial_i,
    int N, int K, int M
) { nc_lm_head_fp8_tc_fused_core<1, 1>(W_u8, W_sc, X, partial_v, partial_i, N, K, M); }

extern "C" __global__ __launch_bounds__(256, 3) void nc_lm_head_fp8_tc_m32_argmax(
    const uint8_t* __restrict__ W_u8, const float* __restrict__ W_sc,
    const __nv_bfloat16* __restrict__ X, float* __restrict__ partial_v, int32_t* __restrict__ partial_i,
    int N, int K, int M
) { nc_lm_head_fp8_tc_fused_core<2, 1>(W_u8, W_sc, X, partial_v, partial_i, N, K, M); }

extern "C" __global__ __launch_bounds__(256, 2) void nc_lm_head_fp8_tc_m64_argmax(
    const uint8_t* __restrict__ W_u8, const float* __restrict__ W_sc,
    const __nv_bfloat16* __restrict__ X, float* __restrict__ partial_v, int32_t* __restrict__ partial_i,
    int N, int K, int M
) { nc_lm_head_fp8_tc_fused_core<4, 1>(W_u8, W_sc, X, partial_v, partial_i, N, K, M); }

extern "C" __global__ __launch_bounds__(256, 4) void nc_lm_head_fp8_tc_m16_top4(
    const uint8_t* __restrict__ W_u8, const float* __restrict__ W_sc,
    const __nv_bfloat16* __restrict__ X, float* __restrict__ cand_v, int32_t* __restrict__ cand_i,
    int N, int K, int M
) { nc_lm_head_fp8_tc_fused_core<1, 4>(W_u8, W_sc, X, cand_v, cand_i, N, K, M); }

extern "C" __global__ __launch_bounds__(256, 3) void nc_lm_head_fp8_tc_m32_top4(
    const uint8_t* __restrict__ W_u8, const float* __restrict__ W_sc,
    const __nv_bfloat16* __restrict__ X, float* __restrict__ cand_v, int32_t* __restrict__ cand_i,
    int N, int K, int M
) { nc_lm_head_fp8_tc_fused_core<2, 4>(W_u8, W_sc, X, cand_v, cand_i, N, K, M); }

extern "C" __global__ __launch_bounds__(256, 3) void nc_lm_head_fp8_tc_m64_top4(
    const uint8_t* __restrict__ W_u8, const float* __restrict__ W_sc,
    const __nv_bfloat16* __restrict__ X, float* __restrict__ cand_v, int32_t* __restrict__ cand_i,
    int N, int K, int M
) { nc_lm_head_fp8_tc_fused_core<4, 4>(W_u8, W_sc, X, cand_v, cand_i, N, K, M); }

extern "C" __global__ __launch_bounds__(256) void nc_quant_x_bf16_to_fp8_blk32(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_fp8,
    float* __restrict__ X_sc,
    int K, int M
) {
    const int r = blockIdx.x;
    if (r >= M) return;
    const int tid = threadIdx.x;
    const int grp = tid >> 3;
    const int sl = tid & 7;
    const int n_blk32 = K >> 5;
    for (int blk = grp; blk < n_blk32; blk += 32) {
        const int k_col = (blk << 5) + (sl << 2);
        const uint2 raw = *reinterpret_cast<const uint2*>(X + (size_t)r * K + k_col);
        const __nv_bfloat162_raw b0 = { (unsigned short)(raw.x & 0xFFFFu), (unsigned short)(raw.x >> 16) };
        const __nv_bfloat162_raw b1 = { (unsigned short)(raw.y & 0xFFFFu), (unsigned short)(raw.y >> 16) };
        const float2 f0 = __bfloat1622float2(__nv_bfloat162(b0));
        const float2 f1 = __bfloat1622float2(__nv_bfloat162(b1));
        float a = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
        a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
        const float sc = (a == 0.0f) ? 0.0f : (a * (1.0f / 448.0f));
        const float inv = (a == 0.0f) ? 0.0f : (448.0f / a);
        const uint32_t q0 = (uint32_t)f32_to_fp8_e4m3(f0.x * inv);
        const uint32_t q1 = (uint32_t)f32_to_fp8_e4m3(f0.y * inv);
        const uint32_t q2 = (uint32_t)f32_to_fp8_e4m3(f1.x * inv);
        const uint32_t q3 = (uint32_t)f32_to_fp8_e4m3(f1.y * inv);
        *reinterpret_cast<uint32_t*>(X_fp8 + (size_t)r * K + k_col) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (sl == 0) X_sc[(size_t)r * n_blk32 + blk] = sc;
    }
}

__device__ __forceinline__ void nc_xpose_fp8_4x2(uint4x2_nc& w, int t) {
    uint32_t tmp;
    tmp = __shfl_xor_sync(0xffffffffu, (t & 1) ? w.lo.x : w.lo.z, 1);
    if (t & 1) w.lo.x = tmp; else w.lo.z = tmp;
    tmp = __shfl_xor_sync(0xffffffffu, (t & 1) ? w.lo.y : w.lo.w, 1);
    if (t & 1) w.lo.y = tmp; else w.lo.w = tmp;
    tmp = __shfl_xor_sync(0xffffffffu, (t & 1) ? w.hi.x : w.hi.z, 1);
    if (t & 1) w.hi.x = tmp; else w.hi.z = tmp;
    tmp = __shfl_xor_sync(0xffffffffu, (t & 1) ? w.hi.y : w.hi.w, 1);
    if (t & 1) w.hi.y = tmp; else w.hi.w = tmp;
    tmp = __shfl_xor_sync(0xffffffffu, (t & 2) ? w.lo.x : w.hi.x, 2);
    if (t & 2) w.lo.x = tmp; else w.hi.x = tmp;
    tmp = __shfl_xor_sync(0xffffffffu, (t & 2) ? w.lo.y : w.hi.y, 2);
    if (t & 2) w.lo.y = tmp; else w.hi.y = tmp;
    tmp = __shfl_xor_sync(0xffffffffu, (t & 2) ? w.lo.z : w.hi.z, 2);
    if (t & 2) w.lo.z = tmp; else w.hi.z = tmp;
    tmp = __shfl_xor_sync(0xffffffffu, (t & 2) ? w.lo.w : w.hi.w, 2);
    if (t & 2) w.lo.w = tmp; else w.hi.w = tmp;
}

__device__ __forceinline__ uint4x2_nc nc_load_fp8_blk4(
    const uint8_t* w_row, int blk_base, int t, int n_blk32, bool row_valid
) {
    uint4x2_nc w;
    if (row_valid && (blk_base + 3 < n_blk32)) {
        w = ld_cs_u8_v8(w_row + (blk_base << 5) + (t << 5));
    } else {
        w.lo = make_uint4(0u, 0u, 0u, 0u);
        w.hi = make_uint4(0u, 0u, 0u, 0u);
        if (row_valid && (blk_base + t < n_blk32)) {
            const uint2* p = reinterpret_cast<const uint2*>(w_row + ((blk_base + t) << 5));
            const uint2 a = ld_cs_u2(p + 0);
            const uint2 b = ld_cs_u2(p + 1);
            const uint2 c = ld_cs_u2(p + 2);
            const uint2 d = ld_cs_u2(p + 3);
            w.lo = make_uint4(a.x, a.y, b.x, b.y);
            w.hi = make_uint4(c.x, c.y, d.x, d.y);
        }
    }
    return w;
}

template <int M_TILES, int K_TOP>
__device__ __forceinline__ void nc_lm_head_fp8_tc_pq_core(
    const uint8_t* __restrict__ W_u8,
    const float* __restrict__ W_sc,
    const uint8_t* __restrict__ X_fp8,
    const float* __restrict__ X_sc,
    float* __restrict__ out_cand_v,
    int32_t* __restrict__ out_cand_i,
    int N, int K, int M
) {
    constexpr int TILE_K = (K_TOP == 1) ? 256 : 128;
    constexpr int TILE_BLKS = TILE_K >> 5;
    constexpr int SX_ROWS = M_TILES * 16;
    constexpr int SX_STRIDE_U32 = (TILE_K >> 2) + 4;
    constexpr int ROW_U4 = TILE_K >> 4;

    __shared__ __align__(16) uint32_t s_x[SX_ROWS][SX_STRIDE_U32];
    __shared__ float s_x_sc[SX_ROWS][TILE_BLKS];
    __shared__ float s_warp_v[8][SX_ROWS][K_TOP];
    __shared__ int32_t s_warp_i[8][SX_ROWS][K_TOP];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n_blk32 = K >> 5;

    for (int r = lane; r < SX_ROWS; r += 32) {
        #pragma unroll
        for (int k = 0; k < K_TOP; ++k) {
            s_warp_v[warp][r][k] = -3.402823466e+38f;
            s_warp_i[warp][r][k] = 0x7FFFFFFF;
        }
    }
    __syncwarp();

    const int tile_stride = gridDim.x * 64;
    for (int n_tile_base = blockIdx.x * 64; n_tile_base < N; n_tile_base += tile_stride) {
        const int n_base = n_tile_base + warp * 8;
        const int n_row = n_base + g;
        const bool row_valid = (n_row < N);
        const uint8_t* w_row = row_valid ? (W_u8 + (size_t)n_row * K) : nullptr;
        const float* s_row = row_valid ? (W_sc + (size_t)n_row * n_blk32) : nullptr;

        float acc[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            acc[mt][0] = 0.0f;
            acc[mt][1] = 0.0f;
            acc[mt][2] = 0.0f;
            acc[mt][3] = 0.0f;
        }

        #pragma unroll 1
        for (int k0 = 0; k0 < K; k0 += TILE_K) {
            const int blk0 = k0 >> 5;
            const int cur_blks = min(TILE_BLKS, n_blk32 - blk0);

            uint4x2_nc w_g0 = nc_load_fp8_blk4(w_row, blk0, t, n_blk32, row_valid);
            float sc_lo = 0.0f, sc_hi = 0.0f;
            if constexpr (TILE_BLKS == 8) {
                if (row_valid && cur_blks == 8) {
                    const uint2 sr = ld_cs_u2(reinterpret_cast<const uint2*>(s_row + blk0 + (t << 1)));
                    sc_lo = __uint_as_float(sr.x);
                    sc_hi = __uint_as_float(sr.y);
                } else if (row_valid) {
                    if ((t << 1) < cur_blks) sc_lo = ld_cs_f32(s_row + blk0 + (t << 1));
                    if ((t << 1) + 1 < cur_blks) sc_hi = ld_cs_f32(s_row + blk0 + (t << 1) + 1);
                }
            } else {
                if (row_valid && t < cur_blks) sc_lo = ld_cs_f32(s_row + blk0 + t);
            }

            for (int idx = tid; idx < SX_ROWS * ROW_U4; idx += 256) {
                const int r = idx / ROW_U4;
                const int cu4 = idx % ROW_U4;
                const int k_col = k0 + (cu4 << 4);
                const uint4 xv = (r < M && k_col < K)
                    ? ld_hot_u4(reinterpret_cast<const uint4*>(X_fp8 + (size_t)r * K + k_col))
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&s_x[r][cu4 << 2]) = xv;
            }
            for (int idx = tid; idx < SX_ROWS * TILE_BLKS; idx += 256) {
                const int r = idx / TILE_BLKS;
                const int blk = idx % TILE_BLKS;
                s_x_sc[r][blk] = (r < M && blk < cur_blks)
                    ? __ldg(&X_sc[(size_t)r * n_blk32 + blk0 + blk])
                    : 0.0f;
            }
            __syncthreads();

            if (cur_blks > 0) {
                uint4x2_nc w_g1;
                if constexpr (TILE_BLKS == 8) {
                    w_g1 = nc_load_fp8_blk4(w_row, blk0 + 4, t, n_blk32, row_valid);
                }
                nc_xpose_fp8_4x2(w_g0, t);
                #pragma unroll 1
                for (int b = 0; b < 4; ++b) {
                    if (b < cur_blks) {
                        const uint32_t b0 = (b == 0) ? w_g0.lo.x : ((b == 1) ? w_g0.lo.z : ((b == 2) ? w_g0.hi.x : w_g0.hi.z));
                        const uint32_t b1 = (b == 0) ? w_g0.lo.y : ((b == 1) ? w_g0.lo.w : ((b == 2) ? w_g0.hi.y : w_g0.hi.w));
                        const float my_sc = (TILE_BLKS == 8 && (b & 1)) ? sc_hi : sc_lo;
                        const int bl_t = (TILE_BLKS == 8) ? (b >> 1) : b;
                        const float sc_even = __shfl_sync(0xffffffffu, my_sc, (t << 3) + bl_t);
                        const float sc_odd = __shfl_sync(0xffffffffu, my_sc, (t << 3) + 4 + bl_t);
                        const int ku = (b << 3) + (t << 1);
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) {
                            const int r0 = mt * 16 + g;
                            const int r1 = r0 + 8;
                            const uint2 a02 = *reinterpret_cast<const uint2*>(&s_x[r0][ku]);
                            const uint2 a13 = *reinterpret_cast<const uint2*>(&s_x[r1][ku]);
                            const float xsc0 = s_x_sc[r0][b];
                            const float xsc1 = s_x_sc[r1][b];
                            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                            mma_m16n8k32_e4m3_f32(
                                d0, d1, d2, d3,
                                a02.x, a13.x, a02.y, a13.y,
                                b0, b1,
                                0.0f, 0.0f, 0.0f, 0.0f);
                            acc[mt][0] = fmaf(d0, xsc0 * sc_even, acc[mt][0]);
                            acc[mt][1] = fmaf(d1, xsc0 * sc_odd, acc[mt][1]);
                            acc[mt][2] = fmaf(d2, xsc1 * sc_even, acc[mt][2]);
                            acc[mt][3] = fmaf(d3, xsc1 * sc_odd, acc[mt][3]);
                        }
                    }
                }
                if constexpr (TILE_BLKS == 8) {
                    if (cur_blks > 4) {
                        nc_xpose_fp8_4x2(w_g1, t);
                        #pragma unroll 1
                        for (int b = 0; b < 4; ++b) {
                            const int blk = 4 + b;
                            if (blk < cur_blks) {
                                const uint32_t b0 = (b == 0) ? w_g1.lo.x : ((b == 1) ? w_g1.lo.z : ((b == 2) ? w_g1.hi.x : w_g1.hi.z));
                                const uint32_t b1 = (b == 0) ? w_g1.lo.y : ((b == 1) ? w_g1.lo.w : ((b == 2) ? w_g1.hi.y : w_g1.hi.w));
                                const float my_sc = (b & 1) ? sc_hi : sc_lo;
                                const int bl_t = blk >> 1;
                                const float sc_even = __shfl_sync(0xffffffffu, my_sc, (t << 3) + bl_t);
                                const float sc_odd = __shfl_sync(0xffffffffu, my_sc, (t << 3) + 4 + bl_t);
                                const int ku = (blk << 3) + (t << 1);
                                #pragma unroll
                                for (int mt = 0; mt < M_TILES; ++mt) {
                                    const int r0 = mt * 16 + g;
                                    const int r1 = r0 + 8;
                                    const uint2 a02 = *reinterpret_cast<const uint2*>(&s_x[r0][ku]);
                                    const uint2 a13 = *reinterpret_cast<const uint2*>(&s_x[r1][ku]);
                                    const float xsc0 = s_x_sc[r0][blk];
                                    const float xsc1 = s_x_sc[r1][blk];
                                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                                    mma_m16n8k32_e4m3_f32(
                                        d0, d1, d2, d3,
                                        a02.x, a13.x, a02.y, a13.y,
                                        b0, b1,
                                        0.0f, 0.0f, 0.0f, 0.0f);
                                    acc[mt][0] = fmaf(d0, xsc0 * sc_even, acc[mt][0]);
                                    acc[mt][1] = fmaf(d1, xsc0 * sc_odd, acc[mt][1]);
                                    acc[mt][2] = fmaf(d2, xsc1 * sc_even, acc[mt][2]);
                                    acc[mt][3] = fmaf(d3, xsc1 * sc_odd, acc[mt][3]);
                                }
                            }
                        }
                    }
                }
            }
            if (k0 + TILE_K < K) __syncthreads();
        }

        const int n_col = n_base + (t << 1);
        const bool c0_ok = (n_col < N);
        const bool c1_ok = (n_col + 1 < N);
        if constexpr (K_TOP == 1) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int r0 = mt * 16 + g;
                const int r1 = r0 + 8;
                {
                    float bv = c0_ok ? acc[mt][0] : -3.402823466e+38f;
                    int32_t bi = c0_ok ? n_col : 0x7FFFFFFF;
                    if (c1_ok && acc[mt][1] > bv) { bv = acc[mt][1]; bi = n_col + 1; }
                    const float ov2 = __shfl_down_sync(0xffffffffu, bv, 2);
                    const int32_t oi2 = __shfl_down_sync(0xffffffffu, bi, 2);
                    if (ov2 > bv || (ov2 == bv && oi2 < bi)) { bv = ov2; bi = oi2; }
                    const float ov1 = __shfl_down_sync(0xffffffffu, bv, 1);
                    const int32_t oi1 = __shfl_down_sync(0xffffffffu, bi, 1);
                    if (ov1 > bv || (ov1 == bv && oi1 < bi)) { bv = ov1; bi = oi1; }
                    if (t == 0 && r0 < M && (bv > s_warp_v[warp][r0][0] || (bv == s_warp_v[warp][r0][0] && bi < s_warp_i[warp][r0][0]))) {
                        s_warp_v[warp][r0][0] = bv;
                        s_warp_i[warp][r0][0] = bi;
                    }
                }
                {
                    float bv = c0_ok ? acc[mt][2] : -3.402823466e+38f;
                    int32_t bi = c0_ok ? n_col : 0x7FFFFFFF;
                    if (c1_ok && acc[mt][3] > bv) { bv = acc[mt][3]; bi = n_col + 1; }
                    const float ov2 = __shfl_down_sync(0xffffffffu, bv, 2);
                    const int32_t oi2 = __shfl_down_sync(0xffffffffu, bi, 2);
                    if (ov2 > bv || (ov2 == bv && oi2 < bi)) { bv = ov2; bi = oi2; }
                    const float ov1 = __shfl_down_sync(0xffffffffu, bv, 1);
                    const int32_t oi1 = __shfl_down_sync(0xffffffffu, bi, 1);
                    if (ov1 > bv || (ov1 == bv && oi1 < bi)) { bv = ov1; bi = oi1; }
                    if (t == 0 && r1 < M && (bv > s_warp_v[warp][r1][0] || (bv == s_warp_v[warp][r1][0] && bi < s_warp_i[warp][r1][0]))) {
                        s_warp_v[warp][r1][0] = bv;
                        s_warp_i[warp][r1][0] = bi;
                    }
                }
            }
        } else {
            bool beat = false;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int r0 = mt * 16 + g;
                const int r1 = r0 + 8;
                if (r0 < M) {
                    const float th0 = s_warp_v[warp][r0][K_TOP - 1];
                    if ((c0_ok && acc[mt][0] >= th0) || (c1_ok && acc[mt][1] >= th0)) beat = true;
                }
                if (r1 < M) {
                    const float th1 = s_warp_v[warp][r1][K_TOP - 1];
                    if ((c0_ok && acc[mt][2] >= th1) || (c1_ok && acc[mt][3] >= th1)) beat = true;
                }
            }
            if (__any_sync(0xffffffffu, beat)) {
                for (int tt = 0; tt < 4; ++tt) {
                    if (t == tt) {
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) {
                            const int r0 = mt * 16 + g;
                            const int r1 = r0 + 8;
                            if (r0 < M) {
                                if (c0_ok) nc_topk_insert_smem<K_TOP>(s_warp_v[warp][r0], s_warp_i[warp][r0], acc[mt][0], n_col);
                                if (c1_ok) nc_topk_insert_smem<K_TOP>(s_warp_v[warp][r0], s_warp_i[warp][r0], acc[mt][1], n_col + 1);
                            }
                            if (r1 < M) {
                                if (c0_ok) nc_topk_insert_smem<K_TOP>(s_warp_v[warp][r1], s_warp_i[warp][r1], acc[mt][2], n_col);
                                if (c1_ok) nc_topk_insert_smem<K_TOP>(s_warp_v[warp][r1], s_warp_i[warp][r1], acc[mt][3], n_col + 1);
                            }
                        }
                    }
                    __syncwarp();
                }
            }
        }
        __syncthreads();
    }

    const int stride_out = gridDim.x * K_TOP;
    for (int r = tid; r < M; r += 256) {
        float best_v[K_TOP];
        int32_t best_i[K_TOP];
        #pragma unroll
        for (int k = 0; k < K_TOP; ++k) {
            best_v[k] = s_warp_v[0][r][k];
            best_i[k] = s_warp_i[0][r][k];
        }
        for (int w = 1; w < 8; ++w) {
            #pragma unroll
            for (int k = 0; k < K_TOP; ++k) {
                nc_topk_insert_smem<K_TOP>(best_v, best_i, s_warp_v[w][r][k], s_warp_i[w][r][k]);
            }
        }
        #pragma unroll
        for (int k = 0; k < K_TOP; ++k) {
            out_cand_v[(size_t)r * stride_out + blockIdx.x * K_TOP + k] = best_v[k];
            out_cand_i[(size_t)r * stride_out + blockIdx.x * K_TOP + k] = best_i[k];
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 3) void nc_lm_head_fp8_tc_pq_m16_argmax(
    const uint8_t* __restrict__ W_u8, const float* __restrict__ W_sc,
    const uint8_t* __restrict__ X_fp8, const float* __restrict__ X_sc,
    float* __restrict__ partial_v, int32_t* __restrict__ partial_i,
    int N, int K, int M
) { nc_lm_head_fp8_tc_pq_core<1, 1>(W_u8, W_sc, X_fp8, X_sc, partial_v, partial_i, N, K, M); }

extern "C" __global__ __launch_bounds__(256, 3) void nc_lm_head_fp8_tc_pq_m32_argmax(
    const uint8_t* __restrict__ W_u8, const float* __restrict__ W_sc,
    const uint8_t* __restrict__ X_fp8, const float* __restrict__ X_sc,
    float* __restrict__ partial_v, int32_t* __restrict__ partial_i,
    int N, int K, int M
) { nc_lm_head_fp8_tc_pq_core<2, 1>(W_u8, W_sc, X_fp8, X_sc, partial_v, partial_i, N, K, M); }

extern "C" __global__ __launch_bounds__(256, 2) void nc_lm_head_fp8_tc_pq_m64_argmax(
    const uint8_t* __restrict__ W_u8, const float* __restrict__ W_sc,
    const uint8_t* __restrict__ X_fp8, const float* __restrict__ X_sc,
    float* __restrict__ partial_v, int32_t* __restrict__ partial_i,
    int N, int K, int M
) { nc_lm_head_fp8_tc_pq_core<4, 1>(W_u8, W_sc, X_fp8, X_sc, partial_v, partial_i, N, K, M); }

extern "C" __global__ __launch_bounds__(256, 3) void nc_lm_head_fp8_tc_pq_m16_top4(
    const uint8_t* __restrict__ W_u8, const float* __restrict__ W_sc,
    const uint8_t* __restrict__ X_fp8, const float* __restrict__ X_sc,
    float* __restrict__ cand_v, int32_t* __restrict__ cand_i,
    int N, int K, int M
) { nc_lm_head_fp8_tc_pq_core<1, 4>(W_u8, W_sc, X_fp8, X_sc, cand_v, cand_i, N, K, M); }

extern "C" __global__ __launch_bounds__(256, 3) void nc_lm_head_fp8_tc_pq_m32_top4(
    const uint8_t* __restrict__ W_u8, const float* __restrict__ W_sc,
    const uint8_t* __restrict__ X_fp8, const float* __restrict__ X_sc,
    float* __restrict__ cand_v, int32_t* __restrict__ cand_i,
    int N, int K, int M
) { nc_lm_head_fp8_tc_pq_core<2, 4>(W_u8, W_sc, X_fp8, X_sc, cand_v, cand_i, N, K, M); }

extern "C" __global__ __launch_bounds__(256, 3) void nc_lm_head_fp8_tc_pq_m64_top4(
    const uint8_t* __restrict__ W_u8, const float* __restrict__ W_sc,
    const uint8_t* __restrict__ X_fp8, const float* __restrict__ X_sc,
    float* __restrict__ cand_v, int32_t* __restrict__ cand_i,
    int N, int K, int M
) { nc_lm_head_fp8_tc_pq_core<4, 4>(W_u8, W_sc, X_fp8, X_sc, cand_v, cand_i, N, K, M); }

extern "C" __global__ __launch_bounds__(256) void nc_argmax_stage2_n(
    const float* __restrict__ partial_v,
    const int32_t* __restrict__ partial_i,
    int32_t* __restrict__ out_ids,
    int M, int num_parts
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    float best_v = (tid < num_parts) ? partial_v[(size_t)tok * num_parts + tid] : -3.402823466e+38f;
    int32_t best_i = (tid < num_parts) ? partial_i[(size_t)tok * num_parts + tid] : 0x7FFFFFFF;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        best_v = (lane < 8) ? s_v[lane] : -3.402823466e+38f;
        best_i = (lane < 8) ? s_i[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) out_ids[tok] = best_i;
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_dequant_nvfp4_to_bf16(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_sc,
    float tensor_scale,
    __nv_bfloat16* __restrict__ out,
    int N, int K
) {
    const int row = blockIdx.x;
    const int kb = blockIdx.y * 16 + (threadIdx.x >> 4);
    const int lane16 = threadIdx.x & 15;
    if (row >= N || kb >= (K >> 4)) return;
    float sc = fp8_to_f32(W_sc[(size_t)row * (K >> 4) + kb]) * tensor_scale;
    const int col = (kb << 4) + lane16;
    uint8_t byte = W_u8[(size_t)row * (K >> 1) + (col >> 1)];
    uint32_t nib = (lane16 & 1) ? (byte >> 4) : (byte & 0xFu);
    out[(size_t)row * K + col] = f32_to_bf16(e2m1_to_f32(nib) * sc);
}

extern "C" __global__ __launch_bounds__(256) void nc_dequant_fp8_block32_to_bf16(
    const uint8_t* __restrict__ W_u8,
    const float* __restrict__ W_sc,
    __nv_bfloat16* __restrict__ out,
    int N, int K
) {
    const int row = blockIdx.x;
    const int blk = blockIdx.y * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= N || blk >= (K >> 5)) return;
    float sc = W_sc[(size_t)row * (K >> 5) + blk];
    const int col = (blk << 5) + lane;
    out[(size_t)row * K + col] = f32_to_bf16(fp8_to_f32(W_u8[(size_t)row * K + col]) * sc);
}

extern "C" __global__ __launch_bounds__(256) void nc_argmax_stage1_f32(
    const float* __restrict__ logits,
    float* __restrict__ partial_v,
    int32_t* __restrict__ partial_i,
    int V, int M
) {
    const int chunk = blockIdx.x;
    const int tok = blockIdx.y;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int per_cta = (V + 63) >> 6;
    const int start = chunk * per_cta;
    const int end = min(V, start + per_cta);
    const float* row = logits + (size_t)tok * V;

    float best_v = -3.402823466e+38f;
    int32_t best_i = 0;
    if ((start & 3) == 0 && (end & 3) == 0) {
        const int s4 = start >> 2;
        const int e4 = end >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i4 = s4 + tid; i4 < e4; i4 += 256) {
            const float4 v4 = row4[i4];
            const int base = i4 << 2;
            if (v4.x > best_v) { best_v = v4.x; best_i = base; }
            if (v4.y > best_v) { best_v = v4.y; best_i = base + 1; }
            if (v4.z > best_v) { best_v = v4.z; best_i = base + 2; }
            if (v4.w > best_v) { best_v = v4.w; best_i = base + 3; }
        }
    } else {
        for (int i = start + tid; i < end; i += 256) {
            const float v = row[i];
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        best_v = (lane < 8) ? s_v[lane] : -3.402823466e+38f;
        best_i = (lane < 8) ? s_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            partial_v[(size_t)tok * 64 + chunk] = best_v;
            partial_i[(size_t)tok * 64 + chunk] = best_i;
        }
    }
}

extern "C" __global__ __launch_bounds__(64) void nc_argmax_stage2_f32(
    const float* __restrict__ partial_v,
    const int32_t* __restrict__ partial_i,
    int32_t* __restrict__ out_ids,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float best_v = partial_v[(size_t)tok * 64 + tid];
    int32_t best_i = partial_i[(size_t)tok * 64 + tid];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    __shared__ float s_v[2];
    __shared__ int32_t s_i[2];
    if (lane == 0) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        if (s_v[1] > s_v[0] || (s_v[1] == s_v[0] && s_i[1] < s_i[0])) {
            out_ids[tok] = s_i[1];
        } else {
            out_ids[tok] = s_i[0];
        }
    }
}

__device__ __forceinline__ void nc_top4_insert(float (&lv)[4], int32_t (&li)[4], float v, int32_t idx) {
    if (v > lv[3]) {
        int pos = 3;
        while (pos > 0 && v > lv[pos - 1]) {
            lv[pos] = lv[pos - 1];
            li[pos] = li[pos - 1];
            --pos;
        }
        lv[pos] = v;
        li[pos] = idx;
    }
}

__device__ __forceinline__ void nc_top4_emit_block(
    float (&lv)[4], int32_t (&li)[4],
    float* __restrict__ cand_v, int32_t* __restrict__ cand_i,
    int tok, int chunk
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_v[8 * 4];
    __shared__ int32_t s_i[8 * 4];
    for (int k = 0; k < 4; ++k) {
        float bv = lv[0];
        int32_t bi = li[0];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            bv = (lane < 8) ? s_v[lane] : -3.4e38f;
            bi = (lane < 8) ? s_i[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                s_v[16] = bv;
                s_i[16] = bi;
                cand_v[(size_t)tok * 256 + chunk * 4 + k] = bv;
                cand_i[(size_t)tok * 256 + chunk * 4 + k] = bi;
            }
        }
        __syncthreads();
        if (li[0] == s_i[16] && lv[0] == s_v[16]) {
            lv[0] = lv[1]; li[0] = li[1];
            lv[1] = lv[2]; li[1] = li[2];
            lv[2] = lv[3]; li[2] = li[3];
            lv[3] = -3.4e38f; li[3] = 0;
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_sample_stage1_top4(
    const float* __restrict__ logits,
    float* __restrict__ cand_v,
    int32_t* __restrict__ cand_i,
    int V, int M
) {
    const int chunk = blockIdx.x;
    const int tok = blockIdx.y;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const int per_cta = (V + 63) >> 6;
    const int start = chunk * per_cta;
    const int end = min(V, start + per_cta);
    const float* row = logits + (size_t)tok * V;

    float lv[4] = {-3.4e38f, -3.4e38f, -3.4e38f, -3.4e38f};
    int32_t li[4] = {0, 0, 0, 0};
    if ((start & 3) == 0 && (end & 3) == 0) {
        const int s4 = start >> 2;
        const int e4 = end >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i4 = s4 + tid; i4 < e4; i4 += 256) {
            const float4 v4 = row4[i4];
            const int base = i4 << 2;
            nc_top4_insert(lv, li, v4.x, base);
            nc_top4_insert(lv, li, v4.y, base + 1);
            nc_top4_insert(lv, li, v4.z, base + 2);
            nc_top4_insert(lv, li, v4.w, base + 3);
        }
    } else {
        for (int i = start + tid; i < end; i += 256) {
            nc_top4_insert(lv, li, row[i], i);
        }
    }
    nc_top4_emit_block(lv, li, cand_v, cand_i, tok, chunk);
}

__device__ __forceinline__ float nc_splitmix64_u01(uint64_t seed, uint64_t salt) {
    uint64_t z = (seed ^ salt) ^ 0x9e3779b97f4a7c15ULL;
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return (float)(z >> 40) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ void nc_bitonic_sort_256(
    float (&sv)[256], int32_t (&si)[256], float my_v, int32_t my_i
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool desc = ((tid & k) == 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, my_v, j);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, my_i, j);
            const bool take_other = ((lane & j) == 0)
                ? (desc ? (ov > my_v || (ov == my_v && oi < my_i))
                        : (my_v > ov || (my_v == ov && my_i < oi)))
                : (desc ? (my_v > ov || (my_v == ov && my_i < oi))
                        : (ov > my_v || (ov == my_v && oi < my_i)));
            if (take_other) { my_v = ov; my_i = oi; }
        }
    }
    sv[tid] = my_v;
    si[tid] = my_i;
    __syncthreads();
    for (int k = 64; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const bool desc = ((tid & k) == 0);
                const float va = sv[tid], vb = sv[ixj];
                const int32_t ia = si[tid], ib = si[ixj];
                const bool swap_cond = desc
                    ? (vb > va || (vb == va && ib < ia))
                    : (va > vb || (va == vb && ia < ib));
                if (swap_cond) {
                    sv[tid] = vb; si[tid] = ib;
                    sv[ixj] = va; si[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_sample_stage2_n(
    const float* __restrict__ cand_v,
    const int32_t* __restrict__ cand_i,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const float* __restrict__ min_ps,
    const uint64_t* __restrict__ seeds,
    int32_t* __restrict__ out_ids,
    int M, int num_cands
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    __shared__ float sv[1024];
    __shared__ int32_t si[1024];
    __shared__ float s_probs[256];
    __shared__ float s_red[8];

    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int idx = tid + e * 256;
        if (idx < num_cands) {
            sv[idx] = cand_v[(size_t)tok * num_cands + idx];
            si[idx] = cand_i[(size_t)tok * num_cands + idx];
        } else {
            sv[idx] = -3.402823466e+38f;
            si[idx] = 0x7FFFFFFF;
        }
    }
    __syncthreads();

    for (int k = 2; k <= 1024; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int idx = tid + e * 256;
                const int ixj = idx ^ j;
                if (ixj > idx) {
                    const bool desc = ((idx & k) == 0);
                    const float va = sv[idx], vb = sv[ixj];
                    const int32_t ia = si[idx], ib = si[ixj];
                    const bool swap_cond = desc
                        ? (vb > va || (vb == va && ib < ia))
                        : (va > vb || (va == vb && ia < ib));
                    if (swap_cond) {
                        sv[idx] = vb; si[idx] = ib;
                        sv[ixj] = va; si[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    const float temp = temps[tok];
    if (temp <= 1e-5f) {
        if (tid == 0) out_ids[tok] = si[0];
        return;
    }
    const float d = (sv[tid] - sv[0]) * (1.0f / temp);
    const float p = (d > -20.0f) ? __expf(d) : 0.0f;
    s_probs[tid] = p;
    const float sum = block_reduce_sum_256(p, s_red);

    if (tid == 0) {
        const float top_p = fminf(fmaxf(top_ps[tok], 0.0f), 1.0f);
        const float min_p = fmaxf(min_ps[tok], 0.0f);
        const float min_thresh = s_probs[0] * min_p;
        const float top_lim = top_p * sum;
        float kept_sum = 0.0f;
        int keep_n = 0;
        for (int i = 0; i < 256; ++i) {
            const float pi = s_probs[i];
            if (keep_n > 0 && pi < min_thresh) break;
            kept_sum += pi;
            keep_n = i + 1;
            if (kept_sum >= top_lim) break;
        }
        const float target = nc_splitmix64_u01(seeds[tok], 0ULL) * kept_sum;
        float acc = 0.0f;
        int32_t chosen = si[0];
        for (int i = 0; i < keep_n; ++i) {
            acc += s_probs[i];
            if (acc >= target) { chosen = si[i]; break; }
        }
        out_ids[tok] = chosen;
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_sample_stage2_256_q(
    const float* __restrict__ cand_v,
    const int32_t* __restrict__ cand_i,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const float* __restrict__ min_ps,
    const uint64_t* __restrict__ seeds,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_q_tok_prob,
    float* __restrict__ out_q_probs,
    int32_t* __restrict__ out_q_ids,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    __shared__ float s_probs[256];
    __shared__ float s_red[8];
    __shared__ float s_kept_sum;
    __shared__ int s_keep_n;

    nc_bitonic_sort_256(sv, si, cand_v[(size_t)tok * 256 + tid], cand_i[(size_t)tok * 256 + tid]);

    const float temp = temps[tok];
    if (temp <= 1e-5f) {
        if (out_q_probs != nullptr) out_q_probs[(size_t)tok * 256 + tid] = (tid == 0) ? 1.0f : 0.0f;
        if (out_q_ids != nullptr) out_q_ids[(size_t)tok * 256 + tid] = si[tid];
        if (tid == 0) {
            out_ids[tok] = si[0];
            if (out_q_tok_prob != nullptr) out_q_tok_prob[tok] = 1.0f;
        }
        return;
    }

    const float d = (sv[tid] - sv[0]) * (1.0f / temp);
    const float p = (d > -20.0f) ? __expf(d) : 0.0f;
    s_probs[tid] = p;
    const float sum = block_reduce_sum_256(p, s_red);

    if (tid == 0) {
        const float top_p = fminf(fmaxf(top_ps[tok], 0.0f), 1.0f);
        const float min_p = fmaxf(min_ps[tok], 0.0f);
        const float min_thresh = s_probs[0] * min_p;
        const float top_lim = top_p * sum;
        float kept_sum = 0.0f;
        int keep_n = 0;
        for (int i = 0; i < 256; ++i) {
            const float pi = s_probs[i];
            if (keep_n > 0 && pi < min_thresh) break;
            kept_sum += pi;
            keep_n = i + 1;
            if (kept_sum >= top_lim) break;
        }
        s_kept_sum = kept_sum;
        s_keep_n = keep_n;
        const float target = nc_splitmix64_u01(seeds[tok], 0ULL) * kept_sum;
        float acc = 0.0f;
        int chosen_k = 0;
        for (int i = 0; i < keep_n; ++i) {
            acc += s_probs[i];
            if (acc >= target) { chosen_k = i; break; }
        }
        out_ids[tok] = si[chosen_k];
        if (out_q_tok_prob != nullptr) {
            out_q_tok_prob[tok] = (kept_sum > 0.0f) ? (s_probs[chosen_k] / kept_sum) : 0.0f;
        }
    }
    __syncthreads();
    if (out_q_probs != nullptr) {
        const float inv = (s_kept_sum > 0.0f) ? (1.0f / s_kept_sum) : 0.0f;
        out_q_probs[(size_t)tok * 256 + tid] = (tid < s_keep_n) ? (s_probs[tid] * inv) : 0.0f;
    }
    if (out_q_ids != nullptr) {
        out_q_ids[(size_t)tok * 256 + tid] = si[tid];
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_spec_verify_sample_256(
    const float* __restrict__ cand_v,
    const int32_t* __restrict__ cand_i,
    const int32_t* __restrict__ draft_ids,
    const float* __restrict__ draft_q_probs,
    const int32_t* __restrict__ draft_q_ids,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const float* __restrict__ min_ps,
    const uint64_t* __restrict__ seeds,
    int32_t* __restrict__ out_ids,
    int32_t* __restrict__ out_accepted,
    int depth, int w
) {
    const int tok = blockIdx.x;
    if (tok >= w) return;
    const int tid = threadIdx.x;
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    __shared__ float s_p[256];
    __shared__ float s_qp[256];
    __shared__ int32_t s_qi[256];
    __shared__ float s_res[256];
    __shared__ float s_red[8];
    __shared__ float s_kept_sum;
    __shared__ int s_keep_n;
    __shared__ int s_accepted;

    nc_bitonic_sort_256(sv, si, cand_v[(size_t)tok * 256 + tid], cand_i[(size_t)tok * 256 + tid]);

    const float temp = temps[tok];
    if (temp <= 1e-5f) {
        if (tid == 0) {
            out_ids[tok] = si[0];
            if (tok < depth && out_accepted != nullptr) {
                out_accepted[tok] = (si[0] == draft_ids[tok]) ? 1 : 0;
            }
        }
        return;
    }

    const float d = (sv[tid] - sv[0]) * (1.0f / temp);
    const float p_raw = (d > -20.0f) ? __expf(d) : 0.0f;
    s_p[tid] = p_raw;
    const float sum = block_reduce_sum_256(p_raw, s_red);

    if (tid == 0) {
        const float top_p = fminf(fmaxf(top_ps[tok], 0.0f), 1.0f);
        const float min_p = fmaxf(min_ps[tok], 0.0f);
        const float min_thresh = s_p[0] * min_p;
        const float top_lim = top_p * sum;
        float kept_sum = 0.0f;
        int keep_n = 0;
        for (int i = 0; i < 256; ++i) {
            const float pi = s_p[i];
            if (keep_n > 0 && pi < min_thresh) break;
            kept_sum += pi;
            keep_n = i + 1;
            if (kept_sum >= top_lim) break;
        }
        s_kept_sum = kept_sum;
        s_keep_n = keep_n;
        if (tok >= depth) {
            const float target = nc_splitmix64_u01(seeds[tok], 0ULL) * kept_sum;
            float acc = 0.0f;
            int32_t chosen = si[0];
            for (int i = 0; i < keep_n; ++i) {
                acc += s_p[i];
                if (acc >= target) { chosen = si[i]; break; }
            }
            out_ids[tok] = chosen;
        }
    }
    __syncthreads();
    if (tok >= depth) return;

    const float inv_p = (s_kept_sum > 0.0f) ? (1.0f / s_kept_sum) : 0.0f;
    const float p_norm = (tid < s_keep_n) ? (s_p[tid] * inv_p) : 0.0f;
    s_p[tid] = p_norm;
    s_qp[tid] = draft_q_probs[(size_t)tok * 256 + tid];
    s_qi[tid] = draft_q_ids[(size_t)tok * 256 + tid];
    __syncthreads();

    if (tid == 0) {
        const int32_t dt = draft_ids[tok];
        float p_d = 0.0f;
        float q_d = 0.0f;
        for (int i = 0; i < s_keep_n; ++i) {
            if (si[i] == dt) { p_d = s_p[i]; break; }
        }
        for (int j = 0; j < 256; ++j) {
            if (s_qi[j] == dt) q_d += s_qp[j];
        }
        const float u = nc_splitmix64_u01(seeds[tok], 0ULL);
        const int accept = (q_d <= 0.0f || u * q_d <= p_d) ? 1 : 0;
        s_accepted = accept;
        if (out_accepted != nullptr) out_accepted[tok] = accept;
        if (accept) out_ids[tok] = dt;
    }
    __syncthreads();
    if (s_accepted) return;

    const int32_t my_t = si[tid];
    float my_q = 0.0f;
    if (tid < s_keep_n) {
        for (int j = 0; j < 256; ++j) {
            if (s_qi[j] == my_t) my_q += s_qp[j];
        }
    }
    const float r = (tid < s_keep_n) ? fmaxf(0.0f, p_norm - my_q) : 0.0f;
    s_res[tid] = r;
    const float res_sum = block_reduce_sum_256(r, s_red);

    if (tid == 0) {
        const float u2 = nc_splitmix64_u01(seeds[tok], 0xD1B54A32D192ED03ULL);
        int32_t chosen = si[0];
        if (res_sum > 1e-12f) {
            const float target = u2 * res_sum;
            float acc = 0.0f;
            for (int i = 0; i < s_keep_n; ++i) {
                acc += s_res[i];
                if (acc >= target) { chosen = si[i]; break; }
            }
        } else {
            const float target = u2;
            float acc = 0.0f;
            for (int i = 0; i < s_keep_n; ++i) {
                acc += s_p[i];
                if (acc >= target) { chosen = si[i]; break; }
            }
        }
        out_ids[tok] = chosen;
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_sample_stage2_256(
    const float* __restrict__ cand_v,
    const int32_t* __restrict__ cand_i,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const float* __restrict__ min_ps,
    const uint64_t* __restrict__ seeds,
    int32_t* __restrict__ out_ids,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    __shared__ float s_probs[256];
    __shared__ float s_red[8];

    nc_bitonic_sort_256(sv, si, cand_v[(size_t)tok * 256 + tid], cand_i[(size_t)tok * 256 + tid]);

    const float temp = temps[tok];
    if (temp <= 1e-5f) {
        if (tid == 0) out_ids[tok] = si[0];
        return;
    }
    const float inv_t = 1.0f / temp;
    const float max_l = sv[0];
    const float d = (sv[tid] - max_l) * inv_t;
    const float p = (d > -20.0f) ? __expf(d) : 0.0f;
    s_probs[tid] = p;
    const float sum = block_reduce_sum_256(p, s_red);

    if (tid == 0) {
        const float top_p = fminf(fmaxf(top_ps[tok], 0.0f), 1.0f);
        const float min_p = fmaxf(min_ps[tok], 0.0f);
        const float min_thresh = s_probs[0] * min_p;
        const float top_lim = top_p * sum;
        float kept_sum = 0.0f;
        int keep_n = 0;
        for (int i = 0; i < 256; ++i) {
            const float pi = s_probs[i];
            if (keep_n > 0 && pi < min_thresh) break;
            kept_sum += pi;
            keep_n = i + 1;
            if (kept_sum >= top_lim) break;
        }
        const float target = nc_splitmix64_u01(seeds[tok], 0ULL) * kept_sum;
        float acc = 0.0f;
        int32_t chosen = si[0];
        for (int i = 0; i < keep_n; ++i) {
            acc += s_probs[i];
            if (acc >= target) {
                chosen = si[i];
                break;
            }
        }
        out_ids[tok] = chosen;
    }
}

__device__ __forceinline__ uint32_t nc_bnb_f32_to_ord(float v) {
    uint32_t b = __float_as_uint(v);
    return b ^ ((b & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

__device__ __forceinline__ float nc_bnb_ord_to_f32(uint32_t ord) {
    uint32_t b = ord ^ ((ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu);
    return __uint_as_float(b);
}

__device__ __forceinline__ unsigned long long nc_bnb_pack_key(float logit, int32_t row) {
    const uint64_t hi = (uint64_t)nc_bnb_f32_to_ord(logit);
    const uint64_t lo = (uint64_t)(0xFFFFFFFFu - (uint32_t)row);
    return (unsigned long long)((hi << 32) | lo);
}

template <int MAX_B, int SMEM_STRIDE, bool CACHE_L2 = false>
__device__ __forceinline__ float nc_lm_head_fp8_exact_row_16lane(
    const uint8_t* __restrict__ W_u8,
    const float* __restrict__ W_sc,
    const uint4 (&s_x)[MAX_B][SMEM_STRIDE],
    int row, int b, int sub_lane
) {
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * NC_D);
    const float* s_row = W_sc + (size_t)row * (NC_D >> 5);
    float acc = 0.0f;

    int c = sub_lane;
    uint4x2_nc raw_cur = CACHE_L2 ? ld_ca_u8_v8(w_row + (c << 1)) : ld_cs_u8_v8(w_row + (c << 1));
    float sc16_cur = (CACHE_L2 ? __ldg(s_row + c) : ld_cs_f32(s_row + c)) * 16.0f;
    #pragma unroll 1
    while (c < (NC_D >> 5)) {
        const int next_c = c + 16;
        uint4x2_nc raw_next;
        float sc16_next = 0.0f;
        if (next_c < (NC_D >> 5)) {
            raw_next = CACHE_L2 ? ld_ca_u8_v8(w_row + (next_c << 1)) : ld_cs_u8_v8(w_row + (next_c << 1));
            sc16_next = (CACHE_L2 ? __ldg(s_row + next_c) : ld_cs_f32(s_row + next_c)) * 16.0f;
        }
        const uint16_t* p0 = reinterpret_cast<const uint16_t*>(&raw_cur.lo);
        const uint16_t* p1 = reinterpret_cast<const uint16_t*>(&raw_cur.hi);
        const uint4 xr0 = s_x[b][smem_x_swiz_u4(c, 0)];
        const uint4 xr1 = s_x[b][smem_x_swiz_u4(c, 1)];
        const uint4 xr2 = s_x[b][smem_x_swiz_u4(c, 2)];
        const uint4 xr3 = s_x[b][smem_x_swiz_u4(c, 3)];
        const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
        const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
        const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
        const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);

        __half2 a0 = __hmul2(decode_fp8x2_to_h2(p0[0]), x0[0]);
        a0 = __hfma2(decode_fp8x2_to_h2(p0[1]), x0[1], a0);
        a0 = __hfma2(decode_fp8x2_to_h2(p0[2]), x0[2], a0);
        a0 = __hfma2(decode_fp8x2_to_h2(p0[3]), x0[3], a0);
        a0 = __hfma2(decode_fp8x2_to_h2(p0[4]), x1[0], a0);
        a0 = __hfma2(decode_fp8x2_to_h2(p0[5]), x1[1], a0);
        a0 = __hfma2(decode_fp8x2_to_h2(p0[6]), x1[2], a0);
        a0 = __hfma2(decode_fp8x2_to_h2(p0[7]), x1[3], a0);
        const float2 f0 = __half22float2(a0);

        __half2 a1 = __hmul2(decode_fp8x2_to_h2(p1[0]), x2[0]);
        a1 = __hfma2(decode_fp8x2_to_h2(p1[1]), x2[1], a1);
        a1 = __hfma2(decode_fp8x2_to_h2(p1[2]), x2[2], a1);
        a1 = __hfma2(decode_fp8x2_to_h2(p1[3]), x2[3], a1);
        a1 = __hfma2(decode_fp8x2_to_h2(p1[4]), x3[0], a1);
        a1 = __hfma2(decode_fp8x2_to_h2(p1[5]), x3[1], a1);
        a1 = __hfma2(decode_fp8x2_to_h2(p1[6]), x3[2], a1);
        a1 = __hfma2(decode_fp8x2_to_h2(p1[7]), x3[3], a1);
        const float2 f1 = __half22float2(a1);

        acc = fmaf((f0.x + f0.y) + f1.x + f1.y, sc16_cur, acc);
        raw_cur = raw_next;
        sc16_cur = sc16_next;
        c = next_c;
    }
    const uint32_t sub_mask = ((threadIdx.x >> 4) & 1) ? 0xFFFF0000u : 0x0000FFFFu;
    acc += __shfl_down_sync(sub_mask, acc, 8);
    acc += __shfl_down_sync(sub_mask, acc, 4);
    acc += __shfl_down_sync(sub_mask, acc, 2);
    acc += __shfl_down_sync(sub_mask, acc, 1);
    return acc;
}

extern "C" __global__ __launch_bounds__(32) void nc_lm_head_bnb_finalize(
    const unsigned long long* __restrict__ best_keys,
    int32_t* __restrict__ out_ids,
    int M
) {
    const int i = threadIdx.x;
    if (i < M) {
        const uint32_t inv_row = (uint32_t)(best_keys[i] & 0xFFFFFFFFull);
        out_ids[i] = (int32_t)(0xFFFFFFFFu - inv_row);
    }
}

static constexpr int NC_Q2_MAX_CANDS = 65536;

extern "C" __global__ __launch_bounds__(256) void nc_lm_head_q2_prep(
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ h_norms,
    unsigned long long* __restrict__ best_keys,
    uint32_t* __restrict__ cand_cnt,
    uint32_t* __restrict__ stats_out,
    int M
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* x_row = X + (size_t)tok * NC_D;
    __shared__ float s_red[8];
    float ss = 0.0f;
    for (int c = tid; c < NC_D; c += 256) {
        const float v = bf16_to_f32(x_row[c]);
        ss = fmaf(v, v, ss);
    }
    const float n2 = block_reduce_sum_256(ss, s_red);
    if (tid == 0) {
        h_norms[tok] = sqrtf(n2) * 1.005f + 1e-4f;
        best_keys[tok] = nc_bnb_pack_key(-3.402823466e+38f, 0x7FFFFFFF);
        cand_cnt[tok] = 0u;
        if (tok == 0 && stats_out != nullptr) {
            stats_out[0] = 0u;
            stats_out[1] = 0u;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void nc_lm_head_q2_eval_seeds(
    const uint8_t* __restrict__ W_u8,
    const float* __restrict__ W_sc,
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ seed_rows,
    unsigned long long* __restrict__ best_keys,
    int num_seeds, int M
) {
    const int b = blockIdx.y;
    if (b >= M) return;
    constexpr int TILE_U4 = NC_D >> 3;
    constexpr int SMEM_STRIDE = TILE_U4 + (TILE_U4 >> 3) + 1;
    __shared__ __align__(16) uint4 s_x[1][SMEM_STRIDE];

    const int tid = threadIdx.x;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X + (size_t)b * NC_D);
    for (int u = tid; u < TILE_U4; u += 128) {
        const uint4 raw_x = ld_hot_u4(x_u4 + u);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw_x);
        uint4 out_h;
        __half2* h2 = reinterpret_cast<__half2*>(&out_h);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(b2[j]);
            h2[j] = __floats2half2_rn(f.x * 0.0625f, f.y * 0.0625f);
        }
        s_x[0][smem_pad_u4(u)] = out_h;
    }
    __syncthreads();

    const int sub_row = tid >> 4;
    const int sub_lane = tid & 15;
    const int sid = blockIdx.x * 8 + sub_row;
    if (sid < num_seeds) {
        const int row = seed_rows[(size_t)b * num_seeds + sid];
        const float logit = nc_lm_head_fp8_exact_row_16lane<1, SMEM_STRIDE, false>(
            W_u8, W_sc, s_x, row, 0, sub_lane);
        if (sub_lane == 0) {
            atomicMax(&best_keys[b], nc_bnb_pack_key(logit, row));
        }
    }
}

__device__ __forceinline__ void nc_bnb_emit_ballot(
    bool pass, int32_t row, int lane,
    int32_t* __restrict__ dst, uint32_t* __restrict__ cnt_ptr
) {
    const uint32_t mask = __ballot_sync(0xffffffffu, pass);
    if (mask) {
        uint32_t base = 0u;
        if (lane == 0) base = atomicAdd(cnt_ptr, (uint32_t)__popc(mask));
        base = __shfl_sync(0xffffffffu, base, 0);
        if (pass) {
            const uint32_t off = (uint32_t)__popc(mask & ((1u << lane) - 1u));
            const uint32_t idx = base + off;
            if (idx < (uint32_t)NC_Q2_MAX_CANDS) {
                dst[idx] = row;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_lm_head_q2_filter_ub(
    const float* __restrict__ ub_out,
    const unsigned long long* __restrict__ best_keys,
    int32_t* __restrict__ cand_rows,
    uint32_t* __restrict__ cand_cnt,
    int V, int M
) {
    const int b = blockIdx.y;
    if (b >= M) return;
    const float best_logit = nc_bnb_ord_to_f32((uint32_t)(best_keys[b] >> 32));
    const float* urow = ub_out + (size_t)b * V;
    int32_t* dst = cand_rows + (size_t)b * NC_Q2_MAX_CANDS;
    uint32_t* cnt_ptr = &cand_cnt[b];
    const int lane = threadIdx.x & 31;

    const int v4 = V >> 2;
    const int v4_pad = (v4 + 31) & ~31;
    const int stride = gridDim.x * 256;
    const float4* urow4 = reinterpret_cast<const float4*>(urow);
    for (int i4 = blockIdx.x * 256 + threadIdx.x; i4 < v4_pad; i4 += stride) {
        const bool valid = (i4 < v4);
        const float4 u = valid ? urow4[i4] : make_float4(-3.4e38f, -3.4e38f, -3.4e38f, -3.4e38f);
        const int base = i4 << 2;
        nc_bnb_emit_ballot(valid && (u.x >= best_logit), base + 0, lane, dst, cnt_ptr);
        nc_bnb_emit_ballot(valid && (u.y >= best_logit), base + 1, lane, dst, cnt_ptr);
        nc_bnb_emit_ballot(valid && (u.z >= best_logit), base + 2, lane, dst, cnt_ptr);
        nc_bnb_emit_ballot(valid && (u.w >= best_logit), base + 3, lane, dst, cnt_ptr);
    }
    if (blockIdx.x == 0 && threadIdx.x < (V & 3)) {
        const int row = (v4 << 2) + threadIdx.x;
        if (urow[row] >= best_logit) {
            const uint32_t idx = atomicAdd(cnt_ptr, 1u);
            if (idx < (uint32_t)NC_Q2_MAX_CANDS) dst[idx] = row;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void nc_lm_head_q2_eval_cands(
    const uint8_t* __restrict__ W_u8,
    const float* __restrict__ W_sc,
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ cand_rows,
    const uint32_t* __restrict__ cand_cnt,
    unsigned long long* __restrict__ best_keys,
    uint32_t* __restrict__ stats_out,
    int V, int M
) {
    const int b = blockIdx.y;
    if (b >= M) return;
    const uint32_t cnt = cand_cnt[b];
    if (stats_out != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
        atomicAdd(&stats_out[0], (cnt <= (uint32_t)NC_Q2_MAX_CANDS) ? cnt : (uint32_t)V);
        atomicAdd(&stats_out[1], (uint32_t)V);
    }
    if (cnt == 0u) return;

    constexpr int TILE_U4 = NC_D >> 3;
    constexpr int SMEM_STRIDE = TILE_U4 + (TILE_U4 >> 3) + 1;
    __shared__ __align__(16) uint4 s_x[1][SMEM_STRIDE];

    const int tid = threadIdx.x;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X + (size_t)b * NC_D);
    for (int u = tid; u < TILE_U4; u += 128) {
        const uint4 raw_x = ld_hot_u4(x_u4 + u);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw_x);
        uint4 out_h;
        __half2* h2 = reinterpret_cast<__half2*>(&out_h);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(b2[j]);
            h2[j] = __floats2half2_rn(f.x * 0.0625f, f.y * 0.0625f);
        }
        s_x[0][smem_pad_u4(u)] = out_h;
    }
    __syncthreads();

    const int sub_row = tid >> 4;
    const int sub_lane = tid & 15;
    const int sw_id = blockIdx.x * 8 + sub_row;
    const int sw_stride = gridDim.x * 8;

    if (cnt <= (uint32_t)NC_Q2_MAX_CANDS) {
        const int32_t* crows = cand_rows + (size_t)b * NC_Q2_MAX_CANDS;
        for (uint32_t idx = (uint32_t)sw_id; idx < cnt; idx += (uint32_t)sw_stride) {
            const int row = crows[idx];
            const float logit = nc_lm_head_fp8_exact_row_16lane<1, SMEM_STRIDE, false>(
                W_u8, W_sc, s_x, row, 0, sub_lane);
            if (sub_lane == 0) {
                atomicMax(&best_keys[b], nc_bnb_pack_key(logit, row));
            }
        }
    } else {
        for (int row = sw_id; row < V; row += sw_stride) {
            const float logit = nc_lm_head_fp8_exact_row_16lane<1, SMEM_STRIDE, false>(
                W_u8, W_sc, s_x, row, 0, sub_lane);
            if (sub_lane == 0) {
                atomicMax(&best_keys[b], nc_bnb_pack_key(logit, row));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_lm_head_build_r4_bnb(
    const uint8_t* __restrict__ W8_u8,
    const float* __restrict__ W8_sc,
    const uint8_t* __restrict__ D4_u8,
    const uint8_t* __restrict__ D4_sc,
    float draft_ts,
    float* __restrict__ r4_out,
    int V
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= V) return;

    const uint4* w8_u4 = reinterpret_cast<const uint4*>(W8_u8 + (size_t)row * NC_D);
    const float* s8_row = W8_sc + (size_t)row * (NC_D >> 5);
    const uint2* d4_u2 = reinterpret_cast<const uint2*>(D4_u8 + (size_t)row * (NC_D >> 1));
    const uint8_t* ds_row = D4_sc + (size_t)row * (NC_D >> 4);

    float err2 = 0.0f;
    #pragma unroll
    for (int it = 0; it < 6; ++it) {
        const int g16 = (it << 5) + lane;
        const uint4 w8_raw = ld_cs_u4(w8_u4 + g16);
        const uint2 d4_raw = ld_cs_u2(d4_u2 + g16);
        const float s8 = ld_cs_f32(s8_row + (g16 >> 1));
        const float ds = fp8_to_f32(ds_row[g16]) * draft_ts;
        const uint8_t* w8_b = reinterpret_cast<const uint8_t*>(&w8_raw);
        const uint8_t* d4_b = reinterpret_cast<const uint8_t*>(&d4_raw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 d4_pair = e2m1x2_to_f2(d4_b[j]);
            const float d0 = fp8_to_f32(w8_b[j * 2 + 0]) * s8 - d4_pair.x * ds;
            const float d1 = fp8_to_f32(w8_b[j * 2 + 1]) * s8 - d4_pair.y * ds;
            err2 = fmaf(d0, d0, fmaf(d1, d1, err2));
        }
    }
    err2 = warp_reduce_sum(err2);
    if (lane == 0) {
        r4_out[row] = sqrtf(err2) * 1.005f + 1e-4f;
    }
}

template <int MAX_B>
__device__ __forceinline__ void nc_lm_head_r4_scan_core(
    const uint8_t* __restrict__ D4_u8,
    const uint8_t* __restrict__ D4_sc,
    float draft_ts,
    const float* __restrict__ r4_row,
    const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ h_norms,
    float* __restrict__ ub_out,
    int32_t* __restrict__ seed_rows,
    int V, int M
) {
    constexpr int TILE_U4 = NC_D >> 3;
    constexpr int SMEM_STRIDE = TILE_U4 + (TILE_U4 >> 3) + 1;
    __shared__ __align__(16) uint4 s_x[MAX_B][SMEM_STRIDE];
    __shared__ float s_hn[MAX_B];
    __shared__ float s_best_d[MAX_B][8];
    __shared__ int32_t s_best_v[MAX_B][8];

    const int tid = threadIdx.x;
    if (tid < M) s_hn[tid] = h_norms[tid];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < M) {
            const uint4* x_u4 = reinterpret_cast<const uint4*>(X + (size_t)b * NC_D);
            for (int u = tid; u < TILE_U4; u += 128) {
                s_x[b][smem_pad_u4(u)] = bf16x8_to_fp16x8(ld_hot_u4(x_u4 + u));
            }
        }
    }
    __syncthreads();

    const int sub_row = tid >> 4;
    const int sub_lane = tid & 15;
    const uint32_t sub_mask = (sub_row & 1) ? 0xFFFF0000u : 0x0000FFFFu;
    const int sw_id = blockIdx.x * 8 + sub_row;
    const int sw_stride = gridDim.x * 8;

    float best_d[MAX_B];
    int32_t best_v[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        best_d[b] = -3.402823466e+38f;
        best_v[b] = 0;
    }

    for (int row = sw_id; row < V; row += sw_stride) {
        const uint4* w_row = reinterpret_cast<const uint4*>(D4_u8 + (size_t)row * (NC_D >> 1));
        const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(D4_sc + (size_t)row * (NC_D >> 4));
        float acc[MAX_B];
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

        uint4x2_nc raw_cur = ld_cs_u8_v8(w_row + (sub_lane << 1));
        uint32_t sc_cur = ld_cs_u32(s_row_u32 + sub_lane);
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int c2 = p * 16 + sub_lane;
            uint4x2_nc raw_next;
            uint32_t sc_next = 0u;
            if (p + 1 < 3) {
                const int nc2 = (p + 1) * 16 + sub_lane;
                raw_next = ld_cs_u8_v8(w_row + (nc2 << 1));
                sc_next = ld_cs_u32(s_row_u32 + nc2);
            }
            nc_nvfp4_accum32_smem<MAX_B, SMEM_STRIDE>(
                raw_cur.lo, static_cast<uint16_t>(sc_cur & 0xFFFFu), s_x, c2 << 1, M, acc);
            nc_nvfp4_accum32_smem<MAX_B, SMEM_STRIDE>(
                raw_cur.hi, static_cast<uint16_t>(sc_cur >> 16), s_x, (c2 << 1) + 1, M, acc);
            raw_cur = raw_next;
            sc_cur = sc_next;
        }

        const float r4 = (sub_lane == 0) ? ld_cs_f32(r4_row + row) : 0.0f;
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < M) {
                float s = acc[b];
                s += __shfl_down_sync(sub_mask, s, 8);
                s += __shfl_down_sync(sub_mask, s, 4);
                s += __shfl_down_sync(sub_mask, s, 2);
                s += __shfl_down_sync(sub_mask, s, 1);
                if (sub_lane == 0) {
                    const float d = s * draft_ts;
                    ub_out[(size_t)b * V + row] = fmaf(r4, s_hn[b], d);
                    if (d > best_d[b]) {
                        best_d[b] = d;
                        best_v[b] = row;
                    }
                }
            }
        }
    }

    if (sub_lane == 0) {
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < M) {
                s_best_d[b][sub_row] = best_d[b];
                s_best_v[b][sub_row] = best_v[b];
            }
        }
    }
    __syncthreads();
    if (tid < M) {
        float bd = s_best_d[tid][0];
        int32_t bv = s_best_v[tid][0];
        #pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (s_best_d[tid][i] > bd) {
                bd = s_best_d[tid][i];
                bv = s_best_v[tid][i];
            }
        }
        seed_rows[(size_t)tid * gridDim.x + blockIdx.x] = bv;
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void nc_lm_head_r4_scan_b1(
    const uint8_t* __restrict__ D4_u8, const uint8_t* __restrict__ D4_sc, float draft_ts,
    const float* __restrict__ r4_row, const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ h_norms, float* __restrict__ ub_out, int32_t* __restrict__ seed_rows,
    int V, int M
) { nc_lm_head_r4_scan_core<1>(D4_u8, D4_sc, draft_ts, r4_row, X, h_norms, ub_out, seed_rows, V, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_lm_head_r4_scan_b2(
    const uint8_t* __restrict__ D4_u8, const uint8_t* __restrict__ D4_sc, float draft_ts,
    const float* __restrict__ r4_row, const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ h_norms, float* __restrict__ ub_out, int32_t* __restrict__ seed_rows,
    int V, int M
) { nc_lm_head_r4_scan_core<2>(D4_u8, D4_sc, draft_ts, r4_row, X, h_norms, ub_out, seed_rows, V, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_lm_head_r4_scan_b3(
    const uint8_t* __restrict__ D4_u8, const uint8_t* __restrict__ D4_sc, float draft_ts,
    const float* __restrict__ r4_row, const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ h_norms, float* __restrict__ ub_out, int32_t* __restrict__ seed_rows,
    int V, int M
) { nc_lm_head_r4_scan_core<3>(D4_u8, D4_sc, draft_ts, r4_row, X, h_norms, ub_out, seed_rows, V, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_lm_head_r4_scan_b4(
    const uint8_t* __restrict__ D4_u8, const uint8_t* __restrict__ D4_sc, float draft_ts,
    const float* __restrict__ r4_row, const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ h_norms, float* __restrict__ ub_out, int32_t* __restrict__ seed_rows,
    int V, int M
) { nc_lm_head_r4_scan_core<4>(D4_u8, D4_sc, draft_ts, r4_row, X, h_norms, ub_out, seed_rows, V, M); }

extern "C" __global__ __launch_bounds__(128, 2) void nc_lm_head_r4_scan_b5(
    const uint8_t* __restrict__ D4_u8, const uint8_t* __restrict__ D4_sc, float draft_ts,
    const float* __restrict__ r4_row, const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ h_norms, float* __restrict__ ub_out, int32_t* __restrict__ seed_rows,
    int V, int M
) { nc_lm_head_r4_scan_core<5>(D4_u8, D4_sc, draft_ts, r4_row, X, h_norms, ub_out, seed_rows, V, M); }

extern "C" __global__ __launch_bounds__(128, 2) void nc_lm_head_r4_scan_b6(
    const uint8_t* __restrict__ D4_u8, const uint8_t* __restrict__ D4_sc, float draft_ts,
    const float* __restrict__ r4_row, const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ h_norms, float* __restrict__ ub_out, int32_t* __restrict__ seed_rows,
    int V, int M
) { nc_lm_head_r4_scan_core<6>(D4_u8, D4_sc, draft_ts, r4_row, X, h_norms, ub_out, seed_rows, V, M); }

extern "C" __global__ __launch_bounds__(256) void nc_lm_head_r4_filter_minp(
    float* __restrict__ ub_logits,
    const unsigned long long* __restrict__ best_keys,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const float* __restrict__ min_ps,
    int32_t* __restrict__ cand_rows,
    uint32_t* __restrict__ cand_cnt,
    int V, int M
) {
    const int b = blockIdx.y;
    if (b >= M) return;
    const float best_logit = nc_bnb_ord_to_f32((uint32_t)(best_keys[b] >> 32));
    const float temp = temps[b];
    const float top_p = top_ps[b];
    const float min_p = min_ps[b];
    const float cutoff = (temp <= 1e-5f)
        ? best_logit
        : ((min_p > 1e-6f && top_p >= 0.9999f)
            ? (best_logit + temp * logf(min_p) - 1e-3f)
            : -3.402823466e+38f);
    float* urow = ub_logits + (size_t)b * V;
    int32_t* dst = cand_rows + (size_t)b * NC_Q2_MAX_CANDS;
    uint32_t* cnt_ptr = &cand_cnt[b];
    const int lane = threadIdx.x & 31;

    const int v4 = V >> 2;
    const int v4_pad = (v4 + 31) & ~31;
    const int stride = gridDim.x * 256;
    float4* urow4 = reinterpret_cast<float4*>(urow);
    const float4 neg_inf4 = make_float4(-3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f);
    for (int i4 = blockIdx.x * 256 + threadIdx.x; i4 < v4_pad; i4 += stride) {
        const bool valid = (i4 < v4);
        const float4 u = valid ? urow4[i4] : neg_inf4;
        if (valid) urow4[i4] = neg_inf4;
        const int base = i4 << 2;
        nc_bnb_emit_ballot(valid && (u.x >= cutoff), base + 0, lane, dst, cnt_ptr);
        nc_bnb_emit_ballot(valid && (u.y >= cutoff), base + 1, lane, dst, cnt_ptr);
        nc_bnb_emit_ballot(valid && (u.z >= cutoff), base + 2, lane, dst, cnt_ptr);
        nc_bnb_emit_ballot(valid && (u.w >= cutoff), base + 3, lane, dst, cnt_ptr);
    }
    if (blockIdx.x == 0 && threadIdx.x < (V & 3)) {
        const int row = (v4 << 2) + threadIdx.x;
        const float u = urow[row];
        urow[row] = -3.402823466e+38f;
        if (u >= cutoff) {
            const uint32_t idx = atomicAdd(cnt_ptr, 1u);
            if (idx < (uint32_t)NC_Q2_MAX_CANDS) dst[idx] = row;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_lm_head_r4_filter_minp_sparse(
    const float* __restrict__ ub_logits,
    const unsigned long long* __restrict__ best_keys,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const float* __restrict__ min_ps,
    int32_t* __restrict__ cand_rows,
    uint32_t* __restrict__ cand_cnt,
    int V, int M
) {
    const int b = blockIdx.y;
    if (b >= M) return;
    const float best_logit = nc_bnb_ord_to_f32((uint32_t)(best_keys[b] >> 32));
    const float temp = temps[b];
    const float top_p = top_ps[b];
    const float min_p = min_ps[b];
    const float cutoff = (temp <= 1e-5f)
        ? best_logit
        : ((min_p > 1e-6f && top_p >= 0.9999f)
            ? (best_logit + temp * logf(min_p) - 1e-3f)
            : -3.402823466e+38f);
    const float* urow = ub_logits + (size_t)b * V;
    int32_t* dst = cand_rows + (size_t)b * NC_Q2_MAX_CANDS;
    uint32_t* cnt_ptr = &cand_cnt[b];
    const int lane = threadIdx.x & 31;

    const int v4 = V >> 2;
    const int v4_pad = (v4 + 31) & ~31;
    const int stride = gridDim.x * 256;
    const float4* urow4 = reinterpret_cast<const float4*>(urow);
    const float4 neg_inf4 = make_float4(-3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f, -3.402823466e+38f);
    for (int i4 = blockIdx.x * 256 + threadIdx.x; i4 < v4_pad; i4 += stride) {
        const bool valid = (i4 < v4);
        const float4 u = valid ? urow4[i4] : neg_inf4;
        const int base = i4 << 2;
        nc_bnb_emit_ballot(valid && (u.x >= cutoff), base + 0, lane, dst, cnt_ptr);
        nc_bnb_emit_ballot(valid && (u.y >= cutoff), base + 1, lane, dst, cnt_ptr);
        nc_bnb_emit_ballot(valid && (u.z >= cutoff), base + 2, lane, dst, cnt_ptr);
        nc_bnb_emit_ballot(valid && (u.w >= cutoff), base + 3, lane, dst, cnt_ptr);
    }
    if (blockIdx.x == 0 && threadIdx.x < (V & 3)) {
        const int row = (v4 << 2) + threadIdx.x;
        if (urow[row] >= cutoff) {
            const uint32_t idx = atomicAdd(cnt_ptr, 1u);
            if (idx < (uint32_t)NC_Q2_MAX_CANDS) dst[idx] = row;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_sample_sparse_cands_top4(
    const float* __restrict__ logits,
    const int32_t* __restrict__ cand_rows,
    const uint32_t* __restrict__ cand_cnt,
    float* __restrict__ cand_v,
    int32_t* __restrict__ cand_i,
    int V, int M
) {
    const int chunk = blockIdx.x;
    const int tok = blockIdx.y;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const uint32_t cnt = cand_cnt[tok];
    const float* row = logits + (size_t)tok * V;

    float lv[4] = {-3.4e38f, -3.4e38f, -3.4e38f, -3.4e38f};
    int32_t li[4] = {0, 0, 0, 0};
    if (cnt <= (uint32_t)NC_Q2_MAX_CANDS) {
        const int32_t* crows = cand_rows + (size_t)tok * NC_Q2_MAX_CANDS;
        for (uint32_t idx = (uint32_t)chunk * 256u + (uint32_t)tid; idx < cnt; idx += 64u * 256u) {
            const int r = crows[idx];
            nc_top4_insert(lv, li, row[r], r);
        }
    } else {
        const int per_cta = (V + 63) >> 6;
        const int start = chunk * per_cta;
        const int end = min(V, start + per_cta);
        if ((start & 3) == 0 && (end & 3) == 0) {
            const int s4 = start >> 2;
            const int e4 = end >> 2;
            const float4* row4 = reinterpret_cast<const float4*>(row);
            for (int i4 = s4 + tid; i4 < e4; i4 += 256) {
                const float4 v4 = row4[i4];
                const int base = i4 << 2;
                nc_top4_insert(lv, li, v4.x, base);
                nc_top4_insert(lv, li, v4.y, base + 1);
                nc_top4_insert(lv, li, v4.z, base + 2);
                nc_top4_insert(lv, li, v4.w, base + 3);
            }
        } else {
            for (int i = start + tid; i < end; i += 256) {
                nc_top4_insert(lv, li, row[i], i);
            }
        }
    }
    nc_top4_emit_block(lv, li, cand_v, cand_i, tok, chunk);
}

extern "C" __global__ __launch_bounds__(128, 8) void nc_lm_head_r4_eval_minp_cands(
    const uint8_t* __restrict__ W_u8,
    const float* __restrict__ W_sc,
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ cand_rows,
    const uint32_t* __restrict__ cand_cnt,
    float* __restrict__ logits_out,
    uint32_t* __restrict__ stats_out,
    int V, int M
) {
    const int b = blockIdx.y;
    if (b >= M) return;
    const uint32_t cnt = cand_cnt[b];
    if (stats_out != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
        atomicAdd(&stats_out[0], (cnt <= (uint32_t)NC_Q2_MAX_CANDS) ? cnt : (uint32_t)V);
        atomicAdd(&stats_out[1], (uint32_t)V);
    }
    if (cnt == 0u) return;

    constexpr int TILE_U4 = NC_D >> 3;
    constexpr int SMEM_STRIDE = TILE_U4 + (TILE_U4 >> 3) + 1;
    __shared__ __align__(16) uint4 s_x[1][SMEM_STRIDE];

    const int tid = threadIdx.x;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(X + (size_t)b * NC_D);
    for (int u = tid; u < TILE_U4; u += 128) {
        const uint4 raw_x = ld_hot_u4(x_u4 + u);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw_x);
        uint4 out_h;
        __half2* h2 = reinterpret_cast<__half2*>(&out_h);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(b2[j]);
            h2[j] = __floats2half2_rn(f.x * 0.0625f, f.y * 0.0625f);
        }
        s_x[0][smem_pad_u4(u)] = out_h;
    }
    __syncthreads();

    const int sub_row = tid >> 4;
    const int sub_lane = tid & 15;
    const int sw_id = blockIdx.x * 8 + sub_row;
    const int sw_stride = gridDim.x * 8;
    float* lrow = logits_out + (size_t)b * V;

    if (cnt <= (uint32_t)NC_Q2_MAX_CANDS) {
        const int32_t* crows = cand_rows + (size_t)b * NC_Q2_MAX_CANDS;
        for (uint32_t idx = (uint32_t)sw_id; idx < cnt; idx += (uint32_t)sw_stride) {
            const int row = crows[idx];
            const float logit = nc_lm_head_fp8_exact_row_16lane<1, SMEM_STRIDE, false>(
                W_u8, W_sc, s_x, row, 0, sub_lane);
            if (sub_lane == 0) {
                lrow[row] = logit;
            }
        }
    } else {
        for (int row = sw_id; row < V; row += sw_stride) {
            const float logit = nc_lm_head_fp8_exact_row_16lane<1, SMEM_STRIDE, false>(
                W_u8, W_sc, s_x, row, 0, sub_lane);
            if (sub_lane == 0) {
                lrow[row] = logit;
            }
        }
    }
}

__device__ __forceinline__ int32_t nc_lm_head_local_to_global(
    int32_t local_row, int stripe_rows, int tp_rank, int tp_size
) {
    if (tp_size <= 1 || local_row < 0 || local_row >= NC_VOCAB) return local_row;
    if (stripe_rows <= 0) return local_row + tp_rank * (NC_VOCAB / tp_size);
    const int32_t blk = local_row / stripe_rows;
    const int32_t rem = local_row - blk * stripe_rows;
    return blk * (tp_size * stripe_rows) + tp_rank * stripe_rows + rem;
}

__device__ __forceinline__ uint64_t nc_pack_val_idx(float v, int32_t idx) {
    return (uint64_t)__float_as_uint(v) | ((uint64_t)(uint32_t)idx << 32);
}

extern "C" __global__ __launch_bounds__(256) void nc_lm_head_pack_argmax_pair(
    const float* __restrict__ partial_v,
    const int32_t* __restrict__ partial_i,
    uint64_t* __restrict__ out_pairs,
    int M, int num_parts, int stripe_rows, int tp_rank, int tp_size
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* pv = partial_v + (size_t)tok * num_parts;
    const int32_t* pi = partial_i + (size_t)tok * num_parts;
    float best_v = -3.402823466e+38f;
    int32_t best_i = 0x7FFFFFFF;
    for (int i = tid; i < num_parts; i += 256) {
        const float v = pv[i];
        const int32_t idx = nc_lm_head_local_to_global(pi[i], stripe_rows, tp_rank, tp_size);
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        best_v = (lane < 8) ? s_v[lane] : -3.402823466e+38f;
        best_i = (lane < 8) ? s_i[lane] : 0x7FFFFFFF;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) out_pairs[tok] = nc_pack_val_idx(best_v, best_i);
    }
}

extern "C" __global__ __launch_bounds__(256) void nc_lm_head_reduce_argmax_tp2(
    const uint64_t* __restrict__ gathered_pairs,
    int32_t* __restrict__ out_ids,
    int M, int tp_size
) {
    const int tok = blockIdx.x * 256 + threadIdx.x;
    if (tok >= M) return;
    float best_v = -3.402823466e+38f;
    int32_t best_i = 0x7FFFFFFF;
    for (int r = 0; r < tp_size; ++r) {
        const uint64_t p = gathered_pairs[(size_t)r * M + tok];
        const float v = __uint_as_float((uint32_t)(p & 0xFFFFFFFFull));
        const int32_t idx = (int32_t)(uint32_t)(p >> 32);
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    }
    out_ids[tok] = best_i;
}

extern "C" __global__ __launch_bounds__(256) void nc_lm_head_remap_indices_stripe(
    int32_t* __restrict__ ids,
    int n, int stripe_rows, int tp_rank, int tp_size
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    ids[i] = nc_lm_head_local_to_global(ids[i], stripe_rows, tp_rank, tp_size);
}

extern "C" __global__ __launch_bounds__(256) void nc_lm_head_bnb_rekey_tp2(
    const unsigned long long* __restrict__ best_keys,
    unsigned long long* __restrict__ out_keys,
    int M, int stripe_rows, int tp_rank, int tp_size
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= M) return;
    const unsigned long long k = best_keys[i];
    const uint32_t inv_row = (uint32_t)(k & 0xFFFFFFFFull);
    const int32_t local_row = (int32_t)(0xFFFFFFFFu - inv_row);
    const int32_t global_row = nc_lm_head_local_to_global(local_row, stripe_rows, tp_rank, tp_size);
    const unsigned long long k_hi = k & 0xFFFFFFFF00000000ull;
    out_keys[i] = k_hi | (unsigned long long)(0xFFFFFFFFu - (uint32_t)global_row);
}

extern "C" __global__ __launch_bounds__(256) void nc_lm_head_bnb_reduce_tp2(
    const unsigned long long* __restrict__ gathered_keys,
    int32_t* __restrict__ out_ids,
    int M, int tp_size
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= M) return;
    unsigned long long best = 0ull;
    for (int r = 0; r < tp_size; ++r) {
        const unsigned long long k = gathered_keys[(size_t)r * M + i];
        if (k > best) best = k;
    }
    out_ids[i] = (int32_t)(0xFFFFFFFFu - (uint32_t)(best & 0xFFFFFFFFull));
}

extern "C" __global__ __launch_bounds__(256) void nc_sample_pack_top256_pairs_tp2(
    const float* __restrict__ cand_v,
    const int32_t* __restrict__ cand_i,
    uint64_t* __restrict__ out_pairs,
    int M, int num_parts, int stripe_rows, int tp_rank, int tp_size
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    const float* cv = cand_v + (size_t)tok * num_parts;
    const int32_t* ci = cand_i + (size_t)tok * num_parts;
    if (num_parts <= 256) {
        const float v = (tid < num_parts) ? cv[tid] : -3.402823466e+38f;
        const int32_t idx = (tid < num_parts)
            ? nc_lm_head_local_to_global(ci[tid], stripe_rows, tp_rank, tp_size)
            : 0x7FFFFFFF;
        out_pairs[(size_t)tok * 256 + tid] = nc_pack_val_idx(v, idx);
        return;
    }
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    __shared__ float tv[256];
    __shared__ int32_t ti[256];
    const float v0 = cv[tid];
    const int32_t i0 = nc_lm_head_local_to_global(ci[tid], stripe_rows, tp_rank, tp_size);
    nc_bitonic_sort_256(sv, si, v0, i0);
    for (int base = 256; base < num_parts; base += 256) {
        const int p_idx = base + tid;
        const float vn = (p_idx < num_parts) ? cv[p_idx] : -3.402823466e+38f;
        const int32_t in_id = (p_idx < num_parts)
            ? nc_lm_head_local_to_global(ci[p_idx], stripe_rows, tp_rank, tp_size)
            : 0x7FFFFFFF;
        nc_bitonic_sort_256(tv, ti, vn, in_id);
        const float av = sv[tid];
        const int32_t ai = si[tid];
        const float bv = tv[255 - tid];
        const int32_t bi = ti[255 - tid];
        const bool take_b = (bv > av) || (bv == av && bi < ai);
        __syncthreads();
        nc_bitonic_sort_256(sv, si, take_b ? bv : av, take_b ? bi : ai);
    }
    out_pairs[(size_t)tok * 256 + tid] = nc_pack_val_idx(sv[tid], si[tid]);
}

extern "C" __global__ __launch_bounds__(256) void nc_sample_merge_top256_pairs_tp2(
    const uint64_t* __restrict__ g_pairs,
    float* __restrict__ out_v,
    int32_t* __restrict__ out_i,
    int M, int tp_size
) {
    const int tok = blockIdx.x;
    if (tok >= M) return;
    const int tid = threadIdx.x;
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    __shared__ float tv[256];
    __shared__ int32_t ti[256];
    const uint64_t p0 = g_pairs[(size_t)tok * 256 + tid];
    nc_bitonic_sort_256(
        sv, si,
        __uint_as_float((uint32_t)(p0 & 0xFFFFFFFFull)),
        (int32_t)(uint32_t)(p0 >> 32));
    for (int r = 1; r < tp_size; ++r) {
        const uint64_t pn = g_pairs[((size_t)r * M + tok) * 256 + tid];
        nc_bitonic_sort_256(
            tv, ti,
            __uint_as_float((uint32_t)(pn & 0xFFFFFFFFull)),
            (int32_t)(uint32_t)(pn >> 32));
        const float av = sv[tid];
        const int32_t ai = si[tid];
        const float bv = tv[255 - tid];
        const int32_t bi = ti[255 - tid];
        const bool take_b = (bv > av) || (bv == av && bi < ai);
        __syncthreads();
        nc_bitonic_sort_256(sv, si, take_b ? bv : av, take_b ? bi : ai);
    }
    out_v[(size_t)tok * 256 + tid] = sv[tid];
    out_i[(size_t)tok * 256 + tid] = si[tid];
}

