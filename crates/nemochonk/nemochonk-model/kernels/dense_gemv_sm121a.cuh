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

template <int MAX_B, int LANES_PER_ROW, int TILE_K, bool OUT_F32, bool FUSE_RELU2>
__device__ __forceinline__ void nc_gemv_nvfp4_subwarp_core(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_sc,
    float tensor_scale,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y_void,
    int N, int K, int M
) {
    constexpr int ROWS_PER_CTA = 128 / LANES_PER_ROW;
    constexpr int TILE_U4 = TILE_K >> 3;
    constexpr int SMEM_STRIDE = TILE_U4 + (TILE_U4 >> 3) + 1;

    if (blockIdx.x * ROWS_PER_CTA >= N) return;
    __shared__ __align__(16) uint4 s_x[MAX_B][SMEM_STRIDE];

    const int tid = threadIdx.x;
    const int sub_row = tid / LANES_PER_ROW;
    const int sub_lane = tid & (LANES_PER_ROW - 1);
    const int row = blockIdx.x * ROWS_PER_CTA + sub_row;

    const int scales_per_row = K >> 4;
    const uint4* w_row = (row < N) ? reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1)) : nullptr;
    const uint32_t* s_row_u32 = (row < N) ? reinterpret_cast<const uint32_t*>(W_sc + (size_t)row * scales_per_row) : nullptr;

    float acc[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += TILE_K) {
        const int cur_k = min(TILE_K, K - k0);
        const int cur_u4 = cur_k >> 3;
        const int cur_vec2 = cur_k >> 6;
        const int vec2_base = k0 >> 6;

        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < M) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(X + (size_t)b * K + k0);
                for (int u = tid; u < cur_u4; u += 128) {
                    s_x[b][smem_pad_u4(u)] = bf16x8_to_fp16x8(x_u4[u]);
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

    if (row < N) {
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < M) {
                float sum = acc[b];
                if constexpr (LANES_PER_ROW >= 32) sum += __shfl_down_sync(0xffffffffu, sum, 16);
                if constexpr (LANES_PER_ROW >= 16) sum += __shfl_down_sync(0xffffffffu, sum, 8);
                if constexpr (LANES_PER_ROW >= 8)  sum += __shfl_down_sync(0xffffffffu, sum, 4);
                if constexpr (LANES_PER_ROW >= 4)  sum += __shfl_down_sync(0xffffffffu, sum, 2);
                sum += __shfl_down_sync(0xffffffffu, sum, 1);
                sum *= tensor_scale;
                if constexpr (FUSE_RELU2) {
                    sum = clamped_relu2_f(sum);
                }
                if (sub_lane == 0) {
                    if constexpr (OUT_F32) {
                        reinterpret_cast<float*>(Y_void)[(size_t)b * N + row] = sum;
                    } else {
                        reinterpret_cast<__nv_bfloat16*>(Y_void)[(size_t)b * N + row] = f32_to_bf16(sum);
                    }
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

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_bf16_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<8, 32, 2048, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k3072_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 16, 3072, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k3072_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 16, 3072, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k3072_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 16, 3072, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k3072_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<8, 16, 1536, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k3072_relu2_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 16, 3072, false, true>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k3072_relu2_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 16, 3072, false, true>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k3072_relu2_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 16, 3072, false, true>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k3072_relu2_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<8, 16, 1536, false, true>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k1536_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 8, 1536, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k1536_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 8, 1536, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k1536_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 8, 1536, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_k1536_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<8, 8, 1536, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k768_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 4, 768, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k768_b2(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<2, 4, 768, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_k768_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 4, 768, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 6) void nc_gemv_nvfp4_k768_b8(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, __nv_bfloat16* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<8, 4, 768, false, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 8) void nc_gemv_nvfp4_f32_b1(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<1, 16, 3072, true, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

extern "C" __global__ __launch_bounds__(128, 3) void nc_gemv_nvfp4_f32_b4(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_sc,
    float ts, const __nv_bfloat16* __restrict__ X, float* __restrict__ Y,
    int N, int K, int M
) { nc_gemv_nvfp4_subwarp_core<4, 16, 3072, true, false>(W_u8, W_sc, ts, X, Y, N, K, M); }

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

    const int k_vec = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    float acc[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

    for (int i = lane; i < k_vec; i += 32) {
        uint4 raw = ld_cs_u4(w_row + i);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 wf0 = bf162_to_f2(w2[0]), wf1 = bf162_to_f2(w2[1]);
        float2 wf2 = bf162_to_f2(w2[2]), wf3 = bf162_to_f2(w2[3]);
        const int k_base = i << 3;
        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < M) {
                uint4 xr = *reinterpret_cast<const uint4*>(X + (size_t)b * K + k_base);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr);
                float2 xf0 = bf162_to_f2(x2[0]), xf1 = bf162_to_f2(x2[1]);
                float2 xf2 = bf162_to_f2(x2[2]), xf3 = bf162_to_f2(x2[3]);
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
                    const uint4 raw_x = x_u4[u];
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
            float sc16_cur = s_row[blk_base + c] * 16.0f;
            #pragma unroll 1
            while (c < cur_blk) {
                const int next_c = c + 16;
                uint4x2_nc raw_next;
                float sc16_next = 0.0f;
                if (next_c < cur_blk) {
                    raw_next = ld_cs_u8_v8(w_row + ((blk_base + next_c) << 1));
                    sc16_next = s_row[blk_base + next_c] * 16.0f;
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
    for (int i = start + tid; i < end; i += 256) {
        const float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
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
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int per_cta = (V + 63) >> 6;
    const int start = chunk * per_cta;
    const int end = min(V, start + per_cta);
    const float* row = logits + (size_t)tok * V;

    float lv[4] = {-3.4e38f, -3.4e38f, -3.4e38f, -3.4e38f};
    int32_t li[4] = {0, 0, 0, 0};
    for (int i = start + tid; i < end; i += 256) {
        float v = row[i];
        if (v > lv[3]) {
            int pos = 3;
            while (pos > 0 && v > lv[pos - 1]) {
                lv[pos] = lv[pos - 1];
                li[pos] = li[pos - 1];
                --pos;
            }
            lv[pos] = v;
            li[pos] = i;
        }
    }

    __shared__ float s_v[8 * 4];
    __shared__ int32_t s_i[8 * 4];
    for (int k = 0; k < 4; ++k) {
        float bv = lv[0];
        int32_t bi = li[0];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_v[warp] = bv; s_i[warp] = bi; }
        __syncthreads();
        if (warp == 0) {
            bv = (lane < 8) ? s_v[lane] : -3.4e38f;
            bi = (lane < 8) ? s_i[lane] : 0;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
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
    sv[tid] = cand_v[(size_t)tok * 256 + tid];
    si[tid] = cand_i[(size_t)tok * 256 + tid];
    __syncthreads();

    for (int k = 2; k <= 256; k <<= 1) {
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

    if (tid == 0) {
        const float temp = temps[tok];
        if (temp <= 1e-5f) {
            out_ids[tok] = si[0];
            return;
        }
        const float inv_t = 1.0f / temp;
        const float max_l = sv[0];
        const float top_p = fminf(fmaxf(top_ps[tok], 0.0f), 1.0f);
        const float min_p = fmaxf(min_ps[tok], 0.0f);

        float probs[256];
        float sum = 0.0f;
        for (int i = 0; i < 256; ++i) {
            float d = (sv[i] - max_l) * inv_t;
            float p = (d > -20.0f) ? __expf(d) : 0.0f;
            probs[i] = p;
            sum += p;
        }
        const float min_thresh = probs[0] * min_p;
        const float top_lim = top_p * sum;
        float kept_sum = 0.0f;
        int keep_n = 0;
        for (int i = 0; i < 256; ++i) {
            if (keep_n > 0 && probs[i] < min_thresh) break;
            kept_sum += probs[i];
            keep_n = i + 1;
            if (kept_sum >= top_lim) break;
        }
        uint64_t z = seeds[tok] ^ 0x9e3779b97f4a7c15ULL;
        z += 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= z >> 31;
        float u = (float)(z >> 40) * (1.0f / 16777216.0f);
        float target = u * kept_sum;
        float acc = 0.0f;
        int32_t chosen = si[0];
        for (int i = 0; i < keep_n; ++i) {
            acc += probs[i];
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

template <int MAX_B, int SMEM_STRIDE>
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
    uint4x2_nc raw_cur = ld_cs_u8_v8(w_row + (c << 1));
    float sc16_cur = s_row[c] * 16.0f;
    #pragma unroll 1
    while (c < 96) {
        const int next_c = c + 16;
        uint4x2_nc raw_next;
        float sc16_next = 0.0f;
        if (next_c < 96) {
            raw_next = ld_cs_u8_v8(w_row + (next_c << 1));
            sc16_next = s_row[next_c] * 16.0f;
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
        const uint4 raw_x = x_u4[u];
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
        const float logit = nc_lm_head_fp8_exact_row_16lane<1, SMEM_STRIDE>(
            W_u8, W_sc, s_x, row, 0, sub_lane);
        if (sub_lane == 0) {
            atomicMax(&best_keys[b], nc_bnb_pack_key(logit, row));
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

    const int stride = gridDim.x * 256;
    for (int row = blockIdx.x * 256 + threadIdx.x; row < V; row += stride) {
        if (urow[row] >= best_logit) {
            const uint32_t idx = atomicAdd(&cand_cnt[b], 1u);
            if (idx < (uint32_t)NC_Q2_MAX_CANDS) {
                dst[idx] = row;
            }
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
        const uint4 raw_x = x_u4[u];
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
            const float logit = nc_lm_head_fp8_exact_row_16lane<1, SMEM_STRIDE>(
                W_u8, W_sc, s_x, row, 0, sub_lane);
            if (sub_lane == 0) {
                atomicMax(&best_keys[b], nc_bnb_pack_key(logit, row));
            }
        }
    } else {
        for (int row = sw_id; row < V; row += sw_stride) {
            const float logit = nc_lm_head_fp8_exact_row_16lane<1, SMEM_STRIDE>(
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

    const uint8_t* w8_row = W8_u8 + (size_t)row * NC_D;
    const float* s8_row = W8_sc + (size_t)row * (NC_D >> 5);
    const uint8_t* d4_row = D4_u8 + (size_t)row * (NC_D >> 1);
    const uint8_t* ds_row = D4_sc + (size_t)row * (NC_D >> 4);

    float err2 = 0.0f;
    #pragma unroll 1
    for (int blk = 0; blk < 96; ++blk) {
        const int col = (blk << 5) + lane;
        const float w8 = fp8_to_f32(w8_row[col]) * s8_row[blk];
        const uint8_t byte = d4_row[col >> 1];
        const uint32_t nib = (col & 1) ? (byte >> 4) : (byte & 0xFu);
        const float d4 = e2m1_to_f32(nib) * fp8_to_f32(ds_row[col >> 4]) * draft_ts;
        const float diff = w8 - d4;
        err2 = fmaf(diff, diff, err2);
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
                s_x[b][smem_pad_u4(u)] = bf16x8_to_fp16x8(x_u4[u]);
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

        const float r4 = (sub_lane == 0) ? r4_row[row] : 0.0f;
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

extern "C" __global__ __launch_bounds__(128, 3) void nc_lm_head_r4_scan_b4(
    const uint8_t* __restrict__ D4_u8, const uint8_t* __restrict__ D4_sc, float draft_ts,
    const float* __restrict__ r4_row, const __nv_bfloat16* __restrict__ X,
    const float* __restrict__ h_norms, float* __restrict__ ub_out, int32_t* __restrict__ seed_rows,
    int V, int M
) { nc_lm_head_r4_scan_core<4>(D4_u8, D4_sc, draft_ts, r4_row, X, h_norms, ub_out, seed_rows, V, M); }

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

    const int stride = gridDim.x * 256;
    for (int row = blockIdx.x * 256 + threadIdx.x; row < V; row += stride) {
        const float u = urow[row];
        urow[row] = -3.402823466e+38f;
        if (u >= cutoff) {
            const uint32_t idx = atomicAdd(&cand_cnt[b], 1u);
            if (idx < (uint32_t)NC_Q2_MAX_CANDS) {
                dst[idx] = row;
            }
        }
    }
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
        const uint4 raw_x = x_u4[u];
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
            const float logit = nc_lm_head_fp8_exact_row_16lane<1, SMEM_STRIDE>(
                W_u8, W_sc, s_x, row, 0, sub_lane);
            if (sub_lane == 0) {
                lrow[row] = logit;
            }
        }
    } else {
        for (int row = sw_id; row < V; row += sw_stride) {
            const float logit = nc_lm_head_fp8_exact_row_16lane<1, SMEM_STRIDE>(
                W_u8, W_sc, s_x, row, 0, sub_lane);
            if (sub_lane == 0) {
                lrow[row] = logit;
            }
        }
    }
}

