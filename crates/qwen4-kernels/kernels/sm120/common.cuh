// Shared Blackwell (sm_120a / sm_121a) CUDA primitives, MMA/TMA/PDL helpers, trace ring, and cache-memory copy kernels.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <stdint.h>

// Native Blackwell sm_120a (NVIDIA RTX 5090 / GB202, 170 SMs, 96 MiB L2, 1,792 GB/s GDDR7)
// MAX-PERFORMANCE CUDA kernels for Qwen4-35B-A3B-NVFP4 + Qwen3-VL ViT + FP8 KV Cache.
//
// Compiled with:
//   sm_120a (RTX 5090 / PRO 6000):
//     nvcc -O3 -gencode arch=compute_120a,code=sm_120a --use_fast_math -DQWEN4_ENABLE_PDL -cubin crates/qwen4-kernels/kernels/qwen4_sm120.cu -o target/qwen4_sm120.cubin
//   sm_121a (DGX Spark GB10; CUDA 13.0 rejects -arch=sm_121a for mma.block_scale):
//     nvcc -O3 -gencode arch=compute_121a,code=sm_121a --use_fast_math -DQWEN4_ENABLE_PDL -cubin crates/qwen4-kernels/kernels/qwen4_sm120.cu -o target/qwen4_sm120.cubin
//
// Includes qwen4_sm121.cu so every existing kernel remains available in the same .cubin with
// zero code duplication and zero duplicate extern "C" __global__ symbols.

// Native Blackwell sm_121a (NVIDIA GB10) MAX-PERFORMANCE CUDA kernels for Qwen4-35B-A3B-NVFP4.
// Uses native CUDA 13 Blackwell hardware instructions:
//   - __nv_cvt_fp4x2_to_halfraw2 (1 instruction decodes 2 NVFP4 E2M1 weights -> __half2!)
//   - __nv_cvt_fp8x2_to_halfraw2 (1 instruction decodes 2 FP8 E4M3 weights -> __half2!)
//   - 128-bit streaming coalesced loads (`ld.global.cs.v4.u32`) keeping GB10's 18 MiB L2 clean
//   - ZERO local-memory stack frames across ALL 18 kernels (verified via ptxas -v!)
//   - 32 KiB SMEM-resident Gated DeltaNet + zero-barrier single-warp GQA + 100% warp MoE down_proj

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// Fast pure-register branchless NVFP4 E2M1 decode (beats software-emulated FP4 cvt on sm_121a!)
__device__ __forceinline__ float decode_e2m1_reg(uint32_t nib) {
    uint32_t sign = (nib & 8u) << 28;
    uint32_t mag = nib & 7u;
    uint32_t f_bits = (mag >= 2u)
        ? (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22))
        : (mag * 0x3F000000u);
    return __uint_as_float(sign | f_bits);
}

// Native Blackwell 1-instruction FP8x2 -> float2 decode
__device__ __forceinline__ float2 fp8x2_to_f2(uint16_t pair) {
    __half2 h = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3));
    return __half22float2(h);
}

// ============================================================================
// 1. VECTORIZED 128-BIT BF16 GEMV / SMALL-BATCH GEMM (8 warps = 8 rows/block)
// ============================================================================
template <int MAX_B>
__device__ __forceinline__ void gemv_bf16_impl(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int B
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= N) return;

    const int k_vec = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

    for (int i = lane; i < k_vec; i += 32) {
        uint4 raw = ld_cs_u4(w_row + i);
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 w0 = __bfloat1622float2(bf2[0]);
        float2 w1 = __bfloat1622float2(bf2[1]);
        float2 w2 = __bfloat1622float2(bf2[2]);
        float2 w3 = __bfloat1622float2(bf2[3]);
        const int k_base = i << 3;

        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
                const float* xb = X + (size_t)b * K + k_base;
                const float4 x0 = *reinterpret_cast<const float4*>(xb);
                const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
                acc[b] = fmaf(w0.x, x0.x, acc[b]);
                acc[b] = fmaf(w0.y, x0.y, acc[b]);
                acc[b] = fmaf(w1.x, x0.z, acc[b]);
                acc[b] = fmaf(w1.y, x0.w, acc[b]);
                acc[b] = fmaf(w2.x, x1.x, acc[b]);
                acc[b] = fmaf(w2.y, x1.y, acc[b]);
                acc[b] = fmaf(w3.x, x1.z, acc[b]);
                acc[b] = fmaf(w3.y, x1.w, acc[b]);
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < B) {
            float sum = warp_reduce_sum(acc[b]);
            if (lane == 0) Y[(size_t)b * N + row] = sum;
        }
    }
}

// ============================================================================
// 2. NATIVE BLACKWELL FP8x2 HARDWARE-DECODED GEMV (2x fewer bytes + 8 hw cvts/load!)
// ============================================================================
template <int MAX_B>
__device__ __forceinline__ void gemv_fp8_impl(
    const uint8_t* __restrict__ W_fp8,
    const float* __restrict__ row_scale,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int B
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= N) return;

    const int k_vec = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (size_t)row * K);

    float acc[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

    for (int i = lane; i < k_vec; i += 32) {
        uint4 raw = ld_cs_u4(w_row + i);
        const uint16_t* pairs = reinterpret_cast<const uint16_t*>(&raw);
        float2 w0 = fp8x2_to_f2(pairs[0]);
        float2 w1 = fp8x2_to_f2(pairs[1]);
        float2 w2 = fp8x2_to_f2(pairs[2]);
        float2 w3 = fp8x2_to_f2(pairs[3]);
        float2 w4 = fp8x2_to_f2(pairs[4]);
        float2 w5 = fp8x2_to_f2(pairs[5]);
        float2 w6 = fp8x2_to_f2(pairs[6]);
        float2 w7 = fp8x2_to_f2(pairs[7]);
        const int k_base = i << 4;

        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
                const float* xb = X + (size_t)b * K + k_base;
                const float4 x0 = *reinterpret_cast<const float4*>(xb);
                const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
                const float4 x2 = *reinterpret_cast<const float4*>(xb + 8);
                const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);
                acc[b] = fmaf(w0.x, x0.x, acc[b]);
                acc[b] = fmaf(w0.y, x0.y, acc[b]);
                acc[b] = fmaf(w1.x, x0.z, acc[b]);
                acc[b] = fmaf(w1.y, x0.w, acc[b]);
                acc[b] = fmaf(w2.x, x1.x, acc[b]);
                acc[b] = fmaf(w2.y, x1.y, acc[b]);
                acc[b] = fmaf(w3.x, x1.z, acc[b]);
                acc[b] = fmaf(w3.y, x1.w, acc[b]);
                acc[b] = fmaf(w4.x, x2.x, acc[b]);
                acc[b] = fmaf(w4.y, x2.y, acc[b]);
                acc[b] = fmaf(w5.x, x2.z, acc[b]);
                acc[b] = fmaf(w5.y, x2.w, acc[b]);
                acc[b] = fmaf(w6.x, x3.x, acc[b]);
                acc[b] = fmaf(w6.y, x3.y, acc[b]);
                acc[b] = fmaf(w7.x, x3.z, acc[b]);
                acc[b] = fmaf(w7.y, x3.w, acc[b]);
            }
        }
    }

    const float sc = row_scale[row];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < B) {
            float sum = warp_reduce_sum(acc[b]) * sc;
            if (lane == 0) Y[(size_t)b * N + row] = sum;
        }
    }
}

// ============================================================================
// 3. ULTRA-FAST SMEM-LUT NVFP4 BLOCK-16 GEMV (2 KiB float2 pair LUT + float4 loads!)
//    Decodes 2 NVFP4 weights in 1 LDS.64 instruction, HOISTED outside the batch loop!
// ============================================================================
template <int MAX_B>
__device__ __forceinline__ void gemv_nvfp4_impl(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, int B
) {
    __shared__ float2 s_lut[256];
    s_lut[threadIdx.x] = make_float2(
        decode_e2m1_reg(threadIdx.x & 0xFu),
        decode_e2m1_reg(threadIdx.x >> 4)
    );
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= N) return;

    const int k_vec = K >> 5; // 32 NVFP4 weights = 16 bytes
    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    float acc[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

    for (int i = lane; i < k_vec; i += 32) {
        uint4 raw = ld_cs_u4(w_row + i);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        float2 sc = fp8x2_to_f2(s_row[i]);
        const int k_base = i << 5;

        // Decode all 32 weights ONCE outside the batch loop using 16 LDS.64 instructions!
        float2 w0 = s_lut[bytes[0]],  w1 = s_lut[bytes[1]];
        float2 w2 = s_lut[bytes[2]],  w3 = s_lut[bytes[3]];
        float2 w4 = s_lut[bytes[4]],  w5 = s_lut[bytes[5]];
        float2 w6 = s_lut[bytes[6]],  w7 = s_lut[bytes[7]];
        float2 w8 = s_lut[bytes[8]],  w9 = s_lut[bytes[9]];
        float2 w10 = s_lut[bytes[10]], w11 = s_lut[bytes[11]];
        float2 w12 = s_lut[bytes[12]], w13 = s_lut[bytes[13]];
        float2 w14 = s_lut[bytes[14]], w15 = s_lut[bytes[15]];

        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
                const float* xb = X + (size_t)b * K + k_base;
                const float4 x0 = *reinterpret_cast<const float4*>(xb);
                const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
                const float4 x2 = *reinterpret_cast<const float4*>(xb + 8);
                const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);
                const float4 x4 = *reinterpret_cast<const float4*>(xb + 16);
                const float4 x5 = *reinterpret_cast<const float4*>(xb + 20);
                const float4 x6 = *reinterpret_cast<const float4*>(xb + 24);
                const float4 x7 = *reinterpret_cast<const float4*>(xb + 28);
                float g0 = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, w1.y * x0.w)));
                g0 = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, g0))));
                g0 = fmaf(w4.x, x2.x, fmaf(w4.y, x2.y, fmaf(w5.x, x2.z, fmaf(w5.y, x2.w, g0))));
                g0 = fmaf(w6.x, x3.x, fmaf(w6.y, x3.y, fmaf(w7.x, x3.z, fmaf(w7.y, x3.w, g0))));
                float g1 = fmaf(w8.x, x4.x, fmaf(w8.y, x4.y, fmaf(w9.x, x4.z, w9.y * x4.w)));
                g1 = fmaf(w10.x, x5.x, fmaf(w10.y, x5.y, fmaf(w11.x, x5.z, fmaf(w11.y, x5.w, g1))));
                g1 = fmaf(w12.x, x6.x, fmaf(w12.y, x6.y, fmaf(w13.x, x6.z, fmaf(w13.y, x6.w, g1))));
                g1 = fmaf(w14.x, x7.x, fmaf(w14.y, x7.y, fmaf(w15.x, x7.z, fmaf(w15.y, x7.w, g1))));
                acc[b] = fmaf(g0, sc.x, fmaf(g1, sc.y, acc[b]));
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < B) {
            float sum = warp_reduce_sum(acc[b]) * tensor_scale;
            if (lane == 0) Y[(size_t)b * N + row] = sum;
        }
    }
}

// ============================================================================
// 5. ZERO-SPILL 32 KiB SMEM-RESIDENT GATED DELTANET (0 bytes stack frame!)
//    1 block per value head (32 blocks), 128 threads/block, 32 KiB BF16 state in SMEM
//    Bank-conflict-free transposed padding [128][129]? 128*129*2 = 33,024 B (< 48 KiB!)
// ============================================================================

// ============================================================================
// 6. 8-WARP VECTORIZED 128-BIT FLASHDECODING FULL ATTENTION (256 threads/head!)
//    P1 #18 fixes:
//      1. Eliminates cross-CTA race on k_cache[pos]/v_cache[pos] (and in-batch
//         kt=0..t when B>1): historical kp < start_pos reads read-only k_cache/
//         v_cache, while in-batch kt = 0..=t computes K-norm + RoPE into SMEM
//         in every CTA and reads v_in directly; only leader CTA (qh & 7) == 0
//         at kt == t persists k_cache[pos]/v_cache[pos] for future launches.
//      2. Removes hardcoded 2048 window cap (attends over full causal 0..=pos).
//      3. Bank-conflict-free s_wo[8][264], exact FP32 RoPE, guarded exp_old.
// ============================================================================

// ============================================================================
// 7. NATIVE BLACKWELL FP4x2 MoE ROUTER + GATE/UP/SWIGLU + DOWN_REDUCE
// ============================================================================

// ============================================================================
// 8. FUSED HYPER-CONNECTIONS: silu(x_low * 0.25) + hc.up + hc_mix_reduce_4x2048
//    Eliminates 81 hc_silu_div4 launches + 81 hc_mix_reduce launches + 81 DRAM round-trips!
//    NOTE: x_low [B, 256] is PRE-SiLU (raw output of hc.down).
// ============================================================================

// ============================================================================
// 9. HIGH-OCCUPANCY ZERO-ATOMIC ZERO-MEMSET SPLIT-K hc.inject + hc_combine
//    Replaces 4-block under-occupied hc.inject with 128-block (BF16) / 64-block (FP8) split-K
//    and folds the 32-split reduction directly into hc_combine_4x2048 (100% CUDA-Graph safe!).
// ============================================================================

// ============================================================================
// 10. FUSED SHARED EXPERT GATE + UP + SWIGLU (C=1)
//     Eliminates 80 launches + reads X ONCE instead of twice + skips sh_up buffer!
//     Grid: ((N + 7) / 8, 1, 1) [e.g. (64, 1, 1) for N=512], Block: (256, 1, 1)
// ============================================================================

// ============================================================================
// 11. DEDICATED C=1 ZERO-GROUPING ZERO-ATOMIC NVFP4 MoE FAST PATH
//     Eliminates moe_group_experts + moe_init_shared_out + all atomicAdd traffic (80 launches/step!).
// ============================================================================

// ============================================================================
// 12. BF16x2 SMALL-BATCH NVFP4 GEMV (B=2, B=4, B=8) + MTP + LAYER-1 ENGRAM/PLE
// ============================================================================

// Ultra-fast BF16x2 SMEM-LUT (1 KiB) NVFP4 GEMV for small batches (MTP B=2, B=4, and B=8).
// Decodes all 16 weight pairs once per uint4, then reuses them across B via native __hfma2!
// Grid: ((N + 7) / 8, 1, 1), Block: (256, 1, 1) (8 warps = 8 rows/block).
template <int MAX_B>
__device__ __forceinline__ void gemv_nvfp4_bf16x2_small_b(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __nv_bfloat16* __restrict__ X_bf,
    float* __restrict__ Y,
    int N, int K, int B
) {
    __shared__ __nv_bfloat162 s_lut[256];
    s_lut[threadIdx.x] = __floats2bfloat162_rn(
        decode_e2m1_reg(threadIdx.x & 0xFu),
        decode_e2m1_reg(threadIdx.x >> 4)
    );
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp_id;
    if (row >= N) return;

    const int k_vec = K >> 5; // 32 NVFP4 weights = 16 bytes
    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    float acc[MAX_B];
    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) acc[b] = 0.0f;

    for (int i = lane; i < k_vec; i += 32) {
        const uint4 raw = ld_cs_u4(w_row + i);
        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
        const float2 sc = fp8x2_to_f2(s_row[i]);
        const int k_base = i << 5;

        // Decode all 16 weight pairs (32 NVFP4 weights) ONCE per uint4 (16 regs).
        const __nv_bfloat162 w0  = s_lut[bytes[0]],  w1  = s_lut[bytes[1]];
        const __nv_bfloat162 w2  = s_lut[bytes[2]],  w3  = s_lut[bytes[3]];
        const __nv_bfloat162 w4  = s_lut[bytes[4]],  w5  = s_lut[bytes[5]];
        const __nv_bfloat162 w6  = s_lut[bytes[6]],  w7  = s_lut[bytes[7]];
        const __nv_bfloat162 w8  = s_lut[bytes[8]],  w9  = s_lut[bytes[9]];
        const __nv_bfloat162 w10 = s_lut[bytes[10]], w11 = s_lut[bytes[11]];
        const __nv_bfloat162 w12 = s_lut[bytes[12]], w13 = s_lut[bytes[13]];
        const __nv_bfloat162 w14 = s_lut[bytes[14]], w15 = s_lut[bytes[15]];

        #pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < B) {
                const __nv_bfloat16* xh = X_bf + (size_t)b * K + k_base;
                __nv_bfloat162 a0;
                {
                    const uint4 xr0 = *reinterpret_cast<const uint4*>(xh);
                    const uint4 xr1 = *reinterpret_cast<const uint4*>(xh + 8);
                    const __nv_bfloat162* x0 = reinterpret_cast<const __nv_bfloat162*>(&xr0);
                    const __nv_bfloat162* x1 = reinterpret_cast<const __nv_bfloat162*>(&xr1);
                    a0 = __hmul2(w0, x0[0]);
                    a0 = __hfma2(w1, x0[1], a0);
                    a0 = __hfma2(w2, x0[2], a0);
                    a0 = __hfma2(w3, x0[3], a0);
                    a0 = __hfma2(w4, x1[0], a0);
                    a0 = __hfma2(w5, x1[1], a0);
                    a0 = __hfma2(w6, x1[2], a0);
                    a0 = __hfma2(w7, x1[3], a0);
                }
                __nv_bfloat162 a1;
                {
                    const uint4 xr2 = *reinterpret_cast<const uint4*>(xh + 16);
                    const uint4 xr3 = *reinterpret_cast<const uint4*>(xh + 24);
                    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xr2);
                    const __nv_bfloat162* x3 = reinterpret_cast<const __nv_bfloat162*>(&xr3);
                    a1 = __hmul2(w8,  x2[0]);
                    a1 = __hfma2(w9,  x2[1], a1);
                    a1 = __hfma2(w10, x2[2], a1);
                    a1 = __hfma2(w11, x2[3], a1);
                    a1 = __hfma2(w12, x3[0], a1);
                    a1 = __hfma2(w13, x3[1], a1);
                    a1 = __hfma2(w14, x3[2], a1);
                    a1 = __hfma2(w15, x3[3], a1);
                }
                const float2 f0 = __bfloat1622float2(a0);
                const float2 f1 = __bfloat1622float2(a1);
                acc[b] = fmaf(f0.x + f0.y, sc.x, fmaf(f1.x + f1.y, sc.y, acc[b]));
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < B) {
            float sum = warp_reduce_sum(acc[b]) * tensor_scale;
            if (lane == 0) Y[(size_t)b * N + row] = sum;
        }
    }
}

// ============================================================================
// 13. EXACT QWEN4 INFERENCE KERNELS:
//     - gdn_conv1d_silu_8192 (GatedDeltaNet causal depthwise conv1d k=4 + SiLU)
//     - full_attn_prep_mrope_kv_d256 + full_attn_flash_d256 (race-free, full-ctx, 3D interleaved mRoPE)
//     - fused_ple_engram_layer1_exact_4x2048 (signed-sqrt gate, norm-before-conv, dilation=3, k=4)
//     - embed_tokens_with_mm_to_hc4 (multimodal vision embedding splice into 4 HC streams)
//     - Qwen3-VL Vision Encoder (ViT) kernels: LayerNorm, GELU (tanh/exact), Bias+Residual, 2D-RoPE Attn
// ============================================================================

// Exact double-precision inv_freq table for theta=10_000_000.0, rotary_dim=64 (32 pairs).
// Avoids runtime double pow/exp library calls (0 stack spills) while keeping full f64 phase precision.
static __constant__ double kMropeInvFreq64[32] = {
    1.00000000000000000e+00, 6.04296390238132863e-01,
    3.65174127254837722e-01, 2.20673406908458991e-01,
    1.33352143216332403e-01, 8.05842187761481865e-02,
    4.86967525165863113e-02, 2.94272717620928173e-02,
    1.77827941003892293e-02, 1.07460782832131743e-02,
    6.49381631576211298e-03, 3.92418975848453627e-03,
    2.37137370566165538e-03, 1.43301257023696268e-03,
    8.65964323360065387e-04, 5.23299114681494734e-04,
    3.16227766016837939e-04, 1.91095297497044048e-04,
    1.15478198468945822e-04, 6.97830584859866353e-05,
    4.21696503428582224e-05, 2.54829674797934641e-05,
    1.53992652605949185e-05, 9.30572040929699043e-06,
    5.62341325190349121e-06, 3.39820832894255927e-06,
    2.05352502645714607e-06, 1.24093776075171953e-06,
    7.49894209332455848e-07, 4.53158363760081793e-07,
    2.73841963426436139e-07, 1.65481709994318135e-07
};

__device__ __forceinline__ void mrope_sincos_d64(int32_t pos, int pair_idx, float& c_out, float& s_out) {
    constexpr double TWO_PI = 6.28318530717958647693;
    constexpr double INV_TWO_PI = 0.15915494309189533577;
    const double angle = (double)pos * kMropeInvFreq64[pair_idx];
    const double reduced = angle - floor(angle * INV_TWO_PI) * TWO_PI;
    __sincosf((float)reduced, &s_out, &c_out);
}

// ============================================================================
// 14. QWEN3-VL VISION ENCODER (ViT) KERNELS (depth=27, D=1152, H=16, d=72)
// ============================================================================

// ============================================================================
// RTX 5090 (sm_120a) HARDWARE HELPERS & BLACKWELL PDL (griddepcontrol) HOOKS
// ============================================================================
// Exclude __CUDA_ARCH__ == 1210 (GB10 sm_121a, where PDL regressed -7.7% at C=1).

__device__ __forceinline__ void pdl_wait_primary() {
#if defined(QWEN4_ENABLE_PDL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ != 1210)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_launch_dependents() {
#if defined(QWEN4_ENABLE_PDL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDA_ARCH__ != 1210)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// V13: XOR swizzle for SMEM-staged MoE `mid` vectors (16-byte chunks, 64 chunks per 512-wide slot).
// Lanes that read chunk `8 * q + c` (stride 128 B) or `4 * h + c` (stride 64 B) land in distinct
// 16-byte bank groups, so every LDS.128 phase of 8 lanes is conflict-free.
__device__ __forceinline__ int mid_swz_v13_sm120(int chunk) {
    return chunk ^ ((chunk >> 3) & 7);
}

// ============================================================================
// V13: ZERO-OVERHEAD TIER-0 `%globaltimer` ROUND TELEMETRY
// ============================================================================
// Host enables tracing by writing a device pointer to a power-of-two ring into
// `g_perence_trace_ring` and `ring_len - 1` into `g_perence_trace_mask` (cuModuleGetGlobal).
// With the ring pointer null (default) every stamp is a single predicated-off load.
struct __align__(16) PerenceRoundStamp {
    unsigned long long tvb, tve, tdb, tde;
    float p1, margin, ent;
    unsigned round;
};

__device__ PerenceRoundStamp* g_perence_trace_ring = nullptr;
__device__ unsigned int g_perence_trace_mask = 0;
__device__ unsigned int g_perence_trace_round = 0;

#define PERENCE_TRACE_VERIFY_BEGIN 0u
#define PERENCE_TRACE_VERIFY_END 1u
#define PERENCE_TRACE_DRAFT_BEGIN 2u
#define PERENCE_TRACE_DRAFT_END 3u

__device__ __forceinline__ unsigned long long globaltimer_ns_v13_sm120() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Stamps `%globaltimer` into the current round slot from thread 0 of block 0 only.
// PERENCE_TRACE_VERIFY_END also records verify telemetry and closes the round (round + 1).
__device__ __forceinline__ void trace_stamp_slot_v13_sm120(
    unsigned int phase,
    float p1 = 0.0f,
    float margin = 0.0f,
    float ent = 0.0f
) {
    if (g_perence_trace_ring == nullptr) return;
    if ((threadIdx.x | threadIdx.y | threadIdx.z | blockIdx.x | blockIdx.y | blockIdx.z) != 0u) return;
    const unsigned int round = g_perence_trace_round;
    PerenceRoundStamp* slot = g_perence_trace_ring + (round & g_perence_trace_mask);
    const unsigned long long t = globaltimer_ns_v13_sm120();
    if (phase == PERENCE_TRACE_VERIFY_BEGIN) {
        slot->tvb = t;
    } else if (phase == PERENCE_TRACE_VERIFY_END) {
        slot->tve = t;
        slot->p1 = p1;
        slot->margin = margin;
        slot->ent = ent;
        slot->round = round;
        g_perence_trace_round = round + 1u;
    } else if (phase == PERENCE_TRACE_DRAFT_BEGIN) {
        slot->tdb = t;
    } else {
        slot->tde = t;
    }
}

__device__ __forceinline__ uint64_t createpolicy_l2_evict_first_sm120() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ uint64_t createpolicy_l2_evict_last_sm120() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

// V12-A: Blackwell PTX 8.7+ normal L2 eviction policy (L2::evict_normal) so duplicate
// intra-layer MoE experts survive across sibling tokens (B > 1) inside the 36 MiB non-pinned
// L2 partition while leaving the 60 MiB hardware-pinned SSM pool completely untouched.
__device__ __forceinline__ uint64_t createpolicy_l2_evict_normal_sm120() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_normal.b64 %0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

// Fractional L2 cache eviction policy helper (e.g. power-law hot experts / KV windows).
__device__ __forceinline__ uint64_t createpolicy_l2_frac_sm120(float evict_last_fraction) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_last.L2::evict_first.b64 %0, %1;"
        : "=l"(pol)
        : "f"(evict_last_fraction));
    return pol;
#else
    (void)evict_last_fraction;
    return 0ull;
#endif
}

// Blackwell PTX 8.7+ streaming 128-bit load: L1::no_allocate (keeps L1 clean for activations)
// + L2::evict_first (never evicts pinned L2 arena or FP8 KV cache; .L2::256B stripped per exp-034).
__device__ __forceinline__ uint4 ld_cs_u4_sm120(const uint4* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_first_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol)
    );
#else
    asm volatile(
        "ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
#endif
    return v;
}

__device__ __forceinline__ uint2 ld_cs_u2_sm120(const uint2* ptr) {
    uint2 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_first_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr), "l"(pol)
    );
#else
    asm volatile(
        "ld.global.cs.v2.u32 {%0, %1}, [%2];"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr)
    );
#endif
    return v;
}

// Blackwell PTX 8.7+ L2-persistent 128-bit load (L2::evict_last) for L2-resident
// shortlist lm_head, MTP weights, and hc_inject.
__device__ __forceinline__ uint4 ld_evict_last_u4_sm120(const uint4* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_last_sm120();
    asm volatile(
        "ld.global.nc.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol)
    );
#else
    v = *ptr;
#endif
    return v;
}

struct __align__(32) uint4x2_sm120 {
    uint4 lo;
    uint4 hi;
};

// Native Blackwell 256-bit streaming load (32-byte aligned, 64 NVFP4 weights in 1 LDG.256 on
// PTX 8.8+ / CUDA 12.9+, and dual L1::no_allocate.L2::evict_first 128-bit loads on CUDA 12.8).
__device__ __forceinline__ uint4x2_sm120 ld_cs_u8_v8_sm120(const void* ptr) {
    uint4x2_sm120 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)))
    const uint64_t pol = createpolicy_l2_evict_first_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
        : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
          "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
        : "l"(ptr), "l"(pol)
    );
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    v.lo = ld_cs_u4_sm120(p4);
    v.hi = ld_cs_u4_sm120(p4 + 1);
#endif
    return v;
}

// Warp-uniform leader-thread bulk L2 prefetch via elect.sync (zero warp divergence!).
__device__ __forceinline__ void cp_async_bulk_prefetch_l2_sm120(const void* ptr, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "elect.sync _|p, 0xffffffff;\n\t"
        "@p cp.async.bulk.prefetch.L2.global [%0], %1;\n\t"
        "}"
        :: "l"(ptr), "r"(bytes)
    );
#else
    (void)ptr;
    (void)bytes;
#endif
}

// System-scope release store for zero-copy host-mapped completion flags (PinnedMappedBuffer).
__device__ __forceinline__ void st_release_sys_u32_sm120(uint32_t* ptr, uint32_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    *ptr = val;
#endif
}

__device__ __forceinline__ uint16_t ld_cs_u16_sm120(const uint16_t* ptr) {
    uint16_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_first_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
        : "=h"(v)
        : "l"(ptr), "l"(pol)
    );
#else
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint32_t ld_cs_u32_sm120(const uint32_t* ptr) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_first_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v)
        : "l"(ptr), "l"(pol)
    );
#else
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint8_t ld_cs_u8_sm120(const uint8_t* ptr) {
    uint16_t v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=h"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
}

// Bank-conflict-free index into 264-float s_wo[8][264] (adds 1 pad float per 32 floats).
__device__ __forceinline__ int s_wo_idx_sm120(int d) {
    return d + (d >> 5);
}

// V12-A: Blackwell PTX 8.7+ L2-normal loads (L1::no_allocate.L2::evict_normal):
// never pollutes L1 activations, never evicts hardware-pinned 60 MiB SSM, and keeps duplicate
// intra-layer MoE expert weights alive in the 36 MiB non-pinned L2 partition for sibling tokens.
__device__ __forceinline__ uint4 ld_l2_normal_u4_sm120(const uint4* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint4 v;
    const uint64_t pol = createpolicy_l2_evict_normal_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol)
    );
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint4x2_sm120 ld_l2_normal_u8_v8_sm120(const void* ptr) {
    uint4x2_sm120 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 9)))
    const uint64_t pol = createpolicy_l2_evict_normal_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
        : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
          "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
        : "l"(ptr), "l"(pol)
    );
#else
    const uint4* p4 = reinterpret_cast<const uint4*>(ptr);
    v.lo = ld_l2_normal_u4_sm120(p4);
    v.hi = ld_l2_normal_u4_sm120(p4 + 1);
#endif
    return v;
}

__device__ __forceinline__ uint32_t ld_l2_normal_u32_sm120(const uint32_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t v;
    const uint64_t pol = createpolicy_l2_evict_normal_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v)
        : "l"(ptr), "l"(pol)
    );
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint16_t ld_l2_normal_u16_sm120(const uint16_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint16_t v;
    const uint64_t pol = createpolicy_l2_evict_normal_sm120();
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
        : "=h"(v)
        : "l"(ptr), "l"(pol)
    );
    return v;
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float warp_reduce_sum_all_sm120(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void st_cs_u4_sm120(uint4* ptr, uint4 v) {
    asm volatile(
        "st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory"
    );
}

__device__ __forceinline__ float warp_reduce_max_sm120(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
    }
    return v;
}

// Zero-SMEM direct register Blackwell sm_120a 1-instruction NVFP4x2 -> __half2 decode.
__device__ __forceinline__ __half2 decode_fp4x2_to_h2_sm120(uint8_t byte) {
#if !defined(QWEN4_FP4_USE_REG_DECODE) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    return __half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1));
#else
    return __floats2half2_rn(decode_e2m1_reg(byte & 0xFu), decode_e2m1_reg(byte >> 4));
#endif
}

// Zero-SMEM direct register NVFP4x2 -> __nv_bfloat162 decode (for SwiGLU down_proj where
// intermediate activations can exceed FP16 max 65504 -> zero FP16 overflow risk!).
__device__ __forceinline__ __nv_bfloat162 decode_fp4x2_to_bf16x2_sm120(uint8_t byte) {
    const float2 f = __half22float2(decode_fp4x2_to_h2_sm120(byte));
    return __floats2bfloat162_rn(f.x, f.y);
}

// Packed half2 inner 16-weight block dot product using direct register Blackwell FP4 decode
// (0 bytes SMEM, 0 bank conflicts, packed __hmul2/__hfma2).
__device__ __forceinline__ float dot16_fp4_f32_h2_sm120(
    const uint8_t* bytes,
    const float* xb
) {
    const float4 x0 = *reinterpret_cast<const float4*>(xb);
    const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
    __half2 acc = __hmul2(decode_fp4x2_to_h2_sm120(bytes[0]), __floats2half2_rn(x0.x, x0.y));
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[1]), __floats2half2_rn(x0.z, x0.w), acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[2]), __floats2half2_rn(x1.x, x1.y), acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[3]), __floats2half2_rn(x1.z, x1.w), acc);

    const float4 x2 = *reinterpret_cast<const float4*>(xb + 8);
    const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[4]), __floats2half2_rn(x2.x, x2.y), acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[5]), __floats2half2_rn(x2.z, x2.w), acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[6]), __floats2half2_rn(x3.x, x3.y), acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[7]), __floats2half2_rn(x3.z, x3.w), acc);

    const float2 f = __half22float2(acc);
    return f.x + f.y;
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_sm120(float v) {
    float clamped = fminf(fmaxf(v, -448.0f), 448.0f);
    return (uint8_t)__nv_cvt_float_to_fp8(clamped, __NV_SATFINITE, __NV_E4M3);
}

// Branchless round-to-nearest-even FP32 -> NVFP4 E2M1 nibble matching CPU reference.
__device__ __forceinline__ uint32_t encode_e2m1_reg_sm120(float v) {
    uint32_t sign = (__float_as_uint(v) >> 28) & 8u;
    float a = fabsf(v);
    uint32_t mag = (a <= 0.25f) ? 0u
                 : (a <  0.75f) ? 1u
                 : (a <= 1.25f) ? 2u
                 : (a <  1.75f) ? 3u
                 : (a <= 2.50f) ? 4u
                 : (a <  3.50f) ? 5u
                 : (a <= 5.00f) ? 6u
                 : 7u;
    return sign | mag;
}

// Blackwell sm_120a 1-instruction hardware FP32x2 -> packed NVFP4 E2M1x2 byte
// (`lo` -> bits 3..0, `hi` -> bits 7..4) via `cvt.rn.satfinite.e2m1x2.f32`!
__device__ __forceinline__ uint8_t encode_e2m1x2_hw_sm120(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    uint16_t packed;
    asm(
        "{\n\t"
        ".reg .b8 __fp4x2_b;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 __fp4x2_b, %1, %2;\n\t"
        "mov.b16 %0, {__fp4x2_b, 0};\n\t"
        "}"
        : "=h"(packed)
        : "f"(hi), "f"(lo)
    );
    return static_cast<uint8_t>(packed & 0xFFu);
#else
    return static_cast<uint8_t>((encode_e2m1_reg_sm120(lo) & 0xFu) | ((encode_e2m1_reg_sm120(hi) & 0xFu) << 4));
#endif
}

// ============================================================================
// 15. 170-SM SATURATED SPLIT-K & 2-ROW NVFP4 DECODE GEMV + NVFP4 LM_HEAD
//     (ZERO-SMEM DIRECT REGISTER BLACKWELL FP4 DECODE + PACKED __hfma2 + PDL)
// ============================================================================

// ============================================================================
// 16. 170-SM SATURATED NVFP4 MoE DECODE KERNELS (B=1 & SPECULATIVE MTP B=2..4)
//     (ZERO-SMEM DIRECT REGISTER BLACKWELL FP4 DECODE + PACKED __hfma2 + PDL)
// ============================================================================

// 17. FP8 E4M3 KV CACHE KERNELS (2x LESS VRAM BANDWIDTH & 2x MORE CONTEXT)
//     + DEVICE-POINTER `d_seq_pos` VARIANTS FOR SINGLE-GRAPH 40-LAYER CAPTURE!
// ============================================================================

template <bool DO_PDL_WAIT = true>
__device__ __forceinline__ void full_attn_prep_mrope_kv_fp8_d256_impl(
    const float* __restrict__ q_and_gate,       // [B, 16, 512]
    const float* __restrict__ k_in,             // [B, 2, 256]
    const float* __restrict__ v_in,             // [B, 2, 256]
    const __nv_bfloat16* __restrict__ q_norm_w, // [256] bf16
    const __nv_bfloat16* __restrict__ k_norm_w, // [256] bf16
    const int32_t* __restrict__ pos_t,          // [B] (nullable -> defaults to start_pos + t)
    const int32_t* __restrict__ pos_h,          // [B] (nullable -> defaults to start_pos + t)
    const int32_t* __restrict__ pos_w,          // [B] (nullable -> defaults to start_pos + t)
    float* __restrict__ q_rot_out,              // [B, 16, 256] f32 (scaled by 1/sqrt(256) and rotated)
    float* __restrict__ gate_out,               // [B, 16, 256] f32
    uint8_t* __restrict__ k_cache_fp8,          // [max_seq, 2, 256] fp8 e4m3
    float* __restrict__ k_scales,               // [max_seq, 2] f32
    uint8_t* __restrict__ v_cache_fp8,          // [max_seq, 2, 256] fp8 e4m3
    float* __restrict__ v_scales,               // [max_seq, 2] f32
    int start_pos,
    int B
) {
    const int qh = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= B) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31
    const int kvh = qh >> 3;
    const int pos = start_pos + t;

    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_red[8];
    __shared__ float s_red_v[8];
    __shared__ float s_inv_sc[2];

    if constexpr (DO_PDL_WAIT) {
        pdl_wait_primary();
    }

    // Step 1: Q GemmaRMSNorm (scaled by 1/sqrt(256)) + gate extract + interleaved 3D mRoPE
    const float qr = q_and_gate[(size_t)t * 8192 + qh * 512 + tid];
    gate_out[(size_t)t * 4096 + qh * 256 + tid] = q_and_gate[(size_t)t * 8192 + qh * 512 + 256 + tid];

    const float qsq_w = warp_reduce_sum(qr * qr);
    if (lane == 0) s_red[warp_id] = qsq_w;
    __syncthreads();
    if (tid < 32) {
        const float tot = warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
        if (tid == 0) s_red[0] = rsqrtf(tot / 256.0f + 1e-6f) * rsqrtf(256.0f);
    }
    __syncthreads();
    s_q[tid] = qr * s_red[0] * (1.0f + __bfloat162float(q_norm_w[tid]));
    __syncthreads();

    float rot_c = 1.0f;
    float rot_s = 0.0f;
    if (tid < 32) {
        const int rem3 = tid % 3;
        const int32_t default_p = (int32_t)pos;
        const int32_t p = (rem3 == 1)
            ? ((pos_h != nullptr) ? pos_h[t] : default_p)
            : ((rem3 == 2 && tid < 30)
                ? ((pos_w != nullptr) ? pos_w[t] : default_p)
                : ((pos_t != nullptr) ? pos_t[t] : default_p));
        mrope_sincos_d64(p, tid, rot_c, rot_s);
        const float q0 = s_q[tid];
        const float q1 = s_q[tid + 32];
        s_q[tid]      = q0 * rot_c - q1 * rot_s;
        s_q[tid + 32] = q0 * rot_s + q1 * rot_c;
    }
    __syncthreads();
    q_rot_out[(size_t)t * 4096 + qh * 256 + tid] = s_q[tid];

    // Step 2: K GemmaRMSNorm + interleaved 3D mRoPE + dynamic FP8 E4M3 K & V quantize (leader block only)
    if ((qh & 7) == 0) {
        const float kr = k_in[(size_t)t * 512 + kvh * 256 + tid];
        const float ksq_w = warp_reduce_sum(kr * kr);
        if (lane == 0) s_red[warp_id] = ksq_w;
        __syncthreads();
        if (tid < 32) {
            const float tot = warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
            if (tid == 0) s_red[0] = rsqrtf(tot / 256.0f + 1e-6f);
        }
        __syncthreads();
        s_k[tid] = kr * s_red[0] * (1.0f + __bfloat162float(k_norm_w[tid]));
        __syncthreads();
        if (tid < 32) {
            const float k0 = s_k[tid];
            const float k1 = s_k[tid + 32];
            s_k[tid]      = k0 * rot_c - k1 * rot_s;
            s_k[tid + 32] = k0 * rot_s + k1 * rot_c;
        }
        __syncthreads();

        const float k_val = s_k[tid];
        const float v_val = v_in[(size_t)t * 512 + kvh * 256 + tid];
        const float k_wmax = warp_reduce_max_sm120(fabsf(k_val));
        const float v_wmax = warp_reduce_max_sm120(fabsf(v_val));
        if (lane == 0) {
            s_red[warp_id] = k_wmax;
            s_red_v[warp_id] = v_wmax;
        }
        __syncthreads();
        if (tid < 32) {
            const float k_max = warp_reduce_max_sm120((tid < 8) ? s_red[tid] : 0.0f);
            const float v_max = warp_reduce_max_sm120((tid < 8) ? s_red_v[tid] : 0.0f);
            if (tid == 0) {
                // Guard reciprocal with 1e-30f floor so subnormal heads never overflow 448.0f / max -> +inf
                // (which would turn 0.0f lanes into 0.0f * inf = NaN).
                const float k_sc = (k_max > 1e-30f) ? (k_max * (1.0f / 448.0f)) : 1.0f;
                const float v_sc = (v_max > 1e-30f) ? (v_max * (1.0f / 448.0f)) : 1.0f;
                k_scales[(size_t)pos * 2 + kvh] = k_sc;
                v_scales[(size_t)pos * 2 + kvh] = v_sc;
                s_inv_sc[0] = (k_max > 1e-30f) ? (448.0f / k_max) : 0.0f;
                s_inv_sc[1] = (v_max > 1e-30f) ? (448.0f / v_max) : 0.0f;
            }
        }
        __syncthreads();

        const size_t kv_off = (size_t)pos * 512 + kvh * 256 + tid;
        k_cache_fp8[kv_off] = f32_to_fp8_e4m3_sm120(k_val * s_inv_sc[0]);
        v_cache_fp8[kv_off] = f32_to_fp8_e4m3_sm120(v_val * s_inv_sc[1]);
    }
    pdl_launch_dependents();
}

template <bool DO_PDL_WAIT = true>
__device__ __forceinline__ void full_attn_flash_fp8_d256_impl(
    const float* __restrict__ q_rot,        // [B, 16, 256] f32
    const float* __restrict__ gate_in,      // [B, 16, 256] f32
    const uint8_t* __restrict__ k_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,     // [max_seq, 2] f32
    const uint8_t* __restrict__ v_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,     // [max_seq, 2] f32
    float* __restrict__ out,                // [B, 16, 256] f32
    int start_pos,
    int B
) {
    const int qh = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= B) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31
    const int kvh = qh >> 3;
    const int pos = start_pos + t;

    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ float s_wo[8][264];

    if constexpr (DO_PDL_WAIT) {
        pdl_wait_primary();
    }

    const int d_base = lane << 3; // 8 contiguous dims per lane (64-bit uint2 FP8 load!)
    const float* q_head = q_rot + (size_t)t * 4096 + qh * 256 + d_base;
    const float4 q0 = *reinterpret_cast<const float4*>(q_head);
    const float4 q1 = *reinterpret_cast<const float4*>(q_head + 4);

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int kp = warp_id; kp <= pos; kp += 8) {
        const size_t kv_base = (size_t)kp * 512 + kvh * 256 + d_base;
        // Normal cacheable loads preserve 8x GQA (and B-way prefill) L2 cache reuse on 96 MiB L2.
        const uint2 kraw = *reinterpret_cast<const uint2*>(k_cache_fp8 + kv_base);
        const uint16_t* kp2 = reinterpret_cast<const uint16_t*>(&kraw);
        const float2 k0 = fp8x2_to_f2(kp2[0]);
        const float2 k1 = fp8x2_to_f2(kp2[1]);
        const float2 k2 = fp8x2_to_f2(kp2[2]);
        const float2 k3 = fp8x2_to_f2(kp2[3]);

        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k1.x, q0.w * k1.y)));
        dot = fmaf(q1.x, k2.x, fmaf(q1.y, k2.y, fmaf(q1.z, k3.x, fmaf(q1.w, k3.y, dot))));
        const float k_sc = k_scales[(size_t)kp * 2 + kvh];
        const float score = __shfl_sync(0xffffffffu, warp_reduce_sum(dot), 0) * k_sc;

        const float new_max = (l_sum > 0.0f) ? fmaxf(m_max, score) : score;
        const float exp_old = (l_sum > 0.0f) ? __expf(m_max - new_max) : 0.0f;
        const float exp_cur = __expf(score - new_max);
        const float ev = exp_cur * v_scales[(size_t)kp * 2 + kvh];

        const uint2 vraw = *reinterpret_cast<const uint2*>(v_cache_fp8 + kv_base);
        const uint16_t* vp2 = reinterpret_cast<const uint16_t*>(&vraw);
        const float2 v0 = fp8x2_to_f2(vp2[0]);
        const float2 v1 = fp8x2_to_f2(vp2[1]);
        const float2 v2 = fp8x2_to_f2(vp2[2]);
        const float2 v3 = fp8x2_to_f2(vp2[3]);

        o0 = fmaf(ev, v0.x, o0 * exp_old);
        o1 = fmaf(ev, v0.y, o1 * exp_old);
        o2 = fmaf(ev, v1.x, o2 * exp_old);
        o3 = fmaf(ev, v1.y, o3 * exp_old);
        o4 = fmaf(ev, v2.x, o4 * exp_old);
        o5 = fmaf(ev, v2.y, o5 * exp_old);
        o6 = fmaf(ev, v3.x, o6 * exp_old);
        o7 = fmaf(ev, v3.y, o7 * exp_old);

        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    if (lane == 0) {
        s_wm[warp_id] = m_max;
        s_wl[warp_id] = l_sum;
    }
    const int wo_base = s_wo_idx_sm120(d_base);
    s_wo[warp_id][wo_base]     = o0;
    s_wo[warp_id][wo_base + 1] = o1;
    s_wo[warp_id][wo_base + 2] = o2;
    s_wo[warp_id][wo_base + 3] = o3;
    s_wo[warp_id][wo_base + 4] = o4;
    s_wo[warp_id][wo_base + 5] = o5;
    s_wo[warp_id][wo_base + 6] = o6;
    s_wo[warp_id][wo_base + 7] = o7;
    __syncthreads();

    float g_max = -3.402823466e+38f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_wl[w] > 0.0f) g_max = fmaxf(g_max, s_wm[w]);
    }
    float g_l = 0.0f;
    float g_o = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float scale_w = (s_wl[w] > 0.0f) ? __expf(s_wm[w] - g_max) : 0.0f;
        g_l = fmaf(s_wl[w], scale_w, g_l);
        g_o = fmaf(s_wo[w][s_wo_idx_sm120(tid)], scale_w, g_o);
    }
    const size_t out_idx = (size_t)t * 4096 + qh * 256 + tid;
    out[out_idx] = (g_o / fmaxf(g_l, 1e-6f)) * sigmoid_f(gate_in[out_idx]);
    pdl_launch_dependents();
}

template <bool DO_PDL_WAIT = true>
__device__ __forceinline__ void fused_full_attn_decode_fp8_d256_impl(
    const float* __restrict__ q_rot,        // [B, 16, 256] f32
    const float* __restrict__ gate_in,      // [B, 16, 256] f32
    const uint8_t* __restrict__ k_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,     // [max_seq, 2] f32
    const uint8_t* __restrict__ v_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,     // [max_seq, 2] f32
    float* __restrict__ out,                // [B, 16, 256] f32 (used when gridDim.y == 1)
    float* __restrict__ partial_out,        // [B, 16, num_splits, 256] f32 (used when gridDim.y > 1)
    float* __restrict__ partial_m,          // [B, 16, num_splits] f32
    float* __restrict__ partial_l,          // [B, 16, num_splits] f32
    int start_pos,
    int B
) {
    const int qh = blockIdx.x;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;
    const int t = blockIdx.z;
    if (t >= B) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31
    const int kvh = qh >> 3;
    const int pos = start_pos + t;
    const int total_kv = pos + 1;

    const int kp_start = (int)(((int64_t)total_kv * split_id) / num_splits);
    const int kp_end   = (int)(((int64_t)total_kv * (split_id + 1)) / num_splits);

    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ float s_wo[8][264];

    if constexpr (DO_PDL_WAIT) {
        pdl_wait_primary();
    }

    const int d_base = lane << 3;
    const float* q_head = q_rot + (size_t)t * 4096 + qh * 256 + d_base;
    const float4 q0 = *reinterpret_cast<const float4*>(q_head);
    const float4 q1 = *reinterpret_cast<const float4*>(q_head + 4);

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int kp = kp_start + warp_id; kp < kp_end; kp += 8) {
        const size_t kv_base = (size_t)kp * 512 + kvh * 256 + d_base;
        // Normal cacheable loads preserve 8x GQA L2 reuse across the 8 query heads sharing each KV head.
        const uint2 kraw = *reinterpret_cast<const uint2*>(k_cache_fp8 + kv_base);
        const uint16_t* kp2 = reinterpret_cast<const uint16_t*>(&kraw);
        const float2 k0 = fp8x2_to_f2(kp2[0]);
        const float2 k1 = fp8x2_to_f2(kp2[1]);
        const float2 k2 = fp8x2_to_f2(kp2[2]);
        const float2 k3 = fp8x2_to_f2(kp2[3]);

        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k1.x, q0.w * k1.y)));
        dot = fmaf(q1.x, k2.x, fmaf(q1.y, k2.y, fmaf(q1.z, k3.x, fmaf(q1.w, k3.y, dot))));
        const float k_sc = k_scales[(size_t)kp * 2 + kvh];
        const float score = __shfl_sync(0xffffffffu, warp_reduce_sum(dot), 0) * k_sc;

        const float new_max = (l_sum > 0.0f) ? fmaxf(m_max, score) : score;
        const float exp_old = (l_sum > 0.0f) ? __expf(m_max - new_max) : 0.0f;
        const float exp_cur = __expf(score - new_max);
        const float ev = exp_cur * v_scales[(size_t)kp * 2 + kvh];

        const uint2 vraw = *reinterpret_cast<const uint2*>(v_cache_fp8 + kv_base);
        const uint16_t* vp2 = reinterpret_cast<const uint16_t*>(&vraw);
        const float2 v0 = fp8x2_to_f2(vp2[0]);
        const float2 v1 = fp8x2_to_f2(vp2[1]);
        const float2 v2 = fp8x2_to_f2(vp2[2]);
        const float2 v3 = fp8x2_to_f2(vp2[3]);

        o0 = fmaf(ev, v0.x, o0 * exp_old);
        o1 = fmaf(ev, v0.y, o1 * exp_old);
        o2 = fmaf(ev, v1.x, o2 * exp_old);
        o3 = fmaf(ev, v1.y, o3 * exp_old);
        o4 = fmaf(ev, v2.x, o4 * exp_old);
        o5 = fmaf(ev, v2.y, o5 * exp_old);
        o6 = fmaf(ev, v3.x, o6 * exp_old);
        o7 = fmaf(ev, v3.y, o7 * exp_old);

        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    if (lane == 0) {
        s_wm[warp_id] = m_max;
        s_wl[warp_id] = l_sum;
    }
    const int wo_base = s_wo_idx_sm120(d_base);
    s_wo[warp_id][wo_base]     = o0;
    s_wo[warp_id][wo_base + 1] = o1;
    s_wo[warp_id][wo_base + 2] = o2;
    s_wo[warp_id][wo_base + 3] = o3;
    s_wo[warp_id][wo_base + 4] = o4;
    s_wo[warp_id][wo_base + 5] = o5;
    s_wo[warp_id][wo_base + 6] = o6;
    s_wo[warp_id][wo_base + 7] = o7;
    __syncthreads();

    float g_max = -3.402823466e+38f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (s_wl[w] > 0.0f) g_max = fmaxf(g_max, s_wm[w]);
    }
    float g_l = 0.0f;
    float g_o = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float scale_w = (s_wl[w] > 0.0f) ? __expf(s_wm[w] - g_max) : 0.0f;
        g_l = fmaf(s_wl[w], scale_w, g_l);
        g_o = fmaf(s_wo[w][s_wo_idx_sm120(tid)], scale_w, g_o);
    }

    if (num_splits == 1) {
        const size_t out_idx = (size_t)t * 4096 + qh * 256 + tid;
        out[out_idx] = (g_o / fmaxf(g_l, 1e-6f)) * sigmoid_f(gate_in[out_idx]);
    } else {
        const size_t head_slot = ((size_t)t * 16 + qh) * num_splits + split_id;
        partial_out[head_slot * 256 + tid] = g_o;
        if (tid == 0) {
            partial_m[head_slot] = g_max;
            partial_l[head_slot] = g_l;
        }
    }
    pdl_launch_dependents();
}

// ============================================================================
// 18. FAST BF16 TILED ViT 2D-RoPE FLASHATTENTION (BLOCK_Q=8, BLOCK_K=32)
// ============================================================================

// ============================================================================
// 19. FAST GPU FP8-TO-F32 ENGRAM DEQUANT KERNEL
// ============================================================================

// ============================================================================
// 20. CUBLASLT BLOCK-16 NVFP4 PREFILL ACTIVATION QUANTIZATION (128x4 SWIZZLED)
// ============================================================================

// ============================================================================
// 21. 170-SM TWO-STAGE GPU BATCHED ARGMAX & LOSSLESS MTP GREEDY VERIFY
//     (4..20 bytes PCIe D2H instead of 1..7 MB logits copy; ~8 us on 170 SMs!)
// ============================================================================

__device__ __forceinline__ void argmax_update_sm120(
    float& best_v,
    int32_t& best_i,
    float cand_v,
    int32_t cand_i
) {
    if (cand_v > best_v || (cand_v == best_v && cand_i < best_i)) {
        best_v = cand_v;
        best_i = cand_i;
    }
}

// ============================================================================
// 22. 170-SM VECTORIZED uint4 LINEAR ATTENTION (B=1 DECODE & STATE-RESIDENT PREFILL)
//     + COMPANION 1-WARP-PER-HEAD RMSNORM + SIGMOID(Z) FINALIZE
// ============================================================================

// Shared 256-block (32 heads x 8 column tiles of 16 contiguous dv columns) state-resident
// Gated DeltaNet core:
//   - Loads [128, 16] BF16 state tile ONCE via 128-bit coalesced uint4 loads (8x fewer mem ops!)
//   - Keeps the entire [128, 16] state tile on-chip in registers across all `B` tokens (ZERO VRAM
//     state traffic per token during prefill -> eliminates ~30 GB of redundant traffic at B=512!)
//   - Writes raw unnormalized out[t, vh, dv] and stores final updated BF16 state ONCE via uint4.
//   - 100% lock-free, 100% CUDA-Graph-safe, bank-conflict-free 4 KiB SMEM staging tile!
template <int FIXED_B>
__device__ __forceinline__ void fused_linear_attn_sm120_d128_impl(
    const float* __restrict__ qkv,           // [B, 8192] (2048 Q | 2048 K | 4096 V)
    const float* __restrict__ a_proj,        // [B, 32]
    const float* __restrict__ b_proj,        // [B, 32]
    const __nv_bfloat16* __restrict__ A_log, // [32] bf16
    const __nv_bfloat16* __restrict__ dt_bias,// [32] bf16
    __nv_bfloat16* __restrict__ ssm_state,   // [32, 128, 128] bf16 (dv contiguous)
    float* __restrict__ raw_out,             // [B, 32, 128] f32
    int runtime_B
) {
    const int vh = blockIdx.x;        // 0..31
    const int col_tile = blockIdx.y;  // 0..7
    if (vh >= 32 || col_tile >= 8) return;

    const int B = (FIXED_B > 0) ? FIXED_B : runtime_B;
    if (B <= 0) return;

    const int dv_base = col_tile << 4; // 16 contiguous dv columns
    const int kh = vh >> 1;            // 16 key heads -> 32 value heads (2x GQA repeat)
    const int tid = threadIdx.x;       // 0..127
    const int warp_id = tid >> 5;      // 0..3
    const int lane = tid & 31;         // 0..31
    const int k_grp = tid >> 4;        // 0..7 (8 groups of 16 rows: ki = k_grp + r * 8)
    const int col = tid & 15;          // 0..15

    // 16-byte aligned 4 KiB staging tile (bank-conflict-free for both uint4 load/store and strided k_grp!)
    __shared__ __align__(16) __nv_bfloat16 s_state[128][16];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red_v[4][16];
    __shared__ float s_norm[2];

    __nv_bfloat16* head_ptr = ssm_state + (size_t)vh * 128 * 128;
    const float a_exp = -__expf(__bfloat162float(A_log[vh]));
    const float dt_b = __bfloat162float(dt_bias[vh]);
    const float q_scale = rsqrtf(128.0f);

    pdl_wait_primary();

    // Load [128, 16] BF16 state tile ONCE via 128-bit coalesced uint4 loads!
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 128; // 0..255 (128 rows x 2 uint4s/row)
        const int ki = idx >> 1;
        const int half_col = (idx & 1) << 3;
        *reinterpret_cast<uint4*>(&s_state[ki][half_col]) =
            *reinterpret_cast<const uint4*>(head_ptr + (size_t)ki * 128 + dv_base + half_col);
    }
    __syncthreads();

    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_reg[r] = __bfloat162float(s_state[k_grp + (r << 3)][col]);
    }

    for (int t = 0; t < B; ++t) {
        const float* qkv_t = qkv + (size_t)t * 8192;
        const float q_raw = qkv_t[kh * 128 + tid];
        const float k_raw = qkv_t[2048 + kh * 128 + tid];
        s_q[tid] = q_raw;
        s_k[tid] = k_raw;
        __syncthreads();

        if (tid < 32) {
            float q_sq = 0.0f;
            float k_sq = 0.0f;
            #pragma unroll
            for (int j = tid; j < 128; j += 32) {
                q_sq = fmaf(s_q[j], s_q[j], q_sq);
                k_sq = fmaf(s_k[j], s_k[j], k_sq);
            }
            q_sq = warp_reduce_sum(q_sq);
            k_sq = warp_reduce_sum(k_sq);
            if (tid == 0) {
                s_norm[0] = rsqrtf(q_sq + 1e-6f) * q_scale;
                s_norm[1] = rsqrtf(k_sq + 1e-6f);
            }
        }
        __syncthreads();
        s_q[tid] = q_raw * s_norm[0];
        s_k[tid] = k_raw * s_norm[1];
        __syncthreads();

        const float x_a = a_proj[(size_t)t * 32 + vh] + dt_b;
        const float sp = (x_a > 20.0f) ? x_a : log1pf(__expf(x_a));
        const float decay = __expf(a_exp * sp);
        const float beta = sigmoid_f(b_proj[(size_t)t * 32 + vh]);

        float pred_v = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int ki = k_grp + (r << 3);
            s_reg[r] *= decay;
            pred_v = fmaf(s_reg[r], s_k[ki], pred_v);
        }

        pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 16);
        if (lane < 16) s_red_v[warp_id][col] = pred_v;
        __syncthreads();
        const float full_pred_v =
            s_red_v[0][col] + s_red_v[1][col] + s_red_v[2][col] + s_red_v[3][col];
        const float v_val = qkv_t[4096 + vh * 128 + dv_base + col];
        const float delta = beta * (v_val - full_pred_v);

        float y = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int ki = k_grp + (r << 3);
            s_reg[r] = fmaf(s_k[ki], delta, s_reg[r]);
            y = fmaf(s_reg[r], s_q[ki], y);
        }

        y += __shfl_xor_sync(0xffffffffu, y, 16);
        __syncthreads();
        if (lane < 16) s_red_v[warp_id][col] = y;
        __syncthreads();
        if (tid < 16) {
            const float full_y =
                s_red_v[0][tid] + s_red_v[1][tid] + s_red_v[2][tid] + s_red_v[3][tid];
            raw_out[(size_t)t * 4096 + vh * 128 + dv_base + tid] = full_y;
        }
    }

    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_state[k_grp + (r << 3)][col] = __float2bfloat16(s_reg[r]);
    }
    __syncthreads();
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 128;
        const int ki = idx >> 1;
        const int half_col = (idx & 1) << 3;
        *reinterpret_cast<uint4*>(head_ptr + (size_t)ki * 128 + dv_base + half_col) =
            *reinterpret_cast<const uint4*>(&s_state[ki][half_col]);
    }
    pdl_launch_dependents();
}

// ============================================================================
// 23. ULTRA-FUSED BLACKWELL sm_120a DECODE & SPECULATIVE VERIFY KERNELS
//     - f32_to_fp16_vec + pre-converted X_fp16 NVFP4 GEMVs (B=1, small-N, lm_head, B=2..4)
//     - Parallel warp+block moe_router_top8_256_fast (~1.8 us vs 13.5 us serial sort)
//     - Single-launch fused_hc_norm_down_nvfp4_b1 (16 KiB half SMEM, 0 memset, 0 atomics)
//     - Single-launch fused_hc_inject_combine_{bf16,fp8}_b1 (0 intermediate buffer)
//     - Single-launch fused_shared_down_gated_nvfp4_b1 (fuses shared_gate_w into down_proj)
// ============================================================================

// Packed half2 inner 16-weight block dot product using pre-converted __half* X_fp16
// (ZERO F2FP.F16.F32 conversions in inner loop; 2 uint4 loads vs 4 float4 loads = 2x less L1 BW!).
__device__ __forceinline__ float dot16_fp4_fp16x_h2_sm120(
    const uint8_t* bytes,
    const __half* xh
) {
    const uint4 xr0 = *reinterpret_cast<const uint4*>(xh);
    const uint4 xr1 = *reinterpret_cast<const uint4*>(xh + 8);
    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);

    __half2 acc = __hmul2(decode_fp4x2_to_h2_sm120(bytes[0]), x0[0]);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[1]), x0[1], acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[2]), x0[2], acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[3]), x0[3], acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[4]), x1[0], acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[5]), x1[1], acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[6]), x1[2], acc);
    acc = __hfma2(decode_fp4x2_to_h2_sm120(bytes[7]), x1[3], acc);

    const float2 f = __half22float2(acc);
    return f.x + f.y;
}

// V10-P4: Read-only k0=0..2047 NVFP4 weight & scale prefetch helper executed ABOVE
// `pdl_wait_primary()` so Blackwell PDL overlaps GDDR7 weight fetches with the producer's epilogue!
struct Nvfp4K0PrefetchSm120 {
    uint4x2_sm120 w;
    uint32_t sc;
    bool aligned_32;
};

__device__ __forceinline__ Nvfp4K0PrefetchSm120 prefetch_nvfp4_k0_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    int N,
    int K,
    int row,
    int lane
) {
    Nvfp4K0PrefetchSm120 pre{};
    pre.aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u) && ((K & 63) == 0);
    if (row >= N) return pre;

    const int k_vec = K >> 5;
    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);
    // V13: rows longer than the 2048-wide k0 prefetch also pull their weight/scale tail into L2
    // before pdl_wait_primary() (warp-collective elect.sync helper; the row is warp-uniform;
    // 16-byte aligned multiples of 16 when K % 256 == 0).
    if (K > 2048 && (K & 255) == 0 &&
        ((reinterpret_cast<uintptr_t>(W_u8) | reinterpret_cast<uintptr_t>(W_scale)) & 15u) == 0u) {
        cp_async_bulk_prefetch_l2_sm120(
            W_u8 + (size_t)row * (K >> 1) + 1024, static_cast<uint32_t>((K - 2048) >> 1));
        cp_async_bulk_prefetch_l2_sm120(
            W_scale + (size_t)row * scales_per_row + 128, static_cast<uint32_t>((K - 2048) >> 4));
    }
    if (pre.aligned_32) {
        if (lane < (K >> 6)) {
            pre.w = ld_cs_u8_v8_sm120(w_row + (lane << 1));
            pre.sc = ld_cs_u32_sm120(reinterpret_cast<const uint32_t*>(s_row) + lane);
        }
    } else if (lane < k_vec) {
        pre.w.lo = ld_cs_u4_sm120(w_row + lane);
        pre.sc = static_cast<uint32_t>(ld_cs_u16_sm120(s_row + lane));
        if (lane + 32 < k_vec) {
            pre.w.hi = ld_cs_u4_sm120(w_row + lane + 32);
            pre.sc |= (static_cast<uint32_t>(ld_cs_u16_sm120(s_row + lane + 32)) << 16);
        }
    }
    return pre;
}

// V11-P1: `gemv_nvfp4_fp16x_b1_sm120` is defined below alongside `b2`/`b3`/`b4_exact` using
// bank-conflict-free 4 KiB SMEM `s_x[1][256]` + hoisted `k0=0` PDL weight prefetch!

// ============================================================================
// 23b. V4 LOW-REGISTER TEMPLATE-SPECIALIZED NVFP4 FP16X GEMVs (B = 1..4)
//      + 4-WAY FUSED GDN IN_PROJ + 3-WAY FUSED FULL-ATTN QKV PROJ
// ============================================================================

// Accumulates ONE 32-weight NVFP4 chunk (16 bytes `raw` + 2 FP8 scales `sc_raw`) across
// `B_CONST` pre-converted FP16 input vectors in TWO 8-byte halves so ONLY 8 __half2 weight
// registers are live at once (ZERO register spills, full 8 blocks/SM occupancy on sm_120a!).
template <int B_CONST>
__device__ __forceinline__ void gemv_nvfp4_fp16x_accum32_constb(
    const uint4& raw,
    uint16_t sc_raw,
    const __half* __restrict__ X_fp16,
    int K,
    int k_base,
    float (&acc)[B_CONST]
) {
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(sc_raw);

    // First half: bytes[0..7] (elements 0..15, scale sc.x) -> 8 __half2 weight regs live.
    {
        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);

        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const __half* xh = X_fp16 + (size_t)bi * K + k_base;
            const uint4 xr0 = *reinterpret_cast<const uint4*>(xh);
            const uint4 xr1 = *reinterpret_cast<const uint4*>(xh + 8);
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
            acc[bi] = fmaf(f0.x + f0.y, sc.x, acc[bi]);
        }
    }

    // Second half: bytes[8..15] (elements 16..31, scale sc.y) -> reuses same 8 __half2 regs.
    {
        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);

        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const __half* xh = X_fp16 + (size_t)bi * K + k_base + 16;
            const uint4 xr2 = *reinterpret_cast<const uint4*>(xh);
            const uint4 xr3 = *reinterpret_cast<const uint4*>(xh + 8);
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
            acc[bi] = fmaf(f1.x + f1.y, sc.y, acc[bi]);
        }
    }
}

// Low-register compile-time-B NVFP4 FP16x GEMV core for 1 warp = 1 output row:
//   - K == 2048 fast path issues BOTH streaming ld_cs_u4 + ld_cs_u16_sm120 loads upfront to
//     double GDDR7 memory-level parallelism on all lm_head & dense input projections!
//   - Zero dynamic branches inside K loop, zero SMEM, zero __syncthreads().
template <int B_CONST>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_impl(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int lane
) {
    if (row >= N) return;

    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    const bool aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u) && ((K & 63) == 0);
    if (aligned_32) {
        const int k_vec2 = K >> 6;
        const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(s_row);
        #pragma unroll 1
        for (int i = lane; i < k_vec2; i += 32) {
            const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + (i << 1));
            const uint32_t sc_u32 = ld_cs_u32_sm120(s_row_u32 + i);
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                raw2.lo, static_cast<uint16_t>(sc_u32 & 0xFFFFu), X_fp16, K, i << 6, acc
            );
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                raw2.hi, static_cast<uint16_t>(sc_u32 >> 16), X_fp16, K, (i << 6) + 32, acc
            );
        }
    } else {
        const int k_vec = K >> 5;
        #pragma unroll 1
        for (int i = lane; i < k_vec; i += 32) {
            const uint4 raw = ld_cs_u4_sm120(w_row + i);
            const uint16_t sc_raw = ld_cs_u16_sm120(s_row + i);
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(raw, sc_raw, X_fp16, K, i << 5, acc);
        }
    }

    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) {
        const float sum = warp_reduce_sum(acc[bi]) * tensor_scale;
        if (lane == 0) Y[(size_t)bi * N + row] = sum;
    }
}

// V10-P4: Compile-time-B NVFP4 FP16x GEMV consuming PDL-hoisted `k0 = 0..2047` weight prefetch.
template <int B_CONST>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_vals_prefetched(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    int N,
    int K,
    int row,
    int lane,
    const Nvfp4K0PrefetchSm120& pre,
    float (&out_vals)[B_CONST]
) {
    if (row >= N) return;

    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    if (pre.aligned_32) {
        const int k_vec2 = K >> 6;
        if (lane < k_vec2) {
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                pre.w.lo, static_cast<uint16_t>(pre.sc & 0xFFFFu), X_fp16, K, lane << 6, acc
            );
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                pre.w.hi, static_cast<uint16_t>(pre.sc >> 16), X_fp16, K, (lane << 6) + 32, acc
            );
        }
        const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(s_row);
        #pragma unroll 1
        for (int i = lane + 32; i < k_vec2; i += 32) {
            const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + (i << 1));
            const uint32_t sc_u32 = ld_cs_u32_sm120(s_row_u32 + i);
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                raw2.lo, static_cast<uint16_t>(sc_u32 & 0xFFFFu), X_fp16, K, i << 6, acc
            );
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                raw2.hi, static_cast<uint16_t>(sc_u32 >> 16), X_fp16, K, (i << 6) + 32, acc
            );
        }
    } else {
        const int k_vec = K >> 5;
        if (lane < k_vec) {
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                pre.w.lo, static_cast<uint16_t>(pre.sc & 0xFFFFu), X_fp16, K, lane << 5, acc
            );
            if (lane + 32 < k_vec) {
                gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                    pre.w.hi, static_cast<uint16_t>(pre.sc >> 16), X_fp16, K, (lane + 32) << 5, acc
                );
            }
        }
        #pragma unroll 1
        for (int i = lane + 64; i < k_vec; i += 32) {
            const uint4 raw = ld_cs_u4_sm120(w_row + i);
            const uint16_t sc_raw = ld_cs_u16_sm120(s_row + i);
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(raw, sc_raw, X_fp16, K, i << 5, acc);
        }
    }

    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) {
        out_vals[bi] = warp_reduce_sum(acc[bi]) * tensor_scale;
    }
}

template <int B_CONST>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_impl_prefetched(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int lane,
    const Nvfp4K0PrefetchSm120& pre
) {
    float vals[B_CONST];
    gemv_nvfp4_fp16x_constb_vals_prefetched<B_CONST>(
        W_u8, W_scale, tensor_scale, X_fp16, N, K, row, lane, pre, vals
    );
    if (row < N && lane == 0) {
        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            Y[(size_t)bi * N + row] = vals[bi];
        }
    }
}

// Bank-conflict-free 16-byte-aligned XOR swizzle for staging a 2048-half (256 uint4) tile
// into SMEM: 64 chunks of 4 uint4s (i = 0..63, c = 0..3).
//   - Cooperative load (u = 0..255, i = u>>2, c = u&3): 0 write bank conflicts!
//   - Both 128-bit stride (i = lane) AND 256-bit LDG.256 stride (i = 2*lane, 2*lane+1):
//     all 8 lanes in each quarter-warp hit all 8 distinct 4-bank groups -> 0 read bank conflicts!
__device__ __forceinline__ int smem_x_swiz_u4_sm120(int i, int c) {
    return ((i & ~7) << 2) | (c << 3) | ((i & 7) ^ (c << 1) ^ ((i >> 3) & 1));
}

// Accumulates ONE 32-weight NVFP4 chunk against bank-conflict-free SMEM-staged X_fp16 across
// `B_CONST` tokens in two 8-byte halves (only 8 __half2 weight regs live -> ZERO register spills!).
template <int B_CONST, int S_B>
__device__ __forceinline__ void gemv_nvfp4_fp16x_accum32_smem_constb(
    const uint4& raw,
    uint16_t sc_raw,
    const uint4 (&s_x)[S_B][256],
    int chunk_in_tile,
    float (&acc)[B_CONST]
) {
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(sc_raw);
    const int idx0 = smem_x_swiz_u4_sm120(chunk_in_tile, 0);
    const int idx1 = smem_x_swiz_u4_sm120(chunk_in_tile, 1);
    const int idx2 = smem_x_swiz_u4_sm120(chunk_in_tile, 2);
    const int idx3 = smem_x_swiz_u4_sm120(chunk_in_tile, 3);

    // First half: bytes[0..7] (elements 0..15, scale sc.x) -> 8 __half2 weight regs live.
    {
        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);

        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const uint4 xr0 = s_x[bi][idx0];
            const uint4 xr1 = s_x[bi][idx1];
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
            acc[bi] = fmaf(f0.x + f0.y, sc.x, acc[bi]);
        }
    }

    // Second half: bytes[8..15] (elements 16..31, scale sc.y) -> reuses same 8 __half2 regs.
    {
        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);

        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const uint4 xr2 = s_x[bi][idx2];
            const uint4 xr3 = s_x[bi][idx3];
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
            acc[bi] = fmaf(f1.x + f1.y, sc.y, acc[bi]);
        }
    }
}

// SMEM-staged compile-time-B NVFP4 FP16x GEMV core eliminating 64-byte uncoalesced X_fp16 L1
// replays across B = 3..=8! All 128 threads must enter cooperatively (never early-return per-warp).
template <int B_CONST, int S_B>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_impl_smem_vals(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    int N,
    int K,
    int row,
    int tid,
    int lane,
    uint4 (&s_x)[S_B][256],
    float (&out_vals)[B_CONST]
) {
    const int scales_per_row = K >> 4;
    const uint4* w_row = (row < N) ? reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1)) : nullptr;
    const uint16_t* s_row = (row < N) ? reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row) : nullptr;

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    if (K == 2048) {
        // Coalesced 128-bit global load of all B_CONST x 2048 FP16 activations into swizzled SMEM.
        const int u0 = tid;
        const int u1 = tid + 128;
        const int s0 = smem_x_swiz_u4_sm120(u0 >> 2, u0 & 3);
        const int s1 = smem_x_swiz_u4_sm120(u1 >> 2, u1 & 3);
        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * 2048);
            s_x[bi][s0] = x_u4[u0];
            s_x[bi][s1] = x_u4[u1];
        }
        __syncthreads();

        if (row < N) {
            const bool aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u);
            if (aligned_32) {
                const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + (lane << 1));
                const uint32_t sc_u32 = ld_cs_u32_sm120(reinterpret_cast<const uint32_t*>(s_row) + lane);
                gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                    raw2.lo, static_cast<uint16_t>(sc_u32 & 0xFFFFu), s_x, lane << 1, acc
                );
                gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                    raw2.hi, static_cast<uint16_t>(sc_u32 >> 16), s_x, (lane << 1) + 1, acc
                );
            } else {
                const uint4 raw0 = ld_cs_u4_sm120(w_row + lane);
                const uint4 raw1 = ld_cs_u4_sm120(w_row + lane + 32);
                const uint16_t sc_raw0 = ld_cs_u16_sm120(s_row + lane);
                const uint16_t sc_raw1 = ld_cs_u16_sm120(s_row + lane + 32);

                gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(raw0, sc_raw0, s_x, lane, acc);
                gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(raw1, sc_raw1, s_x, lane + 32, acc);
            }
        }
        __syncthreads();
    } else {
        const bool aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u) && ((K & 63) == 0);
        for (int k0 = 0; k0 < K; k0 += 2048) {
            const int tile_k = min(2048, K - k0);
            const int tile_u4 = tile_k >> 3;
            const int tile_vec = tile_k >> 5;
            const int vec_base = k0 >> 5;

            #pragma unroll
            for (int bi = 0; bi < B_CONST; ++bi) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K + k0);
                for (int u = tid; u < tile_u4; u += 128) {
                    s_x[bi][smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
                }
            }
            __syncthreads();

            if (row < N) {
                if (aligned_32 && ((tile_vec & 1) == 0)) {
                    const int tile_vec2 = tile_vec >> 1;
                    const uint32_t* s_tile_u32 =
                        reinterpret_cast<const uint32_t*>(s_row + vec_base);
                    #pragma unroll 1
                    for (int c2 = lane; c2 < tile_vec2; c2 += 32) {
                        const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + vec_base + (c2 << 1));
                        const uint32_t sc_u32 = ld_cs_u32_sm120(s_tile_u32 + c2);
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                            raw2.lo, static_cast<uint16_t>(sc_u32 & 0xFFFFu), s_x, c2 << 1, acc
                        );
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                            raw2.hi, static_cast<uint16_t>(sc_u32 >> 16), s_x, (c2 << 1) + 1, acc
                        );
                    }
                } else {
                    #pragma unroll 1
                    for (int c = lane; c < tile_vec; c += 32) {
                        const uint4 raw = ld_cs_u4_sm120(w_row + vec_base + c);
                        const uint16_t sc_raw = ld_cs_u16_sm120(s_row + vec_base + c);
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(raw, sc_raw, s_x, c, acc);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (row < N) {
        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            out_vals[bi] = warp_reduce_sum(acc[bi]) * tensor_scale;
        }
    }
}

template <int B_CONST, int S_B>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_impl_smem(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int tid,
    int lane,
    uint4 (&s_x)[S_B][256]
) {
    float vals[B_CONST];
    gemv_nvfp4_fp16x_constb_impl_smem_vals<B_CONST, S_B>(
        W_u8, W_scale, tensor_scale, X_fp16, N, K, row, tid, lane, s_x, vals
    );
    if (row < N && lane == 0) {
        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            Y[(size_t)bi * N + row] = vals[bi];
        }
    }
}

// V10-P4: SMEM-staged compile-time-B NVFP4 FP16x GEMV consuming PDL-hoisted `k0 = 0..2047` weights!
template <int B_CONST, int S_B>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_impl_smem_vals_prefetched(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    int N,
    int K,
    int row,
    int tid,
    int lane,
    uint4 (&s_x)[S_B][256],
    const Nvfp4K0PrefetchSm120& pre,
    float (&out_vals)[B_CONST]
) {
    const int scales_per_row = K >> 4;
    const uint4* w_row = (row < N) ? reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1)) : nullptr;
    const uint16_t* s_row = (row < N) ? reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row) : nullptr;

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    // First tile k0 = 0..min(2048, K): stage X_fp16 into SMEM while pre-fetched weights land!
    {
        const int tile_k = min(2048, K);
        const int tile_u4 = tile_k >> 3;
        const int tile_vec = tile_k >> 5;
        if (tile_k == 2048) {
            const int u0 = tid;
            const int u1 = tid + 128;
            const int s0 = smem_x_swiz_u4_sm120(u0 >> 2, u0 & 3);
            const int s1 = smem_x_swiz_u4_sm120(u1 >> 2, u1 & 3);
            #pragma unroll
            for (int bi = 0; bi < B_CONST; ++bi) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K);
                s_x[bi][s0] = x_u4[u0];
                s_x[bi][s1] = x_u4[u1];
            }
        } else {
            #pragma unroll
            for (int bi = 0; bi < B_CONST; ++bi) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K);
                for (int u = tid; u < tile_u4; u += 128) {
                    s_x[bi][smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
                }
            }
        }
        __syncthreads();

        if (row < N) {
            if (pre.aligned_32) {
                const int tile_vec2 = tile_vec >> 1;
                if (lane < tile_vec2) {
                    gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                        pre.w.lo, static_cast<uint16_t>(pre.sc & 0xFFFFu), s_x, lane << 1, acc
                    );
                    gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                        pre.w.hi, static_cast<uint16_t>(pre.sc >> 16), s_x, (lane << 1) + 1, acc
                    );
                }
            } else {
                if (lane < tile_vec) {
                    gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                        pre.w.lo, static_cast<uint16_t>(pre.sc & 0xFFFFu), s_x, lane, acc
                    );
                    if (lane + 32 < tile_vec) {
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                            pre.w.hi, static_cast<uint16_t>(pre.sc >> 16), s_x, lane + 32, acc
                        );
                    }
                }
            }
        }
    }

    if (K > 2048) {
        __syncthreads();
        for (int k0 = 2048; k0 < K; k0 += 2048) {
            const int tile_k = min(2048, K - k0);
            const int tile_u4 = tile_k >> 3;
            const int tile_vec = tile_k >> 5;
            const int vec_base = k0 >> 5;

            #pragma unroll
            for (int bi = 0; bi < B_CONST; ++bi) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K + k0);
                for (int u = tid; u < tile_u4; u += 128) {
                    s_x[bi][smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
                }
            }
            __syncthreads();

            if (row < N) {
                if (pre.aligned_32 && ((tile_vec & 1) == 0)) {
                    const int tile_vec2 = tile_vec >> 1;
                    const uint32_t* s_tile_u32 =
                        reinterpret_cast<const uint32_t*>(s_row + vec_base);
                    #pragma unroll 1
                    for (int c2 = lane; c2 < tile_vec2; c2 += 32) {
                        const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + vec_base + (c2 << 1));
                        const uint32_t sc_u32 = ld_cs_u32_sm120(s_tile_u32 + c2);
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                            raw2.lo, static_cast<uint16_t>(sc_u32 & 0xFFFFu), s_x, c2 << 1, acc
                        );
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(
                            raw2.hi, static_cast<uint16_t>(sc_u32 >> 16), s_x, (c2 << 1) + 1, acc
                        );
                    }
                } else {
                    #pragma unroll 1
                    for (int c = lane; c < tile_vec; c += 32) {
                        const uint4 raw = ld_cs_u4_sm120(w_row + vec_base + c);
                        const uint16_t sc_raw = ld_cs_u16_sm120(s_row + vec_base + c);
                        gemv_nvfp4_fp16x_accum32_smem_constb<B_CONST, S_B>(raw, sc_raw, s_x, c, acc);
                    }
                }
            }
            if (k0 + 2048 < K) {
                __syncthreads();
            }
        }
    }

    if (row < N) {
        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            out_vals[bi] = warp_reduce_sum(acc[bi]) * tensor_scale;
        }
    }
}

template <int B_CONST, int S_B>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_impl_smem_prefetched(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int tid,
    int lane,
    uint4 (&s_x)[S_B][256],
    const Nvfp4K0PrefetchSm120& pre
) {
    float vals[B_CONST];
    gemv_nvfp4_fp16x_constb_impl_smem_vals_prefetched<B_CONST, S_B>(
        W_u8, W_scale, tensor_scale, X_fp16, N, K, row, tid, lane, s_x, pre, vals
    );
    if (row < N && lane == 0) {
        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            Y[(size_t)bi * N + row] = vals[bi];
        }
    }
}

template <int S_B>
__device__ __forceinline__ void gemv_nvfp4_fp16x_dispatch_b_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K,
    int B,
    int row,
    int tid,
    int lane,
    uint4 (&s_x)[S_B][256]
) {
    for (int b0 = 0; b0 < B; b0 += 4) {
        const int tile = min(4, B - b0);
        const __half* x_tile = X_fp16 + (size_t)b0 * K;
        float* y_tile = Y + (size_t)b0 * N;
        if (tile == 1) {
            gemv_nvfp4_fp16x_constb_impl<1>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, lane);
        } else if (tile == 2) {
            gemv_nvfp4_fp16x_constb_impl<2>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, lane);
        } else if (tile == 3) {
            gemv_nvfp4_fp16x_constb_impl_smem<3, S_B>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, tid, lane, s_x);
        } else {
            gemv_nvfp4_fp16x_constb_impl_smem<4, S_B>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, tid, lane, s_x);
        }
    }
}

// 1 row/block (4 warps = 128 threads split K) exact-F32 BF16 GEMV helper for fused_gdn_in_proj_4way_sm120.
template <int B_CONST>
__device__ __forceinline__ void gemv_bf16_1row_block128_constb(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X_f32,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int tid,
    float (&s_red)[4][4]
) {
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31
    const int k_vec = K >> 3;     // 8 BF16 elements = 16 bytes (uint4)
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    for (int i = tid; i < k_vec; i += 128) {
        const uint4 raw = ld_cs_u4(w_row + i);
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 w0 = __bfloat1622float2(bf2[0]);
        const float2 w1 = __bfloat1622float2(bf2[1]);
        const float2 w2 = __bfloat1622float2(bf2[2]);
        const float2 w3 = __bfloat1622float2(bf2[3]);
        const int k_base = i << 3;

        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const float* xb = X_f32 + (size_t)bi * K + k_base;
            const float4 x0 = *reinterpret_cast<const float4*>(xb);
            const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
            acc[bi] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[bi]))));
            acc[bi] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[bi]))));
        }
    }

    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) {
        const float ws = warp_reduce_sum(acc[bi]);
        if (lane == 0) s_red[bi][warp_id] = ws;
    }
    __syncthreads();

    if (tid < B_CONST) {
        Y[(size_t)tid * N + row] = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3];
    }
    __syncthreads();
}

__device__ __forceinline__ void gemv_bf16_1row_block128_dispatch(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X_f32,
    float* __restrict__ Y,
    int N,
    int K,
    int B,
    int row,
    int tid,
    float (&s_red)[4][4]
) {
    for (int b0 = 0; b0 < B; b0 += 4) {
        const int tile = min(4, B - b0);
        const float* x_tile = X_f32 + (size_t)b0 * K;
        float* y_tile = Y + (size_t)b0 * N;
        if (tile == 1) {
            gemv_bf16_1row_block128_constb<1>(W, x_tile, y_tile, N, K, row, tid, s_red);
        } else if (tile == 2) {
            gemv_bf16_1row_block128_constb<2>(W, x_tile, y_tile, N, K, row, tid, s_red);
        } else if (tile == 3) {
            gemv_bf16_1row_block128_constb<3>(W, x_tile, y_tile, N, K, row, tid, s_red);
        } else {
            gemv_bf16_1row_block128_constb<4>(W, x_tile, y_tile, N, K, row, tid, s_red);
        }
    }
}

// ============================================================================
// 24. V6 ULTRA-DECODE MEGA-FUSIONS (B = 1..=4, sm_120a)
//     - 2-Launch MoE Prelude:
//         1) fused_router_and_shared_gate_up_sm120 (router_gate BF16 + shared gate/up SwiGLU NVFP4)
//         2) fused_top8_and_shared_down_sm120 (warp+block Top-8 + shared down*sigmoid(gate) NVFP4)
//     - Race-Free Out-of-Place HC Inject+Combine+Norm+Down:
//         3) fused_hc_inject_and_norm_down_bf16_sm120
//         4) fused_hc_inject_and_norm_down_fp8_sm120
// ============================================================================

// ============================================================================
// 25. V7 BLACKWELL sm_120a KERNELS (B = 1..=8, ZERO REGISTER SPILLS, PDL)
//     - 4-block HC inject + in-place combine + RMSNorm dual F32/FP16 (BF16 & FP8)
//     - V7-P1: In-kernel zero-rollback streaming-checkpoint GDN verify
//     - V7-P2: Single-W-read HC up_mix / router+shared_gate_up / top8+shared_down
//              + L2-cached direct MoE (B=2..4) + FP16x grouped MoE (B=5..8)
//     - V7-P3: L2-resident shortlist lm_head + fused Stage-1 argmax
//     - V7-P5: Fused 4-way GDN in_proj + conv1d + SiLU + conv_ckpt
//              + Multi-split batched FP8 full-attn (dual FP16) + padded NVFP4 quant
// ============================================================================

// Helper computing NVFP4 dot product for `B_CONST` tokens into register array `out_vals[B_CONST]`
// (zero-SMEM for B_CONST=1, 2) for in-register conv1d + SiLU fusion.
template <int B_CONST>
__device__ __forceinline__ void gemv_nvfp4_fp16x_constb_vals_nosmem(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    int N,
    int K,
    int row,
    int lane,
    float (&out_vals)[B_CONST]
) {
    if (row >= N) return;

    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    const bool aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u) && ((K & 63) == 0);
    if (aligned_32) {
        const int k_vec2 = K >> 6;
        const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(s_row);
        #pragma unroll 1
        for (int i = lane; i < k_vec2; i += 32) {
            const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + (i << 1));
            const uint32_t sc_u32 = ld_cs_u32_sm120(s_row_u32 + i);
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                raw2.lo, static_cast<uint16_t>(sc_u32 & 0xFFFFu), X_fp16, K, i << 6, acc
            );
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(
                raw2.hi, static_cast<uint16_t>(sc_u32 >> 16), X_fp16, K, (i << 6) + 32, acc
            );
        }
    } else {
        const int k_vec = K >> 5;
        #pragma unroll 1
        for (int i = lane; i < k_vec; i += 32) {
            const uint4 raw = ld_cs_u4_sm120(w_row + i);
            const uint16_t sc_raw = ld_cs_u16_sm120(s_row + i);
            gemv_nvfp4_fp16x_accum32_constb<B_CONST>(raw, sc_raw, X_fp16, K, i << 5, acc);
        }
    }

    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) {
        out_vals[bi] = warp_reduce_sum(acc[bi]) * tensor_scale;
    }
}

// ============================================================================
// 26. V8 BLACKWELL sm_120a KERNELS:
//     - GPU-side PLE conv-state reject splice (`splice_ple_conv_state_after_reject_gpu`)
//     - Single-W-read B=1..=8 GDN 4-way conv & QKV 3-way specializations (`_b{1,2,4,8}_sm120`)
//     - Wave-friendly 512-block GDN verify (`fused_linear_attn_verify_ckpt_w512_sm120_d128`)
//     - PDL-enabled fast `moe_group_experts_sm120`
//     - Fused persistent Top-K `lm_head`, shortlist Top-K, Stage-2 softmax/filter/Philox,
//       and 1-warp lossless stochastic speculative verification (100% CUDA Graph safe!)
// ============================================================================

// Single-W-read BF16 1-row/block GEMV helper supporting compile-time B_CONST up to 8 (128 threads).
template <int B_CONST, int S_B>
__device__ __forceinline__ void gemv_bf16_1row_block128_constb_smem(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X_f32,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int tid,
    float (&s_red)[S_B][4]
) {
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31
    const int k_vec = K >> 3;     // 8 BF16 elements = 16 bytes (uint4)
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    for (int i = tid; i < k_vec; i += 128) {
        const uint4 raw = ld_cs_u4(w_row + i);
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 w0 = __bfloat1622float2(bf2[0]);
        const float2 w1 = __bfloat1622float2(bf2[1]);
        const float2 w2 = __bfloat1622float2(bf2[2]);
        const float2 w3 = __bfloat1622float2(bf2[3]);
        const int k_base = i << 3;

        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const float* xb = X_f32 + (size_t)bi * K + k_base;
            const float4 x0 = *reinterpret_cast<const float4*>(xb);
            const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
            acc[bi] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[bi]))));
            acc[bi] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[bi]))));
        }
    }

    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) {
        const float ws = warp_reduce_sum(acc[bi]);
        if (lane == 0) s_red[bi][warp_id] = ws;
    }
    __syncthreads();

    if (tid < B_CONST) {
        Y[(size_t)tid * N + row] = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3];
    }
    __syncthreads();
}

// In-register 4-tap depthwise conv1d + SiLU + optional rolling checkpoint for `lane == 0`
// (loads conv_w/conv_state AFTER the GEMV finishes to minimize live register pressure!).
template <int B_CONST>
__device__ __forceinline__ void gdn_apply_conv1d_silu_lane0_sm120(
    const float (&qkv_vals)[B_CONST],
    const __nv_bfloat16* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ conv_ckpt_base,
    size_t conv_ckpt_slot_stride_elems,
    float* __restrict__ Y_qkv,
    int N_qkv,
    int row,
    int lane
) {
    if (lane != 0 || row >= N_qkv) return;
    const size_t st_off = (size_t)row * 3;
    const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)row * 4);
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);
    float s0 = conv_state[st_off];
    float s1 = conv_state[st_off + 1];
    float s2 = conv_state[st_off + 2];

    #pragma unroll
    for (int t = 0; t < B_CONST; ++t) {
        const float cur = qkv_vals[t];
        const float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, cur * w23.y)));
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (conv_ckpt_base != nullptr && t < B_CONST - 1) {
            float* ckpt = conv_ckpt_base + (size_t)t * conv_ckpt_slot_stride_elems + st_off;
            ckpt[0] = s0;
            ckpt[1] = s1;
            ckpt[2] = s2;
        }
        Y_qkv[(size_t)t * N_qkv + row] = silu_f(y);
    }

    conv_state[st_off]     = s0;
    conv_state[st_off + 1] = s1;
    conv_state[st_off + 2] = s2;
}

// V10-P4: BF16 1-row/block GEMV consuming PDL-hoisted first weight chunk `pre_bf16` (0 trailing barrier).
template <int B_CONST, int S_B>
__device__ __forceinline__ void gemv_bf16_1row_block128_constb_smem_prefetched(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X_f32,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int tid,
    float (&s_red)[S_B][4],
    const uint4& pre_bf16
) {
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31
    const int k_vec = K >> 3;     // 8 BF16 elements = 16 bytes (uint4)
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[B_CONST];
    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) acc[bi] = 0.0f;

    for (int i = tid; i < k_vec; i += 128) {
        const uint4 raw = (i == tid) ? pre_bf16 : ld_cs_u4_sm120(w_row + i);
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 w0 = __bfloat1622float2(bf2[0]);
        const float2 w1 = __bfloat1622float2(bf2[1]);
        const float2 w2 = __bfloat1622float2(bf2[2]);
        const float2 w3 = __bfloat1622float2(bf2[3]);
        const int k_base = i << 3;

        #pragma unroll
        for (int bi = 0; bi < B_CONST; ++bi) {
            const float* xb = X_f32 + (size_t)bi * K + k_base;
            const float4 x0 = *reinterpret_cast<const float4*>(xb);
            const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
            acc[bi] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[bi]))));
            acc[bi] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[bi]))));
        }
    }

    #pragma unroll
    for (int bi = 0; bi < B_CONST; ++bi) {
        const float ws = warp_reduce_sum(acc[bi]);
        if (lane == 0) s_red[bi][warp_id] = ws;
    }
    __syncthreads();

    if (tid < B_CONST) {
        Y[(size_t)tid * N + row] = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3];
    }
}

// ============================================================================
// V8-P4: STATELESS PHILOX-4x32-10, PERSISTENT FUSED LM_HEAD + TOP-K (K <= 32),
//        STAGE-2 SOFTMAX/MIN-P/TOP-P FILTER, AND 1-WARP LOSSLESS STOCHASTIC VERIFY
// ============================================================================

// Exact Salmon et al. (2011) Philox-4x32-10 uniform float in [0.0, 1.0) (bit-exact vs Rust ref!).
__device__ __forceinline__ float philox_u01_sm120(
    uint32_t seed_lo,
    uint32_t seed_hi,
    uint32_t step,
    uint32_t substream
) {
    uint32_t c0 = step;
    uint32_t c1 = substream;
    uint32_t c2 = 0u;
    uint32_t c3 = 0u;
    uint32_t k0 = seed_lo;
    uint32_t k1 = seed_hi;
    constexpr uint32_t M0 = 0xD2511F53u;
    constexpr uint32_t M1 = 0xCD9E8D57u;
    constexpr uint32_t W0 = 0x9E3779B9u;
    constexpr uint32_t W1 = 0xBB67AE85u;

    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t hi0 = __umulhi(M0, c0);
        const uint32_t lo0 = M0 * c0;
        const uint32_t hi1 = __umulhi(M1, c2);
        const uint32_t lo1 = M1 * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += W0;
        k1 += W1;
    }
    return static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);
}

// V10-P3: Zero-shuffle direct-fill warp-distributed register Top-K (2 <= eff_k <= 32) insertion:
//   - Direct-fill phase (`fill_cnt < eff_k`): writes directly to `lane == fill_cnt` with ZERO shuffles!
//     Computes exact `cur_min` ONCE when `fill_cnt == eff_k` (eliminates 100% of shortlist shuffle storms!).
//   - Steady-state phase (`fill_cnt == eff_k`): 1-compare fast reject `if (!(val > cur_min)) return;`
//     (handles `val <= cur_min` AND `NaN` with zero shuffle work!).
//   - Only on `val > cur_min`: evicts strict-total-order min lane `(wv, -wi, -wl)` and refreshes `cur_min`.
__device__ __forceinline__ void warp_topk_insert_sm120(
    float val,
    int32_t row,
    int eff_k,
    int lane,
    float& tk_v,
    int32_t& tk_i,
    float& cur_min,
    int& fill_cnt
) {
    if (isnan(val)) return;

    if (eff_k == 1) {
        if (lane == 0) {
            argmax_update_sm120(tk_v, tk_i, val, row);
        }
        return;
    }

    const float pos_inf = __int_as_float(0x7f800000);
    if (fill_cnt < eff_k) {
        if (lane == fill_cnt) {
            tk_v = val;
            tk_i = row;
        }
        ++fill_cnt;
        if (fill_cnt == eff_k) {
            float nm = (lane < eff_k) ? tk_v : pos_inf;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                nm = fminf(nm, __shfl_xor_sync(0xffffffffu, nm, off));
            }
            cur_min = nm;
        }
        return;
    }

    if (!(val >= cur_min)) return;

    float wv = (lane < eff_k) ? tk_v : pos_inf;
    int32_t wi = (lane < eff_k) ? tk_i : -1;
    int wl = lane;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
        const int ol = __shfl_xor_sync(0xffffffffu, wl, off);
        if ((ov < wv) || (ov == wv && (oi > wi || (oi == wi && ol > wl)))) {
            wv = ov;
            wi = oi;
            wl = ol;
        }
    }
    if (val > wv || (val == wv && row < wi)) {
        if (lane == wl) {
            tk_v = val;
            tk_i = row;
        }
    }
    float nm = (lane < eff_k) ? tk_v : pos_inf;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        nm = fminf(nm, __shfl_xor_sync(0xffffffffu, nm, off));
    }
    cur_min = nm;
}

// V10-P3: Low-barrier merge of `num_warps` (4 or 8) warps' register Top-K candidates into exact
// descending `out_vals[0..top_k-1]`, `out_ids[0..top_k-1]`:
//   - `eff_k == 1`: single-pass 8-warp max reduction with ONLY 1 `__syncthreads()` per token
//     (distinct `col_slot = bi` eliminates trailing sync across batched tokens!).
//   - `eff_k > 1`: in-register 32-lane descending bitonic sort per warp + 1 `__syncthreads()` +
//     warp-0 O(eff_k) sorted-cursor merge (cuts 65 barriers -> 1-2 barriers per token, 0 spills!).
__device__ __forceinline__ void block_merge_warps_topk_sm120(
    float tk_v,
    int32_t tk_i,
    int eff_k,
    int top_k,
    int tid,
    int warp_id,
    int lane,
    int num_warps,
    int col_slot,
    bool need_trailing_sync,
    float (&s_sorted_v)[8][32],
    int32_t (&s_sorted_i)[8][32],
    float* out_vals,
    int32_t* out_ids
) {
    const float neg_inf = -__int_as_float(0x7f800000);
    float my_v = (lane < eff_k) ? tk_v : neg_inf;
    int32_t my_i = (lane < eff_k) ? tk_i : 0x7fffffff;

    // Fast path for top_k == 1: single-pass 8-warp reduction with ONLY 1 __syncthreads()!
    if (eff_k == 1) {
        if (lane == 0) {
            s_sorted_v[warp_id][col_slot] = my_v;
            s_sorted_i[warp_id][col_slot] = my_i;
        }
        __syncthreads();
        if (tid < 32) {
            float bv = (tid < num_warps) ? s_sorted_v[tid][col_slot] : neg_inf;
            int32_t bi = (tid < num_warps) ? s_sorted_i[tid][col_slot] : 0x7fffffff;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                argmax_update_sm120(bv, bi, ov, oi);
            }
            if (tid == 0) {
                out_vals[0] = bv;
                out_ids[0] = (bi == 0x7fffffff) ? -1 : bi;
                for (int r = 1; r < top_k; ++r) {
                    out_vals[r] = neg_inf;
                    out_ids[r] = -1;
                }
            }
        }
        return;
    }

    // Per-warp 32-lane descending bitonic sort in registers (0 barriers, 0 spills).
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir_asc = ((lane & k) != 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, my_v, j);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, my_i, j);
            const bool lane_is_lo = ((lane & j) == 0);
            const bool other_better = (ov > my_v) || (ov == my_v && oi < my_i);
            const bool want_better = (lane_is_lo != dir_asc);
            if (want_better ? other_better : (!other_better && (ov != my_v || oi != my_i))) {
                my_v = ov;
                my_i = oi;
            }
        }
    }

    if (lane < eff_k) {
        s_sorted_v[warp_id][lane] = my_v;
        s_sorted_i[warp_id][lane] = my_i;
    }
    __syncthreads();

    if (tid < 32) {
        int cur = 0;
        float wv = (tid < num_warps) ? s_sorted_v[tid][0] : neg_inf;
        int32_t wi = (tid < num_warps) ? s_sorted_i[tid][0] : 0x7fffffff;
        for (int r = 0; r < eff_k; ++r) {
            float bv = wv;
            int32_t bi = wi;
            int bw = tid;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                const int ow = __shfl_down_sync(0xffffffffu, bw, off);
                if ((ov > bv) || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                    bw = ow;
                }
            }
            const int win_w = __shfl_sync(0xffffffffu, bw, 0);
            if (tid == 0) {
                out_vals[r] = bv;
                out_ids[r] = (bi == 0x7fffffff) ? -1 : bi;
            }
            if (tid == win_w) {
                ++cur;
                if (cur < eff_k) {
                    wv = s_sorted_v[tid][cur];
                    wi = s_sorted_i[tid][cur];
                } else {
                    wv = neg_inf;
                    wi = 0x7fffffff;
                }
            }
        }
        if (tid == 0) {
            for (int r = eff_k; r < top_k; ++r) {
                out_vals[r] = neg_inf;
                out_ids[r] = -1;
            }
        }
    }
    if (need_trailing_sync) {
        __syncthreads();
    }
}

// Legacy 4-warp helper (dead s_cand_v/s_cand_i writes & redundant barrier removed).
__device__ __forceinline__ void block128_merge_4warp_topk_sm120(
    float tk_v,
    int32_t tk_i,
    int eff_k,
    int top_k,
    int tid,
    int warp_id,
    int lane,
    float (&s_wv)[4],
    int32_t (&s_wi)[4],
    int (&s_wt)[4],
    int& s_win_t,
    float* out_vals,
    int32_t* out_ids
) {
    const float neg_inf = -__int_as_float(0x7f800000);
    float my_v = (lane < eff_k) ? tk_v : neg_inf;
    int32_t my_i = (lane < eff_k) ? tk_i : 0x7fffffff;

    if (eff_k == 1) {
        if (lane == 0) {
            s_wv[warp_id] = my_v;
            s_wi[warp_id] = my_i;
        }
        __syncthreads();
        if (tid < 32) {
            float bv = (tid < 4) ? s_wv[tid] : neg_inf;
            int32_t bi = (tid < 4) ? s_wi[tid] : 0x7fffffff;
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                argmax_update_sm120(bv, bi, ov, oi);
            }
            if (tid == 0) {
                out_vals[0] = bv;
                out_ids[0] = (bi == 0x7fffffff) ? -1 : bi;
                for (int r = 1; r < top_k; ++r) {
                    out_vals[r] = neg_inf;
                    out_ids[r] = -1;
                }
            }
        }
        __syncthreads();
        return;
    }

    for (int r = 0; r < eff_k; ++r) {
        float bv = my_v;
        int32_t bi = my_i;
        int bt = tid;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            const int ot = __shfl_down_sync(0xffffffffu, bt, off);
            if ((ov > bv) || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bt = ot;
            }
        }
        if (lane == 0) {
            s_wv[warp_id] = bv;
            s_wi[warp_id] = bi;
            s_wt[warp_id] = bt;
        }
        __syncthreads();

        if (tid < 32) {
            float wv = (tid < 4) ? s_wv[tid] : neg_inf;
            int32_t wi = (tid < 4) ? s_wi[tid] : 0x7fffffff;
            int wt = (tid < 4) ? s_wt[tid] : -1;
            #pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, wv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
                const int ot = __shfl_down_sync(0xffffffffu, wt, off);
                if ((ov > wv) || (ov == wv && oi < wi)) {
                    wv = ov;
                    wi = oi;
                    wt = ot;
                }
            }
            if (tid == 0) {
                out_vals[r] = wv;
                out_ids[r] = (wi == 0x7fffffff) ? -1 : wi;
                s_win_t = wt;
            }
        }
        __syncthreads();

        if (tid == s_win_t) {
            my_v = neg_inf;
            my_i = 0x7fffffff;
        }
    }

    if (tid == 0) {
        for (int r = eff_k; r < top_k; ++r) {
            out_vals[r] = neg_inf;
            out_ids[r] = -1;
        }
    }
    __syncthreads();
}

// V12-B: Scalar-register, zero-stack, zero-spill 3x-occupancy NVFP4 `lm_head` + Stage-1 Top-K
// (`1 <= top_k <= 32`) for ALL `B = 1..=8`:
//   - Unions `s_x[8][256]` (32 KiB) with `s_sorted_v/i` (2 KiB) + 256B warp-uniform `s_cur_min[8][8]`
//     so total SMEM is 33,024 B -> fits 3 blocks/SM in 100 KiB SMEM on Blackwell sm_120a!
//   - Explicit scalar registers (`tk_v0..7`, `tk_i0..7`, `acc0..7`) eliminate the V9 128B local stack
//     frame (LDL/STL on every inner FMA!) and read the 286 MB vocab ONCE for B = 5..=8!
//   - Streams weights via Blackwell 256-bit `ld_cs_u8_v8_sm120` (32B aligned) / `ld_cs_u4_sm120`!
// Grid: (510, 1, 1) (3 blocks/SM across 170 SMs), Block: (256, 1, 1).
__device__ __forceinline__ float dot16_h2_smem_sm120(
    __half2 w0, __half2 w1, __half2 w2, __half2 w3,
    __half2 w4, __half2 w5, __half2 w6, __half2 w7,
    const uint4* __restrict__ s_x_row,
    int s_lo,
    int s_hi,
    float sc,
    float acc
) {
    const uint4 xr0 = s_x_row[s_lo];
    const uint4 xr1 = s_x_row[s_hi];
    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
    __half2 a = __hmul2(w0, x0[0]);
    a = __hfma2(w1, x0[1], a); a = __hfma2(w2, x0[2], a); a = __hfma2(w3, x0[3], a);
    a = __hfma2(w4, x1[0], a); a = __hfma2(w5, x1[1], a); a = __hfma2(w6, x1[2], a);
    a = __hfma2(w7, x1[3], a);
    const float2 f = __half22float2(a);
    return fmaf(f.x + f.y, sc, acc);
}

// ============================================================================
// V9: SINGLE-GRAPH MULTI-STEP MTP KERNELS + PING-PONG S_A/S_B & COMPACT REPLAY
// ============================================================================

// ============================================================================
// V13 (Wave 1A): WEIGHT-RESIDENT hc_down, STAGED / EXPERT-MAJOR MoE, FUSED T=0.2 STOCHASTIC
// REDUCE+VERIFY, %globaltimer TELEMETRY, AND 16-SLOT CONTINUOUS-BATCHING DECODE KERNELS
// ============================================================================

// One 16-weight NVFP4 group (8 bytes held in two 32-bit registers) against 16 FP16 activations
// (2 x uint4), FP16x2 chain. Bytes are extracted with shifts so the weights never need an
// addressable (local-memory) copy when they stay resident across a token loop.
__device__ __forceinline__ float dot16_fp4_h2_regs_v13_sm120(
    uint32_t w_lo, uint32_t w_hi, const uint4& xr0, const uint4& xr1
) {
    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
    __half2 a = __hmul2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo)), x0[0]);
    a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 8)), x0[1], a);
    a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 16)), x0[2], a);
    a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 24)), x0[3], a);
    a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi)), x1[0], a);
    a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 8)), x1[1], a);
    a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 16)), x1[2], a);
    a = __hfma2(decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 24)), x1[3], a);
    const float2 f = __half22float2(a);
    return f.x + f.y;
}

// V13-5: Fused 510-partial top-32 reduce + T softmax + top-k/top-p filter + lossless stochastic
// speculative verify (`min(1, p_target / p_draft)`) for B = k_drafts + 1 <= 8 in ONE block:
//   - Replaces `gpu_topk_softmax_filter_reduce` (grid B) + `gpu_mtp_stochastic_verify` (1 warp),
//     keeping all B filtered target distributions in SMEM (no global round trip, one launch).
//   - O(1)-per-round 4-cursor merge over <= 1024 descending partial lists (tid, tid + 256,
//     tid + 512, tid + 768), identical ordering to the reference (value desc, id asc).
//   - Emits per-position telemetry over the T-softmax of the merged top-k (before min_p/top_p):
//     top1_prob, margin = p1 - p2, entropy_top32 = -sum p ln p; greedy (T = 0) -> (1, 1, 0).
// Grid: (1, 1, 1), Block: (256, 1, 1).
__device__ __forceinline__ void stoch_head_v13_sm120(
    const float* __restrict__ p_vals, const int32_t* __restrict__ p_ids,
    int p, int cur, int num_partials, int partial_top_k, float& v, int32_t& id
) {
    v = -__int_as_float(0x7f800000);
    id = 0x7fffffff;
    if (p < num_partials && cur < partial_top_k) {
        const size_t off = (size_t)p * partial_top_k + cur;
        const int32_t cid = p_ids[off];
        const float cv = p_vals[off];
        if (cid >= 0 && cid != 0x7fffffff && isfinite(cv)) {
            v = cv;
            id = cid;
        }
    }
}

__device__ __forceinline__ void stoch_pick_v13_sm120(
    float& bv, int32_t& bi, int& bq, float v, int32_t id, int q
) {
    if ((v > bv) || (v == bv && id < bi)) {
        bv = v;
        bi = id;
        bq = q;
    }
}

// Causal 4-tap depthwise conv + SiLU over the single-stream `[8192, 3]` shift register
// `st[ch * 3 + 0..2] = [x(t-3), x(t-2), x(t-1)]` (same layout and FMA order as
// `gdn_apply_conv1d_silu_lane0_sm120`). Returns the SiLU output and the two entries that survive
// the shift (`s1`, `s2`) so the writer can store `[s1, s2, x0]` without re-reading.
__device__ __forceinline__ float gdn_shift_conv_silu_v13_sm120(
    const float* st, const __nv_bfloat16* __restrict__ conv_w,
    int ch, float x0, float& s1, float& s2
) {
    const float* r = st + (size_t)ch * 3;
    const float s0 = r[0];
    s1 = r[1];
    s2 = r[2];
    const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4);
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);
    return silu_f(fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, x0 * w23.y))));
}

// Native Blackwell sm_120a (NVIDIA RTX 5090 / GB202, 170 SMs, 96 MiB L2, 100 KiB SMEM/SM)
// V9 Tensor Core Prefill & Pure-BF16 Vision Kernels for Qwen4-35B-A3B-NVFP4 + Qwen3-VL ViT.
//
// Standalone compilation:
//   nvcc -cubin -arch=sm_120a -O3 --use_fast_math --ptxas-options=-v \
//       crates/qwen4-kernels/kernels/qwen4_sm120_prefill.cu -o /tmp/prefill_v9.cubin
//
// Also cleanly #include-able at the end of qwen4_sm120.cu:
//   - Protected by `#pragma once`
//   - All internal helpers prefixed with `v9p_` (zero symbol collisions!)
//   - Every kernel <= 64 KiB static SMEM, 0 bytes register spills, NO tcgen05/TMEM.

// ============================================================================
// INTERNAL BLACKWELL sm_120a HELPERS (v9p_ prefixed for zero include collisions)
// ============================================================================

__device__ __forceinline__ void v9p_pdl_wait_primary() {
#if defined(QWEN4_ENABLE_PDL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void v9p_pdl_launch_dependents() {
#if defined(QWEN4_ENABLE_PDL) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ bool v9p_elect_one() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t pred = 0;
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  elect.sync _|p, 0xffffffff;\n"
        "  selp.u32 %0, 1, 0, p;\n"
        "}\n"
        : "=r"(pred)
    );
    return pred != 0;
#else
    return (threadIdx.x & 31) == 0;
#endif
}

__device__ __forceinline__ float v9p_silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float v9p_sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float v9p_warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float v9p_warp_reduce_sum_all(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float v9p_decode_e2m1_reg(uint32_t nib) {
    uint32_t sign = (nib & 8u) << 28;
    uint32_t mag = nib & 7u;
    uint32_t f_bits = (mag >= 2u)
        ? (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22))
        : (mag * 0x3F000000u);
    return __uint_as_float(sign | f_bits);
}

__device__ __forceinline__ __half2 v9p_decode_fp4x2_to_h2(uint8_t byte) {
#if !defined(QWEN4_FP4_USE_REG_DECODE) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    return __half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1));
#else
    return __floats2half2_rn(v9p_decode_e2m1_reg(byte & 0xFu), v9p_decode_e2m1_reg(byte >> 4));
#endif
}

__device__ __forceinline__ float2 v9p_fp8x2_to_f2(uint16_t pair) {
    __half2 h = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3));
    return __half22float2(h);
}

__device__ __forceinline__ __half v9p_fp8_to_half(uint8_t b) {
    return __half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3));
}

__device__ __forceinline__ uint32_t v9p_pack_h2_u32(__half2 h) {
    uint32_t u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*reinterpret_cast<const uint32_t*>(&h)));
    return u;
}

__device__ __forceinline__ uint32_t v9p_pack_bf2_u32(__nv_bfloat162 b) {
    uint32_t u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "r"(*reinterpret_cast<const uint32_t*>(&b)));
    return u;
}

__device__ __forceinline__ uint32_t v9p_pack_2bf_u32(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    __nv_bfloat162 p(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ void v9p_mma_m16n8k16_f16(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float& d0, float& d1, float& d2, float& d3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void v9p_mma_m16n8k16_bf16(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float& d0, float& d1, float& d2, float& d3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Ampere+ asynchronous global -> shared copies (cp.async) for 2-stage double-buffered K-loops.
// `src_bytes` < 16 zero-fills the remainder (src_bytes = 0 writes a zero row for padded tokens).
__device__ __forceinline__ void v9p_cp_async_ca_16(void* smem_dst, const void* gmem_src, uint32_t src_bytes) {
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes) : "memory"
    );
}

__device__ __forceinline__ uint64_t v9p_make_evict_first_policy() {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

// Streaming 16-byte cp.async with explicit `.cg` (L1 bypass + L2 cache hint).
__device__ __forceinline__ void v9p_cp_async_cg_16_evict_first(void* smem_dst, const void* gmem_src, uint64_t policy) {
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
        :: "r"(dst), "l"(gmem_src), "l"(policy) : "memory"
    );
}

// 16-byte cp.async `.ca` (L1+L2 cached) with explicit L2 cache hint (matches its name: `.ca`, never `.cg`).
__device__ __forceinline__ void v9p_cp_async_ca_16_evict_first(void* smem_dst, const void* gmem_src, uint64_t policy) {
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile(
        "cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
        :: "r"(dst), "l"(gmem_src), "l"(policy) : "memory"
    );
}

// Blackwell 1D TMA bulk copy helper (exp-041: 246.60 GB/s persistent 1D TMA vs 200-219 GB/s cp.async.cg cap).
__device__ __forceinline__ void v9p_tma_mbarrier_init_sm120(uint64_t* mbar, uint32_t count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(addr), "r"(count) : "memory");
#else
    (void)mbar;
    (void)count;
#endif
}

__device__ __forceinline__ void v9p_tma_mbarrier_expect_tx_sm120(uint64_t* mbar, uint32_t bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(addr), "r"(bytes) : "memory");
#else
    (void)mbar;
    (void)bytes;
#endif
}

__device__ __forceinline__ void v9p_tma_cp_async_bulk_1d_sm120(
    void* smem_dst, const void* gmem_src, uint32_t bytes, uint64_t* mbar
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
        :: "r"(dst), "l"(gmem_src), "r"(bytes), "r"(mb) : "memory"
    );
#else
    (void)smem_dst;
    (void)gmem_src;
    (void)bytes;
    (void)mbar;
#endif
}

__device__ __forceinline__ void v9p_tma_mbarrier_wait_parity_sm120(uint64_t* mbar, uint32_t phase) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t mb = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        "L_TMA_WAIT_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
        "@!p bra L_TMA_WAIT_%=;\n\t"
        "}\n\t"
        :: "r"(mb), "r"(phase) : "memory"
    );
#else
    (void)mbar;
    (void)phase;
    __syncthreads();
#endif
}

// Zero-fill 16-byte streaming copy with L1 bypass + L2::evict_first
// (used by 286 MB/step lm_head kernels so streaming vocab weights never evict KV/SSM from L2).
__device__ __forceinline__ void v9p_cp_async_cg_16_zfill_evict_first(
    void* smem_dst, const void* gmem_src, uint32_t src_bytes, uint64_t policy
) {
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem_dst);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes), "l"(policy) : "memory"
    );
#else
    asm volatile(
        "cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes), "l"(policy) : "memory"
    );
#endif
}

// Zero-extra-SMEM XOR swizzles for GDN chunk64 prefill tiles (eliminates ~1.9M bank conflicts/layer).
__device__ __forceinline__ int v9p_swz_bf16(int row, int col) {
    return col ^ ((row & 7) << 3);
}
__device__ __forceinline__ int v9p_swz_f32_m(int row, int col) {
    return col ^ ((row & 7) << 2);
}
__device__ __forceinline__ int v9p_swz_f32_s(int ki, int dv) {
    return dv ^ ((ki & 15) << 1);
}

__device__ __forceinline__ void v9p_cp_async_ca_4_evict_first(void* smem_dst, const void* gmem_src, uint64_t policy) {
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile(
        "cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2;"
        :: "r"(dst), "l"(gmem_src), "l"(policy) : "memory"
    );
}

__device__ __forceinline__ void v9p_cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

// Waits until at most N committed cp.async groups are still in flight.
template <int N>
__device__ __forceinline__ void v9p_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

// ============================================================================
// FAMILY 1: W4A16 MIXED-PRECISION TENSOR CORE GROUPED MoE (mma.m16n8k16)
// ============================================================================

// ============================================================================
// FAMILY 2: CHUNKWISE PARALLEL WY GATED DELTANET (C = 64, BF16 MMA) + 2D CONV1D
// ============================================================================

// ============================================================================
// FAMILY 3: BF16 TENSOR CORE FLASHATTENTION-2 (QSA D=256 FP8 KV & ViT D=72)
// ============================================================================

// ============================================================================
// FAMILY 4: PARALLEL LAYER-1 PLE PREFILL + PURE-BF16 VECTORIZED ViT KERNELS
// ============================================================================

// ============================================================================
// V13-7: SINGLE-LAUNCH PER-TOKEN-SCALED NVFP4 PREFILL GEMM (moe.shared_down_proj)
// ============================================================================

// One 16-weight NVFP4 group (8 bytes) against 16 FP16 activations (2 x uint4), FP16x2 chain.
__device__ __forceinline__ float v9p_v13_dot16_fp4_h2(const uint8_t* b, const uint4& xr0, const uint4& xr1) {
    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
    __half2 a = __hmul2(v9p_decode_fp4x2_to_h2(b[0]), x0[0]);
    a = __hfma2(v9p_decode_fp4x2_to_h2(b[1]), x0[1], a);
    a = __hfma2(v9p_decode_fp4x2_to_h2(b[2]), x0[2], a);
    a = __hfma2(v9p_decode_fp4x2_to_h2(b[3]), x0[3], a);
    a = __hfma2(v9p_decode_fp4x2_to_h2(b[4]), x1[0], a);
    a = __hfma2(v9p_decode_fp4x2_to_h2(b[5]), x1[1], a);
    a = __hfma2(v9p_decode_fp4x2_to_h2(b[6]), x1[2], a);
    a = __hfma2(v9p_decode_fp4x2_to_h2(b[7]), x1[3], a);
    const float2 f = __half22float2(a);
    return f.x + f.y;
}

// ============================================================================
// V14 (Wave 3A-1-Decode): MEGA-FUSED sm_120a DECODE KERNELS
// ============================================================================

// ============================================================================
// V14.1: K = 8192 WEIGHT-RESIDENT SMALL-N GEMV, GATED MoE SHARED DOWN, MULTI-SLOT LAYER-1 PLE
// ============================================================================

// ============================================================================
// V15 (Wave 5A): DFlash2 DRAFT GPU KERNELS (BF16, 2048-TOKEN SLIDING-WINDOW KV RING)
//                + B = 8 EXPERT-MAJOR MoE (8 ROWS / BLOCK, CHUNK-OF-4 TOKEN REUSE)
// ============================================================================
// Fixed DFlash2 geometry: hidden 2048, 16 Q / 2 KV heads, head_dim 128 (full NeoX RoPE),
// QKV row stride 2560 (`Q 0..2048 | K 2048..2304 | V 2304..2560`), ring slot `pos & 2047`.
// CPU references: `fused_ops::dflash2_*_ref` and `fused_ops::moe_expert_major_v15_parity_ref`.

// Exact BF16x2 (packed in one 32-bit register) -> two FP32 (low half first) via bit shifts, so
// packed vector loads never need an addressable (local-memory) copy.
__device__ __forceinline__ float2 bf16x2_bits_to_f2_v15_sm120(uint32_t u) {
    return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u));
}

// Exact FP64 inv_freq table for DFlash2 RoPE (`rope_theta = 10_000_000.0`, `head_dim = 128`, 64 pairs).
// Eliminates 1/64-rate runtime FP64 exp()/log() calls (`75.1 us -> ~2.5 us`) while preserving
// full IEEE-754 double-precision phase accuracy at 512K..1M context.
static __constant__ double kDflash2InvFreq64[64] = {
    1.00000000000000000e+00, 7.77365030238775789e-01, 6.04296390238132752e-01, 4.69758881670649220e-01,
    3.65174127254837666e-01, 2.83873596475875456e-01, 2.20673406908458991e-01, 1.71543789634287902e-01,
    1.33352143216332403e-01, 1.03663292843769808e-01, 8.05842187761481588e-02, 6.26433536656885587e-02,
    4.86967525165863183e-02, 3.78551524925862942e-02, 2.94272717620928173e-02, 2.28757320031839489e-02,
    1.77827941003892258e-02, 1.38237222735789964e-02, 1.07460782832131761e-02, 8.35362546957825643e-03,
    6.49381631576211038e-03, 5.04806571666746931e-03, 3.92418975848453540e-03, 3.05052789026702582e-03,
    2.37137370566165582e-03, 1.84342299240910948e-03, 1.43301257023696225e-03, 1.11397385999480224e-03,
    8.65964323360065278e-04, 6.73170382414498350e-04, 5.23299114681494409e-04, 4.06794432108304523e-04,
    3.16227766016837831e-04, 2.45824406892019491e-04, 1.91095297497044048e-04, 1.48550801717277397e-04,
    1.15478198468945849e-04, 8.97687132447313817e-05, 6.97830584859865540e-05, 5.42469093701132573e-05,
    4.21696503428581885e-05, 3.27812115139345918e-05, 2.54829674797934506e-05, 1.98095677855033633e-05,
    1.53992652605949151e-05, 1.19708503049572880e-05, 9.30572040929699043e-06, 7.23394162736674305e-06,
    5.62341325190349290e-06, 4.37144481261108823e-06, 3.39820832894255588e-06, 2.64164832038609264e-06,
    2.05352502645714437e-06, 1.59633854428794284e-06, 1.24093776075171910e-06, 9.64661619911198082e-07,
    7.49894209332455742e-07, 5.82941534713606898e-07, 4.53158363760081899e-07, 3.52269465147309970e-07,
    2.73841963426435769e-07, 2.12875166179637211e-07, 1.65481709994317977e-07, 1.28639694493697462e-07,
};

// Volatile 128-bit shared-memory load: the weights staged in SMEM are loop-invariant, so a plain
// load would let the compiler hoist all 64 FP4 decodes of a row out of the chunk loop (128 live
// half2 registers -> spills). The volatile load keeps the decode inside each 4-token chunk.
__device__ __forceinline__ uint4 lds_u4_volatile_v15_sm120(const uint4* p) {
    uint4 v;
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ld.volatile.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(addr));
    return v;
}

// One 16-weight NVFP4 group pre-decoded to 8 half2 (decoded ONCE per chunk of tokens).
struct Fp4GroupH2V15 {
    __half2 w[8];
};

__device__ __forceinline__ Fp4GroupH2V15 decode_fp4_group_h2_v15_sm120(uint32_t w_lo, uint32_t w_hi) {
    Fp4GroupH2V15 g;
    g.w[0] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo));
    g.w[1] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 8));
    g.w[2] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 16));
    g.w[3] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_lo >> 24));
    g.w[4] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi));
    g.w[5] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 8));
    g.w[6] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 16));
    g.w[7] = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(w_hi >> 24));
    return g;
}

// Same FP16x2 chain as `dot16_fp4_h2_regs_v13_sm120`, on a pre-decoded group.
__device__ __forceinline__ float dot16_pre_h2_v15_sm120(const Fp4GroupH2V15& g, const uint4& xr0, const uint4& xr1) {
    const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
    const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
    __half2 a = __hmul2(g.w[0], x0[0]);
    a = __hfma2(g.w[1], x0[1], a);
    a = __hfma2(g.w[2], x0[2], a);
    a = __hfma2(g.w[3], x0[3], a);
    a = __hfma2(g.w[4], x1[0], a);
    a = __hfma2(g.w[5], x1[1], a);
    a = __hfma2(g.w[6], x1[2], a);
    a = __hfma2(g.w[7], x1[3], a);
    const float2 f = __half22float2(a);
    return f.x + f.y;
}

// Applies one gate group and the matching up group (same K slice, each FP4-decoded ONCE) to the
// `n <= 4` chunk tokens. `xq` is the uint4 index (within a 2048-wide FP16 row) of the slice's first
// 8 activations; each token's X slice is loaded once for both dots. The token loop is not unrolled
// (accumulators update through predicated FMAs on compile-time indices), so only one token's
// activations are in flight and the kernel stays inside 64 registers with zero local memory.
__device__ __forceinline__ void moe_gate_up_group_chunk4_v15_sm120(
    uint32_t g_lo, uint32_t g_hi, float gs,
    uint32_t u_lo, uint32_t u_hi, float us,
    const __half* __restrict__ X_fp16,
    const int (&ent)[4], int n, int xq,
    float (&g_acc)[4], float (&u_acc)[4]
) {
    const Fp4GroupH2V15 gw = decode_fp4_group_h2_v15_sm120(g_lo, g_hi);
    const Fp4GroupH2V15 uw = decode_fp4_group_h2_v15_sm120(u_lo, u_hi);
    #pragma unroll 1
    for (int t = 0; t < n; ++t) {
        const int e_t = (t == 0) ? ent[0] : (t == 1) ? ent[1] : (t == 2) ? ent[2] : ent[3];
        const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)(e_t >> 3) * 2048);
        const uint4 x0 = x_u4[xq];
        const uint4 x1 = x_u4[xq + 1];
        const float gd = dot16_pre_h2_v15_sm120(gw, x0, x1);
        const float ud = dot16_pre_h2_v15_sm120(uw, x0, x1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (i == t) {
                g_acc[i] = fmaf(gd, gs, g_acc[i]);
                u_acc[i] = fmaf(ud, us, u_acc[i]);
            }
        }
    }
}

// ============================================================================
// V16 (Wave 6A): DFlash2 FP8 GEMV, B = 8 shortlist NVFP4 lm_head Top-K, BF16-slot MoE.
// CPU references: `fused_ops::dflash2_gemv_fp8_b8_ref`, `fused_ops::shortlist_lmhead_topk_b8_ref`,
// `fused_ops::moe_bf16slot_reduce_ref`.
// ============================================================================

// One 32-weight NVFP4 chunk `c` (16 packed bytes + 2 FP8 group scales) against the SMEM-staged
// FP16 X of tokens 0..B-1, using the `gemv_nvfp4_lmhead_topk_batched_sm120` FP16x2 chain.
__device__ __forceinline__ void lmhead_chunk32_b8_v16_sm120(
    const uint4& raw, float2 sc, int c, const uint4 (*__restrict__ s_x)[256], int B,
    float& acc0, float& acc1, float& acc2, float& acc3,
    float& acc4, float& acc5, float& acc6, float& acc7
) {
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int s_lo = smem_x_swiz_u4_sm120(c, 2 * h);
        const int s_hi = smem_x_swiz_u4_sm120(c, 2 * h + 1);
        const float s = (h == 0) ? sc.x : sc.y;
        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8 * h + 0]);
        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[8 * h + 1]);
        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[8 * h + 2]);
        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[8 * h + 3]);
        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[8 * h + 4]);
        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[8 * h + 5]);
        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[8 * h + 6]);
        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[8 * h + 7]);
        acc0 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, s_x[0], s_lo, s_hi, s, acc0);
        if (B > 1) acc1 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, s_x[1], s_lo, s_hi, s, acc1);
        if (B > 2) acc2 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, s_x[2], s_lo, s_hi, s, acc2);
        if (B > 3) acc3 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, s_x[3], s_lo, s_hi, s, acc3);
        if (B > 4) acc4 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, s_x[4], s_lo, s_hi, s, acc4);
        if (B > 5) acc5 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, s_x[5], s_lo, s_hi, s, acc5);
        if (B > 6) acc6 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, s_x[6], s_lo, s_hi, s, acc6);
        if (B > 7) acc7 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, s_x[7], s_lo, s_hi, s, acc7);
    }
}

// ============================================================================
// V17 (Wave 7A): Tensor Core `mma.sync.aligned.m16n8k16` GEMVs for B = 1..8 tokens.
// CPU references: `fused_ops::gemv_nvfp4_tc_b8_v17_ref`,
// `fused_ops::fused_gdn_in_proj_4way_conv_tc_b8_v17_ref`, `fused_ops::fused_qkv_proj_3way_tc_b8_v17_ref`,
// `fused_ops::hc_down_nvfp4_k8192_b8_v17_ref`, `fused_ops::dflash2_gemv_fp8_tc_b8_v17_ref`,
// `fused_ops::fused_top8_and_shared_down_v17_ref`.
//
// Y[B, N] = X[B, K] . W[N, K]^T maps onto m16n8k16 as A = W tile (16 rows x 16 k, row-major),
// B = X^T tile (16 k x 8 tokens), D = Y^T tile (16 rows x 8 tokens, FP32), so B <= 8 tokens fill
// the MMA N = 8 with no M padding. PTX fragment layout for lane l (g = l >> 2, t = l & 3):
//   a0 = (row g, k 2t..2t+1)   a1 = (row g+8, k 2t..2t+1)
//   a2 = (row g, k 2t+8..2t+9) a3 = (row g+8, k 2t+8..2t+9)
//   b0 = (k 2t..2t+1, token g) b1 = (k 2t+8..2t+9, token g)
//   d0, d1 = (row g, tokens 2t, 2t+1)   d2, d3 = (row g+8, tokens 2t, 2t+1)
// The MMA sums over k, so any permutation of k applied identically to A and B is exact. Each
// block = 16 rows; its 4 warps take 64-wide K chunks c = warp, warp + 4, ... (4 MMAs per chunk).
// ============================================================================

// D = A . B with C = 0 (FP16 inputs, FP32 accumulate).
__device__ __forceinline__ void mma_m16n8k16_f16_v17_sm120(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
    float& d0, float& d1, float& d2, float& d3
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.0f));
}

// acc += A . B (BF16 inputs, FP32 accumulate in place).
__device__ __forceinline__ void mma_m16n8k16_bf16_v17_sm120(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float (&acc)[4]
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// One NVFP4 byte (low nibble = lower k) -> exact FP16x2 bits (low half = lower k).
__device__ __forceinline__ uint32_t fp4x2_to_h2_bits_v17_sm120(uint32_t byte) {
    const __half2_raw r = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(byte & 0xFFu));
    return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

// Two FP8 E4M3 bytes (low byte = lower k) -> exact BF16x2 bits (every E4M3 value is a BF16 value).
__device__ __forceinline__ uint32_t fp8x2_to_bf16x2_bits_v17_sm120(uint32_t pair) {
    const float2 f = fp8x2_to_f2(static_cast<uint16_t>(pair & 0xFFFFu));
    const __nv_bfloat162_raw r = __floats2bfloat162_rn(f.x, f.y);
    return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

// Per-lane NVFP4 weight stream of one 16-row tile: rows lo = row_base + g and hi = lo + 8.
// A 64-wide chunk c is 32 bytes per row = two 16-byte spans (groups 4c, 4c+1 and 4c+2, 4c+3).
// Each lane t = lane & 3 in 4-lane group g issues ONE 128-bit uint4 load:
//   t == 0: w_lo span 0 (16B)    t == 1: w_lo span 1 (16B)
//   t == 2: w_hi span 0 (16B)    t == 3: w_hi span 1 (16B)
// And only t == 0 loads s_lo[c], t == 1 loads s_hi[c] (4x fewer weight AND scale LDGs!).
struct Nvfp4TcStreamV17Sm120 {
    const uint4* w_ptr;
    const uint32_t* s_ptr;
    uint4 wv;
    uint32_t sv;
};

// V18: L2::evict_last 32-bit load for L2-pinned weights (the 32K shortlist lm_head rows).
__device__ __forceinline__ uint32_t ld_evict_last_u32_v18_sm120(const uint32_t* ptr) {
    uint32_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_last_sm120();
    asm volatile("ld.global.nc.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(ptr), "l"(pol));
#else
    v = *ptr;
#endif
    return v;
}

// Batch 3: L2::evict_last 128-bit load for L2-pinned shortlist weights (4x fewer LDGs).
__device__ __forceinline__ uint4 ld_evict_last_u4_v18_sm120(const uint4* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_last_sm120();
    asm volatile(
        "ld.global.nc.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(pol)
    );
#else
    v = *ptr;
#endif
    return v;
}

// kEvictLast = false streams weights once (L2::evict_first); true keeps them in L2 (V18 shortlist).
template <bool kEvictLast = false>
__device__ __forceinline__ void nvfp4_tc_load_chunk_v17_sm120(Nvfp4TcStreamV17Sm120& s, int c) {
    if (kEvictLast) {
        s.wv = ld_evict_last_u4_v18_sm120(s.w_ptr + (c << 1));
        s.sv = (s.s_ptr != nullptr) ? ld_evict_last_u32_v18_sm120(s.s_ptr + c) : 0u;
    } else {
#ifdef QWEN4_WIDE_L2_SM120A
        s.wv = ld_l2_256b_u4_sm120(s.w_ptr + (c << 1));
        s.sv = (s.s_ptr != nullptr) ? __ldg(s.s_ptr + c) : 0u;
#else
        s.wv = ld_cs_u4_sm120(s.w_ptr + (c << 1));
        s.sv = (s.s_ptr != nullptr) ? ld_cs_u32_sm120(s.s_ptr + c) : 0u;
#endif
    }
}

// Unpacks the 4 lanes' 128-bit weight spans (t=0: lo0, t=1: lo1, t=2: hi0, t=3: hi1) into the exact
// MMA A-fragment packed byte layout (wl0, wl1, wh0, wh1) via 4 byte_perms + 4 xor-shuffles (same
// shuffle count as before!) and broadcasts (slo, shi) from t=0,1 via 2 shuffles.
__device__ __forceinline__ void nvfp4_tc_unpack_chunk_v17_sm120(
    uint4 wv, uint32_t sv, int lane,
    uint32_t& wl0, uint32_t& wl1, uint32_t& wh0, uint32_t& wh1,
    uint32_t& slo, uint32_t& shi
) {
    const int t = lane & 3;
    const int g0 = lane & ~3;
    // Pre-pack all 4 destination lanes' byte-permuted words for this lane's span:
    const uint32_t m0 = __byte_perm(wv.x, wv.z, 0x5410u);
    const uint32_t m1 = __byte_perm(wv.y, wv.w, 0x5410u);
    const uint32_t m2 = __byte_perm(wv.x, wv.z, 0x7632u);
    const uint32_t m3 = __byte_perm(wv.y, wv.w, 0x7632u);
    // 4-shuffle 4x4 in-warp transpose across lanes [g0..g0+3]:
    const uint32_t s0 = __shfl_xor_sync(0xffffffffu, (t & 1) ? m0 : m1, 1);
    const uint32_t s1 = __shfl_xor_sync(0xffffffffu, (t & 1) ? m2 : m3, 1);
    const uint32_t a0 = (t & 1) ? s0 : m0;
    const uint32_t a1 = (t & 1) ? m1 : s0;
    const uint32_t a2 = (t & 1) ? s1 : m2;
    const uint32_t a3 = (t & 1) ? m3 : s1;
    const uint32_t q0 = __shfl_xor_sync(0xffffffffu, (t & 2) ? a0 : a2, 2);
    const uint32_t q1 = __shfl_xor_sync(0xffffffffu, (t & 2) ? a1 : a3, 2);
    wl0 = (t & 2) ? q0 : a0;
    wl1 = (t & 2) ? q1 : a1;
    wh0 = (t & 2) ? a2 : q0;
    wh1 = (t & 2) ? a3 : q1;
    slo = __shfl_sync(0xffffffffu, sv, g0);
    shi = __shfl_sync(0xffffffffu, sv, g0 | 1);
}

// Sets up the stream and loads this warp's first chunk (call before pdl_wait_primary()).
// Rows past N are clamped to N - 1 (their results are never stored). Requires K % 64 == 0.
__device__ __forceinline__ Nvfp4TcStreamV17Sm120 nvfp4_tc_begin_v17_sm120(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_scale,
    int N, int K, int row_base, int warp_id, int lane
) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const int r_lo = min(row_base + g, N - 1);
    const int r_hi = min(row_base + g + 8, N - 1);
    const int r_w = (t & 2) ? r_hi : r_lo;
    Nvfp4TcStreamV17Sm120 s;
    s.w_ptr = reinterpret_cast<const uint4*>(W_u8 + (size_t)r_w * (size_t)(K >> 1)) + (t & 1);
    s.s_ptr = (t < 2)
        ? reinterpret_cast<const uint32_t*>(W_scale + (size_t)((t == 0) ? r_lo : r_hi) * (size_t)(K >> 4))
        : nullptr;
    if (warp_id < (K >> 6)) {
        nvfp4_tc_load_chunk_v17_sm120(s, warp_id);
    } else {
        s.wv = make_uint4(0u, 0u, 0u, 0u);
        s.sv = 0u;
    }
    return s;
}

// Per-warp NVFP4 x FP16 accumulation over chunks c = warp_id, warp_id + 4, ...: one MMA per
// block-16 group with C = 0, then acc = fma(d, scale(row), acc) in FP32 (no FP16 pre-scaling).
// X rows are `x_stride` halves apart (global X: K; SMEM-staged X: padded stride).
template <bool kEvictLast = false>
__device__ __forceinline__ void nvfp4_tc_accum_v17_sm120(
    Nvfp4TcStreamV17Sm120& s, const __half* __restrict__ X, int x_stride, int K, int B,
    int warp_id, int lane, float (&acc)[4]
) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const int o2 = ((t & 1) << 3) | ((t & 2) << 1);
    const bool tok = g < B;
    const __half* xg = X + (size_t)(tok ? g : 0) * (size_t)x_stride + o2;
    const int n_chunks = K >> 6;
    acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;

    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint4 wv = s.wv;
        const uint32_t sv = s.sv;
        if (c + 4 < n_chunks) nvfp4_tc_load_chunk_v17_sm120<kEvictLast>(s, c + 4);

        uint2 xv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            xv[j] = tok ? *reinterpret_cast<const uint2*>(xg + (c << 6) + (j << 4)) : make_uint2(0u, 0u);
        }

        uint32_t wl0, wl1, wh0, wh1, slo, shi;
        nvfp4_tc_unpack_chunk_v17_sm120(wv, sv, lane, wl0, wl1, wh0, wh1, slo, shi);
        const float2 sl01 = fp8x2_to_f2(static_cast<uint16_t>(slo & 0xFFFFu));
        const float2 sl23 = fp8x2_to_f2(static_cast<uint16_t>(slo >> 16));
        const float2 sh01 = fp8x2_to_f2(static_cast<uint16_t>(shi & 0xFFFFu));
        const float2 sh23 = fp8x2_to_f2(static_cast<uint16_t>(shi >> 16));

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t wl = ((j & 2) ? wl1 : wl0) >> ((j & 1) << 4);
            const uint32_t wh = ((j & 2) ? wh1 : wh0) >> ((j & 1) << 4);
            float d0, d1, d2, d3;
            mma_m16n8k16_f16_v17_sm120(
                fp4x2_to_h2_bits_v17_sm120(wl), fp4x2_to_h2_bits_v17_sm120(wh),
                fp4x2_to_h2_bits_v17_sm120(wl >> 8), fp4x2_to_h2_bits_v17_sm120(wh >> 8),
                xv[j].x, xv[j].y, d0, d1, d2, d3
            );
            const float sc_lo = (j == 0) ? sl01.x : (j == 1) ? sl01.y : (j == 2) ? sl23.x : sl23.y;
            const float sc_hi = (j == 0) ? sh01.x : (j == 1) ? sh01.y : (j == 2) ? sh23.x : sh23.y;
            acc[0] = fmaf(d0, sc_lo, acc[0]);
            acc[1] = fmaf(d1, sc_lo, acc[1]);
            acc[2] = fmaf(d2, sc_hi, acc[2]);
            acc[3] = fmaf(d3, sc_hi, acc[3]);
        }
    }
}

// 4-warp [16 x 8] FP32 tile reduction through 2 KiB SMEM: warp w's lane l stores its 4 D values
// at s_red[w][l][0..3]; (l, j) is row (l >> 2) + 8 (j >> 1), token 2 (l & 3) + (j & 1).
__device__ __forceinline__ void tc_tile_stash_v17_sm120(float (&s_red)[4][32][4], const float (&acc)[4], int tid) {
    *reinterpret_cast<float4*>(&s_red[tid >> 5][tid & 31][0]) = make_float4(acc[0], acc[1], acc[2], acc[3]);
}

__device__ __forceinline__ float tc_tile_sum_v17_sm120(const float (&s_red)[4][32][4], int l, int j) {
    return ((s_red[0][l][j] + s_red[1][l][j]) + s_red[2][l][j]) + s_red[3][l][j];
}

// Thread tid stores tile element (l = tid >> 2, j = tid & 3): Y[col * N + row_base + r] * scale.
__device__ __forceinline__ void tc_tile_store_f32_v17_sm120(
    float (&s_red)[4][32][4], const float (&acc)[4], float* __restrict__ Y, float scale,
    int N, int B, int row_base, int tid
) {
    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int r = (l >> 2) + ((j >> 1) << 3);
    const int col = ((l & 3) << 1) | (j & 1);
    const int row = row_base + r;
    if (col < B && row < N) {
        Y[(size_t)col * N + row] = tc_tile_sum_v17_sm120(s_red, l, j) * scale;
    }
}

// BF16 1-row/block GEMV over F32 activations for runtime B = 1..8 (same per-thread fmaf chain,
// warp reduction and 4-warp sum as `gemv_bf16_1row_block128_constb_smem`).
// V18.1: single 8-token pass (live RTX 5090 measured 467.7 us vs 633.0 us with 4 passes of 2
// tokens, where the 64 a / b blocks became the straggler tail of the 832-block GDN launch).
__device__ __forceinline__ void gemv_bf16_1row_b8_v17_sm120(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ X_f32,
    float* __restrict__ Y,
    int N,
    int K,
    int row,
    int tid,
    int B,
    float (&s_red)[8][4]
) {
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k_vec = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (size_t)row * K);

    float acc[8];
    #pragma unroll
    for (int bi = 0; bi < 8; ++bi) acc[bi] = 0.0f;

    #pragma unroll 1
    for (int i = tid; i < k_vec; i += 128) {
        const uint4 raw = ld_cs_u4_sm120(w_row + i);
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 w0 = __bfloat1622float2(bf2[0]);
        const float2 w1 = __bfloat1622float2(bf2[1]);
        const float2 w2 = __bfloat1622float2(bf2[2]);
        const float2 w3 = __bfloat1622float2(bf2[3]);
        const int k_base = i << 3;

        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            if (bi < B) {
                const float* xb = X_f32 + (size_t)bi * K + k_base;
                const float4 x0 = *reinterpret_cast<const float4*>(xb);
                const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
                acc[bi] = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc[bi]))));
                acc[bi] = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc[bi]))));
            }
        }
    }

    #pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        if (bi < B) {
            const float ws = warp_reduce_sum(acc[bi]);
            if (lane == 0) s_red[bi][warp_id] = ws;
        }
    }
    __syncthreads();

    if (tid < B) {
        Y[(size_t)tid * N + row] = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3];
    }
}

// ============================================================================
// V18 (Wave 8A): the remaining CUDA-core GEMVs of the B = 8 decode round on `m16n8k16`.
// CPU references: `fused_ops::hc_down_nvfp4_tc_splitk_v18_ref`, `fused_ops::fused_hc_up_mix_tc_b8_v18_ref`,
// `fused_ops::fused_router_and_shared_gate_up_tc_b8_v18_ref`, `fused_ops::fused_top8_and_shared_down_v18_ref`,
// `fused_ops::dflash2_gemv_bf16_tc_b8_v18_ref`, `fused_ops::gemv_nvfp4_lmhead_topk_tc_b8_v18_ref`,
// `fused_ops::gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_ref`.
// All NVFP4 tiles reuse the V17 stream / accumulate / 4-warp SMEM tile helpers.
// ============================================================================

// FP32 pair -> BF16x2 bits of hi = bf16(x) and lo = bf16(x - hi) (low half = lower k), so
// W . x = W . hi + W . lo keeps ~16 mantissa bits of x on the BF16 Tensor Core.
__device__ __forceinline__ void bf16_hi_lo_bits_v18_sm120(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    const __nv_bfloat162_raw h = __floats2bfloat162_rn(x0, x1);
    const float h0 = __uint_as_float(static_cast<uint32_t>(h.x) << 16);
    const float h1 = __uint_as_float(static_cast<uint32_t>(h.y) << 16);
    const __nv_bfloat162_raw r = __floats2bfloat162_rn(x0 - h0, x1 - h1);
    hi = static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
    lo = static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

// 6. lm_head Stage-1 Top-K on m16n8k16 (B = 1..8, top_k <= 32): persistent blocks walk 16-row
//    tiles t = blockIdx.x, + gridDim.x, ...; the 4 warps split K, the tile is summed in SMEM
//    (double-buffered: one barrier per tile) and warp w keeps the register Top-K of tokens w and
//    w + 4 (lane i = entry i, as in warp_topk_insert_sm120). The next tile's first chunk is issued
//    before the current tile's reduction, so the weight stream never waits on Top-K bookkeeping.

// Stream for two arbitrary weight rows r_lo / r_hi (the shortlist's gathered vocab ids).
template <bool kEvictLast>
__device__ __forceinline__ Nvfp4TcStreamV17Sm120 nvfp4_tc_begin_rows_v18_sm120(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_scale,
    int K, int r_lo, int r_hi, int warp_id, int lane
) {
    const int t = lane & 3;
    const int r_w = (t & 2) ? r_hi : r_lo;
    Nvfp4TcStreamV17Sm120 s;
    s.w_ptr = reinterpret_cast<const uint4*>(W_u8 + (size_t)r_w * (size_t)(K >> 1)) + (t & 1);
    s.s_ptr = (t < 2)
        ? reinterpret_cast<const uint32_t*>(W_scale + (size_t)((t == 0) ? r_lo : r_hi) * (size_t)(K >> 4))
        : nullptr;
    if (warp_id < (K >> 6)) {
        nvfp4_tc_load_chunk_v17_sm120<kEvictLast>(s, warp_id);
    } else {
        s.wv = make_uint4(0u, 0u, 0u, 0u);
        s.sv = 0u;
    }
    return s;
}

// Shortlist tile starting at entry idx_base: rows shortlist_ids[min(idx_base + g (+ 8), len - 1)].
__device__ __forceinline__ Nvfp4TcStreamV17Sm120 lmhead_shortlist_begin_v18_sm120(
    const uint8_t* __restrict__ W_u8, const uint8_t* __restrict__ W_scale,
    const int32_t* __restrict__ shortlist_ids, int shortlist_len, int K, int idx_base, int warp_id, int lane
) {
    const int g = lane >> 2;
    const int r_lo = shortlist_ids[min(idx_base + g, shortlist_len - 1)];
    const int r_hi = shortlist_ids[min(idx_base + g + 8, shortlist_len - 1)];
    return nvfp4_tc_begin_rows_v18_sm120<true>(W_u8, W_scale, K, r_lo, r_hi, warp_id, lane);
}

// Tile element (row r, token tok) of a stashed [16 x 8] tile.
__device__ __forceinline__ float tc_tile_at_v18_sm120(const float (&s_red)[4][32][4], int r, int tok) {
    return tc_tile_sum_v17_sm120(s_red, ((r & 7) << 2) | (tok >> 1), ((r >> 3) << 1) | (tok & 1));
}

// Inserts one tile's candidates (lane i < 16 holds entry i: val, id, valid) into the warp's
// register Top-K. eff_k == 1: 16-lane argmax (lowest id on ties) merged into lane 0. Otherwise
// only lanes whose val beats cur_min (or all valid lanes while filling) are visited, in lane order.
__device__ __forceinline__ void lmhead_tile_topk_v18_sm120(
    float val, int32_t id, bool valid, int eff_k, int lane,
    float& tk_v, int32_t& tk_i, float& cur_min, int& fill_cnt
) {
    if (eff_k == 1) {
        float bv = valid ? val : -__int_as_float(0x7f800000);
        int32_t bi = valid ? id : 0x7fffffff;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            argmax_update_sm120(bv, bi, ov, oi);
        }
        if (lane == 0) argmax_update_sm120(tk_v, tk_i, bv, bi);
        return;
    }
    uint32_t mask = __ballot_sync(0xffffffffu, valid && (fill_cnt < eff_k || val > cur_min));
    while (mask != 0u) {
        const int src = __ffs(mask) - 1;
        mask &= mask - 1u;
        const float cv = __shfl_sync(0xffffffffu, val, src);
        const int32_t ci = __shfl_sync(0xffffffffu, id, src);
        warp_topk_insert_sm120(cv, ci, eff_k, lane, tk_v, tk_i, cur_min, fill_cnt);
        if (fill_cnt == eff_k) mask &= __ballot_sync(0xffffffffu, val > cur_min);
    }
}

// Sorts the warp's Top-K descending (ties: lowest id) and writes partial_vals / partial_ids
// [b, blockIdx.x, 0..top_k) with empty slots -inf / -1 (the layout topk_reduce consumes).
__device__ __forceinline__ void lmhead_write_topk_v18_sm120(
    float tk_v, int32_t tk_i, int eff_k, int top_k, int lane, int b,
    float* __restrict__ partial_vals, int32_t* __restrict__ partial_ids
) {
    const float neg_inf = -__int_as_float(0x7f800000);
    float my_v = (lane < eff_k) ? tk_v : neg_inf;
    int32_t my_i = (lane < eff_k) ? tk_i : 0x7fffffff;
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir_asc = ((lane & k) != 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, my_v, j);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, my_i, j);
            const bool lane_is_lo = ((lane & j) == 0);
            const bool other_better = (ov > my_v) || (ov == my_v && oi < my_i);
            const bool want_better = (lane_is_lo != dir_asc);
            if (want_better ? other_better : (!other_better && (ov != my_v || oi != my_i))) {
                my_v = ov;
                my_i = oi;
            }
        }
    }
    const size_t base = ((size_t)b * gridDim.x + blockIdx.x) * (size_t)top_k;
    for (int r = lane; r < top_k; r += 32) {
        const bool live = r < eff_k;
        partial_vals[base + r] = live ? my_v : neg_inf;
        partial_ids[base + r] = (!live || my_i == 0x7fffffff) ? -1 : my_i;
    }
}

// ============================================================================
// V19 (Wave 9A): MoE launch fusion (router + expert groups, atomic down_proj into the pre-seeded
// shared output), GDN a / b on the BF16 hi/lo Tensor Core path, lm_head stochastic Top-K with a
// parallel per-token warp merge, and DFlash2 NVFP4 Tensor Core linears + fused conv / RMSNorm.
// CPU references: `fused_ops::fused_top8_groups_and_shared_down_v19_ref`,
// `fused_ops::moe_nvfp4_down_atomic_v19_ref`, `fused_ops::fused_gdn_in_proj_4way_conv_tc_b8_v19_ref`,
// `fused_ops::gemv_nvfp4_lmhead_topk_fast_v19_ref`, `fused_ops::dflash2_gemv_nvfp4_tc_b8_v19_ref`,
// `fused_ops::dflash2_gate_up_swiglu_nvfp4_tc_b8_v19_ref`,
// `fused_ops::dflash2_grouped_conv_rmsnorm_v19_ref`.
// ============================================================================

// 3. GDN 4-way input projection + conv (same ABI and semantics as
//    fused_gdn_in_proj_4way_conv_tc_b8_v17_sm120) with the a / b rows on the BF16 Tensor Core:
//    16 BF16 rows per block against the hi / lo BF16 split of X_f32 (bf16_hi_lo_bits_v18_sm120,
//    two MMAs per k step), exactly the router tile of fused_router_and_shared_gate_up_tc_b8_v18_sm120.
//    The kernel no longer instantiates gemv_bf16_1row_b8_v17_sm120 (its 8 FP32 accumulators and
//    float4 X pairs set the 114-register ceiling of v17).
__device__ __forceinline__ void bf16_tc_hilo_rows_v19_sm120(
    const __nv_bfloat16* __restrict__ W,   // [N, K] BF16
    const float* __restrict__ X_f32,       // [B, K]
    float* __restrict__ Y,                 // [B, N]
    int N,
    int K,
    int B,
    int row_base,
    int tid,
    float (&s_red)[4][32][4]
) {
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const __nv_bfloat16* w_lo = W + (size_t)min(row_base + g, N - 1) * K + (t << 4);
    const __nv_bfloat16* w_hi = W + (size_t)min(row_base + g + 8, N - 1) * K + (t << 4);
    const bool tok = g < B;
    const float* xg = X_f32 + (size_t)(tok ? g : 0) * K + (t << 4);
    const int n_chunks = K >> 6;
    pdl_wait_primary();

    // No cross-chunk weight prefetch: only 4 a / b blocks run this path, and the second buffer
    // (16 registers) would set the register ceiling of all 768 qkv / z blocks.
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint4 wl0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (c << 6)));
        const uint4 wl1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (c << 6)) + 1);
        const uint4 wh0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (c << 6)));
        const uint4 wh1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (c << 6)) + 1);
        const uint32_t lq[8] = {wl0.x, wl0.y, wl0.z, wl0.w, wl1.x, wl1.y, wl1.z, wl1.w};
        const uint32_t hq[8] = {wh0.x, wh0.y, wh0.z, wh0.w, wh1.x, wh1.y, wh1.z, wh1.w};
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const float4 xv = tok ? reinterpret_cast<const float4*>(xg + (c << 6))[jj] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t b0_hi, b0_lo, b1_hi, b1_lo;
            bf16_hi_lo_bits_v18_sm120(xv.x, xv.y, b0_hi, b0_lo);
            bf16_hi_lo_bits_v18_sm120(xv.z, xv.w, b1_hi, b1_lo);
            mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_hi, b1_hi, acc);
            mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_lo, b1_lo, acc);
        }
    }
    pdl_launch_dependents();
    tc_tile_store_f32_v17_sm120(s_red, acc, Y, 1.0f, N, B, row_base, tid);
}

// 4. Full-vocab lm_head Stage-1 Top-K (same ABI, partial layout and dot loop as
//    gemv_nvfp4_lmhead_topk_batched_sm120) with the two stochastic (eff_k > 1) costs removed:
//    - per row, a token whose logit cannot enter the warp Top-K (filled and val <= cur_min) skips
//      warp_topk_insert_sm120 and the s_cur_min store;
//    - epilogue: every warp stashes its per-token register lists in the unioned s_x SMEM
//      (8 tokens x 8 warps x 32 x 8 B = 16 KiB), one __syncthreads(), then warp b sorts token b's
//      8 lists and merges them (8-lane sorted-cursor merge, the same order rule as
//      block_merge_warps_topk_sm120), all tokens in parallel instead of 8 serial block merges.

// Stores one warp's register Top-K list (lane i = entry i; lanes >= eff_k empty) to s_v / s_i[lane].
__device__ __forceinline__ void lmhead_stash_v19_sm120(
    float tk_v, int32_t tk_i, int eff_k, int lane, float (&s_v)[32], int32_t (&s_i)[32]
) {
    s_v[lane] = (lane < eff_k) ? tk_v : -__int_as_float(0x7f800000);
    s_i[lane] = (lane < eff_k) ? tk_i : 0x7fffffff;
}

// Descending 32-lane bitonic sort in place of one stashed list (ties: lowest id).
__device__ __forceinline__ void lmhead_sort_list_v19_sm120(float (&s_v)[32], int32_t (&s_i)[32], int lane) {
    float my_v = s_v[lane];
    int32_t my_i = s_i[lane];
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir_asc = ((lane & k) != 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, my_v, j);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, my_i, j);
            const bool lane_is_lo = ((lane & j) == 0);
            const bool other_better = (ov > my_v) || (ov == my_v && oi < my_i);
            const bool want_better = (lane_is_lo != dir_asc);
            if (want_better ? other_better : (!other_better && (ov != my_v || oi != my_i))) {
                my_v = ov;
                my_i = oi;
            }
        }
    }
    s_v[lane] = my_v;
    s_i[lane] = my_i;
}

// One warp sorts, then merges num_warps (<= 8) lists: lane w < num_warps holds the head of list w; each
// of the eff_k rounds takes the best head (ties: lowest id) and advances that list.
__device__ __forceinline__ void lmhead_warp_merge_v19_sm120(
    float (&s_v)[8][32], int32_t (&s_i)[8][32], int eff_k, int top_k, int lane, int num_warps,
    float* __restrict__ out_vals, int32_t* __restrict__ out_ids
) {
    const float neg_inf = -__int_as_float(0x7f800000);
    if (eff_k > 1) {
        #pragma unroll 1
        for (int w = 0; w < num_warps; ++w) lmhead_sort_list_v19_sm120(s_v[w], s_i[w], lane);
        __syncwarp();
    }
    int cur = 0;
    float wv = (lane < num_warps) ? s_v[lane][0] : neg_inf;
    int32_t wi = (lane < num_warps) ? s_i[lane][0] : 0x7fffffff;
    for (int r = 0; r < eff_k; ++r) {
        float bv = wv;
        int32_t bi = wi;
        int bw = lane;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
            const int ow = __shfl_down_sync(0xffffffffu, bw, off);
            if ((ov > bv) || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
                bw = ow;
            }
        }
        const int win_w = __shfl_sync(0xffffffffu, bw, 0);
        if (lane == 0) {
            out_vals[r] = bv;
            out_ids[r] = (bi == 0x7fffffff) ? -1 : bi;
        }
        if (lane == win_w && lane < num_warps) {
            ++cur;
            wv = (cur < eff_k) ? s_v[lane][cur] : neg_inf;
            wi = (cur < eff_k) ? s_i[lane][cur] : 0x7fffffff;
        }
    }
    for (int r = eff_k + lane; r < top_k; r += 32) {
        out_vals[r] = neg_inf;
        out_ids[r] = -1;
    }
}

// 5 / 6. DFlash2 NVFP4 x BF16 Tensor Core GEMVs: the nvfp4_tc_accum_v17_sm120 stream, lane-swap
//    layout and per-group FP32 scaling (`acc = fma(d, scale(row), acc)` after a C = 0 MMA), with
//    the E2M1 weights decoded to BF16 (exact) and X read as BF16 directly (no conversion), on
//    `m16n8k16 .bf16`. Halves the DFlash2 weight stream vs FP8 (0.5625 vs 1 byte per weight).

// D = A . B with C = 0 (BF16 inputs, FP32 accumulate).
__device__ __forceinline__ void mma_m16n8k16_bf16_c0_v19_sm120(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
    float& d0, float& d1, float& d2, float& d3
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.0f));
}

// One NVFP4 byte (low nibble = lower k) -> exact BF16x2 bits (low half = lower k).
__device__ __forceinline__ uint32_t fp4x2_to_bf16x2_bits_v19_sm120(uint32_t byte) {
    const __nv_bfloat162_raw r = static_cast<__nv_bfloat162_raw>(
        decode_fp4x2_to_bf16x2_sm120(static_cast<uint8_t>(byte & 0xFFu))
    );
    return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

// nvfp4_tc_accum_v17_sm120 on BF16 activations X [B, K] (row stride K).
__device__ __forceinline__ void nvfp4_tc_accum_bf16x_v19_sm120(
    Nvfp4TcStreamV17Sm120& s, const __nv_bfloat16* __restrict__ X, int K, int B,
    int warp_id, int lane, float (&acc)[4]
) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const int o2 = ((t & 1) << 3) | ((t & 2) << 1);
    const bool tok = g < B;
    const __nv_bfloat16* xg = X + (size_t)(tok ? g : 0) * (size_t)K + o2;
    const int n_chunks = K >> 6;
    acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;

    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint4 wv = s.wv;
        const uint32_t sv = s.sv;
        if (c + 4 < n_chunks) nvfp4_tc_load_chunk_v17_sm120(s, c + 4);

        uint2 xv[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            xv[j] = tok ? *reinterpret_cast<const uint2*>(xg + (c << 6) + (j << 4)) : make_uint2(0u, 0u);
        }

        uint32_t wl0, wl1, wh0, wh1, slo, shi;
        nvfp4_tc_unpack_chunk_v17_sm120(wv, sv, lane, wl0, wl1, wh0, wh1, slo, shi);
        const float2 sl01 = fp8x2_to_f2(static_cast<uint16_t>(slo & 0xFFFFu));
        const float2 sl23 = fp8x2_to_f2(static_cast<uint16_t>(slo >> 16));
        const float2 sh01 = fp8x2_to_f2(static_cast<uint16_t>(shi & 0xFFFFu));
        const float2 sh23 = fp8x2_to_f2(static_cast<uint16_t>(shi >> 16));

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t wl = ((j & 2) ? wl1 : wl0) >> ((j & 1) << 4);
            const uint32_t wh = ((j & 2) ? wh1 : wh0) >> ((j & 1) << 4);
            float d0, d1, d2, d3;
            mma_m16n8k16_bf16_c0_v19_sm120(
                fp4x2_to_bf16x2_bits_v19_sm120(wl), fp4x2_to_bf16x2_bits_v19_sm120(wh),
                fp4x2_to_bf16x2_bits_v19_sm120(wl >> 8), fp4x2_to_bf16x2_bits_v19_sm120(wh >> 8),
                xv[j].x, xv[j].y, d0, d1, d2, d3
            );
            const float sc_lo = (j == 0) ? sl01.x : (j == 1) ? sl01.y : (j == 2) ? sl23.x : sl23.y;
            const float sc_hi = (j == 0) ? sh01.x : (j == 1) ? sh01.y : (j == 2) ? sh23.x : sh23.y;
            acc[0] = fmaf(d0, sc_lo, acc[0]);
            acc[1] = fmaf(d1, sc_lo, acc[1]);
            acc[2] = fmaf(d2, sc_hi, acc[2]);
            acc[3] = fmaf(d3, sc_hi, acc[3]);
        }
    }
}

// ============================================================================
// V20 (Wave 10A): parallel per-token router blocks with an arrival-counter expert-group build,
// and the GQA 8:1 m16n8k16 Tensor Core FlashDecoding full attention.
// CPU references: `fused_ops::fused_top8_groups_and_shared_down_v20_ref` (+
// `fused_ops::router_arrival_v20_ref`), `fused_ops::full_attn_decode_fp8_tc_b8_v20_ref`.
// ============================================================================

// 2. GQA 8:1 m16n8k16 Tensor Core FlashDecoding over the FP8 KV cache (head_dim 256), ABI of
//    fused_full_attn_decode_fp8_d256_batched_devpos. Block (kvh, split, tok_pair) puts the 8 Q
//    heads of kvh for tokens 2 * tok_pair and 2 * tok_pair + 1 on the 16 MMA rows
//    (m -> tok = 2 * tok_pair + m / 8, qh = 8 * kvh + m % 8), so every K / V tile is read once
//    for 16 queries instead of once per query. Warp w owns head dims w * 64 .. +63: it adds
//    its QK^T partial to s_sc (summed in warp order) and keeps its 16 x 64 FP32 O slice in 32
//    registers per lane.
//    Numerics: Q rows staged as FP16 q * inv (q_sc = qmax / 16384 when qmax > 16384); raw FP8
//    K / V bytes are exact in FP16 and their per-position scales are applied in FP32; the
//    probabilities enter P . V as FP16 (p * v_scale) / pv_max in [-1, 1] and the tile is
//    rescaled by pv_max in FP32, so no v_scale can overflow or underflow FP16.
//    SMEM layout: rows of 264 halves (s_kv, s_q staging) and 24 halves (s_p) make every
//    fragment gather bank-conflict free.
// Grid: (2, num_splits, (B + 1) / 2), Block: (128, 1, 1).
#define V20_KV_STRIDE 264
#define V20_P_STRIDE 24

// acc += A . B (FP16 inputs, FP32 accumulate in place).
__device__ __forceinline__ void mma_m16n8k16_f16_acc_v20_sm120(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, float (&acc)[4]
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t fp8x2_to_h2_bits_v20_sm120(uint32_t pair) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pair & 0xffffu), __NV_E4M3);
    return static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
}

__device__ __forceinline__ uint32_t lds_u32_v20_sm120(const __half* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ uint32_t pack_h2_v20_sm120(__half lo, __half hi) {
    return static_cast<uint32_t>(__half_as_ushort(lo)) | (static_cast<uint32_t>(__half_as_ushort(hi)) << 16);
}

// Raw FP8 bytes of tile row (tid >> 3), bytes (tid & 7) * 32 .. +31, zero past kp_end.
__device__ __forceinline__ void kv_tile_ld_v20_sm120(
    const uint8_t* __restrict__ cache, int kp, int kp_end, int kvh, int tid, uint4& r0, uint4& r1
) {
    if (kp < kp_end) {
        const uint4* src = reinterpret_cast<const uint4*>(cache + ((size_t)kp * 2 + kvh) * 256 + ((tid & 7) << 5));
        r0 = __ldg(src);
        r1 = __ldg(src + 1);
    } else {
        r0 = make_uint4(0u, 0u, 0u, 0u);
        r1 = r0;
    }
}

__device__ __forceinline__ uint4 fp8x8_to_h8_v20_sm120(uint32_t lo, uint32_t hi) {
    return make_uint4(
        fp8x2_to_h2_bits_v20_sm120(lo), fp8x2_to_h2_bits_v20_sm120(lo >> 16),
        fp8x2_to_h2_bits_v20_sm120(hi), fp8x2_to_h2_bits_v20_sm120(hi >> 16)
    );
}

__device__ __forceinline__ void kv_tile_st_v20_sm120(__half* s_kv, int tid, const uint4& r0, const uint4& r1) {
    uint4* dst = reinterpret_cast<uint4*>(s_kv + (tid >> 3) * V20_KV_STRIDE + ((tid & 7) << 5));
    dst[0] = fp8x8_to_h8_v20_sm120(r0.x, r0.y);
    dst[1] = fp8x8_to_h8_v20_sm120(r0.z, r0.w);
    dst[2] = fp8x8_to_h8_v20_sm120(r1.x, r1.y);
    dst[3] = fp8x8_to_h8_v20_sm120(r1.z, r1.w);
}

__device__ __forceinline__ float kv_tile_scale_ld_v20_sm120(
    const float* __restrict__ k_scales, const float* __restrict__ v_scales, int kp_base, int kp_end, int kvh, int tid
) {
    const int kp = kp_base + (tid & 15);
    if (tid >= 32 || kp >= kp_end) return 0.0f;
    return (tid < 16) ? k_scales[(size_t)kp * 2 + kvh] : v_scales[(size_t)kp * 2 + kvh];
}

__device__ __forceinline__ float shfl_xor8_max_v20_sm120(float v) {
    #pragma unroll
    for (int off = 1; off < 8; off <<= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// ============================================================================
// V21 (Wave 11A): target hc.down + hc.up mix in ONE launch, DFlash2 GQA 8:1 BF16 Tensor Core
// sliding attention, the 256-thread L2::evict_last shortlist lm_head and the DFlash2 conv_proj
// GEMV + grouped conv fused through a last-block arrival counter.
// CPU references: `fused_ops::fused_hc_down_up_mix_tc_b8_v21_ref` (+ `hc_down_up_arrival_v21_ref`),
// `fused_ops::dflash2_attn_sliding_bf16_tc_b8_v21_ref`,
// `fused_ops::gemv_nvfp4_shortlist_lmhead_topk_fast_v21_ref`,
// `fused_ops::dflash2_conv_proj_and_grouped_conv_v21_ref` (+ `arrival_counter_v21_ref`).
// ============================================================================

// 1. hc_down_nvfp4_tc_splitk_v18_sm120 (N = 256, K = 8192) + fused_hc_up_mix_tc_b8_v18_sm120 in one
//    128-block launch (both kernels already ran 128 blocks, so 80 launches per round disappear):
//    - Phase 1: block = (row tile blockIdx.x & 15, K split blockIdx.x >> 4); the 8th split of a tile
//      to arrive on done_u32[tile] sums the 8 FP32 partials in split order, scales once and writes
//      x_low_fp16 = fp16(silu(0.25 hc_down)) (exactly the FP16 the V18 hc_up kernel staged), re-arms
//      done_u32[tile] and bumps done_u32[16].
//    - Grid barrier: thread 0 of every block polls done_u32[16] until all 16 tiles are closed. All
//      128 blocks must be co-resident: 128 threads, <= 16 KiB SMEM and <= 128 registers keep 4
//      blocks per SM (192 slots on 48-SM GB10, 680 on 170-SM RTX 5090), so no block can wait on a
//      block that never gets scheduled.
//    - Phase 2: every block stages x_low (L2 reads), counts itself out on done_u32[17] (the 128th
//      resets [16] and [17], after which no block reads [16] again), then runs the V18 4-stream hc_up
//      tile of output columns blockIdx.x * 16 .. +15.
//    done_u32[18] is zeroed once at allocation and returns to all-zero after every launch.
// Blackwell 4-CTA Thread-Block Cluster DSMEM helpers (exp-041: 214.4 ns/iter sync+load,
// hardware co-scheduled 4-CTA clusters, zero global spinlock deadlock risk).
__device__ __forceinline__ void cluster_sync_sm120() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("barrier.cluster.arrive.aligned;\n\tbarrier.cluster.wait.aligned;" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float ld_dsmem_f32_sm120(const float* smem_ptr, uint32_t peer_rank) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    uint32_t peer_addr;
    float val;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peer_addr) : "r"(addr), "r"(peer_rank));
    asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(val) : "r"(peer_addr));
    return val;
#else
    (void)peer_rank;
    return *smem_ptr;
#endif
}

// 2. DFlash2 sliding-window (2048) attention on m16n8k16 .bf16 (drop-in ABI of
//    dflash2_attn_sliding_bf16_v15_sm120, same partial layout as dflash2_attn_splitkv_reduce_v15_sm120).
//    Block (kvh, split, tok_pair) owns 16 MMA rows m -> (qb = 2 tok_pair + m / 8, qh = 8 kvh + m % 8),
//    so the 2 KV heads are read once per 16 query heads instead of once per head. The split range
//    is cut from the union window of tok0 = 2 tok_pair; split 0 also walks the B block keys. Per
//    16-key tile (K / V double-buffered in SMEM, one barrier per tile) every warp computes the full
//    16 x 16 FP32 score tile (8 k-steps x 2 n-tiles, Q fragments in registers), masks per row
//    (own window start, causal kb <= qb), runs the online softmax from m = -1e30 and feeds P (BF16)
//    straight from the score registers into P . V on its own 32 output dims (4 n8 tiles), so P
//    never touches SMEM. Rows / splits without keys write (m, l, acc) = (-1e30, 0, 0).
//    B = 2 * gridDim.z, so B must be even (DFlash2 always runs B = 8).
// Grid: (2, num_splits, B / 2), Block: (128, 1, 1).
#define V21_ATTN_STRIDE 136

__device__ __forceinline__ uint32_t lds_u32_bf16_v21_sm120(const __nv_bfloat16* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ uint32_t pack_bf16x2_v21_sm120(__nv_bfloat16 lo, __nv_bfloat16 hi) {
    return static_cast<uint32_t>(__bfloat16_as_ushort(lo)) | (static_cast<uint32_t>(__bfloat16_as_ushort(hi)) << 16);
}

// FP32 pair -> BF16x2 bits (low half = lo); returns the two rounded values' sum for `l`.
__device__ __forceinline__ uint32_t f2_to_bf16x2_v21_sm120(float lo, float hi, float& rsum) {
    const __nv_bfloat162_raw r = __floats2bfloat162_rn(lo, hi);
    rsum += __uint_as_float(static_cast<uint32_t>(r.x) << 16) + __uint_as_float(static_cast<uint32_t>(r.y) << 16);
    return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
}

// Thread tid loads dims (tid & 7) * 16 .. +15 of tile key idx (tid >> 3 offset applied by caller).
__device__ __forceinline__ void attn_kv_ld_v21_sm120(
    const __nv_bfloat16* __restrict__ qkv_blk, const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring, int idx, int n_ctx, int total, int k_beg, int kvh, int c,
    uint4 (&kr)[2], uint4 (&vr)[2]
) {
    const uint4* kp;
    const uint4* vp;
    if (idx < n_ctx) {
        const size_t off = ((size_t)((k_beg + idx) & 2047) * 2 + kvh) * 128 + c * 16;
        kp = reinterpret_cast<const uint4*>(k_ring + off);
        vp = reinterpret_cast<const uint4*>(v_ring + off);
    } else if (idx < total) {
        const size_t off = (size_t)(idx - n_ctx) * 2560 + kvh * 128 + c * 16;
        kp = reinterpret_cast<const uint4*>(qkv_blk + off + 2048);
        vp = reinterpret_cast<const uint4*>(qkv_blk + off + 2304);
    } else {
        kr[0] = kr[1] = vr[0] = vr[1] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }
    kr[0] = kp[0];
    kr[1] = kp[1];
    vr[0] = vp[0];
    vr[1] = vp[1];
}

// 3. Shortlist lm_head Stage-1 Top-K (drop-in ABI and partial layout of
//    gemv_nvfp4_shortlist_lmhead_topk_tc_b8_v18_sm120) at 2 x 8 warps per SM: warp w of block blk
//    scores shortlist entries idx = blk * 8 + w, + 8 gridDim.x, ... (row = shortlist_ids[idx], the
//    GLOBAL vocab id kept as the Top-K id) against X_fp16 staged once in swizzled SMEM; weights and
//    scales use L2::evict_last so the shortlist rows stay resident in L2 across draft rounds. The
//    register Top-K, fast reject and the parallel per-token warp merge are those of
//    gemv_nvfp4_lmhead_topk_fast_v19_sm120. Requires K % 32 == 0 and K <= 2048.
// Grid: (340, 1, 1) (up to 510), Block: (256, 1, 1).
__device__ __forceinline__ uint16_t ld_evict_last_u16_v21_sm120(const uint16_t* ptr) {
    uint16_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint64_t pol = createpolicy_l2_evict_last_sm120();
    asm volatile("ld.global.nc.L2::cache_hint.u16 %0, [%1], %2;" : "=h"(v) : "l"(ptr), "l"(pol));
#else
    v = *ptr;
#endif
    return v;
}

__device__ __forceinline__ __half2 fp4x2_of_u4_v21_sm120(const uint4& raw, int i) {
    const uint32_t w = (i < 4) ? raw.x : (i < 8) ? raw.y : (i < 12) ? raw.z : raw.w;
    return decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((w >> ((i & 3) << 3)) & 0xFFu));
}

// One 32-weight chunk c (two block-16 groups, scales sc_pair) against every staged token.
__device__ __forceinline__ void shortlist_chunk_v21_sm120(
    const uint4& raw, uint16_t sc_pair, int c, const uint4 (&s_x)[8][256], int B, float (&acc)[8]
) {
    const float2 sc = fp8x2_to_f2(sc_pair);
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const __half2 w0 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 0);
        const __half2 w1 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 1);
        const __half2 w2 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 2);
        const __half2 w3 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 3);
        const __half2 w4 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 4);
        const __half2 w5 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 5);
        const __half2 w6 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 6);
        const __half2 w7 = fp4x2_of_u4_v21_sm120(raw, 8 * h + 7);
        const int s_lo = smem_x_swiz_u4_sm120(c, 2 * h);
        const int s_hi = smem_x_swiz_u4_sm120(c, 2 * h + 1);
        const float s = h ? sc.y : sc.x;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < B) acc[b] = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, s_x[b], s_lo, s_hi, s, acc[b]);
        }
    }
}

// ============================================================================
// Wave 1 (V25): RTX PRO 6000 Multi-Slot Batched Speculative Decoding (C=1..64)
// ============================================================================
// Wave 1A-1 (RTX PRO 6000 Blackwell, sm_120a, 188 SMs, 128 MiB L2): batched multi-slot DFlash2
// drafter kernels. C = 1..=64 slots x block_size = 8 tokens = up to 512 rows in one pass.
//
// Included at the bottom of qwen4_sm120.cu, so every device helper used here (PDL hooks,
// ld_cs_u4_sm120, fp8x2_to_bf16x2_bits_v17_sm120, mma_m16n8k16_bf16_v17_sm120, tc_tile_*_v17,
// attn_kv_ld_v21_sm120, shortlist_chunk_v21_sm120, lmhead_*_v19, philox_u01_sm120, ...) is the
// exact single-slot implementation. All per-slot dynamic state (anchors, prefix lengths, slot ids,
// row positions, sampling params) is read from device pointers, so every kernel is CUDA-Graph safe.
//
// DFlash2 shapes: hidden 2048, 16 Q heads, 2 KV heads, head_dim 128, qkv row 2560, sliding window
// 2048. One slot's K (or V) ring per layer is 2048 * 2 * 128 = 524288 BF16; `ring_slot_stride_elems`
// is the distance between consecutive slots' rings for the same layer (5 layers x K/V = 10 MiB/slot).

// V25 (Wave 1A-2, RTX PRO 6000 Blackwell sm_120a, 188 SMs, 128 MiB L2): batched multi-slot
// multi-token target verify for C = 1..=64 slots x K = 1..=16 tokens (up to 1024 verify rows) in one
// unbroken 40-layer pass, plus exact rollback to num_accepted[c] and the batched lm_head Top-32 +
// lossless stochastic verify.
//
// Included at the bottom of `qwen4_sm120.cu`, so it reuses that file's device helpers
// (pdl_wait_primary / pdl_launch_dependents, silu_f, sigmoid_f, warp_reduce_sum,
// warp_reduce_max_sm120, warp_reduce_sum_all_sm120, fp8x2 / mma V20 helpers, philox_u01_sm120,
// warp_topk_insert_sm120, block_merge_warps_topk_sm120, stoch_head_v13_sm120, stoch_pick_v13_sm120,
// mrope_sincos_d64, f32_to_fp8_e4m3_sm120) and defines no duplicate symbols.
//
// Row convention: verify row r = c * K + k is token k of slot c. Rows fed for slot c are
// [last committed token, draft_0, ..., draft_{K-2}], so num_accepted[c] = adv in 1..=K means the
// committed recurrent / conv state is the state after the first adv rows.
//
// CPU references: `crates/qwen4-kernels/tests/pro6000_verify_tdd.rs`.

#define V25_MAX_SLOTS 64
#define V25_MAX_K 16

// ============================================================================
// V25-3: multi-slot K-token GDN ping-pong verify + fused per-head RMSNorm + SiLU(z) gate.
// ============================================================================

// ============================================================================
// V25-4: ReplaySSM for ALL layers x ALL slots in one launch.
// ============================================================================

// ============================================================================
// V25-6: multi-slot causal paged FP8 Tensor Core (m16n8k16) GQA verify attention.
// ============================================================================
// `full_attn_decode_fp8_tc_b8_v20_sm120` (16 MMA rows = 8 Q heads of kvh x 2 tokens) with each
// K / V tile row gathered through the slot's page table. Token tok of slot c attends to KV
// positions 0 .. seq_lens[c] + tok (row_len = seq_lens[c] + 1 + tok). gridDim.y == 1 writes the
// gated output; gridDim.y > 1 writes split partials at global row c * K + tok in the
// `fused_full_attn_splitkv_reduce_fp8_d256` layout [C * K, 16, num_splits(, 256)].
// Grid: (2, num_splits, C * ((K + 1) / 2)), Block: (128, 1, 1).

// Physical page row of logical KV position kp (kp < kp_end), or -1.
__device__ __forceinline__ int64_t paged_row_v25_sm120(
    const int32_t* __restrict__ pt_row, int kp, int kp_end, int page_shift
) {
    if (kp >= kp_end) return -1;
    return ((int64_t)pt_row[kp >> page_shift] << page_shift) + (int64_t)(kp & ((1 << page_shift) - 1));
}

// Raw FP8 K and V bytes of tile row (tid >> 3), bytes (tid & 7) * 32 .. +31 (zero past kp_end).
__device__ __forceinline__ void kv_tile_ld_paged_v25_sm120(
    const uint8_t* __restrict__ k_pages, const uint8_t* __restrict__ v_pages,
    const int32_t* __restrict__ pt_row, int kp, int kp_end, int page_shift, int kvh, int tid,
    uint4& kr0, uint4& kr1, uint4& vr0, uint4& vr1
) {
    const int64_t row = paged_row_v25_sm120(pt_row, kp, kp_end, page_shift);
    if (row >= 0) {
        const size_t off = ((size_t)row * 2 + kvh) * 256 + ((tid & 7) << 5);
        const uint4* ks = reinterpret_cast<const uint4*>(k_pages + off);
        const uint4* vs = reinterpret_cast<const uint4*>(v_pages + off);
        kr0 = __ldg(ks);
        kr1 = __ldg(ks + 1);
        vr0 = __ldg(vs);
        vr1 = __ldg(vs + 1);
    } else {
        kr0 = make_uint4(0u, 0u, 0u, 0u);
        kr1 = kr0;
        vr0 = kr0;
        vr1 = kr0;
    }
}

// Threads 0..15 load the K scale, 16..31 the V scale of tile position kp_base + (tid & 15).
__device__ __forceinline__ float kv_tile_scale_ld_paged_v25_sm120(
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    const int32_t* __restrict__ pt_row, int kp_base, int kp_end, int page_shift, int kvh, int tid
) {
    if (tid >= 32) return 0.0f;
    const int64_t row = paged_row_v25_sm120(pt_row, kp_base + (tid & 15), kp_end, page_shift);
    if (row < 0) return 0.0f;
    return (tid < 16) ? k_scales[(size_t)row * 2 + kvh] : v_scales[(size_t)row * 2 + kvh];
}

// ============================================================================
// V25-8: Stage-1 Top-K (top_k <= 32) over dense FP32 logits [B, N] (cuBLASLt NVFP4 lm_head GEMM).
// ============================================================================
// Block (x, b) scans slice x of row b (num_blocks_per_row equal 4-aligned slices) with float4
// loads when N % 4 == 0. Each lane builds a 4-bit candidate mask (value not NaN and, once the
// warp list is full, strictly above the warp's current minimum); the warp walks candidate lanes
// in ascending id order and inserts them with `warp_topk_insert_sm120`, so in steady state a
// 128-element step costs one ballot. `block_merge_warps_topk_sm120` merges the 8 warps into one
// descending list (ties: lower id wins) written to
// partial_vals / partial_ids[(b * num_blocks_per_row + x) * top_k + r] (padding: -inf / -1), the
// [B, num_partials, top_k] layout of `gpu_topk_softmax_filter_reduce` and V25-9.
// Grid: (num_blocks_per_row, B, 1), Block: (256, 1, 1).
__device__ __forceinline__ void topk_warp_offer4_v25_sm120(
    float4 v, int32_t id0, unsigned cm, int eff_k, int lane,
    float& tk_v, int32_t& tk_i, float& cur_min, int& fill_cnt
) {
    unsigned lanes = __ballot_sync(0xffffffffu, cm != 0u);
    while (lanes != 0u) {
        const int src = __ffs(lanes) - 1;
        lanes &= lanes - 1u;
        const unsigned scm = __shfl_sync(0xffffffffu, cm, src);
        const int32_t sid = __shfl_sync(0xffffffffu, id0, src);
        const float e0 = __shfl_sync(0xffffffffu, v.x, src);
        const float e1 = __shfl_sync(0xffffffffu, v.y, src);
        const float e2 = __shfl_sync(0xffffffffu, v.z, src);
        const float e3 = __shfl_sync(0xffffffffu, v.w, src);
        if (scm & 1u) warp_topk_insert_sm120(e0, sid, eff_k, lane, tk_v, tk_i, cur_min, fill_cnt);
        if (scm & 2u) warp_topk_insert_sm120(e1, sid + 1, eff_k, lane, tk_v, tk_i, cur_min, fill_cnt);
        if (scm & 4u) warp_topk_insert_sm120(e2, sid + 2, eff_k, lane, tk_v, tk_i, cur_min, fill_cnt);
        if (scm & 8u) warp_topk_insert_sm120(e3, sid + 3, eff_k, lane, tk_v, tk_i, cur_min, fill_cnt);
    }
}

__device__ __forceinline__ unsigned topk_cand_bit_v25_sm120(
    float val, bool in_range, int fill_cnt, int eff_k, float cur_min, float best1, int32_t id, int32_t best1_i
) {
    if (!in_range || val != val) return 0u;
    if (eff_k == 1) {
        return (val > best1 || (val == best1 && id < best1_i)) ? 1u : 0u;
    }
    return (fill_cnt < eff_k || val > cur_min) ? 1u : 0u;
}

// ============================================================================
// V25-9: C-slot fused partial Top-32 reduce + T softmax / min_p / top_p filter + lossless
//        stochastic speculative verify (one block per slot).
// ============================================================================

// ============================================================================
// Wave 2 (V26): Native Blackwell W4A4 NVFP4 Prefill MoE + QSA Sparse Indexer
// ============================================================================
// V26 (Wave 2A, Blackwell sm_120a / sm_121a): native W4A4 NVFP4 grouped MoE prefill on the
// block-scaled FP4 Tensor Core instruction
//   mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
// plus the Qwen4-35B-A3B QSA sparse indexer (4 query heads + 1 key head of dim 128, 4-token mean
// pooled block keys, top-512 blocks = 2,048 tokens) and sparse FP8 attention for prefill and
// multi-slot verify.
//
// Included at the bottom of `qwen4_sm120.cu` (after `qwen4_sm120_pro6000_verify.cuh`), so it reuses
// that translation unit's helpers (pdl_wait_primary / pdl_launch_dependents, silu_f, sigmoid_f,
// warp_reduce_sum_all_sm120, warp_reduce_max_sm120, fp8x2_to_f2, f32_to_fp8_e4m3_sm120,
// encode_e2m1_reg_sm120, mrope_sincos_d64, v9p_cp_async_*, v9p_make_evict_first_policy, the V20
// FP16 attention tile helpers and V25_MAX_SLOTS / V25_MAX_K) and includes no headers of its own.
//
// NVFP4 layouts (identical to `moe_nvfp4_gate_up_swiglu_tc_prefill_sm120`):
//   packed  [rows, K/2]   byte j = element 2j (bits 3..0) | element 2j+1 (bits 7..4)
//   scales  [rows, K/16]  UE4M3 (FP8 E4M3, non-negative) per 16-element block, row-major
//   tensor  FP32 per expert (weights) or per row (activations, `g = amax / (6 * 448)`)
// The value of element i is e2m1(nib_i) * ue4m3(scale_{i/16}) * tensor_scale.
//
// m16n8k64 fragments (4-bit operands, PTX ISA "mma-16864"), g = lane >> 2, t = lane & 3:
//   A (16x64, row-major): a0 = row g, k 8t..8t+7; a1 = row g+8, same k; a2 / a3 = k + 32.
//   B (64x8, col-major):  b0 = col g, k 8t..8t+7; b1 = col g, k + 32.
//   Each 32-bit register holds 8 consecutive K elements, element 0 in bits 3..0, so with the
//   [rows, K/2] layout a fragment register is the 4 bytes at byte offset 4t (+16) of a 32-byte
//   K slice: a plain 32-bit shared-memory load, no repacking.
//   scale_vec::4X: one 32-bit scale register = 4 UE4M3 bytes for k blocks 0..3 of the 64-wide
//   slice. With thread-id-a = 0 the scale of A row g comes from the t == 0 lane of quad g and
//   that of row g+8 from the t == 1 lane; with thread-id-b = 0 the scale of B column g comes
//   from the t == 0 lane. Every lane loads the row (g + 8 * (t & 1)) / column g scales, so the
//   selected lanes always hold the right ones.
//   D: d0, d1 = row g, cols 2t, 2t+1; d2, d3 = row g+8.
//
// CPU references: `crates/qwen4-kernels/tests/v26_prefill_qsa_tdd.rs`.

#define V26_MOE_BM 32
#define V26_SMEM_ROW 80
// 64-byte XOR-swizzled SMEM stride for V26 W4A4 MoE tiles: cuts gate_up SMEM from
// 28,416 B -> 23,296 B (fits 4 CTAs/SM = 33.3% occupancy instead of 3 CTAs/SM = 24.6%)
// with 0 shared-memory bank conflicts across all 32 warp lanes.
#define V26_MOE_SMEM_ROW 64
#define V26_QSA_SEL 512
#define V26_QSA_DENSE_LEN 2048
#define V26_NVFP4_INV_GS (1.0f / 2688.0f)
#define V26_INV_6 (1.0f / 6.0f)

// ============================================================================
// V26 helpers
// ============================================================================

// 8-byte cp.async with zero fill (src_bytes = 0 writes zeros for padded rows).
__device__ __forceinline__ void cp_async_8_zfill_v26(void* smem_dst, const void* gmem_src, uint32_t src_bytes) {
    const uint32_t dst = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 8, %2;"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes) : "memory"
    );
}

__device__ __forceinline__ int v26_swz64(int row, int col) {
    return col ^ (((row >> 1) & 3) << 4);
}

__device__ __forceinline__ uint32_t lds_b32_v26(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

// acc += (A * scale_a) . (B * scale_b) on the Blackwell block-scaled FP4 Tensor Core.
__device__ __forceinline__ void mma_nvfp4_m16n8k64_v26(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb, float (&acc)[4]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint16_t sel = 0; // byte-id and thread-id selectors (scale_vec::4X uses byte 0)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, {%13}, {%14, %15};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sfa), "h"(sel), "h"(sel), "r"(sfb), "h"(sel), "h"(sel)
    );
#elif defined(__CUDA_ARCH__)
    // These kernels only run on sm_120a / sm_121a; any other device arch traps instead of
    // returning wrong sums.
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb; (void)acc;
    __trap();
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb; (void)acc;
#endif
}

// 16 consecutive activations from an FP32 or (non-null) BF16 row.
__device__ __forceinline__ void load16_v26(
    const float* __restrict__ src_f32, const __nv_bfloat16* __restrict__ src_bf16, size_t off, float (&v)[16]
) {
    if (src_bf16 != nullptr) {
        const uint4* p = reinterpret_cast<const uint4*>(src_bf16 + off);
        const uint4 r0 = p[0];
        const uint4 r1 = p[1];
        const uint32_t w[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[2 * i] = __uint_as_float(w[i] << 16);
            v[2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
        }
    } else {
        const float4* p = reinterpret_cast<const float4*>(src_f32 + off);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 f = p[i];
            v[4 * i] = f.x;
            v[4 * i + 1] = f.y;
            v[4 * i + 2] = f.z;
            v[4 * i + 3] = f.w;
        }
    }
}

// Expert e whose M tiles contain global tile t: tile_offsets[e] <= t < tile_offsets[e + 1].
__device__ __forceinline__ int moe_tile_expert_v26(const int32_t* __restrict__ tile_offsets, int t) {
    int lo = 0;
    int hi = 257;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (__ldg(tile_offsets + mid) <= t) lo = mid + 1;
        else hi = mid;
    }
    return lo - 1;
}

// ============================================================================
// V26-5: QSA indexer Q/K prep (per-head GemmaRMSNorm + partial RoPE) and 4-token key pooling.
// ============================================================================
// One warp normalizes one 128-wide head held lane-strided (x_j = head[lane + 32 j]):
// x * rsqrt(mean(x^2) + eps) * (1 + w), then rotates pairs (i, i + 16), i < 16 (rot_dim = 32 =
// 0.25 * 128) by rp * theta^(-2i / 32) = rp * kMropeInvFreq64[2i] (theta = 1e7) using interleaved
// 3D mRoPE positions (pos_t, pos_h, pos_w) across pairs i = 0..15.
__device__ __forceinline__ void idx_head_norm_rope_v26(
    const float* __restrict__ src, const __nv_bfloat16* __restrict__ w,
    int pos_t, int pos_h, int pos_w, float eps, int lane,
    float& x0, float& x1, float& x2, float& x3
) {
    x0 = src[lane];
    x1 = src[lane + 32];
    x2 = src[lane + 64];
    x3 = src[lane + 96];
    const float ss = warp_reduce_sum_all_sm120(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
    const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    x0 = x0 * inv * (1.0f + __bfloat162float(w[lane]));
    x1 = x1 * inv * (1.0f + __bfloat162float(w[lane + 32]));
    x2 = x2 * inv * (1.0f + __bfloat162float(w[lane + 64]));
    x3 = x3 * inv * (1.0f + __bfloat162float(w[lane + 96]));
    const int pair = lane & 15;
    const int rem3 = pair % 3;
    const int rp = (rem3 == 1) ? pos_h : ((rem3 == 2 && pair < 15) ? pos_w : pos_t);
    float c;
    float s;
    mrope_sincos_d64(rp, pair << 1, c, s);
    const float partner = __shfl_xor_sync(0xffffffffu, x0, 16);
    x0 = (lane < 16) ? (x0 * c - partner * s) : (partner * s + x0 * c);
}

// ============================================================================
// V26-6: QSA indexer block scoring + exact top-512 block selection (8-bit radix select).
// ============================================================================
// Block-wide exclusive prefix count of `flag` (256 threads), plus the block total.
__device__ __forceinline__ void block_count_scan_v26(bool flag, int32_t* s_w, int& excl, int& total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const unsigned bal = __ballot_sync(0xffffffffu, flag);
    const int in_warp = __popc(bal & ((1u << lane) - 1u));
    if (lane == 0) s_w[warp] = __popc(bal);
    __syncthreads();
    int before = 0;
    int tot = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const int c = s_w[w];
        before += (w < warp) ? c : 0;
        tot += c;
    }
    __syncthreads();
    excl = before + in_warp;
    total = tot;
}

// ============================================================================
// V26-7 / V26-8: sparse causal FP8 attention over the selected 4-token blocks.
// ============================================================================
// One CTA = one query token x one KV head: MMA rows 0..7 are its 8 GQA query heads (rows 8..15
// stay zero), each 16-row K / V tile is 4 selected blocks x 4 tokens gathered by position, so the
// whole `full_attn_paged_fp8_verify_tc_v25_sm120` FP16 m16n8k16 pipeline (FP8 -> FP16 tile,
// per-row Q rescale, online softmax with per-tile P rescale, register prefetch of tile i + 1)
// is reused unchanged. With L <= 2048 the selection is the identity, i.e. dense causal attention.

// Logical KV position of row j (0..15) of sparse tile `tile`, or -1 (padding or k_pos > q_pos).
__device__ __forceinline__ int qsa_tile_kp_v26(
    const int32_t* __restrict__ sel_row, int num_sel, int tile, int j, int q_pos
) {
    const int si = (tile << 2) + (j >> 2);
    if (si >= num_sel) return -1;
    const int blk = __ldg(sel_row + si);
    if (blk < 0) return -1;
    const int kp = (blk << 2) + (j & 3);
    return (kp <= q_pos) ? kp : -1;
}

// Physical cache row of logical position kp: kp itself (contiguous, pt_row == nullptr) or the
// page-table row; -1 for kp < 0.
__device__ __forceinline__ int64_t qsa_kv_row_v26(const int32_t* __restrict__ pt_row, int kp, int page_shift) {
    if (kp < 0) return -1;
    if (pt_row == nullptr) return (int64_t)kp;
    return ((int64_t)pt_row[kp >> page_shift] << page_shift) + (int64_t)(kp & ((1 << page_shift) - 1));
}

// Raw FP8 K and V bytes of tile row (tid >> 3), bytes (tid & 7) * 32 .. +31 (zero for row < 0).
__device__ __forceinline__ void qsa_kv_tile_ld_v26(
    const uint8_t* __restrict__ k_cache, const uint8_t* __restrict__ v_cache, int64_t row, int kvh, int tid,
    uint4& kr0, uint4& kr1, uint4& vr0, uint4& vr1
) {
    if (row >= 0) {
        const size_t off = ((size_t)row * 2 + kvh) * 256 + ((tid & 7) << 5);
        const uint4* ks = reinterpret_cast<const uint4*>(k_cache + off);
        const uint4* vs = reinterpret_cast<const uint4*>(v_cache + off);
        kr0 = __ldg(ks);
        kr1 = __ldg(ks + 1);
        vr0 = __ldg(vs);
        vr1 = __ldg(vs + 1);
    } else {
        kr0 = make_uint4(0u, 0u, 0u, 0u);
        kr1 = kr0;
        vr0 = kr0;
        vr1 = kr0;
    }
}

// Threads 0..15 load the K scale, 16..31 the V scale of tile row (tid & 15); 0 for padding.
__device__ __forceinline__ float qsa_kv_scale_ld_v26(
    const float* __restrict__ k_scales, const float* __restrict__ v_scales, const int32_t* __restrict__ pt_row,
    int page_shift, int kp, int kvh, int tid
) {
    if (tid >= 32) return 0.0f;
    const int64_t row = qsa_kv_row_v26(pt_row, kp, page_shift);
    if (row < 0) return 0.0f;
    return (tid < 16) ? k_scales[(size_t)row * 2 + kvh] : v_scales[(size_t)row * 2 + kvh];
}

// Gated sparse attention of query row `row` (position q_pos) for KV head kvh; writes
// out[(row * 16 + qh) * 256 + d] = softmax(q k^T) v * sigmoid(gate_in) for qh = kvh * 8 .. +7.
__device__ __forceinline__ void qsa_sparse_attn_core_v26(
    const float* __restrict__ q_rot, const float* __restrict__ gate_in,
    const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scales,
    const int32_t* __restrict__ pt_row, int page_shift,
    const int32_t* __restrict__ sel_row, int num_sel, int q_pos, size_t row, int kvh,
    float* __restrict__ out, __half* __restrict__ out_fp16,
    int split = 0, int num_splits = 1,
    float* __restrict__ partial_out = nullptr,
    float* __restrict__ partial_m = nullptr,
    float* __restrict__ partial_l = nullptr
) {
    __shared__ __align__(16) __half s_kv[16 * V20_KV_STRIDE];
    __shared__ __align__(16) __half s_p[16 * V20_P_STRIDE];
    __shared__ __align__(16) float s_sc[4][16][24];
    __shared__ float s_qsc[16];
    __shared__ float s_ksc[16];
    __shared__ float s_vsc[16];
    __shared__ int32_t s_kpos[16];
    __shared__ float s_alpha[16];
    __shared__ float s_pvs[16];
    __shared__ float s_lsum[16];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int m = (warp_id << 2) + r;
        float4 qa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 qb = qa;
        if (m < 8) {
            const float4* src =
                reinterpret_cast<const float4*>(q_rot + (row * 16 + kvh * 8 + m) * 256 + (lane << 3));
            qa = src[0];
            qb = src[1];
        }
        float qmax = fmaxf(fmaxf(fmaxf(fabsf(qa.x), fabsf(qa.y)), fmaxf(fabsf(qa.z), fabsf(qa.w))),
                           fmaxf(fmaxf(fabsf(qb.x), fabsf(qb.y)), fmaxf(fabsf(qb.z), fabsf(qb.w))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) qmax = fmaxf(qmax, __shfl_xor_sync(0xffffffffu, qmax, off));
        const float inv = (qmax > 16384.0f) ? (16384.0f / qmax) : 1.0f;
        if (lane == 0) s_qsc[m] = (qmax > 16384.0f) ? (qmax / 16384.0f) : 1.0f;
        const __half2_raw h0 = __floats2half2_rn(qa.x * inv, qa.y * inv);
        const __half2_raw h1 = __floats2half2_rn(qa.z * inv, qa.w * inv);
        const __half2_raw h2 = __floats2half2_rn(qb.x * inv, qb.y * inv);
        const __half2_raw h3 = __floats2half2_rn(qb.z * inv, qb.w * inv);
        *reinterpret_cast<uint4*>(&s_kv[m * V20_KV_STRIDE + (lane << 3)]) = make_uint4(
            static_cast<uint32_t>(h0.x) | (static_cast<uint32_t>(h0.y) << 16),
            static_cast<uint32_t>(h1.x) | (static_cast<uint32_t>(h1.y) << 16),
            static_cast<uint32_t>(h2.x) | (static_cast<uint32_t>(h2.y) << 16),
            static_cast<uint32_t>(h3.x) | (static_cast<uint32_t>(h3.y) << 16)
        );
    }
    __syncthreads();

    uint32_t qf[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int kb = (warp_id << 6) + (ks << 4);
        qf[ks][0] = lds_u32_v20_sm120(&s_kv[g * V20_KV_STRIDE + kb + 2 * t]);
        qf[ks][1] = lds_u32_v20_sm120(&s_kv[(g + 8) * V20_KV_STRIDE + kb + 2 * t]);
        qf[ks][2] = lds_u32_v20_sm120(&s_kv[g * V20_KV_STRIDE + kb + 2 * t + 8]);
        qf[ks][3] = lds_u32_v20_sm120(&s_kv[(g + 8) * V20_KV_STRIDE + kb + 2 * t + 8]);
    }

    const int sm_row = (warp_id << 2) + (lane >> 3);
    const int j0 = (lane & 7) << 1;
    const bool row_live = sm_row < 8;
    const float row_qsc = s_qsc[sm_row];
    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }

    const int num_tiles = (num_sel + 3) >> 2;
    const int tile_start = (num_splits > 1) ? ((num_tiles * split) / num_splits) : 0;
    const int tile_end = (num_splits > 1) ? ((num_tiles * (split + 1)) / num_splits) : num_tiles;
    if (num_splits > 1 && tile_start >= tile_end) {
        if (warp_id == 0 && t == 0) {
            const int qh = kvh * 8 + g;
            const size_t head_split = (row * 16 + qh) * (size_t)num_splits + (size_t)split;
            partial_m[head_split] = -3.402823466e+38f;
            partial_l[head_split] = 0.0f;
        }
        return;
    }
    const int ld_j = tid >> 3;
    uint4 kr0, kr1, vr0, vr1;
    qsa_kv_tile_ld_v26(k_cache, v_cache,
                       qsa_kv_row_v26(pt_row, qsa_tile_kp_v26(sel_row, num_sel, tile_start, ld_j, q_pos), page_shift),
                       kvh, tid, kr0, kr1, vr0, vr1);
    int kp_pref = qsa_tile_kp_v26(sel_row, num_sel, tile_start, tid & 15, q_pos);
    float sc_pref = qsa_kv_scale_ld_v26(k_scales, v_scales, pt_row, page_shift, kp_pref, kvh, tid);
    __syncthreads();

    #pragma unroll 1
    for (int tile = tile_start; tile < tile_end; ++tile) {
        kv_tile_st_v20_sm120(s_kv, tid, kr0, kr1);
        if (tid < 16) {
            s_ksc[tid] = sc_pref;
            s_kpos[tid] = kp_pref;
        } else if (tid < 32) {
            s_vsc[tid - 16] = sc_pref;
        }
        __syncthreads();

        float sc[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            sc[nt][0] = 0.0f;
            sc[nt][1] = 0.0f;
            sc[nt][2] = 0.0f;
            sc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kb = (warp_id << 6) + (ks << 4);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t b0 = lds_u32_v20_sm120(&s_kv[(nt * 8 + g) * V20_KV_STRIDE + kb + 2 * t]);
                const uint32_t b1 = lds_u32_v20_sm120(&s_kv[(nt * 8 + g) * V20_KV_STRIDE + kb + 2 * t + 8]);
                mma_m16n8k16_f16_acc_v20_sm120(qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b0, b1, sc[nt]);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            *reinterpret_cast<float2*>(&s_sc[warp_id][g][nt * 8 + 2 * t]) = make_float2(sc[nt][0], sc[nt][1]);
            *reinterpret_cast<float2*>(&s_sc[warp_id][g + 8][nt * 8 + 2 * t]) = make_float2(sc[nt][2], sc[nt][3]);
        }
        __syncthreads();

        kv_tile_st_v20_sm120(s_kv, tid, vr0, vr1);
        if (tile + 1 < tile_end) {
            qsa_kv_tile_ld_v26(k_cache, v_cache,
                               qsa_kv_row_v26(pt_row, qsa_tile_kp_v26(sel_row, num_sel, tile + 1, ld_j, q_pos), page_shift),
                               kvh, tid, kr0, kr1, vr0, vr1);
            const int kp_next = qsa_tile_kp_v26(sel_row, num_sel, tile + 1, tid & 15, q_pos);
            sc_pref = qsa_kv_scale_ld_v26(k_scales, v_scales, pt_row, page_shift, kp_next, kvh, tid);
            kp_pref = kp_next;
        }

        const float2 w0 = *reinterpret_cast<const float2*>(&s_sc[0][sm_row][j0]);
        const float2 w1 = *reinterpret_cast<const float2*>(&s_sc[1][sm_row][j0]);
        const float2 w2 = *reinterpret_cast<const float2*>(&s_sc[2][sm_row][j0]);
        const float2 w3 = *reinterpret_cast<const float2*>(&s_sc[3][sm_row][j0]);
        const float s0 = (((w0.x + w1.x) + w2.x) + w3.x) * row_qsc * s_ksc[j0];
        const float s1 = (((w0.y + w1.y) + w2.y) + w3.y) * row_qsc * s_ksc[j0 + 1];
        const bool ok0 = row_live && s_kpos[j0] >= 0;
        const bool ok1 = row_live && s_kpos[j0 + 1] >= 0;
        int any = (ok0 || ok1) ? 1 : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) any |= __shfl_xor_sync(0xffffffffu, any, off);
        const float row_max = shfl_xor8_max_v20_sm120(fmaxf(ok0 ? s0 : -3.402823466e+38f, ok1 ? s1 : -3.402823466e+38f));
        const float new_m = (l_sum > 0.0f) ? fmaxf(m_max, row_max) : row_max;
        const float alpha_raw = (l_sum > 0.0f) ? __expf(m_max - new_m) : 0.0f;
        const float p0 = ok0 ? __expf(s0 - new_m) : 0.0f;
        const float p1 = ok1 ? __expf(s1 - new_m) : 0.0f;
        float tile_l = p0 + p1;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) tile_l += __shfl_xor_sync(0xffffffffu, tile_l, off);
        const float pv0 = p0 * s_vsc[j0];
        const float pv1 = p1 * s_vsc[j0 + 1];
        const float pv_max = shfl_xor8_max_v20_sm120(fmaxf(fabsf(pv0), fabsf(pv1)));
        const float inv_pv = (pv_max > 0.0f) ? (1.0f / pv_max) : 0.0f;
        float alpha = 1.0f;
        float pvs = 0.0f;
        __half2_raw ph;
        ph.x = 0;
        ph.y = 0;
        if (any != 0) {
            alpha = alpha_raw;
            pvs = pv_max;
            l_sum = l_sum * alpha_raw + tile_l;
            m_max = new_m;
            ph = __floats2half2_rn(pv0 * inv_pv, pv1 * inv_pv);
        }
        *reinterpret_cast<uint32_t*>(&s_p[sm_row * V20_P_STRIDE + j0]) =
            static_cast<uint32_t>(ph.x) | (static_cast<uint32_t>(ph.y) << 16);
        if ((lane & 7) == 0) {
            s_alpha[sm_row] = alpha;
            s_pvs[sm_row] = pvs;
        }
        __syncthreads();

        const float al_lo = s_alpha[g];
        const float al_hi = s_alpha[g + 8];
        const float pv_lo = s_pvs[g];
        const float pv_hi = s_pvs[g + 8];
        const uint32_t pa0 = lds_u32_v20_sm120(&s_p[g * V20_P_STRIDE + 2 * t]);
        const uint32_t pa1 = lds_u32_v20_sm120(&s_p[(g + 8) * V20_P_STRIDE + 2 * t]);
        const uint32_t pa2 = lds_u32_v20_sm120(&s_p[g * V20_P_STRIDE + 2 * t + 8]);
        const uint32_t pa3 = lds_u32_v20_sm120(&s_p[(g + 8) * V20_P_STRIDE + 2 * t + 8]);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int n = (warp_id << 6) + (nt << 3) + g;
            const uint32_t b0 = pack_h2_v20_sm120(s_kv[(2 * t) * V20_KV_STRIDE + n], s_kv[(2 * t + 1) * V20_KV_STRIDE + n]);
            const uint32_t b1 = pack_h2_v20_sm120(s_kv[(2 * t + 8) * V20_KV_STRIDE + n], s_kv[(2 * t + 9) * V20_KV_STRIDE + n]);
            float d0, d1, d2, d3;
            mma_m16n8k16_f16_v17_sm120(pa0, pa1, pa2, pa3, b0, b1, d0, d1, d2, d3);
            o_acc[nt][0] = fmaf(d0, pv_lo, o_acc[nt][0] * al_lo);
            o_acc[nt][1] = fmaf(d1, pv_lo, o_acc[nt][1] * al_lo);
            o_acc[nt][2] = fmaf(d2, pv_hi, o_acc[nt][2] * al_hi);
            o_acc[nt][3] = fmaf(d3, pv_hi, o_acc[nt][3] * al_hi);
        }
        __syncthreads();
    }

    if ((lane & 7) == 0) {
        s_lsum[sm_row] = l_sum;
        s_alpha[sm_row] = m_max;
    }
    __syncthreads();

    // Rows 0..7 (accumulator elements 0 and 1) are the 8 live query heads.
    const int qh = kvh * 8 + g;
    if (num_splits > 1) {
        const size_t head_split = (row * 16 + qh) * (size_t)num_splits + (size_t)split;
        if (warp_id == 0 && t == 0) {
            partial_m[head_split] = s_alpha[g];
            partial_l[head_split] = s_lsum[g];
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d = (warp_id << 6) + (nt << 3) + 2 * t;
            *reinterpret_cast<float2*>(&partial_out[head_split * 256u + (size_t)d]) =
                make_float2(o_acc[nt][0], o_acc[nt][1]);
        }
        return;
    }
    const float l_den = fmaxf(s_lsum[g], 1e-6f);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d = (warp_id << 6) + (nt << 3) + 2 * t;
        const size_t out_idx = (row * 16 + qh) * 256 + d;
        const float v0 = (o_acc[nt][0] / l_den) * sigmoid_f(gate_in[out_idx]);
        const float v1 = (o_acc[nt][1] / l_den) * sigmoid_f(gate_in[out_idx + 1]);
        *reinterpret_cast<float2*>(&out[out_idx]) = make_float2(v0, v1);
        if (out_fp16 != nullptr) {
            *reinterpret_cast<__half2*>(&out_fp16[out_idx]) = __floats2half2_rn(v0, v1);
        }
    }
}

// ============================================================================
// Wave 3 (V27): Fused NVFP4 TC lm_head Top-32 + 16-Token TC Chunked GDN Prefill
// ============================================================================
// V27 (Wave 3A, Blackwell sm_120a / sm_121a): two prefill / C = 32 verify kernels.
//
//   1. lmhead_nvfp4_w4a4_topk32_v27_sm120: W4A4 NVFP4 lm_head on the block-scaled FP4 Tensor Core
//      (mma_nvfp4_m16n8k64_v26, the GB10-verified m16n8k64 fragment / scale mapping) with an
//      on-chip per-row Top-32 epilogue. The [B, V] FP32 logits never reach global memory: the
//      kernel writes only [B, num_v_blocks, 32] sorted (val desc, id asc) partial lists, the exact
//      partial_vals / partial_ids input of `lmhead_stoch_verify_multi_slot_v25_sm120`.
//   2. gdn_prefill_tc_chunk16_{prep,recur}_v27_sm120: chunked (CK = 16) Gated DeltaNet prefill.
//      prep is fully parallel over (chunk, v_head); recur carries the 128 x 128 state of one head
//      in FP32 registers across all chunks and runs every GEMM on mma.m16n8k16 BF16 Tensor Cores
//      in split-BF16 ("bf16x3": a_hi*b_hi + a_hi*b_lo + a_lo*b_hi) so the result tracks the FP32
//      sequential recurrence to ~3e-5 after RMSNorm (plain BF16 operands drift to ~1e-2).
//
// Included at the bottom of `qwen4_sm120.cu` after `qwen4_sm120_prefill_v26.cuh`, so it reuses
// that translation unit's helpers (pdl_wait_primary / pdl_launch_dependents, sigmoid_f,
// warp_reduce_sum_all_sm120, warp_topk_insert_sm120, v9p_mma_m16n8k16_bf16, v9p_cp_async_ca_16,
// v9p_cp_async_commit / v9p_cp_async_wait, cp_async_8_zfill_v26, lds_b32_v26,
// mma_nvfp4_m16n8k64_v26, V26_SMEM_ROW) and includes no headers of its own.
//
// GDN math (identical to `gdn_verify_pingpong_multi_slot_v25_sm120` step by step):
//   g_t = -exp(A_log) * softplus(a_t + dt_bias), beta_t = sigmoid(b_t), q / k L2-normalized
//   (eps 1e-6), S <- exp(g_t) S; delta = beta_t (v_t - S^T k_t); S += k_t delta^T;
//   y_t = S^T q_t / sqrt(128); out = y * rsqrt(mean(y^2) + 1e-6) * norm_w * sigmoid(z).
// Chunk form (G_i = sum_{t <= i} g_t inside the chunk, S0 = state at chunk start):
//   L_ij   = beta_i exp(G_i - G_j) (k_i . k_j)   (j < i),  solve = (I + L)^-1 diag(beta)
//   mqk_ij = exp(G_i - G_j) (q_i . k_j)          (j <= i)
//   P = K S0, Delta = solve (V - diag(exp(G)) P), Y = diag(exp(G)) Q S0 + mqk Delta,
//   S1 = exp(G_15) S0 + K^T diag(exp(G_15 - G)) Delta.
// Padded tail rows have q = k = v = 0, g = 0 and beta = 0, so they contribute nothing and
// G_15 = G_{c_len - 1}.
//
// CPU references: `crates/qwen4-kernels/tests/v27_lmhead_gdn_tdd.rs`.

#define V27_TOPK 32
#define V27_LM_BM 32
#define V27_LM_BN 128
#define V27_LM_TILE_LD 136
#define V27_CK 16
#define V27_GDN_LD 136
#define V27_GDN_TLD 24

// Zero-extra-SMEM XOR swizzle for transposed key tile s_kth/s_ktl[128][V27_GDN_TLD]:
// eliminates 16-way bank conflicts on stride-4 row writes while preserving 4-byte bf16x2 alignment.
__device__ __forceinline__ int kt_swz_v27(int d, int t) {
    return t ^ (((d >> 3) & 7) << 1);
}
#define V27_GDN_YLD 132

// ============================================================================
// V27 helpers
// ============================================================================

__device__ __forceinline__ uint32_t ld_bf16x2_v27(const __nv_bfloat16* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

// x = hi + lo with hi = bf16_rn(x), lo = bf16_rn(x - hi).
__device__ __forceinline__ void split_bf16_v27(float x, __nv_bfloat16& hi, __nv_bfloat16& lo) {
    hi = __float2bfloat16_rn(x);
    lo = __float2bfloat16_rn(x - __bfloat162float(hi));
}

// Packed {x0 (bits 15..0), x1 (bits 31..16)} hi / lo BF16 pairs for an MMA fragment register.
__device__ __forceinline__ void split_pack_bf16x2_v27(float x0, float x1, uint32_t& hi, uint32_t& lo) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(x0, x1);
    const float2 hf = __bfloat1622float2(h);
    const __nv_bfloat162 l = __floats2bfloat162_rn(x0 - hf.x, x1 - hf.y);
    hi = *reinterpret_cast<const uint32_t*>(&h);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}

// acc += A * B with A = ah + al, B = bh + bl in split BF16 (the al * bl term is below FP32 ulp).
__device__ __forceinline__ void mma_bf16x3_v27(
    const uint32_t (&ah)[4], const uint32_t (&al)[4],
    uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1, float (&acc)[4]
) {
    v9p_mma_m16n8k16_bf16(al[0], al[1], al[2], al[3], bh0, bh1, acc[0], acc[1], acc[2], acc[3]);
    v9p_mma_m16n8k16_bf16(ah[0], ah[1], ah[2], ah[3], bl0, bl1, acc[0], acc[1], acc[2], acc[3]);
    v9p_mma_m16n8k16_bf16(ah[0], ah[1], ah[2], ah[3], bh0, bh1, acc[0], acc[1], acc[2], acc[3]);
}

// 32-lane descending (val desc, id asc) bitonic sort in registers (same network as
// block_merge_warps_topk_sm120).
__device__ __forceinline__ void warp_sort32_desc_v27(float& v, int32_t& id, int lane) {
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir_asc = ((lane & k) != 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, j);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, id, j);
            const bool lane_is_lo = ((lane & j) == 0);
            const bool other_better = (ov > v) || (ov == v && oi < id);
            const bool want_better = (lane_is_lo != dir_asc);
            if (want_better ? other_better : (!other_better && (ov != v || oi != id))) {
                v = ov;
                id = oi;
            }
        }
    }
}

// Parallel 32-lane Batcher bitonic top-32 merge of one incoming 32-column chunk `(cv, ci, valid)`
// into an already-descending `(rv, ri)` register vector (`lane 0` best .. `lane 31` worst = `rmin`),
// under the exact `(val desc, id asc)` total order.
// Replaces up to 32 serial `warp_topk_insert_sm120` calls (640 SHFLs) with a 1-cycle fast-skip
// when no lane beats `rmin`, or 20 parallel SHFLs (no loop, zero divergence!) when any lane enters.
__device__ __forceinline__ void warp_topk32_merge_chunk_v36(
    float cv,
    int32_t ci,
    bool valid,
    int lane,
    float& rv,
    int32_t& ri,
    float& rmin
) {
    const float neg_inf = -__int_as_float(0x7f800000);
    const bool ok = valid && (cv == cv);
    if (!__any_sync(0xffffffffu, ok && (cv >= rmin))) {
        return;
    }
    if (!ok) {
        cv = neg_inf;
        ci = 0x7fffffff;
    }
    // 1. Sort incoming 32 elements ASCENDING (`lane 0` worst .. `lane 31` best) so `[rv, cv]` is bitonic.
    #pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir_asc = ((lane & k) == 0);
        #pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, cv, j);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, ci, j);
            const bool lane_is_lo = ((lane & j) == 0);
            const bool other_better = (ov > cv) || (ov == cv && oi < ci);
            const bool want_better = (lane_is_lo != dir_asc);
            if (want_better ? other_better : (!other_better && (ov != cv || oi != ci))) {
                cv = ov;
                ci = oi;
            }
        }
    }
    // 2. Compare-take-max lane-by-lane: exact 32-element bitonic top half of the 64 elements.
    if ((cv > rv) || (cv == rv && ci < ri)) {
        rv = cv;
        ri = ci;
    }
    // 3. 5-stage bitonic merge back to exact DESCENDING order (`lane 0` best .. `lane 31` worst).
    #pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, rv, j);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, ri, j);
        const bool lane_is_lo = ((lane & j) == 0);
        const bool other_better = (ov > rv) || (ov == rv && oi < ri);
        if (lane_is_lo ? other_better : (!other_better && (ov != rv || oi != ri))) {
            rv = ov;
            ri = oi;
        }
    }
    rmin = __shfl_sync(0xffffffffu, rv, 31);
}

// ============================================================================
// V27-1: W4A4 NVFP4 lm_head on m16n8k64 FP4 Tensor Cores + on-chip per-row Top-32.
// ============================================================================

// ============================================================================
// V27-3: chunk-16 GDN prefill recurrence + fused RMSNorm + sigmoid(z) gate, with optional
// parallel-V column tiling over gridDim.y.
// ============================================================================
// ============================================================================
// Cache & Memory Transfer Kernels (Blackwell sm_120a / sm_121)
//
// 1. kv_fp8_scatter_gather_all_layers_sm120:
//    Replaces up to 57,862 tiny cuMemcpyDtoDAsync_v2 calls in
//    copy_prefill_state_to_slot / copy_slot_state_to_single_stream with a
//    single vectorized 128-bit GPU launch across all 10 full-attention layers.
// 2. ssm_conv_copy_all_layers_sm120:
//    Replaces 61 SSM/conv/PLE cuMemcpyDtoDAsync_v2 calls with 1 launch.
// 3. qsa_pooled_k_f32_to_bf16_sm120 / qsa_pooled_k_bf16_to_f32_sm120:
//    Packs/unpacks compact BF16 QSA indexer pooled-K cache (640 B/tok) for
//    snapshot/prefix persistence without dense O(N^2) fallback on restore.
// 4. copy_mapped_slices_sm120:
//    Scatters N packed control slices from one zero-copy PinnedMappedBuffer
//    (CU_MEMHOSTALLOC_DEVICEMAP) into device buffers in 1 GPU launch,
//    eliminating 20+ pageable cuMemcpyHtoDAsync_v2 stalls per decode step.
// ============================================================================

// ============================================================================
// Wave 4 (V28): BF16 TC shared_down + Adaptive M=16 W4A16 MoE + Full-Warp GDN
// ============================================================================
// V28 (Wave 4A, Blackwell sm_120a / sm_121a): Tensor Core decode / verify kernels for
// Qwen4-35B-A3B-NVFP4:
//   1. nvfp4_gemm_bf16_tc_v28_sm120: NVFP4 weight x BF16 activation GEMM on
//      mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 for moe.shared_down_proj (and any dense
//      projection whose activations spike). SwiGLU outputs above 65,504 overflow FP16; BF16 keeps
//      the FP32 8-bit exponent, so +-1e5 spikes lose only 2^-9 relative precision and never clip.
//      Replaces the SIMT packed-half `nvfp4_gemm_per_tok_scale_prefill_v13_sm120` (M <= 1024).
//   2. A 16-row adaptive W4A16 routed MoE: `moe_plan_tiles_m16_v28_sm120` splits every expert's
//      routed rows into 16-row tiles, and the gate_up / down GEMMs run one CTA per (tile, 64-col
//      block). At C = 4..32 (B = 32..256, mean 2..8 routes per expert) V9's 32-row tiles padded
//      >= 75% of the MMA rows and looped multi-tile experts serially inside one CTA.
//
// Included at the bottom of `qwen4_sm120.cu` (after `qwen4_sm120_v27_lmhead_gdn.cuh`), so it reuses
// that translation unit's helpers (pdl_wait_primary / pdl_launch_dependents, silu_f,
// decode_fp4x2_to_bf16x2_sm120, v9p_decode_fp4x2_to_h2, v9p_fp8_to_half, v9p_pack_bf2_u32,
// v9p_pack_h2_u32, v9p_mma_m16n8k16_bf16 / _f16, v9p_cp_async_*, v9p_make_evict_first_policy) and
// includes no headers of its own.
//
// NVFP4 layouts (identical to `DenseWeight::Nvfp4` and the V9 MoE kernels):
//   packed  [rows, K/2]   byte j = element 2j (bits 3..0) | element 2j+1 (bits 7..4)
//   scales  [rows, K/16]  UE4M3 per 16-element block, row-major
//   tensor  FP32 per matrix / expert, applied once to the FP32 accumulator.
// e2m1 (<= 2 significant bits) x ue4m3 (<= 4 significant bits) is exact in both FP16 and BF16,
// so the dequantized weight fragments carry no rounding error.
//
// m16n8k16 fragments (16-bit operands), g = lane >> 2, tq = lane & 3:
//   A (16x16, row-major): a0 = row g, k 2tq..2tq+1; a1 = row g+8; a2 / a3 = k + 8.
//   B (16x8,  col-major): b0 = col g, k 2tq..2tq+1; b1 = col g, k + 8. With the packed layout
//   that is byte 8 kb + tq (b0) and 8 kb + 4 + tq (b1) of the row's 32-byte BK = 64 slice.
//   D: d0, d1 = row g, cols 2tq, 2tq+1; d2, d3 = row g+8.
// SMEM rows are padded (16-bit operands: 72 elements = 36 words, NVFP4: 48 bytes = 12 words) so
// the 8 quads' fragment loads hit distinct banks.
//
// CPU references: `crates/qwen4-kernels/tests/v28_decode_tdd.rs`.

#define V28_X_LD 72
#define V28_W_LD 48
#define V28_MOE_BM 16

// ============================================================================
// V28 helpers
// ============================================================================

__device__ __forceinline__ __nv_bfloat162 ue4m3_to_bf16x2_v28(uint8_t sc) {
    const float f = __half2float(v9p_fp8_to_half(sc));
    return __floats2bfloat162_rn(f, f);
}

// Two e2m1 weights times their block scale as a BF16x2 B-fragment register (exact).
__device__ __forceinline__ uint32_t fp4x2_scaled_bf16x2_v28(uint8_t byte, __nv_bfloat162 sc) {
    return v9p_pack_bf2_u32(__hmul2(decode_fp4x2_to_bf16x2_sm120(byte), sc));
}

// Two e2m1 weights times their block scale as an FP16x2 B-fragment register (exact).
__device__ __forceinline__ uint32_t fp4x2_scaled_h2_v28(uint8_t byte, __half2 sc) {
    return v9p_pack_h2_u32(__hmul2(v9p_decode_fp4x2_to_h2(byte), sc));
}

// ============================================================================
// V28-2: device-side 16-row MoE tile plan (zero host sync).
// ============================================================================

// ============================================================================
// V28-3: W4A16 grouped MoE gate_proj + up_proj + SwiGLU, 16-row tiles (FP16 Tensor Cores).
// ============================================================================

// ============================================================================
// V28-4: W4A16 grouped MoE down_proj, 16-row tiles (BF16 Tensor Cores, zero atomics).
// ============================================================================
// V28 (Wave 4A-2, Blackwell sm_120a / sm_121a): a prefill bottleneck kernel rebuilt so every
// warp does Tensor Core work.
//
//   gdn_prefill_tc_chunk16_recur_v28_sm120: the V27 chunk-16 Gated DeltaNet recurrence
//   (same 12-argument ABI, same ws_* inputs from gdn_prefill_tc_chunk16_prep_v27_sm120) with
//   the value columns split so that each of the 4 warps owns exactly 8 = the N width of one
//   mma.m16n8k16. V27 at gridDim.y = 4 runs 2 of its 8 warps on math; here all 4 are.
//
// QSA sparse prefill stays on the per-query V26 indexer and attention: a block selection shared
// by several queries would let a later query evict a block an earlier query needs.
//
// Included at the bottom of `qwen4_sm120.cu` after `qwen4_sm120_v27_lmhead_gdn.cuh`, so it reuses
// that translation unit's helpers (pdl_wait_primary / pdl_launch_dependents,
// v9p_mma_m16n8k16_bf16 via mma_bf16x3_v27, ld_bf16x2_v27, split_bf16_v27,
// split_pack_bf16x2_v27, and the macros V27_CK, V27_GDN_LD, V27_GDN_TLD) and includes no headers
// of its own.
//
// m16n8k16 fragments (16-bit operands), g = lane >> 2, tq = lane & 3:
//   A (16x16 row-major): a0 = row g, k 2tq..2tq+1; a1 = row g+8; a2 / a3 = k + 8.
//   B (16x8 col-major):  b0 = k 2tq..2tq+1, col g; b1 = k + 8.
//   C / D (16x8):        c0, c1 = row g, cols 2tq, 2tq+1; c2, c3 = row g+8.
// A C tile packed to 16-bit pairs is, per 8-row half, an m8n8 row fragment; movmatrix.trans turns
// it into the transposed row fragment, which is exactly the B fragment of the same matrix read as
// [k][n]. That is what lets the GDN state live in accumulator registers and feed the next chunk's
// GEMMs as a B operand with no shared-memory round trip.
//
// CPU references: `crates/qwen4-kernels/tests/v28_prefill_tdd.rs`.

#define V28_GDN_DV_TILE 32

// ============================================================================
// V28 helpers
// ============================================================================

// Transpose of an m8n8 16-bit row fragment held across the warp.
__device__ __forceinline__ uint32_t movmatrix_trans_b16_v28(uint32_t x) {
    uint32_t y;
    asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}

// 16 x 8 FP32 accumulator tile X -> split-BF16 B fragments of X read as a [k = 16][n = 8] operand
// (bh0 / bl0 = X[2tq..2tq+1][g], bh1 / bl1 = X[2tq+8..2tq+9][g]).
__device__ __forceinline__ void acc_to_bfrag_bf16x3_v28(
    const float (&c)[4], uint32_t& bh0, uint32_t& bh1, uint32_t& bl0, uint32_t& bl1
) {
    uint32_t h;
    uint32_t l;
    split_pack_bf16x2_v27(c[0], c[1], h, l);
    bh0 = movmatrix_trans_b16_v28(h);
    bl0 = movmatrix_trans_b16_v28(l);
    split_pack_bf16x2_v27(c[2], c[3], h, l);
    bh1 = movmatrix_trans_b16_v28(h);
    bl1 = movmatrix_trans_b16_v28(l);
}

// Split-BF16 A fragment of rows r0 .. r0+15, cols c0 .. c0+15 of a hi / lo [rows][ld] pair.
// When SWZ_KT == true, applies `kt_swz_v27` to eliminate 16-way bank conflicts on s_kth/s_ktl.
template <bool SWZ_KT = false>
__device__ __forceinline__ void lds_afrag_bf16x3_v28(
    const __nv_bfloat16* hi, const __nv_bfloat16* lo, int ld, int r0, int c0, int g, int tq,
    uint32_t (&ah)[4], uint32_t (&al)[4]
) {
    const int row0 = r0 + g;
    const int row1 = row0 + 8;
    const int col0 = c0 + (tq << 1);
    const int col1 = col0 + 8;
    const int o00 = row0 * ld + (SWZ_KT ? kt_swz_v27(row0, col0) : col0);
    const int o10 = row1 * ld + (SWZ_KT ? kt_swz_v27(row1, col0) : col0);
    const int o01 = row0 * ld + (SWZ_KT ? kt_swz_v27(row0, col1) : col1);
    const int o11 = row1 * ld + (SWZ_KT ? kt_swz_v27(row1, col1) : col1);
    ah[0] = ld_bf16x2_v27(hi + o00);
    ah[1] = ld_bf16x2_v27(hi + o10);
    ah[2] = ld_bf16x2_v27(hi + o01);
    ah[3] = ld_bf16x2_v27(hi + o11);
    al[0] = ld_bf16x2_v27(lo + o00);
    al[1] = ld_bf16x2_v27(lo + o10);
    al[2] = ld_bf16x2_v27(lo + o01);
    al[3] = ld_bf16x2_v27(lo + o11);
}

// ============================================================================
// Track K (V29): BF16 shared-gate dot + wide HC inject / up_mix + 32-V-block lm_head
//                + K <= 16 multi-slot stochastic verify + device-length shortlist lm_head
// ============================================================================
// V29 (Track K, Blackwell sm_120a / sm_121a): wide verify, Graph A and K = 16 kernels.
//
//   1. shared_gate_bf16_dot_v29_sm120: the MoE shared-expert gate sigmoid input
//      y[b] = dot(bf16(x[b]), w) in FP32 (one warp per token, zero SMEM), replacing the cuBLAS
//      N = 1 BF16 GEMM plus the f32_to_bf16_vec activation cast that fed it.
//   2. fused_hc_inject_rmsnorm_wide_v29_sm120: the exact math and ABI of
//      fused_hc_inject_rmsnorm_fp16_bf16_sm120 at 6 CTAs per SM, for B = 1..=65535.
//   3. fused_hc_up_mix_nvfp4_wide_v29_sm120: the exact math and ABI of
//      fused_hc_up_mix_nvfp4_v7_sm120 with 16-token tiles spread over blockIdx.y, so B > 8 runs
//      ceil(B / 16) x 256 CTAs instead of one serial 8-token loop per CTA.
//   4. lmhead_nvfp4_w4a4_topk32_v29_sm120: lmhead_nvfp4_w4a4_topk32_v27_sm120 with num_v_blocks
//      defaulting to 32 (when <= 0) and capped at 32 partial lists per row.
//   5. lmhead_topk_stoch_reduce_verify_multi_slot_v29_sm120: lmhead_stoch_verify_multi_slot_v25_sm120
//      raised from K <= 12 to K <= 16 plus per-slot draft counts (slot_draft_lens).
//   6. dflash2_shortlist_lmhead_dynlen_v29_sm120: gemv_nvfp4_shortlist_lmhead_topk_batched_v25_sm120
//      with the shortlist length read from device memory, so a captured CUDA graph replays it
//      unchanged while the shortlist grows.
//
// Included at the bottom of `qwen4_sm120.cu` after `qwen4_sm120_v28_prefill.cuh`, so it reuses
// that translation unit's helpers and includes no headers of its own.
//
// CPU references: `crates/qwen4-kernels/tests/v29_tdd.rs`.

#define V29_MAX_K 16
#define V29_MAX_SPLITS 32
#define V29_LM_VBLOCKS 32
#define V29_HC_BM 16

// BF16 round-to-nearest-even of an FP32 activation, kept in FP32 (the cuBLAS BF16 GEMM input).
__device__ __forceinline__ float bf16_round_v29(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

// ============================================================================
// V29-3: HC up (NVFP4 [8192, 256]) + sigmoid mix over 4 streams, 16-token tiles.
// ============================================================================

// ============================================================================
// V29-4: W4A4 NVFP4 lm_head + per-row Top-32, default 32 V-blocks.
// ============================================================================

// ============================================================================
// Track W6-K (V30): B <= 16 decode / verify kernels (two-slab NVFP4 Tensor Core tiles, 4-token
//                   FP8 attention CTAs, PLE conv history, 2-warp GDN recurrence, W4A4 m16 MoE)
// ============================================================================
// V30 (Blackwell sm_120a): decode / verify kernels with zero register spills.
//
//   1. ple_conv_record_history_v30_sm120 / 2. ple_conv_commit_history_v30_sm120: copy the 9-tap PLE
//      conv state plus the B new rows into a [9 + B, C] history, then copy rows adv .. adv + 8 back,
//      which is exactly the conv state after the first adv accepted rows (adv = 1..=16).
//   3. full_attn_decode_fp8_batched4_v30_sm120: full_attn_decode_fp8_tc_b8_v20_sm120 with 4 query
//      tokens (32 MMA rows) per CTA, so every FP8 K / V tile serves 4 tokens instead of 2.
//   4. fused_hc_down_up_mix_b16_v30_sm120, 5. gdn_in_proj_4way_conv_b16_v30_sm120,
//   6. fused_router_and_shared_gate_up_b16_v30_sm120, 7. fused_top8_and_shared_down_b16_v30_sm120,
//   8. lmhead_nvfp4_topk_b16_v30_sm120: the V21 / V19 / V18 kernels for B = 1..=16. Tokens 0..7
//      form slab 0 and tokens 8..15 slab 1; each decoded weight fragment (the m16n8k16 A operand)
//      feeds one MMA per slab, so B = 9..=16 reads every weight byte once. Slab 0 runs the exact
//      V17 instruction sequence, so B <= 8 results are bit-identical to the kernels they widen.
//   9. gdn_recur_2warp_v30_sm120: gdn_prefill_tc_chunk16_recur_v28_sm120 with 2 warps (16 value
//      columns) per CTA: 256 CTAs instead of 128, identical per-warp math.
//  10. moe_gate_up_w4a4_m16_v30_sm120 / 11. moe_down_w4a4_m16_v30_sm120: the V26 W4A4 block-scaled
//      FP4 MoE GEMMs on 16-row tiles from moe_plan_tiles_m16_v28_sm120 (no per-CTA binary search,
//      no 32-row padding).
//  12. lmhead_nvfp4_w4a4_topk32_v30_sm120: four 16-row slabs reuse each weight tile
//      and write the V29 per-row Top-32 partials.
//
// Included at the bottom of `qwen4_sm120.cu` after `qwen4_sm120_v29.cuh`, so it reuses that
// translation unit's helpers and includes no headers of its own.
//
// CPU references: `crates/qwen4-kernels/tests/v30_tdd.rs`.

#define V30_MAX_B 16
#define V30_GDN_DV_TILE 16
#define V30_MOE_BM 16
#define V30_LM_BM 64

// ============================================================================
// V30 helpers
// ============================================================================

// nvfp4_tc_accum_v17_sm120 for two 8-token slabs: acc0 = tokens 0..7 (the V17 accumulation, bit for
// bit), acc1 = tokens 8..15 (zero when B <= 8). The A fragments (decoded weights) are built once
// per block-16 group and issued against both slabs' B fragments.
__device__ __forceinline__ void nvfp4_tc_accum_b16_v30_sm120(
    Nvfp4TcStreamV17Sm120& s, const __half* __restrict__ X, int x_stride, int K, int B,
    int warp_id, int lane, float (&acc0)[4], float (&acc1)[4]
) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const int o2 = ((t & 1) << 3) | ((t & 2) << 1);
    const bool two = B > 8;
    const bool tok0 = g < B;
    const bool tok1 = g + 8 < B;
    const __half* xg0 = X + (size_t)(tok0 ? g : 0) * (size_t)x_stride + o2;
    const __half* xg1 = X + (size_t)(tok1 ? g + 8 : 0) * (size_t)x_stride + o2;
    const int n_chunks = K >> 6;
    acc0[0] = acc0[1] = acc0[2] = acc0[3] = 0.0f;
    acc1[0] = acc1[1] = acc1[2] = acc1[3] = 0.0f;

    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint4 wv = s.wv;
        const uint32_t sv = s.sv;
        if (c + 4 < n_chunks) nvfp4_tc_load_chunk_v17_sm120(s, c + 4);

        uint2 xv0[4];
        uint2 xv1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            xv0[j] = tok0 ? *reinterpret_cast<const uint2*>(xg0 + (c << 6) + (j << 4)) : make_uint2(0u, 0u);
            if (two) {
                xv1[j] = tok1 ? *reinterpret_cast<const uint2*>(xg1 + (c << 6) + (j << 4)) : make_uint2(0u, 0u);
            }
        }

        uint32_t wl0, wl1, wh0, wh1, slo, shi;
        nvfp4_tc_unpack_chunk_v17_sm120(wv, sv, lane, wl0, wl1, wh0, wh1, slo, shi);
        const float2 sl01 = fp8x2_to_f2(static_cast<uint16_t>(slo & 0xFFFFu));
        const float2 sl23 = fp8x2_to_f2(static_cast<uint16_t>(slo >> 16));
        const float2 sh01 = fp8x2_to_f2(static_cast<uint16_t>(shi & 0xFFFFu));
        const float2 sh23 = fp8x2_to_f2(static_cast<uint16_t>(shi >> 16));

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t wl = ((j & 2) ? wl1 : wl0) >> ((j & 1) << 4);
            const uint32_t wh = ((j & 2) ? wh1 : wh0) >> ((j & 1) << 4);
            const uint32_t a0 = fp4x2_to_h2_bits_v17_sm120(wl);
            const uint32_t a1 = fp4x2_to_h2_bits_v17_sm120(wh);
            const uint32_t a2 = fp4x2_to_h2_bits_v17_sm120(wl >> 8);
            const uint32_t a3 = fp4x2_to_h2_bits_v17_sm120(wh >> 8);
            const float sc_lo = (j == 0) ? sl01.x : (j == 1) ? sl01.y : (j == 2) ? sl23.x : sl23.y;
            const float sc_hi = (j == 0) ? sh01.x : (j == 1) ? sh01.y : (j == 2) ? sh23.x : sh23.y;
            float d0, d1, d2, d3;
            mma_m16n8k16_f16_v17_sm120(a0, a1, a2, a3, xv0[j].x, xv0[j].y, d0, d1, d2, d3);
            acc0[0] = fmaf(d0, sc_lo, acc0[0]);
            acc0[1] = fmaf(d1, sc_lo, acc0[1]);
            acc0[2] = fmaf(d2, sc_hi, acc0[2]);
            acc0[3] = fmaf(d3, sc_hi, acc0[3]);
            if (two) {
                mma_m16n8k16_f16_v17_sm120(a0, a1, a2, a3, xv1[j].x, xv1[j].y, d0, d1, d2, d3);
                acc1[0] = fmaf(d0, sc_lo, acc1[0]);
                acc1[1] = fmaf(d1, sc_lo, acc1[1]);
                acc1[2] = fmaf(d2, sc_hi, acc1[2]);
                acc1[3] = fmaf(d3, sc_hi, acc1[3]);
            }
        }
    }
}

// Stashes both slabs ([slab][warp][lane][4], 4 KiB) through tc_tile_stash layout.
__device__ __forceinline__ void tc_tile_stash2_v30_sm120(
    float (&s_red)[2][4][32][4], const float (&acc0)[4], const float (&acc1)[4], int tid
) {
    *reinterpret_cast<float4*>(&s_red[0][tid >> 5][tid & 31][0]) = make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
    *reinterpret_cast<float4*>(&s_red[1][tid >> 5][tid & 31][0]) = make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
}

// tc_tile_store_f32_v17_sm120 for both slabs: Y[tok * N + row] = tile sum * scale, tok = col + 8 slab.
__device__ __forceinline__ void tc_tile_store2_f32_v30_sm120(
    float (&s_red)[2][4][32][4], const float (&acc0)[4], const float (&acc1)[4], float* __restrict__ Y,
    float scale, int N, int B, int row_base, int tid
) {
    tc_tile_stash2_v30_sm120(s_red, acc0, acc1, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int r = (l >> 2) + ((j >> 1) << 3);
    const int col = ((l & 3) << 1) | (j & 1);
    const int row = row_base + r;
    if (row < N) {
        if (col < B) Y[(size_t)col * N + row] = tc_tile_sum_v17_sm120(s_red[0], l, j) * scale;
        if (col + 8 < B) Y[(size_t)(col + 8) * N + row] = tc_tile_sum_v17_sm120(s_red[1], l, j) * scale;
    }
}

// bf16_tc_hilo_rows_v19_sm120's accumulation for two slabs: each 16-byte weight load feeds 4 MMAs
// (hi and lo of tokens g and g + 8). acc0 is the V19 accumulation, bit for bit. No cross-chunk
// weight prefetch, as in V19 (only the a / b blocks run this path).
__device__ __forceinline__ void bf16_tc_hilo_accum_b16_v30_sm120(
    const __nv_bfloat16* __restrict__ w_lo, const __nv_bfloat16* __restrict__ w_hi,
    const float* __restrict__ X_f32, int K, int B, int warp_id, int lane,
    float (&acc0)[4], float (&acc1)[4]
) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const bool two = B > 8;
    const bool tok0 = g < B;
    const bool tok1 = g + 8 < B;
    const float* xg0 = X_f32 + (size_t)(tok0 ? g : 0) * K + (t << 4);
    const float* xg1 = X_f32 + (size_t)(tok1 ? g + 8 : 0) * K + (t << 4);
    const int n_chunks = K >> 6;
    acc0[0] = acc0[1] = acc0[2] = acc0[3] = 0.0f;
    acc1[0] = acc1[1] = acc1[2] = acc1[3] = 0.0f;

    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint4 wl0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (c << 6)));
        const uint4 wl1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (c << 6)) + 1);
        const uint4 wh0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (c << 6)));
        const uint4 wh1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (c << 6)) + 1);
        const uint32_t lq[8] = {wl0.x, wl0.y, wl0.z, wl0.w, wl1.x, wl1.y, wl1.z, wl1.w};
        const uint32_t hq[8] = {wh0.x, wh0.y, wh0.z, wh0.w, wh1.x, wh1.y, wh1.z, wh1.w};
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const float4 xv = tok0 ? reinterpret_cast<const float4*>(xg0 + (c << 6))[jj] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t b0_hi, b0_lo, b1_hi, b1_lo;
            bf16_hi_lo_bits_v18_sm120(xv.x, xv.y, b0_hi, b0_lo);
            bf16_hi_lo_bits_v18_sm120(xv.z, xv.w, b1_hi, b1_lo);
            mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_hi, b1_hi, acc0);
            mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_lo, b1_lo, acc0);
            if (two) {
                const float4 xw = tok1 ? reinterpret_cast<const float4*>(xg1 + (c << 6))[jj] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                bf16_hi_lo_bits_v18_sm120(xw.x, xw.y, b0_hi, b0_lo);
                bf16_hi_lo_bits_v18_sm120(xw.z, xw.w, b1_hi, b1_lo);
                mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_hi, b1_hi, acc1);
                mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_lo, b1_lo, acc1);
            }
        }
    }
}

// ============================================================================
// V30-9: chunk-16 GDN prefill recurrence, 2 warps (16 value columns) per CTA.
// ============================================================================

// ============================================================================
// V30-10: W4A4 grouped MoE gate_proj + up_proj + SwiGLU, 16-row tiles (m16n8k64 NVFP4 MMA).
// ============================================================================

// ============================================================================
// V30-11: W4A4 grouped MoE down_proj (K = 512, N = 2048), 16-row tiles (m16n8k64 NVFP4 MMA).
// ============================================================================

// ============================================================================
// V30-12: W4A4 NVFP4 output head, four 16-row slabs per vocabulary tile.
// ============================================================================
// Batches above 32 rows otherwise stream the same vocabulary weights once per 32 rows.
// Each block stages a 128-column vocabulary tile once per K step and feeds the same
// weight fragments to four 16-row slabs. For B = 256 this halves the number of row groups
// that read each weight tile, from eight to four. One 16-row score buffer serves all slabs
// in turn to keep enough shared memory for two blocks per multiprocessor.
#define V30_LM_MAX_SPLITS 340
#define V30_LM_MAX_SPLITS_RUNTIME 564

// ============================================================================
// Wave 9 (V31): Pre-top-32 grammar-masked lm_head, 64-row-tile W4A4 prefill MoE,
//               and single-pass B <= 16 NVFP4 dense GEMV
// ============================================================================
// V31 (Wave 9, Blackwell sm_120a / sm_121a):
//   1. lmhead_nvfp4_w4a4_topk32_masked_v31_sm120: W4A4 NVFP4 lm_head with pre-top-32 hardware
//      vocabulary bitmasking (forces disallowed tokens to -inf BEFORE warp top-32 insertion so
//      structured-output grammars never miss legal tokens ranked below top-32).
//   2. apply_vocab_bitmask_f32_v31_sm120: in-place [B, V] FP32 logits bitmask for fallback paths.
//   3. moe_plan_tiles_m64_v31_sm120 / moe_nvfp4_w4a4_gate_up_swiglu_m64_v31_sm120 /
//      moe_nvfp4_w4a4_down_m64_v31_sm120: 64-row-tile (256-thread, 8-warp) W4A4 prefill MoE
//      halving routed-expert weight streaming traffic on large prefill chunks (B >= 512).
//   4. nvfp4_gemv_batched_b16_v31_sm120: single-pass weight-streaming NVFP4 GEMV for B = 1..=16
//      dense projections (eliminates the B = 9..15 weight reread loop).
//
// Included at the bottom of `qwen4_sm120.cu` (after `qwen4_sm120_v30.cuh`).

#define V31_MOE_BM 64

// ============================================================================
// V31-3: 64-row-tile W4A4 prefill MoE tile planner + gate_up + down (256 threads, 8 warps)
// ============================================================================

// ============================================================================
// V31-4: Single-pass NVFP4 GEMV for B = 1..=16 dense projections
// ============================================================================

// ============================================================================
// V31-5: Partial-ring multi-slot sliding-window DFlash2 attention
// ============================================================================

// ============================================================================
// V31-8 & V31-9: Register-direct single-DRAM-load-per-expert W4A16 MoE
// ============================================================================
// Eliminates V28's MIO_THROTTLE bottleneck (55.8 cycles/inst on GB10) and multi-tile
// DRAM weight reloads:
//   - Zero SMEM for NVFP4 weights or scales (reduces SMEM from 18,048 B -> 9,472 B).
//   - Coalesced 8-byte uint2 LDG + 4-byte uint32_t scale LDG per row directly into
//     registers, exchanged across the 4 tq lanes via __shfl_sync (zero LDS.U8, zero
//     cp.async for weights).
//   - BM = 32 (two m16 tiles per CTA, second tile warp-uniformly skipped when <= 16
//     rows), looping m0 = 0, 32, 64, ... inside the same CTA for hot experts.
//   - Adaptive L2 policy: __ldcs (streaming/evict-first) when cnt <= 32 so single-pass
//     weights preserve X in L2; __ldg (L2 cache-all) when cnt > 32 so hot experts'
//     144 KiB weight slices stay 100% resident in L2 across chunks (1 DRAM load/expert).
//   - Only ONE __syncthreads() per K-tile instead of two.

__device__ __forceinline__ uint2 ld_u2_v31(const uint8_t* ptr, bool reuse_in_l2) {
    const uint2* p = reinterpret_cast<const uint2*>(ptr);
    return reuse_in_l2 ? __ldg(p) : __ldcs(p);
}

__device__ __forceinline__ uint32_t ld_u32_v31(const uint8_t* ptr, bool reuse_in_l2) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(ptr);
    return reuse_in_l2 ? __ldg(p) : __ldcs(p);
}

// ============================================================================
// Wave V11 (V33): GB10 Roofline Bandwidth Closure Kernels
// ============================================================================
// Included at the bottom of `qwen4_sm120.cu` (after `qwen4_sm120_v32.cuh`).
//
// Driven directly by `ncu` GB10 sysmem sector counters (`lts__d_sectors_fill_sysmem.sum`):
//   1. `gdn_verify_pingpong_multi_slot_v33_sm120`:
//      16-BF16 (32 B = 1 full LPDDR5X sector) state tiles (Grid `32 x 8 x C`), eliminating the
//      50% partial-sector waste (`Sec/Ld = 3.15`, `124 GB/s`) of V25's 8-BF16 (16 B) tiles.
//   2. `moe_nvfp4_down_atomic_v32_sm120` (retained in v33.cuh to preserve v32.cuh's frozen ABI):
//      16-lane half-warp `ld_cs_u4_sm120` + SMEM `s_mid[8][64]` + `s_w[4][256]` + `atomicAdd`
//      into `block_out` (same 10-arg ABI as V19, Grid `32 x min(8*B, 128)`), replacing V19's
//      scalar 32-bit loads (`119.6 GB/s`, `15.7%` of C=1 GPU time).
//   3. `nvfp4_quantize_rows_fp16_v33_sm120` + `dflash2_shortlist_lmhead_w4a4_v33_sm120`:
//      64-row-slab Blackwell W4A4 Tensor-Core dynamic-length shortlist `lm_head`, replacing the
//      `34.4 GB/s` SIMT `dflash2_shortlist_lmhead_dynlen_v29_sm120` (`3.13-3.82 ms` at C=16/32)
//      and cutting shortlist weight re-reads by ~7x.

// ============================================================================
// V33-1: Full-sector (32 B) multi-slot GDN verify + RMSNorm gate.
// Grid: (32, 8, C), Block: (128, 1, 1). Exact 18-arg ABI of V25.
// ============================================================================

// ============================================================================
// V33-5: Coalesced 16-token-tile HC up + sigmoid mix (replaces V29 uncoalesced mix).
// Eliminates 87-94% partial-sector waste on `normed` / `out` / `out_fp16` (`Sec/Ld = 4.45`,
// `40.9 GB/s` in V29) via a 2-phase barrier-free sigmoid buffer (`s_sig[16][4][8]`) and
// all-8-warps coalesced 32-byte sector Phase 2 (~12.3 KiB SMEM -> 6 CTAs/SM).
// Grid: (256, (B + 15) / 16, 1), Block: (256, 1, 1). Exact 8-arg ABI of V29.
// ============================================================================
#define V33_HC_BM 16

// ============================================================================
// V33-6: SMEM-cached X_fp16 + register-streamed MoE gate_up + SwiGLU (replaces V15 at C=1..8).
// Eliminates V15's 64-byte-strided global X_fp16 reads (`Sec/Ld = 19.46`, `130.8 GB/s`) and
// `s_w[4][256]` SMEM bounce by caching up to 4 tokens of X_fp16 in conflict-free SMEM
// (`sm_idx = ((c & 3) << 6) | (c >> 2)`) and overlapping Phase-1 `ld_cs_u4` weight loads with
// Phase-0 compute. Bit-for-bit identical arithmetic to V15.
// Grid: (64, min(8 * B, 128), 1), Block: (256, 1, 1). Exact 12-arg ABI of V15.
// ============================================================================
template <int CHUNK>
__device__ __forceinline__ void moe_gate_up_group_chunk_smem_v33_sm120(
    uint32_t g_lo, uint32_t g_hi, float gs,
    uint32_t u_lo, uint32_t u_hi, float us,
    const uint4 (&s_x)[CHUNK][256],
    int n, int sm_base, int sm_col,
    float (&g_acc)[CHUNK], float (&u_acc)[CHUNK]
) {
    const Fp4GroupH2V15 gw = decode_fp4_group_h2_v15_sm120(g_lo, g_hi);
    const Fp4GroupH2V15 uw = decode_fp4_group_h2_v15_sm120(u_lo, u_hi);
    #pragma unroll 1
    for (int t = 0; t < n; ++t) {
        const uint4 x0 = s_x[t][sm_base + sm_col];
        const uint4 x1 = s_x[t][sm_base + 64 + sm_col];
        const float gd = dot16_pre_h2_v15_sm120(gw, x0, x1);
        const float ud = dot16_pre_h2_v15_sm120(uw, x0, x1);
        #pragma unroll
        for (int i = 0; i < CHUNK; ++i) {
            if (i == t) {
                g_acc[i] = fmaf(gd, gs, g_acc[i]);
                u_acc[i] = fmaf(ud, us, u_acc[i]);
            }
        }
    }
}

// ============================================================================
// Wave V10 (V34): Blackwell GB10 sm_121a Architecture Fixes
//   - QSA 3D mRoPE prep + split-K/packed sparse verify + widened 4-tok paged verify
//   - Persistent 1D/2D TMA grouped MoE (group+plan, SwiGLU+HW-quant, down+reduce)
//   - Native sm_121a BF16/FP8 small GEMM + ViT FP8 TC GEMM (eliminating sm_80 WMMA)
//   - Fused HC Inject+Norm / TC Down+SiLU+Up+Mix+Quant / QKV+shared-gate-up
//   - FP8 m16n8k32 GQA-8 prefill FlashAttention + deferred-replay GDN verify
//   - Multi-slot DFlash2 FP8/NVFP4 + 1x QK^T sliding attn + GPU penalties + DSMEM sampler
// ============================================================================
// 128-bit L1-bypassing, L2-resident 256B-prefetch load for multi-tile/multi-slab weights:
// keeps activations hot in L1 while caching sibling-tile weights across 24 MiB L2 (zero evict_first).
#ifndef QWEN4_LD_L2_256B_DEFINED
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
#endif
// ============================================================================
// qwen4_sm120_v34.cuh — Blackwell GB10 (sm_121a) & sm_120a Architecture Fixes
// ============================================================================
// Included at the bottom of `qwen4_sm120.cu` so all existing V13..V33 frozen
// ABIs remain intact while V34 supplies Blackwell-native kernels.
// ============================================================================

__device__ __forceinline__ uint32_t fp8x2_to_fp16x2_sm120(uint32_t pair) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pair & 0xffffu), __NV_E4M3);
    return static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32_sm120(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// ============================================================================
// V34-1: QSA indexer prep & 4-token key pooling with full 3D mRoPE (t, h, w)
//        and ceil `max_blocks = (max_tokens + 3) >> 2`.
// ============================================================================

// ============================================================================
// V34-4..6: Blackwell 1D TMA Bulk Copy Helpers + Persistent 48..96-CTA Grouped MoE
// ============================================================================
// Breaks the 200 GB/s `cp.async.cg` cap (measured: 1D TMA 246.60 GB/s vs cp.async.cg
// 219.20 GB/s on GB10) with persistent 48-to-96-CTA 18-to-32 KiB 1D TMA transfers,
// 64B-swizzled M64 tiles fitting 3 CTAs/SM (`__launch_bounds__(256, 3)`), and fused:
//   - V34-4: `moe_group_and_plan_tiles_v34_sm120` (fuses group + M64 tile plan)
//   - V34-5: `moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120` (fuses gate_up + SwiGLU + HW E2M1 quant + shared seed)
//   - V34-6: `moe_w4a4_tma_down_reduce_v34_sm120` (fuses down + weighted reduce into block_out)

__device__ __forceinline__ void v34_tma_mbarrier_init(uint64_t* mbar, uint32_t arrive_count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_addr), "r"(arrive_count) : "memory");
#else
    (void)mbar; (void)arrive_count;
#endif
}

__device__ __forceinline__ void v34_tma_mbarrier_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
        :: "r"(smem_addr), "r"(tx_bytes) : "memory"
    );
#else
    (void)mbar; (void)tx_bytes;
#endif
}

__device__ __forceinline__ void v34_tma_cp_async_bulk_1d(
    void* smem_dst, const void* gmem_src, uint32_t num_bytes, uint64_t* mbar
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1], %2, [%3];"
        :: "r"(dst_addr), "l"(gmem_src), "r"(num_bytes), "r"(mbar_addr) : "memory"
    );
#else
    (void)smem_dst; (void)gmem_src; (void)num_bytes; (void)mbar;
#endif
}

__device__ __forceinline__ void v34_tma_mbarrier_wait_parity(uint64_t* mbar, uint32_t phase_parity) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT_V34:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra LAB_WAIT_V34;\n"
        "}\n"
        :: "r"(mbar_addr), "r"(phase_parity) : "memory"
    );
#else
    (void)mbar; (void)phase_parity;
#endif
}

// Helper: binary search tile_id -> expert e in [0, 255] via tile_offsets[257].
__device__ __forceinline__ int v34_bsearch_expert(const int32_t* __restrict__ tile_offsets, int tile_id) {
    int lo = 0;
    int hi = 255;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_offsets[mid] <= tile_id) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

// ============================================================================
// V34-7..9: Native Blackwell sm_121a BF16/FP8 GEMMs (eliminating sm_80 WMMA)
// ============================================================================

__device__ __forceinline__ void mma_m16n8k16_bf16_f32_sm120(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float (&acc)[4]
) {
    mma_m16n8k16_bf16_v17_sm120(a0, a1, a2, a3, b0, b1, acc);
}

// Native Blackwell/Ada FP8 E4M3 Tensor Core: D[16x8] += A[16x32] (row-major) @ B[32x8] (col-major).
__device__ __forceinline__ void mma_m16n8k32_e4m3_f32_v34(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float (&acc)[4]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)acc;
#endif
}

// ============================================================================
// V34-10..13: Fused 33-Kernel Chain + Native FP8 m16n8k32 GQA-8 Prefill FA
// ============================================================================

// ============================================================================
// V34-14..19: GDN Deferred Replay + Fused Conv/Norm+Gate + DFlash2 V34 Path
// ============================================================================

// ============================================================================
// V34-23: Tensor-Core BF16 16-Query Tiled QSA Indexer + 2-Pass u16 Top-512 Select
// ============================================================================
// Replaces scalar FP32 1-query/iter + 4-pass u32 DRAM `qsa_indexer_score_topk_v26_sm120`
// (~3.3..9.0 ms/layer -> ~0.4..0.9 ms/layer). Each CTA scores 16 queries x 32 pooled keys
// at once via native Blackwell `mma_m16n8k16_bf16_f32_sm120` (4 warps = 4 QSA heads, 16x
// fewer pooled_k reads) and runs 2-pass uint16 radix top-512 selection emitting strictly
// ascending block IDs into `selected_blocks[q, 0..512]`.
// Grid: (tc_grid, 1, 1), Block: (128, 1, 1).
__device__ __forceinline__ void block_count_scan_128_v34(
    bool pred,
    int32_t s_wcnt[4],
    int& excl,
    int& tot
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t m = __ballot_sync(0xffffffffu, pred);
    const int excl_w = __popc(m & ((1u << lane) - 1u));
    if (lane == 0) s_wcnt[warp] = __popc(m);
    __syncthreads();
    const int w0 = s_wcnt[0];
    const int w1 = s_wcnt[1];
    const int w2 = s_wcnt[2];
    const int w3 = s_wcnt[3];
    const int w_off = (warp == 0) ? 0 : (warp == 1) ? w0 : (warp == 2) ? (w0 + w1) : (w0 + w1 + w2);
    excl = w_off + excl_w;
    tot = w0 + w1 + w2 + w3;
    __syncthreads();
}

// ============================================================================
// V34-25..28: Upgrade 1 — BF16 Prefill Hyper-Connections + Fused NVFP4 Quantize
// ============================================================================
// Helper: each thread holds 8 consecutive floats (y0..y7) at `k_col = s*2048 + tid*8`.
// A pair of neighboring threads (even tid, odd tid) forms one 16-element NVFP4 block
// `k_block = s*128 + (tid >> 1)` with a single `__shfl_xor_sync(0xffffffffu, amax, 1)`.
// Emits bit-exact `encode_e2m1x2_hw_sm120` packed bytes + `128x4` swizzled FP8 E4M3 scales.
__device__ __forceinline__ void emit_nvfp4_block16_from_8f_v34(
    float y0, float y1, float y2, float y3,
    float y4, float y5, float y6, float y7,
    float act_ts,
    uint8_t* __restrict__ dst_packed,
    uint8_t* __restrict__ dst_swz,
    int row,
    int B,
    int M_padded,
    int K,
    int k_block,
    int byte_col_offset
) {
    const bool active = (row < B);
    float amax = 0.0f;
    if (active) {
        amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float raw_sc = (active && act_ts > 0.0f) ? ((amax * (1.0f / 6.0f)) / act_ts) : 0.0f;
    const uint8_t fp8_sc = active ? f32_to_fp8_e4m3_sm120(raw_sc) : 0u;

    if ((threadIdx.x & 1) == 0) {
        const size_t num_k_tiles = (size_t)((K >> 4) >> 2);
        const size_t tile_m = (size_t)(row >> 7);
        const size_t tile_k = (size_t)(k_block >> 2);
        const size_t m_sub = (size_t)((row & 127) >> 5);
        const size_t m_inner = (size_t)(row & 31);
        const size_t k_inner = (size_t)(k_block & 3);
        const size_t swizzle_off =
            (tile_m * num_k_tiles + tile_k) * 512 + m_inner * 16 + m_sub * 4 + k_inner;
        dst_swz[swizzle_off] = fp8_sc;
    }

    if (row < M_padded) {
        uint32_t packed4 = 0u;
        if (active) {
            const float eff_scale = fp8x2_to_f2((uint16_t)fp8_sc).x * act_ts;
            const float inv_scale = (eff_scale > 1e-30f) ? (1.0f / eff_scale) : 0.0f;
            const uint32_t p0 = (uint32_t)encode_e2m1x2_hw_sm120(y0 * inv_scale, y1 * inv_scale);
            const uint32_t p1 = (uint32_t)encode_e2m1x2_hw_sm120(y2 * inv_scale, y3 * inv_scale);
            const uint32_t p2 = (uint32_t)encode_e2m1x2_hw_sm120(y4 * inv_scale, y5 * inv_scale);
            const uint32_t p3 = (uint32_t)encode_e2m1x2_hw_sm120(y6 * inv_scale, y7 * inv_scale);
            packed4 = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
        }
        *reinterpret_cast<uint32_t*>(dst_packed + (size_t)row * (size_t)(K >> 1) + (size_t)byte_col_offset) = packed4;
    }
}

// ============================================================================
// V34-29..31: Upgrade 2 — GDN BF16 qkv/z I/O + Fused Head-RMSNorm-Gate -> NVFP4 Quant
// ============================================================================

// ============================================================================

// ============================================================================
// V34-38 (V15 Batch 3D): QSA Indexer 3D mRoPE Prep + Pool writing BF16 Caches
// Halves `raw_k`, `pooled_k`, and `idx_q` storage (800 MiB -> 400 MiB at 131K)
// and halves scorer DRAM bandwidth on `qsa_indexer_score_topk_tc_bf16_v34_sm120`.
// Grid: (B, 1, 1), Block: (128, 1, 1).
// ============================================================================

// Single-BF16 A fragment loader for BF16-workspace GDN recurrence (halves SMEM & lds!).
template <bool SWZ_KT = false>
__device__ __forceinline__ void lds_afrag_bf16_v34(
    const __nv_bfloat16* hi, int ld, int r0, int c0, int g, int tq,
    uint32_t (&ah)[4]
) {
    const int row0 = r0 + g;
    const int row1 = row0 + 8;
    const int col0 = c0 + (tq << 1);
    const int col1 = col0 + 8;
    ah[0] = ld_bf16x2_v27(hi + row0 * ld + (SWZ_KT ? kt_swz_v27(row0, col0) : col0));
    ah[1] = ld_bf16x2_v27(hi + row1 * ld + (SWZ_KT ? kt_swz_v27(row1, col0) : col0));
    ah[2] = ld_bf16x2_v27(hi + row0 * ld + (SWZ_KT ? kt_swz_v27(row0, col1) : col1));
    ah[3] = ld_bf16x2_v27(hi + row1 * ld + (SWZ_KT ? kt_swz_v27(row1, col1) : col1));
}

// 2-MMA BF16 A x split-BF16 (B_h + B_l) Tensor Core product (keeps full FP32/2xBF16 state & delta!).
__device__ __forceinline__ void mma_bf16x2_abhl_v34(
    const uint32_t (&ah)[4],
    uint32_t bh0, uint32_t bh1,
    uint32_t bl0, uint32_t bl1,
    float (&acc)[4]
) {
    mma_m16n8k16_bf16_f32_sm120(ah[0], ah[1], ah[2], ah[3], bh0, bh1, acc);
    mma_m16n8k16_bf16_f32_sm120(ah[0], ah[1], ah[2], ah[3], bl0, bl1, acc);
}

// Single-BF16 B fragment conversion for FP32 accumulator tile (2 movmatrix instead of 4,
// cuts GDN recurrence MMA count 2x from 52 -> 26 while keeping FP32 register state S!).
__device__ __forceinline__ void acc_to_bfrag_bf16_v34(
    const float (&c)[4], uint32_t& b0, uint32_t& b1
) {
    const uint32_t h0 = v9p_pack_bf2_u32(__floats2bfloat162_rn(c[0], c[1]));
    const uint32_t h1 = v9p_pack_bf2_u32(__floats2bfloat162_rn(c[2], c[3]));
    b0 = movmatrix_trans_b16_v28(h0);
    b1 = movmatrix_trans_b16_v28(h1);
}

// ============================================================================
// V15 BATCH 5 KERNELS:
//   - V34-46: gdn_flush_deferred_replay_v34_sm120 (explicit deferred GDN flush)
//   - V34-47: moe_w4a4_group_and_plan_m16_v34_sm120 (M16 tile planner, B = 9..511)
//   - V34-48: moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120 (M16 3-launch gate_up+SwiGLU+quant)
//   - V34-49: moe_w4a4_tma_down_reduce_m16_v34_sm120 (M16 3-launch down+weighted reduce)
//   - V34-50: dflash2_bf16_to_fp16_v34_sm120 (direct vectorized BF16 -> FP16)
// ============================================================================

// ============================================================================
// V15 Batch 9A: BF16-IO Multi-Slot GDN Decode + BF16-In Multi-Slot Paged Prep
// Unlocks V34 BF16 Deep GDN & BF16+NVFP4 FullAttn+QSA inside ragged mixed passes.
// ============================================================================

// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

// ============================================================================
// Wave V11 (V35): NVIDIA RTX PRO 6000 Blackwell Server Edition Hardware Levers
//   1. qsa_indexer_score_topk_decode_local_v35_sm120:
//        Long-context (256K..1M) BF16 decode QSA indexer scorer guaranteeing the recent
//        `local_window_blocks` (e.g. 16 blocks = 64 recent tokens) via +INFINITY alongside
//        top-(512 - local_window_blocks) highest-scoring compressed 4:1 blocks.
//   2. engram_gather_dequant_dual_f32_fp16_v35_sm120 (Fusion 1):
//        Single-launch GPU-VRAM (or GB10 ATS) FP8 n-gram gather + dual F32/FP16 dequantization,
//        eliminating the standalone `f32_to_fp16_vec` launch + GDDR7 round-trip before Layer-1
//        PLE key_proj / value_proj.
//   3. vit_resize_norm_patchify_rgb_v35_sm120 (Fusion 2):
//        Fused Catmull-Rom bicubic GPU resize + `(px/255 - 0.5)/0.5` normalization + `tp=2`
//        temporal duplication + `(bh, bw, mh, mw)` merge-block transpose directly from VRAM
//        RGB (decoded by 4x hardware `libnvjpeg` engines) into `[num_patches, 1536]` ViT input.
// ============================================================================

// 3. Fusion 2: GPU Catmull-Rom bicubic resize + `(px/255 - 0.5)/0.5` normalize + `tp=2` duplicate
//    + exact `(bh, bw, mh, mw)` merge-block patchify directly from VRAM RGB (e.g. `libnvjpeg`).
// Grid: (num_patches, 1, 1), Block: (256, 1, 1) (1 thread per spatial pixel in 16x16 patch).
__device__ __forceinline__ float catmull_rom_w_v35(float x) {
    const float a = fabsf(x);
    if (a < 1.0f) {
        return (1.5f * a - 2.5f) * a * a + 1.0f;
    } else if (a < 2.0f) {
        return ((-0.5f * a + 2.5f) * a - 4.0f) * a + 2.0f;
    }
    return 0.0f;
}

// ============================================================================
// Wave V12 (Pass 2): FP8 E4M3 Compressed QSA Indexer + Tensor Core MMA Split-K
// Decode Scorer + 188-SM Parallel Split-K Top-512 + CUDA-Graph-Captured _devpos
// QSA Sparse Decode Attention (0 eager fallback at 16K..1M!).
// ============================================================================

__device__ __forceinline__ uint32_t fp8x2_to_bf16x2_u32_v35(uint16_t pair) {
    const float2 f = fp8x2_to_f2(pair);
    const __nv_bfloat162 b2 = __float22bfloat162_rn(f);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

// ============================================================================
// Wave 4A: Token-1 QSA Sparse FP8 Flash Attention + Double-Buffered KV Prefetch
// - 1 token = exact N=8 GQA heads in Blackwell native FP8 `m16n8k32`:
//   K[32, 64] @ Q[8, 64]^T (2 M-tiles) and V^T[64, 32] @ P^T[32, 8] (4 M-tiles)!
// - ZERO union bloat: ALWAYS <= 512 blocks (<= 64 KV tiles vs ~95 in pair2, ~140 in pair4!),
//   ZERO union loop, ZERO s_ublk/s_umask SMEM, ZERO mask checks!
// - ONLY 4 Q-regs (`q_reg[2][2]`) + 16 O-regs (`o_acc[4][4]`) + double-buffered `s_kv[2]`
//   (21.2 KB total SMEM -> 4 CTAs/SM = 512 threads/SM!). Adjacent token CTAs share overlapping
//   KV blocks naturally in 128 MiB L2 without forcing wasted attention on disjoint blocks.
// Grid: (rows_padded, 2, 1), Block: (128, 1, 1). Exact 16-arg drop-in with pair2!
// ============================================================================
__device__ __forceinline__ void cp_async_ca_16b_zero_v36(void* smem_ptr, const void* gmem_ptr, bool ok) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = ok ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 : : "r"(saddr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ uint32_t transpose_4x4_bytes_v36(uint32_t w, int sub) {
    const uint32_t p = __shfl_xor_sync(0xffffffffu, w, 8);
    const uint32_t t = (sub < 2) ? __byte_perm(w, p, 0x5140u) : __byte_perm(p, w, 0x7362u);
    const uint32_t q = __shfl_xor_sync(0xffffffffu, t, 4);
    return ((sub & 1) == 0) ? __byte_perm(t, q, 0x5140u) : __byte_perm(q, t, 0x7362u);
}

// ============================================================================
// Wave 4B: Chunk-32 TC GDN Prep + 1-Warp (512-CTA) Chunk-32 GDN Recurrence
// - Doubles GDN recurrence chunk size (16 -> 32): 2x fewer sequential state updates,
//   2x fewer movmatrix conversions, 2x fewer S rescales, fits byte-for-byte in v27_ws_*!
// - 1-warp (32-thread) recurrence at Grid (16, 32, 1) = 512 CTAs: cuts 188-SM peak
//   load from 32 -> 24 V-cols/SM (kills 68-SM wave quantization tail!) and eliminates
//   all __syncthreads() barriers!
// - Uses hardware `ldmatrix.sync.aligned.m8n8.x4.trans` directly on `s_kh[32][136]`:
//   zero `s_kth` SMEM, zero scalar byte transpose!
// ============================================================================
static constexpr int V36_GDN_CK = 32;
static constexpr int V36_GDN_LD = 136;

__device__ __forceinline__ void ldmatrix_m8n8_x4_bf16_v36(
    const void* smem_ptr, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_m8n8_x4_trans_bf16_v36(
    const void* smem_ptr, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr)
    );
}

// V13-6a: `%globaltimer` resolution probe: 10,000 back-to-back reads on one thread; writes the
// minimum non-zero delta (ns) to out[0] and the total span (ns) to out[1].
// Grid: (1, 1, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32, 1) void calibrate_globaltimer_v13_sm120(
    unsigned long long* __restrict__ out // [2]
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const unsigned long long t0 = globaltimer_ns_v13_sm120();
    unsigned long long prev = t0;
    unsigned long long min_delta = ~0ull;
    for (int i = 0; i < 10000; ++i) {
        const unsigned long long t = globaltimer_ns_v13_sm120();
        const unsigned long long d = t - prev;
        if (d != 0ull && d < min_delta) min_delta = d;
        prev = t;
    }
    out[0] = (min_delta == ~0ull) ? 0ull : min_delta;
    out[1] = prev - t0;
}

// V13-6c: one-thread `%globaltimer` stamp of `phase` into the current round (no-op when tracing
// is off). The host launches it with PERENCE_TRACE_VERIFY_BEGIN right before the decode / verify
// forward's `embed_tokens_to_hc4`, so every round gets a real `tvb` next to the in-kernel `tve`.
// Grid: (1, 1, 1), Block: (1, 1, 1).
extern "C" __global__ __launch_bounds__(32, 1) void trace_stamp_v13_sm120(unsigned int phase) {
    trace_stamp_slot_v13_sm120(phase);
}

extern "C" __global__ void kv_fp8_scatter_gather_all_layers_sm120(
    const uint64_t* __restrict__ contig_k_ptrs,
    const uint64_t* __restrict__ contig_v_ptrs,
    const uint64_t* __restrict__ contig_ks_ptrs,
    const uint64_t* __restrict__ contig_vs_ptrs,
    const uint64_t* __restrict__ paged_k_ptrs,
    const uint64_t* __restrict__ paged_v_ptrs,
    const uint64_t* __restrict__ paged_ks_ptrs,
    const uint64_t* __restrict__ paged_vs_ptrs,
    const uint32_t* __restrict__ copy_descs,
    int num_descs,
    int direction
) {
    const int desc_idx = (int)blockIdx.x;
    const int layer = (int)blockIdx.y;
    if (desc_idx >= num_descs) return;

    const uint32_t src_row_base = copy_descs[desc_idx * 4 + 0];
    const uint32_t dst_row_base = copy_descs[desc_idx * 4 + 1];
    const uint32_t rows = copy_descs[desc_idx * 4 + 2];

    uint8_t* ck = (uint8_t*)contig_k_ptrs[layer];
    uint8_t* cv = (uint8_t*)contig_v_ptrs[layer];
    uint8_t* cks = (uint8_t*)contig_ks_ptrs[layer];
    uint8_t* cvs = (uint8_t*)contig_vs_ptrs[layer];

    uint8_t* pk = (uint8_t*)paged_k_ptrs[layer];
    uint8_t* pv = (uint8_t*)paged_v_ptrs[layer];
    uint8_t* pks = (uint8_t*)paged_ks_ptrs[layer];
    uint8_t* pvs = (uint8_t*)paged_vs_ptrs[layer];

    // 256 threads = 16 rows x 16 lanes. Each KV row is 2 * 256 = 512 bytes = 32 uint4s.
    // Each scale row is 2 * 4 = 8 bytes = 1 uint2.
    const uint32_t row_in_tile = threadIdx.x >> 4;
    const uint32_t lane = threadIdx.x & 15u;

    for (uint32_t r_base = 0; r_base < rows; r_base += 16u) {
        const uint32_t r = r_base + row_in_tile;
        if (r >= rows) continue;

        const uint64_t crow = (uint64_t)(src_row_base + r);
        const uint64_t prow = (uint64_t)(dst_row_base + r);

        const uint4* src_k = (const uint4*)((direction == 0 ? ck : pk) + (direction == 0 ? crow : prow) * 512ull);
        uint4* dst_k = (uint4*)((direction == 0 ? pk : ck) + (direction == 0 ? prow : crow) * 512ull);
        const uint4* src_v = (const uint4*)((direction == 0 ? cv : pv) + (direction == 0 ? crow : prow) * 512ull);
        uint4* dst_v = (uint4*)((direction == 0 ? pv : cv) + (direction == 0 ? prow : crow) * 512ull);

        dst_k[lane] = src_k[lane];
        dst_k[lane + 16u] = src_k[lane + 16u];
        dst_v[lane] = src_v[lane];
        dst_v[lane + 16u] = src_v[lane + 16u];

        if (lane == 0u) {
            const uint2* src_ks = (const uint2*)((direction == 0 ? cks : pks) + (direction == 0 ? crow : prow) * 8ull);
            uint2* dst_ks = (uint2*)((direction == 0 ? pks : cks) + (direction == 0 ? prow : crow) * 8ull);
            const uint2* src_vs = (const uint2*)((direction == 0 ? cvs : pvs) + (direction == 0 ? crow : prow) * 8ull);
            uint2* dst_vs = (uint2*)((direction == 0 ? pvs : cvs) + (direction == 0 ? prow : crow) * 8ull);
            *dst_ks = *src_ks;
            *dst_vs = *src_vs;
        }
    }
}

extern "C" __global__ void ssm_conv_copy_all_layers_sm120(
    const uint64_t* __restrict__ src_ptrs,
    const uint64_t* __restrict__ dst_ptrs,
    const uint32_t* __restrict__ byte_lens,
    int num_regions,
    int blocks_per_region
) {
    const int region = (int)blockIdx.x / blocks_per_region;
    const int sub = (int)blockIdx.x % blocks_per_region;
    if (region >= num_regions) return;

    const uint32_t nbytes = byte_lens[region];
    const uint32_t nvec = nbytes >> 4;
    const uint4* src = (const uint4*)src_ptrs[region];
    uint4* dst = (uint4*)dst_ptrs[region];

    const uint32_t stride = (uint32_t)(blocks_per_region * blockDim.x);
    for (uint32_t i = (uint32_t)(sub * blockDim.x + threadIdx.x); i < nvec; i += stride) {
        dst[i] = src[i];
    }
}

extern "C" __global__ void copy_mapped_slices_sm120(
    const uint8_t* __restrict__ mapped_base,
    const uint64_t* __restrict__ dst_ptrs,
    const uint32_t* __restrict__ src_offs,
    const uint32_t* __restrict__ byte_lens,
    int num_slices
) {
    const int slice_idx = (int)blockIdx.x;
    if (slice_idx >= num_slices) return;

    const uint8_t* src = mapped_base + (uint64_t)src_offs[slice_idx];
    uint8_t* dst = (uint8_t*)dst_ptrs[slice_idx];
    const uint32_t len = byte_lens[slice_idx];

    const uint32_t n4 = len >> 2;
    const uint32_t* src4 = (const uint32_t*)src;
    uint32_t* dst4 = (uint32_t*)dst;
    for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
        dst4[i] = src4[i];
    }
    const uint32_t tail_base = n4 << 2;
    for (uint32_t i = tail_base + threadIdx.x; i < len; i += blockDim.x) {
        dst[i] = src[i];
    }
}
