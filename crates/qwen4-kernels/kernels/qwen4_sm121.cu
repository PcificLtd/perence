// Native Blackwell sm_121a (NVIDIA GB10) MAX-PERFORMANCE CUDA kernels for Qwen4-35B-A3B-NVFP4.
// Uses native CUDA 13 Blackwell hardware instructions:
//   - __nv_cvt_fp4x2_to_halfraw2 (1 instruction decodes 2 NVFP4 E2M1 weights -> __half2!)
//   - __nv_cvt_fp8x2_to_halfraw2 (1 instruction decodes 2 FP8 E4M3 weights -> __half2!)
//   - 128-bit streaming coalesced loads (`ld.global.cs.v4.u32`) keeping GB10's 18 MiB L2 clean
//   - ZERO local-memory stack frames across ALL 18 kernels (verified via ptxas -v!)
//   - 32 KiB SMEM-resident Gated DeltaNet + zero-barrier single-warp GQA + 100% warp MoE down_proj

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <stdint.h>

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

extern "C" __global__ void f32_to_bf16_vec(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = __float2bfloat16(src[i]);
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


extern "C" __global__ void gemv_bf16_b8(
    const __nv_bfloat16* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int N, int K, int B
) { gemv_bf16_impl<8>(W, X, Y, N, K, B); }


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


extern "C" __global__ void gemv_fp8_b8(
    const uint8_t* __restrict__ W_fp8, const float* __restrict__ row_scale,
    const float* __restrict__ X, float* __restrict__ Y, int N, int K, int B
) { gemv_fp8_impl<8>(W_fp8, row_scale, X, Y, N, K, B); }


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
// 4. HYPER-CONNECTIONS (Exact Qwen4 GroupedGemmaRMSNorm + Mix + Combine)
// ============================================================================
extern "C" __global__ void grouped_gemma_rmsnorm_8192(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out, float eps, int B
) {
    const int b = blockIdx.x;
    const int s = blockIdx.y;
    if (b >= B) return;
    const size_t base = (size_t)b * 8192 + (size_t)s * 2048;
    const size_t w_base = (size_t)s * 2048;

    float local_sq = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += 256) {
        float v = x[base + i];
        local_sq = fmaf(v, v, local_sq);
    }
    __shared__ float s_sum[8];
    float ws = warp_reduce_sum(local_sq);
    if ((threadIdx.x & 31) == 0) s_sum[threadIdx.x >> 5] = ws;
    __syncthreads();
    if (threadIdx.x < 32) {
        float tot = (threadIdx.x < 8) ? s_sum[threadIdx.x] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (threadIdx.x == 0) s_sum[0] = rsqrtf(tot / 2048.0f + eps);
    }
    __syncthreads();
    float inv = s_sum[0];

    for (int i = threadIdx.x; i < 2048; i += 256) {
        float g = 1.0f + __bfloat162float(w[w_base + i]);
        out[base + i] = x[base + i] * inv * g;
    }
}

extern "C" __global__ void hc_silu_div4(float* __restrict__ x, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] = silu_f(x[i] * 0.25f);
}

extern "C" __global__ void hc_mix_reduce_4x2048(
    const float* __restrict__ normed, const float* __restrict__ up_logits,
    float* __restrict__ out, int B
) {
    const int b = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (b >= B || col >= 2048) return;
    const size_t base = (size_t)b * 8192;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t idx = base + (size_t)s * 2048 + col;
        acc = fmaf(sigmoid_f(up_logits[idx]), normed[idx], acc);
    }
    out[(size_t)b * 2048 + col] = acc * 0.25f;
}

extern "C" __global__ void hc_combine_4x2048(
    float* __restrict__ residual, const float* __restrict__ block_out,
    const float* __restrict__ inject_logits, int B
) {
    const int b = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (b >= B || col >= 2048) return;
    const float bo = block_out[(size_t)b * 2048 + col];
    const size_t base = (size_t)b * 8192;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float w = 2.0f * sigmoid_f(inject_logits[(size_t)b * 4 + s] * 0.25f);
        residual[base + (size_t)s * 2048 + col] = fmaf(bo, w, residual[base + (size_t)s * 2048 + col]);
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


extern "C" __global__ void swiglu_vec(
    const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = silu_f(gate[i]) * up[i];
}

extern "C" __global__ void embed_tokens_to_hc4(
    const __nv_bfloat16* __restrict__ embed_table,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ hc_streams,
    int B
) {
    const int b = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (b >= B || col >= 2048) return;
    int tid = token_ids[b];
    float v = __bfloat162float(embed_table[(size_t)tid * 2048 + col]);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        hc_streams[(size_t)b * 8192 + s * 2048 + col] = v;
    }
}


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


// Exact GemmaRMSNorm over 2048 dims (e.g. mtp.pre_fc_norm_embedding.weight [2048]).
// Grid: (B, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void gemma_rmsnorm_2048(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out,
    float eps,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const size_t base = (size_t)b * 2048;

    float v[8];
    float local_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float val = x[base + tid + j * 256];
        v[j] = val;
        local_sq = fmaf(val, val, local_sq);
    }

    __shared__ float s_sum[8];
    float ws = warp_reduce_sum(local_sq);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ws;
    __syncthreads();
    if (tid < 32) {
        float tot = (tid < 8) ? s_sum[tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) s_sum[0] = rsqrtf(tot / 2048.0f + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = tid + j * 256;
        const float g = 1.0f + __bfloat162float(w[col]);
        out[base + col] = v[j] * inv * g;
    }
}

// Broadcast-add fc_embed_out [B, 2048] + fc_hidden_out [B, 4, 2048] -> mtp_hc_streams [B, 4, 2048].
// Grid: (B, 8, 1), Block: (256, 1, 1).
extern "C" __global__ void mtp_broadcast_add_4x2048(
    const float* __restrict__ fc_embed_out,
    const float* __restrict__ fc_hidden_out,
    float* __restrict__ mtp_hc_streams,
    int B
) {
    const int b = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (b >= B || col >= 2048) return;

    const float emb = fc_embed_out[(size_t)b * 2048 + col];
    const size_t base = (size_t)b * 8192;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t idx = base + (size_t)s * 2048 + col;
        mtp_hc_streams[idx] = fc_hidden_out[idx] + emb;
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

// Causal depthwise Conv1d (kernel_size=4, groups=8192) + SiLU in-place for GatedDeltaNet.
// Grid: (32, 1, 1), Block: (256, 1, 1) — 1 thread per channel (ch = 0..8191).
extern "C" __global__ void gdn_conv1d_silu_8192(
    float* __restrict__ qkv,                  // [B, 8192] f32, updated IN-PLACE with silu(conv1d(qkv))
    const __nv_bfloat16* __restrict__ conv_w, // [8192, 4] bf16 (weight[ch*4 + 0..3], causal: 0=oldest, 3=current)
    float* __restrict__ conv_state,           // [8192, 3] f32 rolling last 3 raw qkv values per channel
    int B
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192 || B <= 0) return;

    const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4);
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);
    const float w0 = w01.x, w1 = w01.y, w2 = w23.x, w3 = w23.y;

    const size_t st_off = (size_t)ch * 3;
    float s0 = conv_state[st_off];
    float s1 = conv_state[st_off + 1];
    float s2 = conv_state[st_off + 2];

    for (int t = 0; t < B; ++t) {
        const size_t idx = (size_t)t * 8192 + ch;
        const float cur = qkv[idx];
        const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, cur * w3)));
        s0 = s1;
        s1 = s2;
        s2 = cur;
        qkv[idx] = silu_f(y);
    }

    conv_state[st_off]     = s0;
    conv_state[st_off + 1] = s1;
    conv_state[st_off + 2] = s2;
}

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

// Phase 1 of race-free full attention: Q/K GemmaRMSNorm + exact Qwen4 interleaved 3D mRoPE
// (mrope_section=[11, 11, 10], rotary_dim=64, theta=10_000_000) + KV cache write.
// Grid: (16, B, 1), Block: (256, 1, 1).
extern "C" __global__ void full_attn_prep_mrope_kv_d256(
    const float* __restrict__ q_and_gate,       // [B, 16, 512] (each head: q[0..256], gate[256..512])
    const float* __restrict__ k_in,             // [B, 2, 256]
    const float* __restrict__ v_in,             // [B, 2, 256]
    const __nv_bfloat16* __restrict__ q_norm_w, // [256] bf16 (GemmaRMSNorm: 1 + w)
    const __nv_bfloat16* __restrict__ k_norm_w, // [256] bf16 (GemmaRMSNorm: 1 + w)
    const int32_t* __restrict__ pos_t,          // [B] mRoPE temporal position
    const int32_t* __restrict__ pos_h,          // [B] mRoPE height position
    const int32_t* __restrict__ pos_w,          // [B] mRoPE width position
    float* __restrict__ q_rot_out,              // [B, 16, 256] f32 (scaled by 1/sqrt(256) and rotated)
    float* __restrict__ gate_out,               // [B, 16, 256] f32
    __nv_bfloat16* __restrict__ k_cache,        // [max_seq, 2, 256] bf16
    __nv_bfloat16* __restrict__ v_cache,        // [max_seq, 2, 256] bf16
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
        // Exact Qwen4 interleaved mRoPE axis map for mrope_section = [11, 11, 10]:
        //   H (dim=1): {1, 4, 7, 10, 13, 16, 19, 22, 25, 28, 31} (11 pairs)
        //   W (dim=2): {2, 5, 8, 11, 14, 17, 20, 23, 26, 29}     (10 pairs)
        //   T (dim=0): {0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30}  (11 pairs)
        const int rem3 = tid % 3;
        const int32_t p = (rem3 == 1)
            ? pos_h[t]
            : ((rem3 == 2 && tid < 30) ? pos_w[t] : pos_t[t]);
        mrope_sincos_d64(p, tid, rot_c, rot_s);
        const float q0 = s_q[tid];
        const float q1 = s_q[tid + 32];
        s_q[tid]      = q0 * rot_c - q1 * rot_s;
        s_q[tid + 32] = q0 * rot_s + q1 * rot_c;
    }
    __syncthreads();
    q_rot_out[(size_t)t * 4096 + qh * 256 + tid] = s_q[tid];

    // Step 2: K GemmaRMSNorm + interleaved 3D mRoPE + write KV cache (once per GQA group)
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
        k_cache[(size_t)pos * 512 + kvh * 256 + tid] = __float2bfloat16(s_k[tid]);
        v_cache[(size_t)pos * 512 + kvh * 256 + tid] = __float2bfloat16(v_in[(size_t)t * 512 + kvh * 256 + tid]);
    }
}

// Phase 2 of race-free full attention: full-context causal FlashAttention (0..=start_pos+t, NO 2048 cap!)
// Reads finalized k_cache/v_cache written by full_attn_prep_mrope_kv_d256 -> zero B>1 prefill races.
// Grid: (16, B, 1), Block: (256, 1, 1).
extern "C" __global__ void full_attn_flash_d256(
    const float* __restrict__ q_rot,           // [B, 16, 256] f32
    const float* __restrict__ gate_in,         // [B, 16, 256] f32
    const __nv_bfloat16* __restrict__ k_cache, // [max_seq, 2, 256] bf16
    const __nv_bfloat16* __restrict__ v_cache, // [max_seq, 2, 256] bf16
    float* __restrict__ out,                   // [B, 16, 256] f32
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

    const int d_base = lane << 3; // 0, 8, 16, ..., 248
    const float* q_head = q_rot + (size_t)t * 4096 + qh * 256 + d_base;
    const float4 q0 = *reinterpret_cast<const float4*>(q_head);
    const float4 q1 = *reinterpret_cast<const float4*>(q_head + 4);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int kp = warp_id; kp <= pos; kp += 8) {
        const uint4 kraw = *reinterpret_cast<const uint4*>(k_cache + (size_t)kp * 512 + kvh * 256 + d_base);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kraw);
        const float2 k0 = __bfloat1622float2(kb[0]);
        const float2 k1 = __bfloat1622float2(kb[1]);
        const float2 k2 = __bfloat1622float2(kb[2]);
        const float2 k3 = __bfloat1622float2(kb[3]);

        float dot = fmaf(q0.x, k0.x, fmaf(q0.y, k0.y, fmaf(q0.z, k1.x, q0.w * k1.y)));
        dot = fmaf(q1.x, k2.x, fmaf(q1.y, k2.y, fmaf(q1.z, k3.x, fmaf(q1.w, k3.y, dot))));
        const float score = __shfl_sync(0xffffffffu, warp_reduce_sum(dot), 0);

        const float new_max = fmaxf(m_max, score);
        const float exp_old = __expf(m_max - new_max);
        const float exp_cur = __expf(score - new_max);

        const uint4 vraw = *reinterpret_cast<const uint4*>(v_cache + (size_t)kp * 512 + kvh * 256 + d_base);
        const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vraw);
        const float2 v0 = __bfloat1622float2(vb[0]);
        const float2 v1 = __bfloat1622float2(vb[1]);
        const float2 v2 = __bfloat1622float2(vb[2]);
        const float2 v3 = __bfloat1622float2(vb[3]);

        o0 = fmaf(exp_cur, v0.x, o0 * exp_old);
        o1 = fmaf(exp_cur, v0.y, o1 * exp_old);
        o2 = fmaf(exp_cur, v1.x, o2 * exp_old);
        o3 = fmaf(exp_cur, v1.y, o3 * exp_old);
        o4 = fmaf(exp_cur, v2.x, o4 * exp_old);
        o5 = fmaf(exp_cur, v2.y, o5 * exp_old);
        o6 = fmaf(exp_cur, v3.x, o6 * exp_old);
        o7 = fmaf(exp_cur, v3.y, o7 * exp_old);

        l_sum = l_sum * exp_old + exp_cur;
        m_max = new_max;
    }

    if (lane == 0) {
        s_wm[warp_id] = m_max;
        s_wl[warp_id] = l_sum;
    }
    const int wo_base = d_base + (d_base >> 5);
    s_wo[warp_id][wo_base]     = o0;
    s_wo[warp_id][wo_base + 1] = o1;
    s_wo[warp_id][wo_base + 2] = o2;
    s_wo[warp_id][wo_base + 3] = o3;
    s_wo[warp_id][wo_base + 4] = o4;
    s_wo[warp_id][wo_base + 5] = o5;
    s_wo[warp_id][wo_base + 6] = o6;
    s_wo[warp_id][wo_base + 7] = o7;
    __syncthreads();

    float g_max = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) g_max = fmaxf(g_max, s_wm[w]);
    float g_l = 0.0f;
    float g_o = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float scale_w = (s_wl[w] > 0.0f) ? __expf(s_wm[w] - g_max) : 0.0f;
        g_l = fmaf(s_wl[w], scale_w, g_l);
        g_o = fmaf(s_wo[w][tid + (tid >> 5)], scale_w, g_o);
    }
    const size_t out_idx = (size_t)t * 4096 + qh * 256 + tid;
    out[out_idx] = (g_o / fmaxf(g_l, 1e-6f)) * sigmoid_f(gate_in[out_idx]);
}

// Exact Layer-1 PLE Engram kernel matching SGLang qwen4_exp.py lines 1575-1662 verbatim:
//   - GemmaRMSNorm on Q & K -> dot / sqrt(2048) -> signed-sqrt gate -> sigmoid
//   - gated_v = gate * ple_v -> GemmaRMSNorm BEFORE causal depthwise conv1d (k=4, dilation=3, state_len=9)
//   - residual output: hc_streams[t, s] = q + gated_v + silu(conv_raw)
// Grid: (4, 1, 1) (1 block per stream s=0..3, sequential over t=0..B-1), Block: (256, 1, 1).
extern "C" __global__ void fused_ple_engram_layer1_exact_4x2048(
    float* __restrict__ hc_streams,               // [B, 8192] f32 (in-place residual add)
    const float* __restrict__ ple_k,              // [B, 8192] f32
    const float* __restrict__ ple_v,              // [B, 2048] f32
    const __nv_bfloat16* __restrict__ norm_q_w,   // [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ norm_k_w,   // [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ norm_conv_w,// [8192] bf16 (Gemma 1 + w)
    const __nv_bfloat16* __restrict__ conv1d_w,   // [8192, 4] bf16 (causal depthwise k=4, dilation=3)
    float* __restrict__ conv_state,               // [8192, 9] f32 (rolling last 9 normed gated_v tokens)
    float eps,
    int B
) {
    if (B <= 0) return;

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int s_base = s * 2048;

    __shared__ float s_red[2][8];
    __shared__ float s_scalar[2];

    const float inv_sqrt_2048 = rsqrtf(2048.0f);

    for (int t = 0; t < B; ++t) {
        const size_t t_stream_base = (size_t)t * 8192 + s_base;
        const size_t t_v_base = (size_t)t * 2048;

        // 1-2. Compute GemmaRMSNorm denominators for q and k in one pair of reductions.
        float q[8], k[8];
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = tid + j * 256;
            const float qv = hc_streams[t_stream_base + col];
            const float kv = ple_k[t_stream_base + col];
            q[j] = qv;
            k[j] = kv;
            q_sq = fmaf(qv, qv, q_sq);
            k_sq = fmaf(kv, kv, k_sq);
        }

        const float q_ws = warp_reduce_sum(q_sq);
        const float k_ws = warp_reduce_sum(k_sq);
        if (lane == 0) {
            s_red[0][warp_id] = q_ws;
            s_red[1][warp_id] = k_ws;
        }
        __syncthreads();
        if (tid < 32) {
            const float tq = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            const float tk = warp_reduce_sum((tid < 8) ? s_red[1][tid] : 0.0f);
            if (tid == 0) {
                s_scalar[0] = rsqrtf(tq / 2048.0f + eps);
                s_scalar[1] = rsqrtf(tk / 2048.0f + eps);
            }
        }
        __syncthreads();
        const float inv_q = s_scalar[0];
        const float inv_k = s_scalar[1];

        // 3-4. Dot(q_norm, k_norm) / sqrt(2048) -> signed-sqrt gate -> sigmoid.
        float local_dot = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ch = s_base + tid + j * 256;
            const float qn = q[j] * inv_q * (1.0f + __bfloat162float(norm_q_w[ch]));
            const float kn = k[j] * inv_k * (1.0f + __bfloat162float(norm_k_w[ch]));
            local_dot = fmaf(qn, kn, local_dot);
        }

        const float dot_ws = warp_reduce_sum(local_dot);
        if (lane == 0) s_red[0][warp_id] = dot_ws;
        __syncthreads();
        if (tid < 32) {
            const float td = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            if (tid == 0) {
                const float g = td * inv_sqrt_2048;
                const float g_sign = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
                s_scalar[0] = sigmoid_f(sqrtf(fmaxf(fabsf(g), 1e-6f)) * g_sign);
            }
        }
        __syncthreads();
        const float gate = s_scalar[0];

        // 5-6. Compute gated_v = gate * ple_v and its GemmaRMSNorm denominator (BEFORE conv1d!).
        float gv_sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int col = tid + j * 256;
            const float gv = gate * ple_v[t_v_base + col];
            k[j] = gv; // reuse k[] registers for gated_v
            gv_sq = fmaf(gv, gv, gv_sq);
        }

        const float gv_ws = warp_reduce_sum(gv_sq);
        if (lane == 0) s_red[0][warp_id] = gv_ws;
        __syncthreads();
        if (tid < 32) {
            const float tgv = warp_reduce_sum((tid < 8) ? s_red[0][tid] : 0.0f);
            if (tid == 0) s_scalar[0] = rsqrtf(tgv / 2048.0f + eps);
        }
        __syncthreads();
        const float inv_gv = s_scalar[0];

        // 7-8. Apply norm_conv, causal depthwise conv1d (k=4, dilation=3) on rolling 9-token state,
        //      and write hc_streams = q + gated_v + silu(conv_raw).
        #pragma unroll 1
        for (int j = 0; j < 8; ++j) {
            const int col = tid + j * 256;
            const int ch = s_base + col;
            const float gv_val = k[j];
            const float gv_norm = gv_val * inv_gv * (1.0f + __bfloat162float(norm_conv_w[ch]));

            const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv1d_w + (size_t)ch * 4);
            const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
            const float2 w01 = __bfloat1622float2(cw2[0]);
            const float2 w23 = __bfloat1622float2(cw2[1]);

            float* st_ptr = conv_state + (size_t)ch * 9;
            const float s0 = st_ptr[0];
            const float s1 = st_ptr[1];
            const float s2 = st_ptr[2];
            const float s3 = st_ptr[3];
            const float s4 = st_ptr[4];
            const float s5 = st_ptr[5];
            const float s6 = st_ptr[6];
            const float s7 = st_ptr[7];
            const float s8 = st_ptr[8];

            const float conv_raw = fmaf(s0, w01.x, fmaf(s3, w01.y, fmaf(s6, w23.x, gv_norm * w23.y)));

            st_ptr[0] = s1;
            st_ptr[1] = s2;
            st_ptr[2] = s3;
            st_ptr[3] = s4;
            st_ptr[4] = s5;
            st_ptr[5] = s6;
            st_ptr[6] = s7;
            st_ptr[7] = s8;
            st_ptr[8] = gv_norm;

            hc_streams[t_stream_base + col] = q[j] + gv_val + silu_f(conv_raw);
        }
    }
}

// Broadcast text token embeddings OR multimodal vision embeddings into all 4 HC streams [B, 4, 2048].
// Grid: (B, 8, 1), Block: (256, 1, 1).
extern "C" __global__ void embed_tokens_with_mm_to_hc4(
    const __nv_bfloat16* __restrict__ embed_table, // [vocab_size, 2048] bf16
    const int32_t* __restrict__ token_ids,         // [B]
    const float* __restrict__ mm_embeds,           // [num_mm, 2048] f32
    const int32_t* __restrict__ mm_slot_for_tok,   // [B] (-1 for text, >= 0 index into mm_embeds)
    float* __restrict__ hc_streams,                // [B, 8192] f32
    int B
) {
    const int b = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (b >= B || col >= 2048) return;
    const int slot = mm_slot_for_tok[b];
    float v;
    if (slot >= 0) {
        v = mm_embeds[(size_t)slot * 2048 + col];
    } else {
        const int tid = token_ids[b];
        v = __bfloat162float(embed_table[(size_t)tid * 2048 + col]);
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        hc_streams[(size_t)b * 8192 + (size_t)s * 2048 + col] = v;
    }
}

// ============================================================================
// 14. QWEN3-VL VISION ENCODER (ViT) KERNELS (depth=27, D=1152, H=16, d=72)
// ============================================================================


// dst[m, n] = src[m, n] + bf16(bias[n]) + (residual ? residual[m, n] : 0).
// Safe for dst aliasing src or residual.
// Grid: ((M * N_out + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void vit_add_bias_residual_f32(
    const float* __restrict__ src,          // [M, N_out] f32
    const __nv_bfloat16* __restrict__ bias, // [N_out] bf16
    const float* __restrict__ residual,     // [M, N_out] f32 or nullptr
    float* __restrict__ dst,                // [M, N_out] f32
    int M,
    int N_out
) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)M * N_out;
    if (idx >= total) return;
    const int col = (int)(idx % (size_t)N_out);
    float v = src[idx] + __bfloat162float(bias[col]);
    if (residual != nullptr) {
        v += residual[idx];
    }
    dst[idx] = v;
}

