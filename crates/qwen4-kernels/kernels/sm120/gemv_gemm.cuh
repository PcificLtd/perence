// Dense NVFP4/FP8/BF16 GEMV/GEMM, activation row quantizers, and elementwise conversion kernels.
#pragma once

extern "C" __global__ void f32_to_bf16_vec(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = __float2bfloat16(src[i]);
}

extern "C" __global__ void gemv_bf16_b8(
    const __nv_bfloat16* __restrict__ W, const float* __restrict__ X, float* __restrict__ Y, int N, int K, int B
) { gemv_bf16_impl<8>(W, X, Y, N, K, B); }

extern "C" __global__ void gemv_fp8_b8(
    const uint8_t* __restrict__ W_fp8, const float* __restrict__ row_scale,
    const float* __restrict__ X, float* __restrict__ Y, int N, int K, int B
) { gemv_fp8_impl<8>(W_fp8, row_scale, X, Y, N, K, B); }

extern "C" __global__ void swiglu_vec(
    const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) out[i] = silu_f(gate[i]) * up[i];
}

// Fast vectorized float4 -> half2 x 2 conversion with Blackwell PDL hooks.
// Grid: ((total + 1023) / 1024, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void f32_to_fp16_vec(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int total
) {
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int base = vec_idx << 2;
    if (base >= total) return;

    pdl_wait_primary();

    if (base + 3 < total) {
        const float4 v = *reinterpret_cast<const float4*>(src + base);
        __half2 h[2];
        h[0] = __floats2half2_rn(v.x, v.y);
        h[1] = __floats2half2_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(dst + base) = *reinterpret_cast<const uint2*>(h);
    } else {
        for (int i = base; i < total && i < base + 4; ++i) {
            dst[i] = __float2half_rn(src[i]);
        }
    }

    pdl_launch_dependents();
}

// V11-P1: Compile-time B=1 4 KiB SMEM-staged low-register NVFP4 FP16x GEMV (8 blocks/SM, 0 spills):
//   - All 4 warps share ONE coalesced X_fp16 load into swizzled `s_x[1][256]` (eliminates 4x L1/L2 replays!).
//   - Hoists k0=0..2047 read-only weight+scale prefetch ABOVE `pdl_wait_primary()`!
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gemv_nvfp4_fp16x_b1_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K
) {
    if (blockIdx.x * 4 >= N) return;
    __shared__ __align__(16) uint4 s_x[1][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;

    const Nvfp4K0PrefetchSm120 pre = prefetch_nvfp4_k0_sm120(W_u8, W_scale, N, K, row, lane);
    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();
    gemv_nvfp4_fp16x_constb_impl_smem_prefetched<1, 1>(W_u8, W_scale, tensor_scale, X_fp16, Y, N, K, row, tid, lane, s_x, pre);;
}

// V11-P1: Compile-time B=2 8 KiB SMEM-staged low-register NVFP4 FP16x GEMV (8 blocks/SM, 0 spills):
//   - Fixes V10 B=2 20-44% regression vs B=4 caused by uncoalesced X_fp16 L1/L2 replays across 4 warps!
//   - Hoists k0=0..2047 read-only weight+scale prefetch ABOVE `pdl_wait_primary()`!
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gemv_nvfp4_fp16x_b2_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K
) {
    if (blockIdx.x * 4 >= N) return;
    __shared__ __align__(16) uint4 s_x[2][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;

    const Nvfp4K0PrefetchSm120 pre = prefetch_nvfp4_k0_sm120(W_u8, W_scale, N, K, row, lane);
    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();
    gemv_nvfp4_fp16x_constb_impl_smem_prefetched<2, 2>(W_u8, W_scale, tensor_scale, X_fp16, Y, N, K, row, tid, lane, s_x, pre);;
}

// Compile-time B=3 SMEM-staged low-register NVFP4 FP16x GEMV (12 KiB SMEM, 8 blocks/SM, 0 spills).
// V10-P4: Hoists k0=0..2047 read-only weight+scale prefetch ABOVE `pdl_wait_primary()`!
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gemv_nvfp4_fp16x_b3_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K
) {
    if (blockIdx.x * 4 >= N) return;
    __shared__ __align__(16) uint4 s_x[3][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;

    const Nvfp4K0PrefetchSm120 pre = prefetch_nvfp4_k0_sm120(W_u8, W_scale, N, K, row, lane);
    pdl_wait_primary();
    gemv_nvfp4_fp16x_constb_impl_smem_prefetched<3, 3>(W_u8, W_scale, tensor_scale, X_fp16, Y, N, K, row, tid, lane, s_x, pre);
    pdl_launch_dependents();
}

// Compile-time B=4 SMEM-staged low-register NVFP4 FP16x GEMV (16 KiB SMEM, 6 blocks/SM, 0 spills).
// V10-P4: Hoists k0=0..2047 read-only weight+scale prefetch ABOVE `pdl_wait_primary()`!
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 6) void gemv_nvfp4_fp16x_b4_exact_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K
) {
    if (blockIdx.x * 4 >= N) return;
    __shared__ __align__(16) uint4 s_x[4][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;

    const Nvfp4K0PrefetchSm120 pre = prefetch_nvfp4_k0_sm120(W_u8, W_scale, N, K, row, lane);
    pdl_wait_primary();
    gemv_nvfp4_fp16x_constb_impl_smem_prefetched<4, 4>(W_u8, W_scale, tensor_scale, X_fp16, Y, N, K, row, tid, lane, s_x, pre);
    pdl_launch_dependents();
}

// Universal B = 1..=8+ dispatcher reading W strictly ONCE across up to 8 tokens:
//   - B=1, 2: zero-SMEM direct L1 path
//   - B=3..=8: single-W-read bank-conflict-free SMEM-staged path (32 KiB SMEM, 0 spills!)
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 3) void gemv_nvfp4_fp16x_b8_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16, // [B, K]
    float* __restrict__ Y,             // [B, N]
    int N,
    int K,
    int B
) {
    if (blockIdx.x * 4 >= N || B <= 0) return;
    __shared__ __align__(16) uint4 s_x[8][256];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 4 + warp_id;

    pdl_wait_primary();
    for (int b0 = 0; b0 < B; b0 += 8) {
        const int tile = min(8, B - b0);
        const __half* x_tile = X_fp16 + (size_t)b0 * K;
        float* y_tile = Y + (size_t)b0 * N;
        if (tile == 1) {
            gemv_nvfp4_fp16x_constb_impl<1>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, lane);
        } else if (tile == 2) {
            gemv_nvfp4_fp16x_constb_impl<2>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, lane);
        } else if (tile == 3) {
            gemv_nvfp4_fp16x_constb_impl_smem<3, 8>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, tid, lane, s_x);
        } else if (tile == 4) {
            gemv_nvfp4_fp16x_constb_impl_smem<4, 8>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, tid, lane, s_x);
        } else if (tile == 5) {
            gemv_nvfp4_fp16x_constb_impl_smem<5, 8>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, tid, lane, s_x);
        } else if (tile == 6) {
            gemv_nvfp4_fp16x_constb_impl_smem<6, 8>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, tid, lane, s_x);
        } else if (tile == 7) {
            gemv_nvfp4_fp16x_constb_impl_smem<7, 8>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, tid, lane, s_x);
        } else {
            gemv_nvfp4_fp16x_constb_impl_smem<8, 8>(W_u8, W_scale, tensor_scale, x_tile, y_tile, N, K, row, tid, lane, s_x);
        }
    }
    pdl_launch_dependents();
}

// V9: SMEM-staged batched small-N (e.g. hc.down [256, 8192] reading hc_normed_fp16) NVFP4 FP16x GEMV
// for B = 1..=8:
//   - Stages 2048-elem K-tiles of `X_fp16` into 32 KiB SMEM `s_x[8][256]` via 100% coalesced `uint4`
//     loads AND stages vectorized 128-bit `uint4` weights (`ld_cs_u4_sm120`) + deduplicated 2-byte
//     `uint16_t` scales (`ld_cs_u16_sm120`) into 1.125 KiB SMEM `s_w[64]` / `s_sc[64]` in the SAME
//     barrier (eliminates 32-bit/1-byte load waste, 4x fewer weight & scale load instructions, 0 spills!).
// Grid: (N, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 3) void gemv_nvfp4_fp16x_small_n_batched_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16, // [B, K]
    float* __restrict__ Y,             // [B, N]
    int N,
    int K,
    int B
) {
    const int row = blockIdx.x;
    if (row >= N || B <= 0) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31
    const int scales_per_row = K >> 4;
    const uint4* w_row_u4 = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row_u16 = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    __shared__ __align__(16) uint4 s_x[8][128]; // 16 KiB SMEM: 8 tokens x 1024 FP16 (< 34 KiB total at LB(256,3))
    __shared__ __align__(16) uint4 s_w[32];     // 512 B SMEM: 32 vectorized uint4 weight chunks
    __shared__ uint16_t s_sc[32];               // 64 B SMEM: 32 deduplicated FP8x2 scale pairs
    __shared__ float s_red[8][8];               // 256 B -> 17,216 B total (3 CTAs/SM = 51.6 KiB <= 100 KiB)

    // V10-P1: Hoist first k0=0 read-only weight & scale prefetch ABOVE pdl_wait_primary()!
    const int tile_vec0 = min(1024, K) >> 5;
    uint4 pre_w0{};
    uint16_t pre_sc0 = 0u;
    if (tid < tile_vec0) {
        pre_w0 = ld_cs_u4_sm120(w_row_u4 + tid);
        pre_sc0 = ld_cs_u16_sm120(s_row_u16 + tid);
    }

    pdl_wait_primary();

    for (int b0 = 0; b0 < B; b0 += 8) {
        const int tile = min(8, B - b0);
        float acc[8];
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) acc[bi] = 0.0f;

        for (int k0 = 0; k0 < K; k0 += 1024) {
            const int tile_k = min(1024, K - k0);
            const int tile_u4 = tile_k >> 3;  // 8 FP16 per uint4 (<= 128)
            const int tile_vec = tile_k >> 5; // 32 NVFP4 weights per uint4 (<= 32)
            const int vec_base = k0 >> 5;

            if (tid < tile_u4) {
                for (int bi = 0; bi < tile; ++bi) {
                    const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)(b0 + bi) * K + k0);
                    s_x[bi][tid] = x_u4[tid];
                }
            }
            if (tid < tile_vec) {
                if (b0 == 0 && k0 == 0) {
                    s_w[tid] = pre_w0;
                    s_sc[tid] = pre_sc0;
                } else {
                    s_w[tid] = ld_cs_u4_sm120(w_row_u4 + vec_base + tid);
                    s_sc[tid] = ld_cs_u16_sm120(s_row_u16 + vec_base + tid);
                }
            }
            __syncthreads();

            if (tid < tile_u4) {
                const int chunk = tid >> 2; // 0..31
                const int q = tid & 3;      // 0..3 (8 NVFP4 weights = 4 bytes)
                const uint32_t raw_w = reinterpret_cast<const uint32_t*>(&s_w[chunk])[q];
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw_w);
                const float2 sc2 = fp8x2_to_f2(s_sc[chunk]);
                const float sc = (q < 2) ? sc2.x : sc2.y;

                const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);

                for (int bi = 0; bi < tile; ++bi) {
                    const uint4 xr = s_x[bi][tid];
                    const __half2* xh = reinterpret_cast<const __half2*>(&xr);
                    __half2 a = __hmul2(w0, xh[0]);
                    a = __hfma2(w1, xh[1], a);
                    a = __hfma2(w2, xh[2], a);
                    a = __hfma2(w3, xh[3], a);
                    const float2 f = __half22float2(a);
                    acc[bi] = fmaf(f.x + f.y, sc, acc[bi]);
                }
            }
            if (k0 + 1024 < K) {
                __syncthreads();
            }
        }

        for (int bi = 0; bi < tile; ++bi) {
            const float ws = warp_reduce_sum(acc[bi]);
            if (lane == 0) s_red[bi][warp_id] = ws;
        }
        __syncthreads();

        if (tid < 32) {
            for (int bi = 0; bi < tile; ++bi) {
                float tot = (tid < 8) ? s_red[bi][tid] : 0.0f;
                tot = warp_reduce_sum(tot);
                if (tid == 0) {
                    Y[(size_t)(b0 + bi) * N + row] = tot * tensor_scale;
                }
            }
        }
    }

    pdl_launch_dependents();
}

// V7-P5: Zero-padded cuBLASLt block-16 NVFP4 prefill activation quantization:
//   - Quantizes rows 0..B-1 from `src [B, K]` into `dst_packed [eff_M_padded, K/2]`
//   - Explicitly zero-pads `dst_packed[row]` for `B <= row < max(B, M_padded)` so bucketed
//     `b_gemm % 16 == 0` cuBLASLt prefill never reads stale padding nibbles!
//   - Zero-pads all `dst_swizzled_scales` padding slots up to `pad128(max(B, M_padded))`.
// Grid: ((pad4(K / 16) + 15) / 16, pad128(max(B, M_padded)), 1), Block: (256, 1, 1).
extern "C" __global__ void quantize_f32_to_nvfp4_block16_swizzled_padded(
    const float* __restrict__ src,             // [B, K] f32
    uint8_t* __restrict__ dst_packed,          // [max(B, M_padded), K/2] nvfp4 e2m1
    uint8_t* __restrict__ dst_swizzled_scales, // [pad128(max(B, M_padded)), pad4(K/16)] fp8 e4m3
    float tensor_scale,
    int B,
    int M_padded,
    int K
) {
    if (B <= 0 || K <= 0) return;
    const int eff_m_padded = (M_padded > B) ? M_padded : B;
    const int row = blockIdx.y;
    const int rows_padded = (eff_m_padded + 127) & ~127;
    if (row >= rows_padded) return;

    pdl_wait_primary();

    const int half_id = threadIdx.x >> 4; // 0..15
    const int hlane = threadIdx.x & 15;   // 0..15
    const int k_block = blockIdx.x * 16 + half_id;
    const int k_blocks = K >> 4;
    const int k_blocks_padded = (k_blocks + 3) & ~3;

    const bool active = (row < B) && (k_block < k_blocks);
    const float v = active ? src[(size_t)row * K + (size_t)k_block * 16 + hlane] : 0.0f;

    float amax = fabsf(v);
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    const float raw_sc = (tensor_scale > 0.0f) ? ((amax * (1.0f / 6.0f)) / tensor_scale) : 0.0f;
    const uint8_t fp8_sc = active ? f32_to_fp8_e4m3_sm120(raw_sc) : 0u;

    const float eff_scale = fp8x2_to_f2((uint16_t)fp8_sc).x * tensor_scale;
    const float inv_scale = (eff_scale > 1e-30f) ? (1.0f / eff_scale) : 0.0f;
    const float v_scaled = active ? (v * inv_scale) : 0.0f;
    const float v_hi = __shfl_down_sync(0xffffffffu, v_scaled, 1);

    if (k_block < k_blocks_padded && hlane == 0) {
        const size_t num_k_tiles = (size_t)(k_blocks_padded >> 2);
        const size_t tile_m = (size_t)(row >> 7);
        const size_t tile_k = (size_t)(k_block >> 2);
        const size_t m_sub = (size_t)((row & 127) >> 5);
        const size_t m_inner = (size_t)(row & 31);
        const size_t k_inner = (size_t)(k_block & 3);
        const size_t swizzle_off =
            (tile_m * num_k_tiles + tile_k) * 512 + m_inner * 16 + m_sub * 4 + k_inner;
        dst_swizzled_scales[swizzle_off] = fp8_sc;
    }

    if (row < eff_m_padded && k_block < k_blocks && ((hlane & 1) == 0)) {
        const size_t byte_off = (size_t)row * (K >> 1) + (size_t)k_block * 8 + (hlane >> 1);
        dst_packed[byte_off] = active
            ? encode_e2m1x2_hw_sm120(v_scaled, v_hi)
            : 0u;
    }

    pdl_launch_dependents();
}

// 1. NVFP4 x FP16 Tensor Core GEMV, 16 rows x B <= 8 tokens per block.
// Grid: ((N + 15) / 16, 1, 1), Block: (128, 1, 1). N % 16 == 0, K % 64 == 0, 1 <= B <= 8.
extern "C" __global__ __launch_bounds__(128, 4) void gemv_nvfp4_tc_b8_v17_sm120(
    const uint8_t* __restrict__ W_u8,    // [N, K/2] packed NVFP4
    const uint8_t* __restrict__ W_scale, // [N, K/16] FP8 E4M3
    float tensor_scale,
    const __half* __restrict__ X_fp16,   // [B, K]
    float* __restrict__ Y,               // [B, N]
    int N,
    int K,
    int B
) {
    __shared__ __align__(16) float s_red[4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int row_base = blockIdx.x * 16;
    if (row_base >= N || B < 1 || B > 8) return;

    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(W_u8, W_scale, N, K, row_base, warp_id, lane);
    pdl_wait_primary();
    float acc[4];
    nvfp4_tc_accum_v17_sm120(st, X_fp16, K, K, B, warp_id, lane, acc);
    pdl_launch_dependents();
    tc_tile_store_f32_v17_sm120(s_red, acc, Y, tensor_scale, N, B, row_base, tid);
}

// ============================================================================
// V26-1: per-row NVFP4 activation quantization (FP32 or BF16 input).
// ============================================================================
// g = amax / (6 * 448) (row_gs), block scale = ue4m3(blk_amax / 6 / g), nibble =
// e2m1_rne(x / (ue4m3 * g)). Every step uses round-to-nearest intrinsics so the result does not
// depend on --use_fast_math and matches the CPU reference bit for bit. One warp per row; lane l
// owns 16-element blocks l, l + 32, ... (K = 2048 -> 4 blocks/lane, K = 512 -> 1 block/lane).
// Grid: ((num_rows + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void nvfp4_quantize_rows_v26_sm120(
    const float* __restrict__ src_f32,          // [num_rows, K] f32 (read when src_bf16 == nullptr)
    const __nv_bfloat16* __restrict__ src_bf16, // [num_rows, K] bf16 (nullable)
    uint8_t* __restrict__ dst_packed,           // [num_rows, K / 2] e2m1
    uint8_t* __restrict__ dst_scales,           // [num_rows, K / 16] ue4m3
    float* __restrict__ row_gs,                 // [num_rows] f32
    int num_rows,
    int K
) {
    pdl_wait_primary();

    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row < num_rows && K >= 16 && (K & 15) == 0) {
        const int nblk = K >> 4;
        const size_t row_off = (size_t)row * K;

        float amax = 0.0f;
        #pragma unroll 1
        for (int blk = lane; blk < nblk; blk += 32) {
            float v[16];
            load16_v26(src_f32, src_bf16, row_off + ((size_t)blk << 4), v);
            #pragma unroll
            for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
        }
        amax = __shfl_sync(0xffffffffu, warp_reduce_max_sm120(amax), 0);

        const float g = __fmul_rn(amax, V26_NVFP4_INV_GS);
        const float inv_g = (g > 0.0f) ? __frcp_rn(g) : 0.0f;

        #pragma unroll 1
        for (int blk = lane; blk < nblk; blk += 32) {
            float v[16];
            load16_v26(src_f32, src_bf16, row_off + ((size_t)blk << 4), v);
            float bmax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) bmax = fmaxf(bmax, fabsf(v[i]));
            const uint8_t sc = f32_to_fp8_e4m3_sm120(__fmul_rn(__fmul_rn(bmax, V26_INV_6), inv_g));
            const float eff = __fmul_rn(fp8x2_to_f2((uint16_t)sc).x, g);
            const float inv_eff = (eff > 1e-30f) ? __frcp_rn(eff) : 0.0f;
            uint32_t lo = 0u;
            uint32_t hi = 0u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t b_lo = static_cast<uint32_t>(
                    encode_e2m1x2_hw_sm120(__fmul_rn(v[2 * i], inv_eff), __fmul_rn(v[2 * i + 1], inv_eff))
                );
                const uint32_t b_hi = static_cast<uint32_t>(
                    encode_e2m1x2_hw_sm120(__fmul_rn(v[8 + 2 * i], inv_eff), __fmul_rn(v[8 + 2 * i + 1], inv_eff))
                );
                lo |= b_lo << (8 * i);
                hi |= b_hi << (8 * i);
            }
            *reinterpret_cast<uint2*>(dst_packed + (size_t)row * (K >> 1) + ((size_t)blk << 3)) = make_uint2(lo, hi);
            dst_scales[(size_t)row * nblk + blk] = sc;
        }
        if (lane == 0) row_gs[row] = g;
    }

    pdl_launch_dependents();
}

// ============================================================================
// V28-1: NVFP4 x BF16 Tensor Core GEMM (shared_down_proj and spike-prone dense projections)
// ============================================================================
// Y[M, N] = (X[M, K] . dequant(W)[N, K]^T) * tensor_scale for any M >= 1, N % 16 == 0,
// K % 64 == 0. CTA tile BM = 32 x BN = 64 x BK = 64; warp w owns output columns 16 w .. 16 w + 15
// (2 n8 tiles) over 2 m16 tiles (the second is skipped, warp-uniformly, when the CTA has <= 16
// valid rows, which is every decode launch with M <= 16).
// Pipeline (2 stages): the weight / scale slices of k-tile kt + 1 stream in with cp.async
// (L2::evict_first) and its FP32 X slice is loaded into registers while the MMAs of k-tile kt
// run; the X registers are then converted to BF16 and stored to the free stage, so no separate
// FP32 -> BF16 conversion kernel exists. Rows >= M load zeros; columns >= N (N % 64 != 0) load
// a clamped valid weight row and are never stored.
// Launch geometry at N = 2048: M = 256 -> 32 x 8 = 256 CTAs (1.5 waves on 170 SMs),
// M = 2048 -> 32 x 64 = 2048 CTAs.
// Static SMEM: 15,872 B. Registers: 16 accumulators + 16 prefetched X floats + 8 A words.
// Grid: ((N + 63) / 64, (M + 31) / 32, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void nvfp4_gemm_bf16_tc_v28_sm120(
    const uint8_t* __restrict__ w_packed, // [N, K / 2] e2m1
    const uint8_t* __restrict__ w_scales, // [N, K / 16] ue4m3
    float tensor_scale,
    const float* __restrict__ X,          // [M, K] f32
    float* __restrict__ Y,                // [M, N] f32
    int M,
    int N,
    int K
) {
    __shared__ __align__(16) __nv_bfloat16 s_x[2][32][V28_X_LD];
    __shared__ __align__(16) uint8_t s_w[2][64][V28_W_LD];
    __shared__ __align__(16) uint8_t s_wsc[2][64][4];

    pdl_wait_primary();

    if (M <= 0 || K <= 0 || (K & 63) != 0 || (N & 15) != 0) return;
    const int m_blk = blockIdx.y * 32;
    const int n_blk = blockIdx.x * 64;
    if (m_blk >= M || n_blk >= N) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const bool two_m = m_blk + 16 < M;
    const int num_k_tiles = K >> 6;

    // Weight slice: row w_r, 16-byte half w_c of its 32-byte BK slice (one cp.async per thread).
    // Scales: threads 0..63 copy the 4 block scales of row tid.
    const int w_r = tid >> 1;
    const int w_c = (tid & 1) << 4;
    const int n_glob = n_blk + w_r;
    const uint8_t* w_src = w_packed + (size_t)min(n_glob, N - 1) * (size_t)(K >> 1) + w_c;
    const uint8_t* sc_src = w_scales + (size_t)min(n_blk + (tid & 63), N - 1) * (size_t)(K >> 4);
    const uint64_t policy = v9p_make_evict_first_policy();

    // X slice: 32 rows x 64 f32 = 512 float4, 4 per thread (row idx >> 4, float4 column idx & 15).
    float4 xr[4];
    auto load_x = [&](int kt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int r = m_blk + (idx >> 4);
            xr[i] = (r < M)
                ? *(reinterpret_cast<const float4*>(X + (size_t)r * K + kt * 64) + (idx & 15))
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    auto store_x = [&](int stage) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const float4 v = xr[i];
            uint2 packed;
            packed.x = v9p_pack_bf2_u32(__floats2bfloat162_rn(v.x, v.y));
            packed.y = v9p_pack_bf2_u32(__floats2bfloat162_rn(v.z, v.w));
            *reinterpret_cast<uint2*>(&s_x[stage][idx >> 4][(idx & 15) << 2]) = packed;
        }
    };
    auto issue_w = [&](int stage, int kt) {
        v9p_cp_async_ca_16_evict_first(&s_w[stage][w_r][w_c], w_src + kt * 32, policy);
        if (tid < 64) {
            v9p_cp_async_ca_4_evict_first(&s_wsc[stage][tid][0], sc_src + kt * 4, policy);
        }
    };

    float acc[2][2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;
        }
    }

    load_x(0);
    issue_w(0, 0);
    v9p_cp_async_commit();
    store_x(0);

    #pragma unroll 1
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        const int cur = kt & 1;
        const bool has_next = kt + 1 < num_k_tiles;
        if (has_next) {
            issue_w(cur ^ 1, kt + 1);
            v9p_cp_async_commit();
            load_x(kt + 1);
            v9p_cp_async_wait<1>();
        } else {
            v9p_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int k_off = (kb << 4) + 2 * tq;
            const int b_off = (kb << 3) + tq;
            const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][g][k_off]);
            const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][g + 8][k_off]);
            const uint32_t a0_2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][g][k_off + 8]);
            const uint32_t a0_3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][g + 8][k_off + 8]);
            uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
            if (two_m) {
                a1_0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][16 + g][k_off]);
                a1_1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][24 + g][k_off]);
                a1_2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][16 + g][k_off + 8]);
                a1_3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][24 + g][k_off + 8]);
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int nr = warp * 16 + nt * 8 + g;
                const __nv_bfloat162 sc = ue4m3_to_bf16x2_v28(s_wsc[cur][nr][kb]);
                const uint32_t b0 = fp4x2_scaled_bf16x2_v28(s_w[cur][nr][b_off], sc);
                const uint32_t b1 = fp4x2_scaled_bf16x2_v28(s_w[cur][nr][b_off + 4], sc);
                v9p_mma_m16n8k16_bf16(
                    a0_0, a0_1, a0_2, a0_3, b0, b1,
                    acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3]
                );
                if (two_m) {
                    v9p_mma_m16n8k16_bf16(
                        a1_0, a1_1, a1_2, a1_3, b0, b1,
                        acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3]
                    );
                }
            }
        }
        // Stage cur ^ 1 was last read in iteration kt - 1, before the barrier above.
        if (has_next) store_x(cur ^ 1);
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r_lo = m_blk + mt * 16 + g;
        const int r_hi = r_lo + 8;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col0 = n_blk + warp * 16 + nt * 8 + 2 * tq;
            if (col0 < N) {
                if (r_lo < M) {
                    *reinterpret_cast<float2*>(Y + (size_t)r_lo * N + col0) =
                        make_float2(acc[mt][nt][0] * tensor_scale, acc[mt][nt][1] * tensor_scale);
                }
                if (r_hi < M) {
                    *reinterpret_cast<float2*>(Y + (size_t)r_hi * N + col0) =
                        make_float2(acc[mt][nt][2] * tensor_scale, acc[mt][nt][3] * tensor_scale);
                }
            }
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// V33-4: FP16 -> NVFP4 block-16 row quantizer (for DFlash2 W4A4 shortlist lm_head).
// Grid: (ceil(num_rows / 4), 1, 1), Block: (128, 1, 1).
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 4) void nvfp4_quantize_rows_fp16_v33_sm120(
    const __half* __restrict__ src_fp16, // [num_rows, K]
    uint8_t* __restrict__ dst_packed,    // [num_rows, K / 2] e2m1
    uint8_t* __restrict__ dst_scales,    // [num_rows, K / 16] ue4m3
    float* __restrict__ row_gs,          // [num_rows] f32
    int num_rows,
    int K
) {
    pdl_wait_primary();

    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row < num_rows && K >= 16 && (K & 15) == 0) {
        const int nblk = K >> 4;
        const size_t row_off = (size_t)row * K;

        float amax = 0.0f;
        #pragma unroll 1
        for (int blk = lane; blk < nblk; blk += 32) {
            const uint4 raw0 = *reinterpret_cast<const uint4*>(src_fp16 + row_off + ((size_t)blk << 4));
            const uint4 raw1 = *reinterpret_cast<const uint4*>(src_fp16 + row_off + ((size_t)blk << 4) + 8);
            const __half2* h0 = reinterpret_cast<const __half2*>(&raw0);
            const __half2* h1 = reinterpret_cast<const __half2*>(&raw1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f0 = __half22float2(h0[i]);
                const float2 f1 = __half22float2(h1[i]);
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            }
        }
        amax = __shfl_sync(0xffffffffu, warp_reduce_max_sm120(amax), 0);

        const float g = __fmul_rn(amax, V26_NVFP4_INV_GS);
        const float inv_g = (g > 0.0f) ? __frcp_rn(g) : 0.0f;

        #pragma unroll 1
        for (int blk = lane; blk < nblk; blk += 32) {
            const uint4 raw0 = *reinterpret_cast<const uint4*>(src_fp16 + row_off + ((size_t)blk << 4));
            const uint4 raw1 = *reinterpret_cast<const uint4*>(src_fp16 + row_off + ((size_t)blk << 4) + 8);
            const __half2* h0 = reinterpret_cast<const __half2*>(&raw0);
            const __half2* h1 = reinterpret_cast<const __half2*>(&raw1);
            float v[16];
            float bmax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f0 = __half22float2(h0[i]);
                const float2 f1 = __half22float2(h1[i]);
                v[2 * i] = f0.x;
                v[2 * i + 1] = f0.y;
                v[8 + 2 * i] = f1.x;
                v[8 + 2 * i + 1] = f1.y;
                bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            }
            const uint8_t sc = f32_to_fp8_e4m3_sm120(__fmul_rn(__fmul_rn(bmax, V26_INV_6), inv_g));
            const float eff = __fmul_rn(fp8x2_to_f2((uint16_t)sc).x, g);
            const float inv_eff = (eff > 1e-30f) ? __frcp_rn(eff) : 0.0f;
            uint32_t lo = 0u;
            uint32_t hi = 0u;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t b_lo = static_cast<uint32_t>(
                    encode_e2m1x2_hw_sm120(__fmul_rn(v[2 * i], inv_eff), __fmul_rn(v[2 * i + 1], inv_eff))
                );
                const uint32_t b_hi = static_cast<uint32_t>(
                    encode_e2m1x2_hw_sm120(__fmul_rn(v[8 + 2 * i], inv_eff), __fmul_rn(v[8 + 2 * i + 1], inv_eff))
                );
                lo |= b_lo << (8 * i);
                hi |= b_hi << (8 * i);
            }
            *reinterpret_cast<uint2*>(dst_packed + (size_t)row * (K >> 1) + ((size_t)blk << 3)) = make_uint2(lo, hi);
            dst_scales[(size_t)row * nblk + blk] = sc;
        }
        if (lane == 0) row_gs[row] = g;
    }

    pdl_launch_dependents();
}

// 8. 188-SM Small-N Blackwell Native NVFP4 W4A4 GEMM (`hc.down [256, 8192]`, `k_proj/v_proj [512, 2048]`):
//    Replaces 2-CTA / 4-CTA `cuBLASLt` launches at `B = 16..512` with `grid = (N / 8, ceil(B / 16), 1)`
//    (128..1024 CTAs across all 188 SMs!). Each CTA uses 4 independent warps splitting K in 128-elem
//    tiles with ZERO `__syncthreads()` inside the K-loop and reads `x_scales_128x4` directly.
//    Grid: (N / 8, ceil(B / 16), 1), Block: (128, 1, 1). Requires N % 8 == 0, K % 128 == 0.
// 8. 188-SM Small-N / Small-M Native NVFP4 W4A4 GEMM (`nvfp4_w4a4_small_n_v36_sm120`):
//    Eliminates 16..32-CTA `cuBLASLt 128x128` + `splitKreduce` under-fill at `B = 9..64`
//    (`N <= 4096`) and narrow `N <= 512` (`B = 9..512`, e.g., `hc.down`, `k_proj`, `v_proj`).
//    Uses 8 warps (256 threads) splitting `K` 8 ways (`kt += 8`) to halve serial K-iterations on
//    `hc.down` (`K = 8192`: 8 iters vs 16!). When `gridDim.y == 1` (`N > 512, B <= 64`), each CTA
//    processes all `m_tiles = ceil(B / 16)` (`<= 4`, `BM <= 64`) reusing each `W` tile in registers.
//    Grid: (N / 8, grid_y, 1), Block: (256, 1, 1). Requires N % 8 == 0, K % 128 == 0.
extern "C" __global__ __launch_bounds__(256, 3) void nvfp4_w4a4_small_n_v36_sm120(
    const uint8_t* __restrict__ w_u8,            // [N, K/2] packed E2M1
    const uint8_t* __restrict__ w_sc,            // [N, K/16] row-major UE4M3
    const uint8_t* __restrict__ x_packed,        // [B_pad, K/2] packed E2M1
    const uint8_t* __restrict__ x_scales_128x4,  // cuBLASLt 128x4 swizzled UE4M3
    float* __restrict__ y_f32,                   // [B, N] FP32
    float alpha,                                 // w_ts * act_ts
    int N,
    int K,
    int B
) {
    __shared__ __align__(128) uint8_t s_a[8][16][64];
    __shared__ __align__(128) uint8_t s_w[8][8][64];
    __shared__ __align__(16) uint8_t s_asc[8][16][8];
    __shared__ __align__(16) uint8_t s_wsc[8][8][8];
    __shared__ __align__(16) float s_red[8][32][4];

    pdl_wait_primary();

    const int n0 = (int)blockIdx.x << 3;
    const int m0 = (int)blockIdx.y << 4;
    if (n0 >= N || m0 >= B) {
        pdl_launch_dependents();
        return;
    }

    const int m_tiles = (gridDim.y == 1u) ? min(4, (B + 15) >> 4) : 1;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c = t << 4;

    const int k_bytes = K >> 1;
    const int k_sc = K >> 4;
    const int k_tiles_64 = K >> 6;
    const int num_k128 = K >> 7;
    const int gn_w = n0 + g;
    const int gn_sc = n0 + lane;

    float acc[4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    #pragma unroll 1
    for (int kt = warp; kt < num_k128; kt += 8) {
        const size_t kb = (size_t)(kt << 6);
        const size_t ks_off = (size_t)(kt << 3);
        const size_t tk0 = (size_t)(kt << 1);

        {
            const uint4* wp = reinterpret_cast<const uint4*>(w_u8 + (size_t)gn_w * (size_t)k_bytes + kb + (size_t)c);
#ifdef QWEN4_WIDE_L2_SM120A
            const uint4 wv = (gn_w < N) ? ld_l2_256b_u4_sm120(wp) : make_uint4(0u, 0u, 0u, 0u);
#else
            const uint4 wv = (gn_w < N) ? __ldg(wp) : make_uint4(0u, 0u, 0u, 0u);
#endif
            *reinterpret_cast<uint4*>(&s_w[warp][g][v26_swz64(g, c)]) = wv;
        }
        if (lane < 8) {
            *reinterpret_cast<uint2*>(&s_wsc[warp][lane][0]) = (gn_sc < N)
                ? *reinterpret_cast<const uint2*>(w_sc + (size_t)gn_sc * (size_t)k_sc + ks_off)
                : make_uint2(0u, 0u);
        }
        __syncwarp();

        uint32_t b0_reg[2], b1_reg[2], sfb_reg[2];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int bo = (ks << 5) + (t << 2);
            const int so = ks << 2;
            b0_reg[ks] = lds_b32_v26(&s_w[warp][g][v26_swz64(g, bo)]);
            b1_reg[ks] = lds_b32_v26(&s_w[warp][g][v26_swz64(g, bo + 16)]);
            sfb_reg[ks] = *reinterpret_cast<const uint32_t*>(&s_wsc[warp][g][so]);
        }

        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt >= m_tiles) break;
            const int m_base = m0 + (mt << 4);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int r = (p << 3) + g;
                const int gr = m_base + r;
                *reinterpret_cast<uint4*>(&s_a[warp][r][v26_swz64(r, c)]) = (gr < B)
                    ? *reinterpret_cast<const uint4*>(x_packed + (size_t)gr * (size_t)k_bytes + kb + (size_t)c)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            if (lane < 16) {
                const int gr_sc = m_base + lane;
                uint32_t sc0 = 0u, sc1 = 0u;
                if (gr_sc < B) {
                    const size_t xsc_row_base = ((size_t)(gr_sc >> 7) * (size_t)k_tiles_64) * 512u
                        + (size_t)(gr_sc & 31) * 16u
                        + (size_t)((gr_sc & 127) >> 5) * 4u;
                    sc0 = *reinterpret_cast<const uint32_t*>(x_scales_128x4 + xsc_row_base + tk0 * 512u);
                    sc1 = *reinterpret_cast<const uint32_t*>(x_scales_128x4 + xsc_row_base + (tk0 + 1u) * 512u);
                }
                *reinterpret_cast<uint32_t*>(&s_asc[warp][lane][0]) = sc0;
                *reinterpret_cast<uint32_t*>(&s_asc[warp][lane][4]) = sc1;
            }
            __syncwarp();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int bo = (ks << 5) + (t << 2);
                const int so = ks << 2;
                const uint32_t af0 = lds_b32_v26(&s_a[warp][g][v26_swz64(g, bo)]);
                const uint32_t af1 = lds_b32_v26(&s_a[warp][g + 8][v26_swz64(g + 8, bo)]);
                const uint32_t af2 = lds_b32_v26(&s_a[warp][g][v26_swz64(g, bo + 16)]);
                const uint32_t af3 = lds_b32_v26(&s_a[warp][g + 8][v26_swz64(g + 8, bo + 16)]);
                const uint32_t sfa = *reinterpret_cast<const uint32_t*>(&s_asc[warp][g + ((t & 1) << 3)][so]);
                mma_nvfp4_m16n8k64_v26(af0, af1, af2, af3, b0_reg[ks], b1_reg[ks], sfa, sfb_reg[ks], acc[mt]);
            }
            __syncwarp();
        }
    }

    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (mt >= m_tiles) break;
        s_red[warp][lane][0] = acc[mt][0];
        s_red[warp][lane][1] = acc[mt][1];
        s_red[warp][lane][2] = acc[mt][2];
        s_red[warp][lane][3] = acc[mt][3];
        __syncthreads();

        if (warp == 0) {
            const float d0 = ((s_red[0][lane][0] + s_red[1][lane][0]) + (s_red[2][lane][0] + s_red[3][lane][0])
                            + (s_red[4][lane][0] + s_red[5][lane][0]) + (s_red[6][lane][0] + s_red[7][lane][0])) * alpha;
            const float d1 = ((s_red[0][lane][1] + s_red[1][lane][1]) + (s_red[2][lane][1] + s_red[3][lane][1])
                            + (s_red[4][lane][1] + s_red[5][lane][1]) + (s_red[6][lane][1] + s_red[7][lane][1])) * alpha;
            const float d2 = ((s_red[0][lane][2] + s_red[1][lane][2]) + (s_red[2][lane][2] + s_red[3][lane][2])
                            + (s_red[4][lane][2] + s_red[5][lane][2]) + (s_red[6][lane][2] + s_red[7][lane][2])) * alpha;
            const float d3 = ((s_red[0][lane][3] + s_red[1][lane][3]) + (s_red[2][lane][3] + s_red[3][lane][3])
                            + (s_red[4][lane][3] + s_red[5][lane][3]) + (s_red[6][lane][3] + s_red[7][lane][3])) * alpha;
            const int r_lo = m0 + (mt << 4) + g;
            const int r_hi = r_lo + 8;
            const int c0 = n0 + (t << 1);
            if (r_lo < B) {
                if (c0 < N) y_f32[(size_t)r_lo * (size_t)N + c0] = d0;
                if (c0 + 1 < N) y_f32[(size_t)r_lo * (size_t)N + c0 + 1] = d1;
            }
            if (r_hi < B) {
                if (c0 < N) y_f32[(size_t)r_hi * (size_t)N + c0] = d2;
                if (c0 + 1 < N) y_f32[(size_t)r_hi * (size_t)N + c0 + 1] = d3;
            }
        }
        if (mt + 1 < m_tiles) {
            __syncthreads();
        }
    }

    pdl_launch_dependents();
}
