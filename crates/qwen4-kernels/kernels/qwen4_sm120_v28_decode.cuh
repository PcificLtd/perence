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
// V28-2: device-side 16-row MoE tile plan (zero host sync).
// ============================================================================

// ============================================================================
// V28-3: W4A16 grouped MoE gate_proj + up_proj + SwiGLU, 16-row tiles (FP16 Tensor Cores).
// ============================================================================

// ============================================================================
// V28-4: W4A16 grouped MoE down_proj, 16-row tiles (BF16 Tensor Cores, zero atomics).
// ============================================================================
