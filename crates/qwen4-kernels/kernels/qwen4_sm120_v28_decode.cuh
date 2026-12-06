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
// Thread e computes tiles_e = ceil(expert_counts[e] / 16); a block-wide exclusive scan gives its
// first tile, and it writes, for j < tiles_e:
//   tile_expert[t] = e, tile_start[t] = expert_offsets[e] + 16 j (row of sorted_tok_slot),
//   tile_len[t] = min(16, expert_counts[e] - 16 j)   (1..16)
// and num_tiles[0] = sum_e tiles_e. The grouped GEMMs launch gridDim.y = max_tiles, an upper
// bound from sum_e ceil(c_e / 16) <= (8B + 15 A) / 16 with A = active experts <= min(256, 8B):
//   max_tiles = (8 * B + 15 * min(256, 8 * B) + 15) / 16
// and CTAs with blockIdx.y >= num_tiles[0] exit at once.
// Static SMEM: 32 B.
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 1) void moe_plan_tiles_m16_v28_sm120(
    const int32_t* __restrict__ expert_counts,  // [256]
    const int32_t* __restrict__ expert_offsets, // [257]
    int32_t* __restrict__ tile_expert,          // [max_tiles]
    int32_t* __restrict__ tile_start,           // [max_tiles]
    int32_t* __restrict__ tile_len,             // [max_tiles]
    int32_t* __restrict__ num_tiles             // [1]
) {
    __shared__ int32_t s_wsum[8];

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int32_t cnt = expert_counts[tid];
    const int32_t tiles = (cnt + V28_MOE_BM - 1) / V28_MOE_BM;
    int32_t incl = tiles;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int32_t up = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d) incl += up;
    }
    if (lane == 31) s_wsum[warp] = incl;
    __syncthreads();
    int32_t base = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) base += (w < warp) ? s_wsum[w] : 0;

    const int32_t first = base + incl - tiles;
    const int32_t row0 = expert_offsets[tid];
    #pragma unroll 1
    for (int32_t j = 0; j < tiles; ++j) {
        tile_expert[first + j] = tid;
        tile_start[first + j] = row0 + j * V28_MOE_BM;
        tile_len[first + j] = min(V28_MOE_BM, cnt - j * V28_MOE_BM);
    }
    if (tid == 255) num_tiles[0] = base + incl;

    pdl_launch_dependents();
}

// ============================================================================
// V28-3: W4A16 grouped MoE gate_proj + up_proj + SwiGLU, 16-row tiles (FP16 Tensor Cores).
// ============================================================================
// CTA (n_blk, t): expert tile_expert[t], rows tile_start[t] .. + tile_len[t] of sorted_tok_slot,
// output columns 64 n_blk .. + 63 (warp w: 16 columns = 2 n8 tiles, one m16 tile). K = 2048 in
// 32 BK = 64 k-tiles, 2 cp.async stages (weights / scales with L2::evict_first, X rows
// >= tile_len zero-filled). Epilogue: silu(gate * gate_ts) * (up * up_ts) in FP32 -> BF16
// mid_out_bf[ts * 512 + col], the exact input of moe_nvfp4_down_w4a16_v28_sm120.
// Static SMEM: 18,048 B. Registers: 16 accumulators + 4 A words.
// Grid: (8, max_tiles, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void moe_nvfp4_gate_up_swiglu_w4a16_v28_sm120(
    const uint8_t* __restrict__ gate_u8,         // [256, 512, 1024] e2m1
    const uint8_t* __restrict__ gate_sc,         // [256, 512, 128] ue4m3
    const float* __restrict__ gate_ts,           // [256]
    const uint8_t* __restrict__ up_u8,           // [256, 512, 1024] e2m1
    const uint8_t* __restrict__ up_sc,           // [256, 512, 128] ue4m3
    const float* __restrict__ up_ts,             // [256]
    const int32_t* __restrict__ tile_expert,     // [max_tiles] (moe_plan_tiles_m16_v28_sm120)
    const int32_t* __restrict__ tile_start,      // [max_tiles]
    const int32_t* __restrict__ tile_len,        // [max_tiles]
    const int32_t* __restrict__ num_tiles,       // [1]
    const int32_t* __restrict__ sorted_tok_slot, // [B * 8] tok * 8 + slot
    const __half* __restrict__ X_fp16,           // [B, 2048] f16
    __nv_bfloat16* __restrict__ mid_out_bf       // [B * 8, 512] bf16
) {
    __shared__ __align__(16) __half s_x[2][V28_MOE_BM][V28_X_LD];
    __shared__ __align__(16) uint8_t s_wg[2][64][V28_W_LD];
    __shared__ __align__(16) uint8_t s_wu[2][64][V28_W_LD];
    __shared__ __align__(16) uint8_t s_sg[2][64][4];
    __shared__ __align__(16) uint8_t s_su[2][64][4];
    __shared__ int32_t s_ts[V28_MOE_BM];
    __shared__ int32_t s_tok[V28_MOE_BM];

    pdl_wait_primary();

    const int t = blockIdx.y;
    if (t >= num_tiles[0]) return;
    const int e = tile_expert[t];
    const int start = tile_start[t];
    const int tile_m = tile_len[t];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int n_blk = blockIdx.x * 64;

    if (tid < V28_MOE_BM) {
        const bool valid = tid < tile_m;
        const int id = valid ? sorted_tok_slot[start + tid] : 0;
        s_ts[tid] = valid ? id : -1;
        s_tok[tid] = id >> 3;
    }
    __syncthreads();

    const float gts = gate_ts[e];
    const float uts = up_ts[e];
    const uint64_t policy = v9p_make_evict_first_policy();

    // X: 16 rows x 64 halves = 128 x 16 B; gate / up: 64 rows x 32 B = 128 x 16 B each (one
    // cp.async per thread per operand); scales: threads 0..63 gate, 64..127 up (4 B per row).
    const int x_r = tid >> 3;
    const int x_c = (tid & 7) << 3;
    const uint32_t x_bytes = (x_r < tile_m) ? 16u : 0u;
    const __half* x_src = X_fp16 + (size_t)s_tok[x_r] * 2048 + x_c;
    const int w_r = tid >> 1;
    const int w_c = (tid & 1) << 4;
    const size_t w_off = ((size_t)e * 512 + n_blk + w_r) * 1024 + w_c;
    const int sc_r = tid & 63;
    const size_t sc_off = ((size_t)e * 512 + n_blk + sc_r) * 128;

    auto issue_stage = [&](int stage, int kt) {
        v9p_cp_async_ca_16(&s_x[stage][x_r][x_c], x_src + kt * 64, x_bytes);
        v9p_cp_async_ca_16_evict_first(&s_wg[stage][w_r][w_c], gate_u8 + w_off + kt * 32, policy);
        v9p_cp_async_ca_16_evict_first(&s_wu[stage][w_r][w_c], up_u8 + w_off + kt * 32, policy);
        if (tid < 64) {
            v9p_cp_async_ca_4_evict_first(&s_sg[stage][sc_r][0], gate_sc + sc_off + kt * 4, policy);
        } else {
            v9p_cp_async_ca_4_evict_first(&s_su[stage][sc_r][0], up_sc + sc_off + kt * 4, policy);
        }
    };

    float acc_g[2][4];
    float acc_u[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc_g[nt][i] = 0.0f;
            acc_u[nt][i] = 0.0f;
        }
    }

    constexpr int NUM_K_TILES = 2048 / 64;
    issue_stage(0, 0);
    v9p_cp_async_commit();

    #pragma unroll 1
    for (int kt = 0; kt < NUM_K_TILES; ++kt) {
        const int cur = kt & 1;
        if (kt + 1 < NUM_K_TILES) {
            issue_stage(cur ^ 1, kt + 1);
            v9p_cp_async_commit();
            v9p_cp_async_wait<1>();
        } else {
            v9p_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int k_off = (kb << 4) + 2 * tq;
            const int b_off = (kb << 3) + tq;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][g][k_off]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][g + 8][k_off]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][g][k_off + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][g + 8][k_off + 8]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int nr = warp * 16 + nt * 8 + g;
                const __half sg = v9p_fp8_to_half(s_sg[cur][nr][kb]);
                const __half su = v9p_fp8_to_half(s_su[cur][nr][kb]);
                const __half2 sg2(sg, sg);
                const __half2 su2(su, su);
                const uint32_t g0 = fp4x2_scaled_h2_v28(s_wg[cur][nr][b_off], sg2);
                const uint32_t g1 = fp4x2_scaled_h2_v28(s_wg[cur][nr][b_off + 4], sg2);
                const uint32_t u0 = fp4x2_scaled_h2_v28(s_wu[cur][nr][b_off], su2);
                const uint32_t u1 = fp4x2_scaled_h2_v28(s_wu[cur][nr][b_off + 4], su2);
                v9p_mma_m16n8k16_f16(a0, a1, a2, a3, g0, g1, acc_g[nt][0], acc_g[nt][1], acc_g[nt][2], acc_g[nt][3]);
                v9p_mma_m16n8k16_f16(a0, a1, a2, a3, u0, u1, acc_u[nt][0], acc_u[nt][1], acc_u[nt][2], acc_u[nt][3]);
            }
        }
        // Stage `cur` is overwritten by the prefetch issued in iteration kt + 1.
        __syncthreads();
    }

    const int ts_lo = s_ts[g];
    const int ts_hi = s_ts[g + 8];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col0 = n_blk + warp * 16 + nt * 8 + 2 * tq;
        if (ts_lo >= 0) {
            const float y0 = silu_f(acc_g[nt][0] * gts) * (acc_u[nt][0] * uts);
            const float y1 = silu_f(acc_g[nt][1] * gts) * (acc_u[nt][1] * uts);
            *reinterpret_cast<__nv_bfloat162*>(mid_out_bf + (size_t)ts_lo * 512 + col0) =
                __floats2bfloat162_rn(y0, y1);
        }
        if (ts_hi >= 0) {
            const float y2 = silu_f(acc_g[nt][2] * gts) * (acc_u[nt][2] * uts);
            const float y3 = silu_f(acc_g[nt][3] * gts) * (acc_u[nt][3] * uts);
            *reinterpret_cast<__nv_bfloat162*>(mid_out_bf + (size_t)ts_hi * 512 + col0) =
                __floats2bfloat162_rn(y2, y3);
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// V28-4: W4A16 grouped MoE down_proj, 16-row tiles (BF16 Tensor Cores, zero atomics).
// ============================================================================
// CTA (n_blk, t): expert tile_expert[t], rows tile_start[t] .. + tile_len[t] of sorted_tok_slot,
// output columns 64 n_blk .. + 63 of 2048. BF16 mid_in_bf (SwiGLU outputs may exceed 65,504) x
// BF16 dequantized NVFP4 down weights on m16n8k16 BF16 MMA, K = 512 in 8 BK = 64 k-tiles, 2
// cp.async stages. Epilogue: acc * topk_weights[ts] * down_ts[e] -> BF16
// slot_out_bf[ts * 2048 + col], the exact input of moe_reduce_8slots_shared_sm120.
// Static SMEM: 11,392 B. Registers: 8 accumulators + 4 A words.
// Grid: (32, max_tiles, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void moe_nvfp4_down_w4a16_v28_sm120(
    const uint8_t* __restrict__ down_u8,         // [256, 2048, 256] e2m1
    const uint8_t* __restrict__ down_sc,         // [256, 2048, 32] ue4m3
    const float* __restrict__ down_ts,           // [256]
    const int32_t* __restrict__ tile_expert,     // [max_tiles] (moe_plan_tiles_m16_v28_sm120)
    const int32_t* __restrict__ tile_start,      // [max_tiles]
    const int32_t* __restrict__ tile_len,        // [max_tiles]
    const int32_t* __restrict__ num_tiles,       // [1]
    const int32_t* __restrict__ sorted_tok_slot, // [B * 8] tok * 8 + slot
    const float* __restrict__ topk_weights,      // [B * 8]
    const __nv_bfloat16* __restrict__ mid_in_bf, // [B * 8, 512] bf16
    __nv_bfloat16* __restrict__ slot_out_bf      // [B * 8, 2048] bf16
) {
    __shared__ __align__(16) __nv_bfloat16 s_mid[2][V28_MOE_BM][V28_X_LD];
    __shared__ __align__(16) uint8_t s_w[2][64][V28_W_LD];
    __shared__ __align__(16) uint8_t s_wsc[2][64][4];
    __shared__ int32_t s_ts[V28_MOE_BM];
    __shared__ float s_rw[V28_MOE_BM];

    pdl_wait_primary();

    const int t = blockIdx.y;
    if (t >= num_tiles[0]) return;
    const int e = tile_expert[t];
    const int start = tile_start[t];
    const int tile_m = tile_len[t];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int n_blk = blockIdx.x * 64;
    const float dts = down_ts[e];

    if (tid < V28_MOE_BM) {
        const bool valid = tid < tile_m;
        const int id = valid ? sorted_tok_slot[start + tid] : 0;
        s_ts[tid] = valid ? id : -1;
        s_rw[tid] = valid ? (topk_weights[id] * dts) : 0.0f;
    }
    __syncthreads();

    const uint64_t policy = v9p_make_evict_first_policy();

    // mid: 16 rows x 64 bf16 = 128 x 16 B; down: 64 rows x 32 B = 128 x 16 B (one cp.async per
    // thread each); scales: threads 0..63, 4 B per row.
    const int x_r = tid >> 3;
    const int x_c = (tid & 7) << 3;
    const uint32_t x_bytes = (x_r < tile_m) ? 16u : 0u;
    const __nv_bfloat16* x_src = mid_in_bf + (size_t)max(s_ts[x_r], 0) * 512 + x_c;
    const int w_r = tid >> 1;
    const int w_c = (tid & 1) << 4;
    const size_t w_off = ((size_t)e * 2048 + n_blk + w_r) * 256 + w_c;
    const size_t sc_off = ((size_t)e * 2048 + n_blk + (tid & 63)) * 32;

    auto issue_stage = [&](int stage, int kt) {
        v9p_cp_async_ca_16(&s_mid[stage][x_r][x_c], x_src + kt * 64, x_bytes);
        v9p_cp_async_ca_16_evict_first(&s_w[stage][w_r][w_c], down_u8 + w_off + kt * 32, policy);
        if (tid < 64) {
            v9p_cp_async_ca_4_evict_first(&s_wsc[stage][tid][0], down_sc + sc_off + kt * 4, policy);
        }
    };

    float acc[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
    }

    constexpr int NUM_K_TILES = 512 / 64;
    issue_stage(0, 0);
    v9p_cp_async_commit();

    #pragma unroll 1
    for (int kt = 0; kt < NUM_K_TILES; ++kt) {
        const int cur = kt & 1;
        if (kt + 1 < NUM_K_TILES) {
            issue_stage(cur ^ 1, kt + 1);
            v9p_cp_async_commit();
            v9p_cp_async_wait<1>();
        } else {
            v9p_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int k_off = (kb << 4) + 2 * tq;
            const int b_off = (kb << 3) + tq;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][g][k_off]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][g + 8][k_off]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][g][k_off + 8]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][g + 8][k_off + 8]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int nr = warp * 16 + nt * 8 + g;
                const __nv_bfloat162 sc = ue4m3_to_bf16x2_v28(s_wsc[cur][nr][kb]);
                const uint32_t b0 = fp4x2_scaled_bf16x2_v28(s_w[cur][nr][b_off], sc);
                const uint32_t b1 = fp4x2_scaled_bf16x2_v28(s_w[cur][nr][b_off + 4], sc);
                v9p_mma_m16n8k16_bf16(a0, a1, a2, a3, b0, b1, acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
            }
        }
        // Stage `cur` is overwritten by the prefetch issued in iteration kt + 1.
        __syncthreads();
    }

    const int ts_lo = s_ts[g];
    const int ts_hi = s_ts[g + 8];
    const float rw_lo = s_rw[g];
    const float rw_hi = s_rw[g + 8];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col0 = n_blk + warp * 16 + nt * 8 + 2 * tq;
        if (ts_lo >= 0) {
            *reinterpret_cast<__nv_bfloat162*>(slot_out_bf + (size_t)ts_lo * 2048 + col0) =
                __floats2bfloat162_rn(acc[nt][0] * rw_lo, acc[nt][1] * rw_lo);
        }
        if (ts_hi >= 0) {
            *reinterpret_cast<__nv_bfloat162*>(slot_out_bf + (size_t)ts_hi * 2048 + col0) =
                __floats2bfloat162_rn(acc[nt][2] * rw_hi, acc[nt][3] * rw_hi);
        }
    }

    pdl_launch_dependents();
}
