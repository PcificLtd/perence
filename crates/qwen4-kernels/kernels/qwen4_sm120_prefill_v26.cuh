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
// V26-2: device-side M-tile plan for the grouped MoE GEMMs (zero host sync).
// ============================================================================
// tile_offsets[e] = sum_{e' < e} ceil(expert_counts[e'] / 32), tile_offsets[256] = total tiles.
// The GEMMs launch gridDim.y = B * 8 / 32 + 256 (an upper bound) and blocks past the total exit.
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 1) void moe_plan_tiles_v26_sm120(
    const int32_t* __restrict__ expert_counts, // [256]
    int32_t* __restrict__ tile_offsets         // [257]
) {
    __shared__ int32_t s_wsum[8];

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int32_t tiles = (expert_counts[tid] + V26_MOE_BM - 1) / V26_MOE_BM;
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
    tile_offsets[tid] = base + incl - tiles;
    if (tid == 255) tile_offsets[256] = base + incl;

    pdl_launch_dependents();
}

// ============================================================================
// V26-3: W4A4 grouped MoE gate_proj + up_proj + SwiGLU on m16n8k64 NVFP4 Tensor Cores.
// ============================================================================
// Block (n_tile, t): expert e = tile owner of t, rows expert_offsets[e] + 32 * m_tile + 0..31 of
// sorted_tok_slot, output cols 64 * n_tile + 0..63 (4 warps x 16 cols). BK = 128 per cp.async
// stage (2 x k64 MMA steps), 2 stages, 16 k-tiles. SMEM rows are padded to 80 B so the 8 quads'
// fragment loads hit 32 distinct banks. Epilogue: silu(g * gs * gate_ts) * (u * gs * up_ts) ->
// BF16 mid_out_bf[ts * 512 + col] (exactly the W4A16 kernel's output, quantized afterwards by
// nvfp4_quantize_rows_v26_sm120 with src_bf16 = mid_out_bf, K = 512, num_rows = B * 8).
// Static SMEM: 28,544 B. Registers: 32 accumulators + 8 A + 6 B/scale words.
// Grid: (8, B * 8 / 32 + 256, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void moe_nvfp4_w4a4_gate_up_swiglu_tc_v26_sm120(
    const uint8_t* __restrict__ gate_u8,         // [256, 512, 1024] e2m1
    const uint8_t* __restrict__ gate_sc,         // [256, 512, 128] ue4m3
    const float* __restrict__ gate_ts,           // [256]
    const uint8_t* __restrict__ up_u8,           // [256, 512, 1024] e2m1
    const uint8_t* __restrict__ up_sc,           // [256, 512, 128] ue4m3
    const float* __restrict__ up_ts,             // [256]
    const int32_t* __restrict__ expert_counts,   // [256]
    const int32_t* __restrict__ expert_offsets,  // [257]
    const int32_t* __restrict__ tile_offsets,    // [257] (moe_plan_tiles_v26_sm120)
    const int32_t* __restrict__ sorted_tok_slot, // [B * 8] tok * 8 + slot
    const uint8_t* __restrict__ act_packed,      // [B, 1024] e2m1
    const uint8_t* __restrict__ act_scales,      // [B, 128] ue4m3
    const float* __restrict__ act_gs,            // [B]
    __nv_bfloat16* __restrict__ mid_out_bf       // [B * 8, 512] bf16
) {
    __shared__ __align__(16) uint8_t s_a[2][V26_MOE_BM][V26_MOE_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_wg[2][64][V26_MOE_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_wu[2][64][V26_MOE_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_sa[2][V26_MOE_BM][8];
    __shared__ __align__(16) uint8_t s_sg[2][64][8];
    __shared__ __align__(16) uint8_t s_su[2][64][8];
    __shared__ int32_t s_ts[V26_MOE_BM];
    __shared__ int32_t s_tok[V26_MOE_BM];
    __shared__ float s_gs[V26_MOE_BM];

    pdl_wait_primary();

    const int t_glob = blockIdx.y;
    if (t_glob >= tile_offsets[256]) return;
    const int e = moe_tile_expert_v26(tile_offsets, t_glob);
    const int m0 = (t_glob - tile_offsets[e]) * V26_MOE_BM;
    const int tile_m = min(V26_MOE_BM, expert_counts[e] - m0);
    const int start = expert_offsets[e] + m0;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int n_blk = blockIdx.x * 64;

    if (tid < V26_MOE_BM) {
        const bool valid = tid < tile_m;
        const int id = valid ? sorted_tok_slot[start + tid] : 0;
        s_ts[tid] = valid ? id : -1;
        s_tok[tid] = id >> 3;
        s_gs[tid] = valid ? act_gs[id >> 3] : 0.0f;
    }
    __syncthreads();

    const size_t w_base = ((size_t)e * 512 + n_blk) * 1024;
    const size_t ws_base = ((size_t)e * 512 + n_blk) * 128;
    const uint64_t policy = v9p_make_evict_first_policy();
    const int a_r = tid >> 2;
    const int a_c = (tid & 3) << 4;

    auto issue_stage = [&](int stage, int kt) {
        v9p_cp_async_ca_16(
            &s_a[stage][a_r][v26_swz64(a_r, a_c)], act_packed + (size_t)s_tok[a_r] * 1024 + kt * 64 + a_c,
            (a_r < tile_m) ? 16u : 0u
        );
        if (tid < V26_MOE_BM) {
            cp_async_8_zfill_v26(
                &s_sa[stage][tid][0], act_scales + (size_t)s_tok[tid] * 128 + kt * 8, (tid < tile_m) ? 8u : 0u
            );
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 128;
            const int r = idx >> 2;
            const int c = (idx & 3) << 4;
            const int cs = v26_swz64(r, c);
            const size_t off = w_base + (size_t)r * 1024 + kt * 64 + c;
            v9p_cp_async_ca_16_evict_first(&s_wg[stage][r][cs], gate_u8 + off, policy);
            v9p_cp_async_ca_16_evict_first(&s_wu[stage][r][cs], up_u8 + off, policy);
        }
        if (tid < 64) {
            cp_async_8_zfill_v26(&s_sg[stage][tid][0], gate_sc + ws_base + (size_t)tid * 128 + kt * 8, 8u);
        } else {
            cp_async_8_zfill_v26(&s_su[stage][tid - 64][0], up_sc + ws_base + (size_t)(tid - 64) * 128 + kt * 8, 8u);
        }
    };

    float acc_g[2][2][4];
    float acc_u[2][2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc_g[mt][nt][i] = 0.0f;
                acc_u[mt][nt][i] = 0.0f;
            }
        }
    }

    constexpr int NUM_K_TILES = 2048 / 128;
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
        for (int kk = 0; kk < 2; ++kk) {
            const int bo = (kk << 5) + (tq << 2);
            uint32_t af[2][4];
            uint32_t sfa[2];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r = mt * 16 + g;
                af[mt][0] = lds_b32_v26(&s_a[cur][r][v26_swz64(r, bo)]);
                af[mt][1] = lds_b32_v26(&s_a[cur][r + 8][v26_swz64(r + 8, bo)]);
                af[mt][2] = lds_b32_v26(&s_a[cur][r][v26_swz64(r, bo + 16)]);
                af[mt][3] = lds_b32_v26(&s_a[cur][r + 8][v26_swz64(r + 8, bo + 16)]);
                sfa[mt] = lds_b32_v26(&s_sa[cur][r + ((tq & 1) << 3)][kk << 2]);
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int n = warp * 16 + nt * 8 + g;
                const int c0 = v26_swz64(n, bo);
                const int c1 = v26_swz64(n, bo + 16);
                const uint32_t g0 = lds_b32_v26(&s_wg[cur][n][c0]);
                const uint32_t g1 = lds_b32_v26(&s_wg[cur][n][c1]);
                const uint32_t sg = lds_b32_v26(&s_sg[cur][n][kk << 2]);
                const uint32_t u0 = lds_b32_v26(&s_wu[cur][n][c0]);
                const uint32_t u1 = lds_b32_v26(&s_wu[cur][n][c1]);
                const uint32_t su = lds_b32_v26(&s_su[cur][n][kk << 2]);
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_nvfp4_m16n8k64_v26(af[mt][0], af[mt][1], af[mt][2], af[mt][3], g0, g1, sfa[mt], sg, acc_g[mt][nt]);
                    mma_nvfp4_m16n8k64_v26(af[mt][0], af[mt][1], af[mt][2], af[mt][3], u0, u1, sfa[mt], su, acc_u[mt][nt]);
                }
            }
        }
        // Stage `cur` is overwritten by the prefetch issued in iteration kt + 1.
        __syncthreads();
    }

    const float gts = gate_ts[e];
    const float uts = up_ts[e];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r_lo = mt * 16 + g;
        const int r_hi = r_lo + 8;
        const int ts_lo = s_ts[r_lo];
        const int ts_hi = s_ts[r_hi];
        const float gg_lo = s_gs[r_lo] * gts;
        const float gu_lo = s_gs[r_lo] * uts;
        const float gg_hi = s_gs[r_hi] * gts;
        const float gu_hi = s_gs[r_hi] * uts;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col = n_blk + warp * 16 + nt * 8 + tq * 2;
            if (ts_lo >= 0) {
                const float y0 = silu_f(acc_g[mt][nt][0] * gg_lo) * (acc_u[mt][nt][0] * gu_lo);
                const float y1 = silu_f(acc_g[mt][nt][1] * gg_lo) * (acc_u[mt][nt][1] * gu_lo);
                *reinterpret_cast<__nv_bfloat162*>(mid_out_bf + (size_t)ts_lo * 512 + col) =
                    __floats2bfloat162_rn(y0, y1);
            }
            if (ts_hi >= 0) {
                const float y2 = silu_f(acc_g[mt][nt][2] * gg_hi) * (acc_u[mt][nt][2] * gu_hi);
                const float y3 = silu_f(acc_g[mt][nt][3] * gg_hi) * (acc_u[mt][nt][3] * gu_hi);
                *reinterpret_cast<__nv_bfloat162*>(mid_out_bf + (size_t)ts_hi * 512 + col) =
                    __floats2bfloat162_rn(y2, y3);
            }
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// V26-4: W4A4 grouped MoE down_proj (K = 512, N = 2048) on m16n8k64 NVFP4 Tensor Cores.
// ============================================================================
// A rows are the NVFP4-quantized SwiGLU rows mid_packed[ts] (indexed by tok * 8 + slot). Epilogue
// multiplies by topk_weights[ts] * mid_gs[ts] * down_ts[e] and stores BF16
// slot_out_bf[ts * 2048 + col], the exact input of `moe_reduce_8slots_shared_sm120`.
// Static SMEM: 15,104 B.
// Grid: (32, B * 8 / 32 + 256, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 6) void moe_nvfp4_w4a4_down_tc_v26_sm120(
    const uint8_t* __restrict__ down_u8,         // [256, 2048, 256] e2m1
    const uint8_t* __restrict__ down_sc,         // [256, 2048, 32] ue4m3
    const float* __restrict__ down_ts,           // [256]
    const int32_t* __restrict__ expert_counts,   // [256]
    const int32_t* __restrict__ expert_offsets,  // [257]
    const int32_t* __restrict__ tile_offsets,    // [257]
    const int32_t* __restrict__ sorted_tok_slot, // [B * 8]
    const float* __restrict__ topk_weights,      // [B * 8]
    const uint8_t* __restrict__ mid_packed,      // [B * 8, 256] e2m1
    const uint8_t* __restrict__ mid_scales,      // [B * 8, 32] ue4m3
    const float* __restrict__ mid_gs,            // [B * 8]
    __nv_bfloat16* __restrict__ slot_out_bf      // [B * 8, 2048] bf16
) {
    __shared__ __align__(16) uint8_t s_a[2][V26_MOE_BM][V26_MOE_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_w[2][64][V26_MOE_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_sa[2][V26_MOE_BM][8];
    __shared__ __align__(16) uint8_t s_sw_all[64][48];
    __shared__ int32_t s_ts[V26_MOE_BM];
    __shared__ float s_rw[V26_MOE_BM];

    pdl_wait_primary();

    const int t_glob = blockIdx.y;
    if (t_glob >= tile_offsets[256]) return;
    const int e = moe_tile_expert_v26(tile_offsets, t_glob);
    const int m0 = (t_glob - tile_offsets[e]) * V26_MOE_BM;
    const int tile_m = min(V26_MOE_BM, expert_counts[e] - m0);
    const int start = expert_offsets[e] + m0;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int n_blk = blockIdx.x * 64;
    const float dts = down_ts[e];

    if (tid < V26_MOE_BM) {
        const bool valid = tid < tile_m;
        const int id = valid ? sorted_tok_slot[start + tid] : 0;
        s_ts[tid] = valid ? id : -1;
        s_rw[tid] = valid ? (topk_weights[id] * mid_gs[id] * dts) : 0.0f;
    }
    __syncthreads();

    const size_t w_base = ((size_t)e * 2048 + n_blk) * 256;
    const size_t ws_base = ((size_t)e * 2048 + n_blk) * 32;
    const uint64_t policy = v9p_make_evict_first_policy();
    const int a_r = tid >> 2;
    const int a_c = (tid & 3) << 4;
    const int a_row = (s_ts[a_r] >= 0) ? s_ts[a_r] : 0;
    const int sa_row = (tid < V26_MOE_BM && s_ts[tid] >= 0) ? s_ts[tid] : 0;

    // Coalesced 1-shot 2,048 B `down_sc` prefetch (16 B/thread, keeps 6 CTAs/SM).
    *reinterpret_cast<uint4*>(&s_sw_all[tid >> 1][(tid & 1) << 4]) =
        ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_sc + ws_base) + tid);

    auto issue_stage = [&](int stage, int kt) {
        v9p_cp_async_ca_16(
            &s_a[stage][a_r][v26_swz64(a_r, a_c)], mid_packed + (size_t)a_row * 256 + kt * 64 + a_c, (a_r < tile_m) ? 16u : 0u
        );
        if (tid < V26_MOE_BM) {
            cp_async_8_zfill_v26(
                &s_sa[stage][tid][0], mid_scales + (size_t)sa_row * 32 + kt * 8, (tid < tile_m) ? 8u : 0u
            );
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 128;
            const int r = idx >> 2;
            const int c = (idx & 3) << 4;
            v9p_cp_async_ca_16_evict_first(
                &s_w[stage][r][v26_swz64(r, c)], down_u8 + w_base + (size_t)r * 256 + kt * 64 + c, policy
            );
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

    constexpr int NUM_K_TILES = 512 / 128;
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
        for (int kk = 0; kk < 2; ++kk) {
            const int bo = (kk << 5) + (tq << 2);
            uint32_t af[2][4];
            uint32_t sfa[2];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r = mt * 16 + g;
                af[mt][0] = lds_b32_v26(&s_a[cur][r][v26_swz64(r, bo)]);
                af[mt][1] = lds_b32_v26(&s_a[cur][r + 8][v26_swz64(r + 8, bo)]);
                af[mt][2] = lds_b32_v26(&s_a[cur][r][v26_swz64(r, bo + 16)]);
                af[mt][3] = lds_b32_v26(&s_a[cur][r + 8][v26_swz64(r + 8, bo + 16)]);
                sfa[mt] = lds_b32_v26(&s_sa[cur][r + ((tq & 1) << 3)][kk << 2]);
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int n = warp * 16 + nt * 8 + g;
                const uint32_t b0 = lds_b32_v26(&s_w[cur][n][v26_swz64(n, bo)]);
                const uint32_t b1 = lds_b32_v26(&s_w[cur][n][v26_swz64(n, bo + 16)]);
                const uint32_t sb = lds_b32_v26(&s_sw_all[n][kt * 8 + (kk << 2)]);
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_nvfp4_m16n8k64_v26(af[mt][0], af[mt][1], af[mt][2], af[mt][3], b0, b1, sfa[mt], sb, acc[mt][nt]);
                }
            }
        }
        if (kt + 1 < NUM_K_TILES) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r_lo = mt * 16 + g;
        const int r_hi = r_lo + 8;
        const int ts_lo = s_ts[r_lo];
        const int ts_hi = s_ts[r_hi];
        const float rw_lo = s_rw[r_lo];
        const float rw_hi = s_rw[r_hi];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col = n_blk + warp * 16 + nt * 8 + tq * 2;
            if (ts_lo >= 0) {
                *reinterpret_cast<__nv_bfloat162*>(slot_out_bf + (size_t)ts_lo * 2048 + col) =
                    __floats2bfloat162_rn(acc[mt][nt][0] * rw_lo, acc[mt][nt][1] * rw_lo);
            }
            if (ts_hi >= 0) {
                *reinterpret_cast<__nv_bfloat162*>(slot_out_bf + (size_t)ts_hi * 2048 + col) =
                    __floats2bfloat162_rn(acc[mt][nt][2] * rw_hi, acc[mt][nt][3] * rw_hi);
            }
        }
    }

    pdl_launch_dependents();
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

// Row b (slot = row_slot[b] or 0, position p = positions[b]): warp h writes the 4 normalized and
// rotated query heads to idx_q_out; the processed key goes to raw_k_buf[slot][p]. The key block
// j = p / 4 is (re)pooled when p closes the block (p % 4 == 3) or row b is the last row of its slot
// in this batch: pooled_k_cache[slot][j] = mean of keys 4j .. p. Warp d (d = 1..3) recomputes
// the in-batch key at p - d from index_qk instead of reading raw_k_buf, so no CTA reads another
// CTA's same-launch output; keys before this batch come from raw_k_buf. Contract: each slot's rows
// are contiguous with consecutive positions (prefill chunk, or verify rows c * K + k).
// Grid: (B, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void qsa_indexer_prep_pool_v26_sm120(
    const float* __restrict__ index_qk,         // [B, 640] (q heads 0..3 x 128, k head 512..640)
    const __nv_bfloat16* __restrict__ q_norm_w, // [128] bf16 (GemmaRMSNorm: 1 + w)
    const __nv_bfloat16* __restrict__ k_norm_w, // [128] bf16 (GemmaRMSNorm: 1 + w)
    const int32_t* __restrict__ positions,      // [B]
    const int32_t* __restrict__ row_slot,       // [B] (nullable -> slot 0)
    float* __restrict__ idx_q_out,              // [B, 4, 128] f32
    float* __restrict__ raw_k_buf,              // [num_slots, max_tokens, 128] f32
    float* __restrict__ pooled_k_cache,         // [num_slots, max_tokens / 4, 128] f32
    int max_tokens,
    float eps,
    int B
) {
    __shared__ float s_k[4][128];
    __shared__ int32_t s_src[4];

    pdl_wait_primary();

    const int b = blockIdx.x;
    if (b < B) {
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int p = positions[b];
        const int slot = (row_slot != nullptr) ? row_slot[b] : 0;

        float x0;
        float x1;
        float x2;
        float x3;
        idx_head_norm_rope_v26(index_qk + (size_t)b * 640 + warp * 128, q_norm_w, p, p, p, eps, lane, x0, x1, x2, x3);
        float* q_dst = idx_q_out + ((size_t)b * 4 + warp) * 128;
        q_dst[lane] = x0;
        q_dst[lane + 32] = x1;
        q_dst[lane + 64] = x2;
        q_dst[lane + 96] = x3;

        const int d = warp;
        const int bd = b - d;
        const bool in_block = d <= (p & 3);
        const bool in_batch = in_block && bd >= 0 && positions[bd] == p - d &&
            ((row_slot != nullptr) ? row_slot[bd] : 0) == slot;
        if (in_batch) {
            idx_head_norm_rope_v26(index_qk + (size_t)bd * 640 + 512, k_norm_w, p - d, p - d, p - d, eps, lane, x0, x1, x2, x3);
            s_k[d][lane] = x0;
            s_k[d][lane + 32] = x1;
            s_k[d][lane + 64] = x2;
            s_k[d][lane + 96] = x3;
        }
        if (lane == 0) s_src[d] = in_batch ? 1 : (in_block ? 0 : -1);
        __syncthreads();

        if (p >= 0 && p < max_tokens) {
            float* k_slot = raw_k_buf + (size_t)slot * max_tokens * 128;
            k_slot[(size_t)p * 128 + tid] = s_k[0][tid];
            const bool next_in_batch = (b + 1 < B) && positions[b + 1] == p + 1 &&
                ((row_slot != nullptr) ? row_slot[b + 1] : 0) == slot;
            if ((p & 3) == 3 || !next_in_batch) {
                float sum = 0.0f;
                #pragma unroll
                for (int dd = 3; dd >= 0; --dd) {
                    const int src = s_src[dd];
                    const float v = (src == 1) ? s_k[dd][tid]
                        : ((src == 0) ? k_slot[(size_t)(p - dd) * 128 + tid] : 0.0f);
                    sum += v;
                }
                const size_t max_blocks = (size_t)((max_tokens + 3) >> 2);
                pooled_k_cache[((size_t)slot * max_blocks + (size_t)(p >> 2)) * 128 + tid] =
                    __fdiv_rn(sum, (float)((p & 3) + 1));
            }
        }
    }

    pdl_launch_dependents();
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

// Query row qi (causal length L = positions[qi] + 1, nb = ceil(L / 4) blocks):
//   L <= 2048: selected_blocks[qi] = 0 .. nb-1 then -1 padding, num_selected = nb.
//   L >  2048: score(blk) = sum_h relu(q_h . pooled_k[blk]) (tail block nb-1 forced to +INFINITY
//   0x7f800000u and non-finite scores clamped to 0.0f so NaN/Inf keys never corrupt radix select),
//   the non-negative FP32 bits are order-preserving u32 keys in score_scratch[blockIdx.x]. Four
//   8-bit MSB-first radix passes find the exact 512th largest key T; the output is every block with
//   key > T plus the lowest-index blocks with key == T, written in ascending block order.
// Grid: (min(B, 2 * num_SMs), 1, 1) grid-striding over rows, Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void qsa_indexer_score_topk_v26_sm120(
    const float* __restrict__ idx_q,          // [B, 4, 128] f32 (qsa_indexer_prep_pool_v26_sm120)
    const float* __restrict__ pooled_k_cache, // [num_slots, max_blocks, 128] f32
    const int32_t* __restrict__ positions,    // [B]
    const int32_t* __restrict__ row_slot,     // [B] (nullable -> slot 0)
    uint32_t* __restrict__ score_scratch,     // [gridDim.x, max_blocks] u32
    int32_t* __restrict__ selected_blocks,    // [B, 512]
    int32_t* __restrict__ num_selected,       // [B]
    int max_blocks,
    int B
) {
    __shared__ __align__(16) float s_q[4][128];
    __shared__ uint32_t s_hist[256];
    __shared__ int32_t s_scan[2][8];
    __shared__ int32_t s_pick[2];

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t* keys = score_scratch + (size_t)blockIdx.x * max_blocks;

    #pragma unroll 1
    for (int qi = blockIdx.x; qi < B; qi += gridDim.x) {
        __syncthreads();
        const int p = positions[qi];
        const int slot = (row_slot != nullptr) ? row_slot[qi] : 0;
        const int seq_len = max(1, min(p + 1, max_blocks * 4));
        const int nb = (seq_len + 3) >> 2;
        int32_t* sel = selected_blocks + (size_t)qi * V26_QSA_SEL;

        if (seq_len <= V26_QSA_DENSE_LEN) {
            for (int j = tid; j < V26_QSA_SEL; j += 256) sel[j] = (j < nb) ? j : -1;
            if (tid == 0) num_selected[qi] = nb;
            continue;
        }

        for (int i = tid; i < 512; i += 256) s_q[i >> 7][i & 127] = idx_q[(size_t)qi * 512 + i];
        __syncthreads();

        const float* pk = pooled_k_cache + (size_t)slot * max_blocks * 128;
        const float4 q0 = *reinterpret_cast<const float4*>(&s_q[0][lane << 2]);
        const float4 q1 = *reinterpret_cast<const float4*>(&s_q[1][lane << 2]);
        const float4 q2 = *reinterpret_cast<const float4*>(&s_q[2][lane << 2]);
        const float4 q3 = *reinterpret_cast<const float4*>(&s_q[3][lane << 2]);
        #pragma unroll 1
        for (int blk = warp; blk < nb; blk += 8) {
            const float4 kv = __ldg(reinterpret_cast<const float4*>(pk + (size_t)blk * 128) + lane);
            float d0 = q0.x * kv.x + q0.y * kv.y + q0.z * kv.z + q0.w * kv.w;
            float d1 = q1.x * kv.x + q1.y * kv.y + q1.z * kv.z + q1.w * kv.w;
            float d2 = q2.x * kv.x + q2.y * kv.y + q2.z * kv.z + q2.w * kv.w;
            float d3 = q3.x * kv.x + q3.y * kv.y + q3.z * kv.z + q3.w * kv.w;
            d0 = warp_reduce_sum_all_sm120(d0);
            d1 = warp_reduce_sum_all_sm120(d1);
            d2 = warp_reduce_sum_all_sm120(d2);
            d3 = warp_reduce_sum_all_sm120(d3);
            if (lane == 0) {
                if (blk == nb - 1) {
                    keys[blk] = 0x7f800000u; // +INFINITY: unconditionally selected over any finite score
                } else {
                    const float raw = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
                    const float score = isfinite(raw) ? raw : 0.0f;
                    keys[blk] = __float_as_uint(score);
                }
            }
        }
        __syncthreads();

        uint32_t prefix = 0u;
        uint32_t mask = 0u;
        int remaining = V26_QSA_SEL;
        #pragma unroll 1
        for (int shift = 24; shift >= 0; shift -= 8) {
            s_hist[tid] = 0u;
            __syncthreads();
            for (int blk = tid; blk < nb; blk += 256) {
                const uint32_t key = keys[blk];
                if ((key & mask) == prefix) atomicAdd(&s_hist[(key >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                int cum = 0;
                int digit = 255;
                for (; digit > 0; --digit) {
                    const int c = (int)s_hist[digit];
                    if (cum + c >= remaining) break;
                    cum += c;
                }
                s_pick[0] = digit;
                s_pick[1] = remaining - cum;
            }
            __syncthreads();
            prefix |= (uint32_t)s_pick[0] << shift;
            mask |= 255u << shift;
            remaining = s_pick[1];
        }

        int run_eq = 0;
        int run_take = 0;
        #pragma unroll 1
        for (int base = 0; base < nb; base += 256) {
            const int blk = base + tid;
            const uint32_t key = (blk < nb) ? keys[blk] : 0u;
            const bool gt = (blk < nb) && key > prefix;
            const bool eq = (blk < nb) && key == prefix;
            int eq_excl;
            int eq_tot;
            block_count_scan_v26(eq, s_scan[0], eq_excl, eq_tot);
            const bool take = gt || (eq && (run_eq + eq_excl) < remaining);
            int tk_excl;
            int tk_tot;
            block_count_scan_v26(take, s_scan[1], tk_excl, tk_tot);
            if (take) sel[run_take + tk_excl] = blk;
            run_eq += eq_tot;
            run_take += tk_tot;
        }
        if (tid == 0) num_selected[qi] = V26_QSA_SEL;
    }

    pdl_launch_dependents();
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

// V26-7: sparse prefill attention over the contiguous FP8 cache (`full_attn_flash_fp8_tc_prefill_d256_sm120`
// layouts and gated output), query b at position start_pos + b.
// Grid: (2, B, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void full_attn_flash_fp8_qsa_sparse_prefill_v26_sm120(
    const float* __restrict__ q_rot,             // [B, 16, 256] f32 (pre-scaled by 1/sqrt(256))
    const float* __restrict__ gate_in,           // [B, 16, 256] f32
    const uint8_t* __restrict__ k_cache_fp8,     // [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,          // [max_seq, 2] f32
    const uint8_t* __restrict__ v_cache_fp8,     // [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,          // [max_seq, 2] f32
    const int32_t* __restrict__ selected_blocks, // [B, 512]
    const int32_t* __restrict__ num_selected,    // [B]
    float* __restrict__ out,                     // [B, 16, 256] f32
    int start_pos,
    int B
) {
    pdl_wait_primary();

    const int kvh = blockIdx.x;
    const int b = blockIdx.y;
    if (kvh < 2 && b < B) {
        const int ns = min(num_selected[b], V26_QSA_SEL);
        qsa_sparse_attn_core_v26(q_rot, gate_in, k_cache_fp8, k_scales, v_cache_fp8, v_scales,
                                 nullptr, 0, selected_blocks + (size_t)b * V26_QSA_SEL, ns, start_pos + b,
                                 (size_t)b, kvh, out, nullptr);
    }

    pdl_launch_dependents();
}

// V26-8: sparse paged attention for multi-slot verify (`full_attn_paged_fp8_verify_tc_v25_sm120`
// page layout and gated output, single pass). Row r = c * K + k at position seq_lens[c] + k.
// Grid: (2, C * K, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void full_attn_paged_fp8_qsa_sparse_verify_v26_sm120(
    const float* __restrict__ q_rot,             // [C * K, 16, 256] f32 (1/sqrt(256)-scaled)
    const float* __restrict__ gate_in,           // [C * K, 16, 256] f32
    const uint8_t* __restrict__ k_pages,         // [num_pages, page_size, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,          // [num_pages, page_size, 2] f32
    const uint8_t* __restrict__ v_pages,         // [num_pages, page_size, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,          // [num_pages, page_size, 2] f32
    const int32_t* __restrict__ page_table,      // [C, max_pages_per_seq]
    const int32_t* __restrict__ seq_lens,        // [C] tokens BEFORE these K
    const int32_t* __restrict__ selected_blocks, // [C * K, 512]
    const int32_t* __restrict__ num_selected,    // [C * K]
    float* __restrict__ out,                     // [C * K, 16, 256] f32
    __half* __restrict__ out_fp16,               // [C * K, 16, 256] fp16 (nullable)
    int max_pages_per_seq,
    int page_shift,
    int C,
    int K
) {
    pdl_wait_primary();

    const int kvh = blockIdx.x;
    const int r = blockIdx.y;
    if (kvh < 2 && K >= 1 && K <= V25_MAX_K && C >= 1 && C <= V25_MAX_SLOTS && r < C * K) {
        const int c = r / K;
        const int k = r - c * K;
        const int ns = min(num_selected[r], V26_QSA_SEL);
        qsa_sparse_attn_core_v26(q_rot, gate_in, k_pages, k_scales, v_pages, v_scales,
                                 page_table + (size_t)c * max_pages_per_seq, page_shift,
                                 selected_blocks + (size_t)r * V26_QSA_SEL, ns, seq_lens[c] + k,
                                 (size_t)r, kvh, out, out_fp16);
    }

    pdl_launch_dependents();
}
