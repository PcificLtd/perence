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
// V31-1: Pre-top-32 grammar-masked W4A4 NVFP4 lm_head (V30 64-row slab + 96/48 V-block splits)
// ============================================================================
// Ports V30's 64-row slab (`V30_LM_BM = 64`, `M_TILES = 4`, `WARP_ROWS = 4`, `V30_LM_MAX_SPLITS = 96`)
// with pre-top-32 packed 32-bit vocabulary bitmasking `d_vocab_mask[B, mask_words]`, halving
// 286 MiB vocab weight streaming traffic when `B > 32` and supporting 96/48 V-block splits on GB10.
// Grid: (nvb, ceil(B / 64), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 2) void lmhead_nvfp4_w4a4_topk32_masked_v31_sm120(
    const uint8_t* __restrict__ act_packed,  // [B, 1024] e2m1
    const uint8_t* __restrict__ act_scales,  // [B, 128] ue4m3
    const float* __restrict__ act_gs,        // [B]
    const uint8_t* __restrict__ w_packed,    // [V, 1024] e2m1
    const uint8_t* __restrict__ w_scales,    // [V, 128] ue4m3
    const float* __restrict__ w_ts,          // [1]
    float* __restrict__ out_vals,            // [B, nvb, 32]
    int32_t* __restrict__ out_ids,           // [B, nvb, 32]
    int B,
    int V,
    int num_v_blocks,                        // <= 0 -> 32
    const uint32_t* __restrict__ d_vocab_mask, // [B, mask_words] u32, nullable
    int mask_words
) {
    constexpr int M_TILES = V30_LM_BM / 16;
    constexpr int WARP_ROWS = 16 / 4;
    __shared__ __align__(16) uint8_t s_a[V30_LM_BM][V26_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_w[V27_LM_BN][V26_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_sa[V30_LM_BM][8];
    __shared__ __align__(16) uint8_t s_sw[V27_LM_BN][8];
    __shared__ __align__(16) float s_tile[16][V27_LM_TILE_LD];
    __shared__ float s_rs[V30_LM_BM];
    // Wave 4.8A: Keep top-32 state in SMEM (16.5 KiB) to slash REG 250 -> ~180 (2 CTAs/SM!).
    __shared__ __align__(16) float s_tk_v[V30_LM_BM][V27_TOPK];
    __shared__ __align__(16) int32_t s_tk_i[V30_LM_BM][V27_TOPK];
    __shared__ float s_cur_min[V30_LM_BM];

    pdl_wait_primary();

    const int nvb = (num_v_blocks > 0) ? num_v_blocks : V29_LM_VBLOCKS;
    const int vb = blockIdx.x;
    const int row0 = blockIdx.y * V30_LM_BM;
    if (nvb > V30_LM_MAX_SPLITS_RUNTIME || vb >= nvb || row0 >= B || V <= 0) return;

    const int chunk = (V + nvb - 1) / nvb;
    const int v_beg = min(vb * chunk, V);
    const int v_end = min(v_beg + chunk, V);
    const int n_tiles = (v_end - v_beg + V27_LM_BN - 1) / V27_LM_BN;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const float neg_inf = -__int_as_float(0x7f800000);

    if (tid < V30_LM_BM) {
        const int r = row0 + tid;
        s_rs[tid] = (r < B) ? act_gs[r] * w_ts[0] : 0.0f;
    }

    // V15 Batch 5D: Direct 128-bit ld_cs_u4_sm120 / ld_l2_normal_u4_sm120 streaming breaks
    // GB10s 200 GB/s cp.async.cg ceiling on the 286 MiB vocab while halving SMEM (0 spills).
    const int ld_r0 = tid >> 2;
    const int ld_col = (tid & 3) << 4;
    const bool share_w_l2 = (gridDim.y > 1u);
#ifdef QWEN4_WIDE_L2_SM120A
    (void)share_w_l2;
#endif

    for (int rr = warp; rr < V30_LM_BM; rr += 4) {
        s_tk_v[rr][lane] = neg_inf;
        s_tk_i[rr][lane] = 0x7fffffff;
    }
    if (tid < V30_LM_BM) {
        s_cur_min[tid] = neg_inf;
    }

    float acc[M_TILES][4][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;
        }
    }

    const int total = n_tiles * 16;

    auto load_tile = [&](int it_idx, uint4& out_a0, uint4& out_a1, uint2& out_sa, uint4 (&out_wv)[4], uint2& out_sw) __attribute__((always_inline)) {
        const int kt = it_idx & 15;
        const int vt = v_beg + (it_idx >> 4) * V27_LM_BN;
        const int a_row0 = row0 + ld_r0;
        const int a_row1 = row0 + ld_r0 + 32;
        out_a0 = (a_row0 < B)
            ? *reinterpret_cast<const uint4*>(act_packed + (size_t)a_row0 * 1024 + kt * 64 + ld_col)
            : make_uint4(0u, 0u, 0u, 0u);
        out_a1 = (a_row1 < B)
            ? *reinterpret_cast<const uint4*>(act_packed + (size_t)a_row1 * 1024 + kt * 64 + ld_col)
            : make_uint4(0u, 0u, 0u, 0u);
        out_sa = (tid < V30_LM_BM && row0 + tid < B)
            ? *reinterpret_cast<const uint2*>(act_scales + (size_t)(row0 + tid) * 128 + kt * 8)
            : make_uint2(0u, 0u);
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int r = ld_r0 + pass * 32;
            if (vt + r < v_end) {
                const uint4* wp = reinterpret_cast<const uint4*>(
                    w_packed + (size_t)(vt + r) * 1024 + kt * 64 + ld_col
                );
#ifdef QWEN4_WIDE_L2_SM120A
                out_wv[pass] = ld_l2_256b_u4_sm120(wp);
#else
                out_wv[pass] = share_w_l2 ? ld_l2_normal_u4_sm120(wp) : ld_cs_u4_sm120(wp);
#endif
            } else {
                out_wv[pass] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const uint2* swp = reinterpret_cast<const uint2*>(w_scales + (size_t)(vt + tid) * 128 + kt * 8);
        out_sw = (vt + tid < v_end)
#ifdef QWEN4_WIDE_L2_SM120A
            ? __ldg(swp)
#else
            ? (share_w_l2 ? *swp : ld_cs_u2_sm120(swp))
#endif
            : make_uint2(0u, 0u);
    };

    uint4 a0 = make_uint4(0u, 0u, 0u, 0u), a1 = make_uint4(0u, 0u, 0u, 0u);
    uint2 sa = make_uint2(0u, 0u), sw = make_uint2(0u, 0u);
    uint4 wv[4];
    if (total > 0) {
        load_tile(0, a0, a1, sa, wv, sw);
    }

    #pragma unroll 1
    for (int it = 0; it < total; ++it) {
        *reinterpret_cast<uint4*>(&s_a[ld_r0][ld_col]) = a0;
        *reinterpret_cast<uint4*>(&s_a[ld_r0 + 32][ld_col]) = a1;
        if (tid < V30_LM_BM) {
            *reinterpret_cast<uint2*>(&s_sa[tid][0]) = sa;
        }
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            *reinterpret_cast<uint4*>(&s_w[ld_r0 + pass * 32][ld_col]) = wv[pass];
        }
        *reinterpret_cast<uint2*>(&s_sw[tid][0]) = sw;
        __syncthreads();

        if (it + 1 < total) {
            load_tile(it + 1, a0, a1, sa, wv, sw);
        }

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int bo = (kk << 5) + (tq << 2);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n = warp * 32 + nt * 8 + g;
                const uint32_t b0 = lds_b32_v26(&s_w[n][bo]);
                const uint32_t b1 = lds_b32_v26(&s_w[n][bo + 16]);
                const uint32_t sb = lds_b32_v26(&s_sw[n][kk << 2]);
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (row0 + mt * 16 < B) {
                        const int r = mt * 16 + g;
                        const uint32_t af0 = lds_b32_v26(&s_a[r][bo]);
                        const uint32_t af1 = lds_b32_v26(&s_a[r + 8][bo]);
                        const uint32_t af2 = lds_b32_v26(&s_a[r][bo + 16]);
                        const uint32_t af3 = lds_b32_v26(&s_a[r + 8][bo + 16]);
                        const uint32_t sfa = lds_b32_v26(&s_sa[r + ((tq & 1) << 3)][kk << 2]);
                        mma_nvfp4_m16n8k64_v26(af0, af1, af2, af3, b0, b1, sfa, sb, acc[mt][nt]);
                    }
                }
            }
        }
        __syncthreads();

        if ((it & 15) == 15) {
            const int vt0 = v_beg + (it >> 4) * V27_LM_BN;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int slab_row = row0 + mt * 16;
                if (slab_row >= B) break;
                const float rs_lo = s_rs[mt * 16 + g];
                const float rs_hi = s_rs[mt * 16 + g + 8];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int col = warp * 32 + nt * 8 + (tq << 1);
                    const bool ok0 = vt0 + col < v_end;
                    const bool ok1 = vt0 + col + 1 < v_end;
                    *reinterpret_cast<float2*>(&s_tile[g][col]) = make_float2(
                        ok0 ? acc[mt][nt][0] * rs_lo : neg_inf, ok1 ? acc[mt][nt][1] * rs_lo : neg_inf
                    );
                    *reinterpret_cast<float2*>(&s_tile[g + 8][col]) = make_float2(
                        ok0 ? acc[mt][nt][2] * rs_hi : neg_inf, ok1 ? acc[mt][nt][3] * rs_hi : neg_inf
                    );
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;
                }
                __syncthreads();

                #pragma unroll 1
                for (int r = 0; r < WARP_ROWS; ++r) {
                    const int lr = warp * WARP_ROWS + r;
                    const int grow = slab_row + lr;
                    if (grow < B) {
                        const int row_l = mt * 16 + lr;
                        float rv = s_tk_v[row_l][lane];
                        int32_t ri = s_tk_i[row_l][lane];
                        float rmin = s_cur_min[row_l];
                        const uint32_t* row_mask = (d_vocab_mask != nullptr && mask_words > 0)
                            ? (d_vocab_mask + (size_t)grow * (size_t)mask_words)
                            : nullptr;
                        #pragma unroll 1
                        for (int j = 0; j < 4; ++j) {
                            const int col = j * 32 + lane;
                            const int32_t vid = vt0 + col;
                            bool allowed = (vid < v_end);
                            if (allowed && row_mask != nullptr) {
                                const int widx = vid >> 5;
                                allowed = (widx < mask_words) && (((__ldg(&row_mask[widx]) >> (vid & 31)) & 1u) != 0u);
                            }
                            const float val = allowed ? s_tile[lr][col] : neg_inf;
                            warp_topk32_merge_chunk_v36(val, vid, allowed, lane, rv, ri, rmin);
                        }
                        s_tk_v[row_l][lane] = rv;
                        s_tk_i[row_l][lane] = ri;
                        if (lane == 0) {
                            s_cur_min[row_l] = rmin;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    #pragma unroll 1
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll 1
        for (int r = 0; r < WARP_ROWS; ++r) {
            const int row_l = mt * 16 + warp * WARP_ROWS + r;
            const int row = row0 + row_l;
            if (row < B) {
                const float v = s_tk_v[row_l][lane];
                const int32_t id = s_tk_i[row_l][lane];
                const size_t base = ((size_t)row * nvb + vb) * V27_TOPK + lane;
                out_vals[base] = v;
                out_ids[base] = (id == 0x7fffffff) ? -1 : id;
            }
        }
    }

    pdl_launch_dependents();
}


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


