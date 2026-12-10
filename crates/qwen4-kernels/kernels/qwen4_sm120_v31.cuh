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
// V31-2: In-place [B, V] FP32 logits vocabulary bitmask
// ============================================================================
// Grid: (ceil(V / 256), B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void apply_vocab_bitmask_f32_v31_sm120(
    float* __restrict__ logits,                // [B, V]
    const uint32_t* __restrict__ d_vocab_mask, // [B, mask_words]
    int B,
    int V,
    int mask_words
) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (row >= B || col >= V || d_vocab_mask == nullptr) return;
    const int widx = col >> 5;
    const bool ok = (widx < mask_words)
        && (((__ldg(&d_vocab_mask[(size_t)row * mask_words + widx]) >> (col & 31)) & 1u) != 0u);
    if (!ok) {
        logits[(size_t)row * V + col] = -__int_as_float(0x7f800000);
    }
}

// ============================================================================
// V31-3: 64-row-tile W4A4 prefill MoE tile planner + gate_up + down (256 threads, 8 warps)
// ============================================================================
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 1) void moe_plan_tiles_m64_v31_sm120(
    const int32_t* __restrict__ expert_counts, // [256]
    int32_t* __restrict__ tile_offsets         // [257]
) {
    __shared__ int32_t s_wsum[8];
    pdl_wait_primary();
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int32_t cnt = expert_counts[tid];
    const int32_t tiles = (cnt + V31_MOE_BM - 1) / V31_MOE_BM;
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
    const int32_t total = base + incl;
    tile_offsets[tid] = total - tiles;
    if (tid == 255) tile_offsets[256] = total;
    pdl_launch_dependents();
}

// 64-row-tile W4A4 routed MoE gate_proj + up_proj + SwiGLU:
// 256 threads = 8 warps (2 M-groups of 32 rows x 4 N-warps of 16 cols), so each warp keeps the
// exact same 32 accumulators as V26 (zero register spills) while halving routed-expert weight loads.
// Static SMEM: 34,560 B (2 CTAs/SM).
// Grid: (8, B * 8 / 64 + 256, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void moe_nvfp4_w4a4_gate_up_swiglu_m64_v31_sm120(
    const uint8_t* __restrict__ gate_u8,         // [256, 512, 1024] e2m1
    const uint8_t* __restrict__ gate_sc,         // [256, 512, 128] ue4m3
    const float* __restrict__ gate_ts,           // [256]
    const uint8_t* __restrict__ up_u8,           // [256, 512, 1024] e2m1
    const uint8_t* __restrict__ up_sc,           // [256, 512, 128] ue4m3
    const float* __restrict__ up_ts,             // [256]
    const int32_t* __restrict__ expert_counts,   // [256]
    const int32_t* __restrict__ expert_offsets,  // [257]
    const int32_t* __restrict__ tile_offsets,    // [257] (moe_plan_tiles_m64_v31_sm120)
    const int32_t* __restrict__ sorted_tok_slot, // [B * 8] tok * 8 + slot
    const uint8_t* __restrict__ act_packed,      // [B, 1024] e2m1
    const uint8_t* __restrict__ act_scales,      // [B, 128] ue4m3
    const float* __restrict__ act_gs,            // [B]
    __nv_bfloat16* __restrict__ mid_out_bf       // [B * 8, 512] bf16
) {
    __shared__ __align__(16) uint8_t s_a[2][V31_MOE_BM][V26_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_wg[2][64][V26_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_wu[2][64][V26_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_sa[2][V31_MOE_BM][8];
    __shared__ __align__(16) uint8_t s_sg[2][64][8];
    __shared__ __align__(16) uint8_t s_su[2][64][8];
    __shared__ int32_t s_ts[V31_MOE_BM];
    __shared__ int32_t s_tok[V31_MOE_BM];
    __shared__ float s_gs[V31_MOE_BM];

    pdl_wait_primary();

    const int t_glob = blockIdx.y;
    if (t_glob >= tile_offsets[256]) return;
    const int e = moe_tile_expert_v26(tile_offsets, t_glob);
    const int m0 = (t_glob - tile_offsets[e]) * V31_MOE_BM;
    const int tile_m = min(V31_MOE_BM, expert_counts[e] - m0);
    const int start = expert_offsets[e] + m0;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int m_grp = warp >> 2;  // 0: rows 0..31, 1: rows 32..63
    const int n_grp = warp & 3;   // 0..3: 16 output columns each
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int n_blk = blockIdx.x * 64;

    if (tid < V31_MOE_BM) {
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
    // 256 threads = 64 rows x 4 (16-byte chunks) = 1 cp.async per thread per operand!
    const int rw = tid >> 2;
    const int cw = (tid & 3) << 4;

    auto issue_stage = [&](int stage, int kt) {
        v9p_cp_async_ca_16(
            &s_a[stage][rw][cw], act_packed + (size_t)s_tok[rw] * 1024 + kt * 64 + cw,
            (rw < tile_m) ? 16u : 0u
        );
        const size_t woff = w_base + (size_t)rw * 1024 + kt * 64 + cw;
        v9p_cp_async_ca_16_evict_first(&s_wg[stage][rw][cw], gate_u8 + woff, policy);
        v9p_cp_async_ca_16_evict_first(&s_wu[stage][rw][cw], up_u8 + woff, policy);
        if (tid < 64) {
            cp_async_8_zfill_v26(
                &s_sa[stage][tid][0], act_scales + (size_t)s_tok[tid] * 128 + kt * 8, (tid < tile_m) ? 8u : 0u
            );
        } else if (tid < 128) {
            const int sr = tid - 64;
            cp_async_8_zfill_v26(&s_sg[stage][sr][0], gate_sc + ws_base + (size_t)sr * 128 + kt * 8, 8u);
        } else if (tid < 192) {
            const int sr = tid - 128;
            cp_async_8_zfill_v26(&s_su[stage][sr][0], up_sc + ws_base + (size_t)sr * 128 + kt * 8, 8u);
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
                const int r = m_grp * 32 + mt * 16 + g;
                af[mt][0] = lds_b32_v26(&s_a[cur][r][bo]);
                af[mt][1] = lds_b32_v26(&s_a[cur][r + 8][bo]);
                af[mt][2] = lds_b32_v26(&s_a[cur][r][bo + 16]);
                af[mt][3] = lds_b32_v26(&s_a[cur][r + 8][bo + 16]);
                sfa[mt] = lds_b32_v26(&s_sa[cur][r + ((tq & 1) << 3)][kk << 2]);
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int n = n_grp * 16 + nt * 8 + g;
                const uint32_t bg0 = lds_b32_v26(&s_wg[cur][n][bo]);
                const uint32_t bg1 = lds_b32_v26(&s_wg[cur][n][bo + 16]);
                const uint32_t sbg = lds_b32_v26(&s_sg[cur][n][kk << 2]);
                const uint32_t bu0 = lds_b32_v26(&s_wu[cur][n][bo]);
                const uint32_t bu1 = lds_b32_v26(&s_wu[cur][n][bo + 16]);
                const uint32_t sbu = lds_b32_v26(&s_su[cur][n][kk << 2]);
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_nvfp4_m16n8k64_v26(af[mt][0], af[mt][1], af[mt][2], af[mt][3], bg0, bg1, sfa[mt], sbg, acc_g[mt][nt]);
                    mma_nvfp4_m16n8k64_v26(af[mt][0], af[mt][1], af[mt][2], af[mt][3], bu0, bu1, sfa[mt], sbu, acc_u[mt][nt]);
                }
            }
        }
        __syncthreads();
    }

    const float gts = gate_ts[e];
    const float uts = up_ts[e];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r_lo = m_grp * 32 + mt * 16 + g;
        const int r_hi = r_lo + 8;
        const int ts_lo = s_ts[r_lo];
        const int ts_hi = s_ts[r_hi];
        const float gs_lo = s_gs[r_lo];
        const float gs_hi = s_gs[r_hi];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col0 = n_blk + n_grp * 16 + nt * 8 + (tq << 1);
            if (ts_lo >= 0) {
                const float v0 = silu_f(acc_g[mt][nt][0] * gs_lo * gts) * (acc_u[mt][nt][0] * gs_lo * uts);
                const float v1 = silu_f(acc_g[mt][nt][1] * gs_lo * gts) * (acc_u[mt][nt][1] * gs_lo * uts);
                *reinterpret_cast<__nv_bfloat162*>(mid_out_bf + (size_t)ts_lo * 512 + col0) = __floats2bfloat162_rn(v0, v1);
            }
            if (ts_hi >= 0) {
                const float v2 = silu_f(acc_g[mt][nt][2] * gs_hi * gts) * (acc_u[mt][nt][2] * gs_hi * uts);
                const float v3 = silu_f(acc_g[mt][nt][3] * gs_hi * gts) * (acc_u[mt][nt][3] * gs_hi * uts);
                *reinterpret_cast<__nv_bfloat162*>(mid_out_bf + (size_t)ts_hi * 512 + col0) = __floats2bfloat162_rn(v2, v3);
            }
        }
    }

    pdl_launch_dependents();
}

// 64-row-tile W4A4 routed MoE down_proj (3-stage cp.async pipeline, 256 threads = 8 warps):
// Static SMEM: 34,304 B (2 CTAs/SM), halves down-weight streaming traffic on prefill chunks.
// Grid: (32, B * 8 / 64 + 256, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void moe_nvfp4_w4a4_down_m64_v31_sm120(
    const uint8_t* __restrict__ down_u8,         // [256, 2048, 256] e2m1
    const uint8_t* __restrict__ down_sc,         // [256, 2048, 32] ue4m3
    const float* __restrict__ down_ts,           // [256]
    const int32_t* __restrict__ expert_counts,   // [256]
    const int32_t* __restrict__ expert_offsets,  // [257]
    const int32_t* __restrict__ tile_offsets,    // [257] (moe_plan_tiles_m64_v31_sm120)
    const int32_t* __restrict__ sorted_tok_slot, // [B * 8] tok * 8 + slot
    const float* __restrict__ topk_weights,      // [B * 8]
    const uint8_t* __restrict__ mid_packed,      // [B * 8, 256] e2m1
    const uint8_t* __restrict__ mid_scales,      // [B * 8, 32] ue4m3
    const float* __restrict__ mid_gs,            // [B * 8]
    __nv_bfloat16* __restrict__ slot_out_bf      // [B * 8, 2048] bf16
) {
    __shared__ __align__(16) uint8_t s_a[3][V31_MOE_BM][V26_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_wd[3][64][V26_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_sa[3][V31_MOE_BM][8];
    __shared__ __align__(16) uint8_t s_sd[3][64][8];
    __shared__ int32_t s_ts[V31_MOE_BM];
    __shared__ float s_rw[V31_MOE_BM];

    pdl_wait_primary();

    const int t_glob = blockIdx.y;
    if (t_glob >= tile_offsets[256]) return;
    const int e = moe_tile_expert_v26(tile_offsets, t_glob);
    const int m0 = (t_glob - tile_offsets[e]) * V31_MOE_BM;
    const int tile_m = min(V31_MOE_BM, expert_counts[e] - m0);
    const int start = expert_offsets[e] + m0;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int m_grp = warp >> 2;
    const int n_grp = warp & 3;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int n_blk = blockIdx.x * 64;

    const float dts = down_ts[e];
    if (tid < V31_MOE_BM) {
        const bool valid = tid < tile_m;
        const int id = valid ? sorted_tok_slot[start + tid] : 0;
        s_ts[tid] = valid ? id : -1;
        s_rw[tid] = valid ? (topk_weights[id] * mid_gs[id] * dts) : 0.0f;
    }
    __syncthreads();

    const size_t w_base = ((size_t)e * 2048 + n_blk) * 256;
    const size_t ws_base = ((size_t)e * 2048 + n_blk) * 32;
    const uint64_t policy = v9p_make_evict_first_policy();
    const int rw = tid >> 2;
    const int cw = (tid & 3) << 4;

    auto issue_stage = [&](int stage, int kt) {
        const int ts_id = s_ts[rw];
        v9p_cp_async_ca_16(
            &s_a[stage][rw][cw], mid_packed + (size_t)(ts_id >= 0 ? ts_id : 0) * 256 + kt * 64 + cw,
            (ts_id >= 0) ? 16u : 0u
        );
        v9p_cp_async_ca_16_evict_first(
            &s_wd[stage][rw][cw], down_u8 + w_base + (size_t)rw * 256 + kt * 64 + cw, policy
        );
        if (tid < 64) {
            const int sid = s_ts[tid];
            cp_async_8_zfill_v26(
                &s_sa[stage][tid][0], mid_scales + (size_t)(sid >= 0 ? sid : 0) * 32 + kt * 8,
                (sid >= 0) ? 8u : 0u
            );
        } else if (tid < 128) {
            const int sr = tid - 64;
            cp_async_8_zfill_v26(&s_sd[stage][sr][0], down_sc + ws_base + (size_t)sr * 32 + kt * 8, 8u);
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

    constexpr int NUM_K_TILES = 512 / 128; // 4 tiles
    issue_stage(0, 0);
    v9p_cp_async_commit();
    issue_stage(1, 1);
    v9p_cp_async_commit();

    #pragma unroll
    for (int kt = 0; kt < NUM_K_TILES; ++kt) {
        const int cur = kt % 3;
        if (kt + 2 < NUM_K_TILES) {
            issue_stage((kt + 2) % 3, kt + 2);
            v9p_cp_async_commit();
            v9p_cp_async_wait<2>();
        } else if (kt + 1 < NUM_K_TILES) {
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
                const int r = m_grp * 32 + mt * 16 + g;
                af[mt][0] = lds_b32_v26(&s_a[cur][r][bo]);
                af[mt][1] = lds_b32_v26(&s_a[cur][r + 8][bo]);
                af[mt][2] = lds_b32_v26(&s_a[cur][r][bo + 16]);
                af[mt][3] = lds_b32_v26(&s_a[cur][r + 8][bo + 16]);
                sfa[mt] = lds_b32_v26(&s_sa[cur][r + ((tq & 1) << 3)][kk << 2]);
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int n = n_grp * 16 + nt * 8 + g;
                const uint32_t bd0 = lds_b32_v26(&s_wd[cur][n][bo]);
                const uint32_t bd1 = lds_b32_v26(&s_wd[cur][n][bo + 16]);
                const uint32_t sbd = lds_b32_v26(&s_sd[cur][n][kk << 2]);
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_nvfp4_m16n8k64_v26(af[mt][0], af[mt][1], af[mt][2], af[mt][3], bd0, bd1, sfa[mt], sbd, acc[mt][nt]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r_lo = m_grp * 32 + mt * 16 + g;
        const int r_hi = r_lo + 8;
        const int ts_lo = s_ts[r_lo];
        const int ts_hi = s_ts[r_hi];
        const float rw_lo = s_rw[r_lo];
        const float rw_hi = s_rw[r_hi];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col0 = n_blk + n_grp * 16 + nt * 8 + (tq << 1);
            if (ts_lo >= 0) {
                *reinterpret_cast<__nv_bfloat162*>(slot_out_bf + (size_t)ts_lo * 2048 + col0) =
                    __floats2bfloat162_rn(acc[mt][nt][0] * rw_lo, acc[mt][nt][1] * rw_lo);
            }
            if (ts_hi >= 0) {
                *reinterpret_cast<__nv_bfloat162*>(slot_out_bf + (size_t)ts_hi * 2048 + col0) =
                    __floats2bfloat162_rn(acc[mt][nt][2] * rw_hi, acc[mt][nt][3] * rw_hi);
            }
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// V31-4: Single-pass NVFP4 GEMV for B = 1..=16 dense projections
// ============================================================================
// Eliminates the ceil(B/8) weight reread loop for B = 9..=15 concurrent plain decode batches.
// One warp per output row n, 4 warps per block (128 threads).
// Grid: (ceil(N / 4), 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void nvfp4_gemv_batched_b16_v31_sm120(
    const uint8_t* __restrict__ w_packed, // [N, K/2] e2m1
    const uint8_t* __restrict__ w_scales, // [N, K/16] ue4m3
    float tensor_scale,
    const float* __restrict__ X,          // [B, K] f32
    float* __restrict__ Y,                // [B, N] f32
    int B,
    int N,
    int K
) {
    pdl_wait_primary();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N || B <= 0 || B > 16 || (K & 15) != 0) return;

    float acc[16];
    #pragma unroll
    for (int b = 0; b < 16; ++b) acc[b] = 0.0f;

    const int n_blocks = K >> 4; // 16 elements per block
    const uint8_t* wp = w_packed + (size_t)n * (size_t)(K >> 1);
    const uint8_t* ws = w_scales + (size_t)n * (size_t)n_blocks;

    for (int blk = lane; blk < n_blocks; blk += 32) {
        const float sc = __half2float(v9p_fp8_to_half(__ldg(&ws[blk])));
        const uint2 packed8 = *reinterpret_cast<const uint2*>(&wp[(size_t)blk * 8]);
        const uint8_t bytes[8] = {
            (uint8_t)(packed8.x & 0xffu),
            (uint8_t)((packed8.x >> 8) & 0xffu),
            (uint8_t)((packed8.x >> 16) & 0xffu),
            (uint8_t)((packed8.x >> 24) & 0xffu),
            (uint8_t)(packed8.y & 0xffu),
            (uint8_t)((packed8.y >> 8) & 0xffu),
            (uint8_t)((packed8.y >> 16) & 0xffu),
            (uint8_t)((packed8.y >> 24) & 0xffu),
        };
        float w16[16];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const __half2 h2 = v9p_decode_fp4x2_to_h2(bytes[j]);
            w16[2 * j] = __half2float(__low2half(h2)) * sc;
            w16[2 * j + 1] = __half2float(__high2half(h2)) * sc;
        }
        const size_t k0 = (size_t)blk * 16;
        #pragma unroll
        for (int b = 0; b < 16; ++b) {
            if (b < B) {
                const float4* xp = reinterpret_cast<const float4*>(X + (size_t)b * K + k0);
                const float4 x0 = xp[0];
                const float4 x1 = xp[1];
                const float4 x2 = xp[2];
                const float4 x3 = xp[3];
                float dot = fmaf(w16[0], x0.x, fmaf(w16[1], x0.y, fmaf(w16[2], x0.z, w16[3] * x0.w)));
                dot = fmaf(w16[4], x1.x, fmaf(w16[5], x1.y, fmaf(w16[6], x1.z, fmaf(w16[7], x1.w, dot))));
                dot = fmaf(w16[8], x2.x, fmaf(w16[9], x2.y, fmaf(w16[10], x2.z, fmaf(w16[11], x2.w, dot))));
                dot = fmaf(w16[12], x3.x, fmaf(w16[13], x3.y, fmaf(w16[14], x3.z, fmaf(w16[15], x3.w, dot))));
                acc[b] += dot;
            }
        }
    }

    #pragma unroll
    for (int b = 0; b < 16; ++b) {
        if (b < B) {
            float v = acc[b];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (lane == 0) {
                Y[(size_t)b * N + n] = v * tensor_scale;
            }
        }
    }
    pdl_launch_dependents();
}

// ============================================================================
// V31-5: Partial-ring multi-slot sliding-window DFlash2 attention
// ============================================================================
// Clamps each slot's context window lower bound to d_ctx_from[slot_idx] so resumed sessions
// with <2048 covered ring tokens draft safely without reading uninitialized ring slots.
// Grid: (2, num_splits, C * (block_size / 2)), Block: (128, 1, 1). block_size even.
extern "C" __global__ __launch_bounds__(128, 4) void dflash2_attn_sliding_bf16_tc_multi_slot_v31_sm120(
    const __nv_bfloat16* __restrict__ qkv_blk, // [C * block_size, 2560]
    const __nv_bfloat16* __restrict__ k_rings, // [slots][2048, 2, 128] at ring_slot_stride_elems
    const __nv_bfloat16* __restrict__ v_rings, // [slots][2048, 2, 128] at ring_slot_stride_elems
    const int32_t* __restrict__ d_prefix_lens, // [C]
    const int32_t* __restrict__ d_ctx_from,    // [C] minimum valid ring pos per slot, nullable
    const int32_t* __restrict__ d_slot_ids,    // [C] physical ring slot, nullable
    __nv_bfloat16* __restrict__ out,           // [C * block_size, 16, 128] (num_splits == 1)
    float* __restrict__ partial_out,           // [C * block_size, 16, num_splits, 128]
    float* __restrict__ partial_m,             // [C * block_size, 16, num_splits]
    float* __restrict__ partial_l,             // [C * block_size, 16, num_splits]
    int num_splits,
    int is_causal,
    int block_size,
    int ring_slot_stride_elems
) {
    __shared__ __align__(16) __nv_bfloat16 s_k[2][16 * V21_ATTN_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 s_v[2][16 * V21_ATTN_STRIDE];
    const int kvh = blockIdx.x;
    const int split = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const float scale = rsqrtf(128.0f);
    if (kvh > 1 || block_size < 1) return;
    const int pairs_per_slot = (block_size + 1) >> 1;
    const int slot_idx = blockIdx.z / pairs_per_slot;
    const int tok_pair = blockIdx.z - slot_idx * pairs_per_slot;

    pdl_wait_primary();
    const int phys_slot = (d_slot_ids != nullptr) ? d_slot_ids[slot_idx] : slot_idx;
    const __nv_bfloat16* k_ring = k_rings + (size_t)phys_slot * (size_t)ring_slot_stride_elems;
    const __nv_bfloat16* v_ring = v_rings + (size_t)phys_slot * (size_t)ring_slot_stride_elems;
    const __nv_bfloat16* qkv_slot = qkv_blk + (size_t)slot_idx * block_size * 2560;
    const int prefix = d_prefix_lens[slot_idx];
    const int ctx_lo = (d_ctx_from != nullptr) ? max(0, min(prefix, d_ctx_from[slot_idx])) : 0;
    const int qb0 = tok_pair * 2;
    const int qb1 = qb0 + 1;
    const bool has_qb1 = (qb1 < block_size);
    const int min_ctx_start = max(ctx_lo, prefix + qb0 - 2047);
    const int ctx_count = max(0, prefix - min_ctx_start);
    const int per = (ctx_count + num_splits - 1) / num_splits;
    const int k_beg = min(prefix, min_ctx_start + split * per);
    const int k_end = min(prefix, k_beg + per);
    const int n_ctx = max(0, k_end - k_beg);
    const int total = n_ctx + ((split == 0) ? block_size : 0);
    const int start0 = max(ctx_lo, prefix + qb0 - 2047);
    const int start1 = max(ctx_lo, prefix + (has_qb1 ? qb1 : qb0) - 2047);

    const __nv_bfloat16* q0 = qkv_slot + (size_t)qb0 * 2560 + (kvh * 8 + g) * 128 + 2 * t;
    const __nv_bfloat16* q1 = has_qb1 ? (q0 + 2560) : q0;
    uint32_t qf[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        qf[ks][0] = lds_u32_bf16_v21_sm120(q0 + ks * 16);
        qf[ks][1] = has_qb1 ? lds_u32_bf16_v21_sm120(q1 + ks * 16) : 0u;
        qf[ks][2] = lds_u32_bf16_v21_sm120(q0 + ks * 16 + 8);
        qf[ks][3] = has_qb1 ? lds_u32_bf16_v21_sm120(q1 + ks * 16 + 8) : 0u;
    }

    float m0 = -1e30f, m1 = -1e30f, l0 = 0.0f, l1 = 0.0f;
    float o[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;

    const int ld_j = tid >> 3;
    const int ld_c = tid & 7;
    const int n_tiles = (total + 15) >> 4;
    uint4 kr[2], vr[2];
    if (n_tiles > 0) attn_kv_ld_v21_sm120(qkv_slot, k_ring, v_ring, ld_j, n_ctx, total, k_beg, kvh, ld_c, kr, vr);

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int buf = tile & 1;
        __nv_bfloat16* sk = s_k[buf];
        __nv_bfloat16* sv = s_v[buf];
        uint4* dk = reinterpret_cast<uint4*>(sk + ld_j * V21_ATTN_STRIDE + ld_c * 16);
        uint4* dv = reinterpret_cast<uint4*>(sv + ld_j * V21_ATTN_STRIDE + ld_c * 16);
        dk[0] = kr[0];
        dk[1] = kr[1];
        dv[0] = vr[0];
        dv[1] = vr[1];
        __syncthreads();
        if (tile + 1 < n_tiles) {
            attn_kv_ld_v21_sm120(qkv_slot, k_ring, v_ring, (tile + 1) * 16 + ld_j, n_ctx, total, k_beg, kvh, ld_c, kr, vr);
        }

        float sc[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const __nv_bfloat16* kp = sk + (nt * 8 + g) * V21_ATTN_STRIDE + ks * 16 + 2 * t;
                mma_m16n8k16_bf16_v17_sm120(
                    qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3],
                    lds_u32_bf16_v21_sm120(kp), lds_u32_bf16_v21_sm120(kp + 8), sc[nt]
                );
            }
        }

        float mx0 = -INFINITY, mx1 = -INFINITY;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int idx = tile * 16 + nt * 8 + 2 * t + e;
                bool ok0, ok1;
                if (idx < n_ctx) {
                    ok0 = (k_beg + idx) >= start0;
                    ok1 = (k_beg + idx) >= start1;
                } else if (idx < total) {
                    const int kb = idx - n_ctx;
                    ok0 = !is_causal || kb <= qb0;
                    ok1 = !is_causal || kb <= qb1;
                } else {
                    ok0 = ok1 = false;
                }
                sc[nt][e] = ok0 ? sc[nt][e] * scale : -INFINITY;
                sc[nt][2 + e] = ok1 ? sc[nt][2 + e] * scale : -INFINITY;
                mx0 = fmaxf(mx0, sc[nt][e]);
                mx1 = fmaxf(mx1, sc[nt][2 + e]);
            }
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        const float mn0 = fmaxf(m0, mx0);
        const float mn1 = fmaxf(m1, mx1);
        const float c0 = __expf(m0 - mn0);
        const float c1 = __expf(m1 - mn1);
        m0 = mn0;
        m1 = mn1;

        float ps0 = 0.0f, ps1 = 0.0f;
        const uint32_t pa0 = f2_to_bf16x2_v21_sm120(__expf(sc[0][0] - mn0), __expf(sc[0][1] - mn0), ps0);
        const uint32_t pa1 = f2_to_bf16x2_v21_sm120(__expf(sc[0][2] - mn1), __expf(sc[0][3] - mn1), ps1);
        const uint32_t pa2 = f2_to_bf16x2_v21_sm120(__expf(sc[1][0] - mn0), __expf(sc[1][1] - mn0), ps0);
        const uint32_t pa3 = f2_to_bf16x2_v21_sm120(__expf(sc[1][2] - mn1), __expf(sc[1][3] - mn1), ps1);
        l0 = fmaf(l0, c0, ps0);
        l1 = fmaf(l1, c1, ps1);

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o[nt][0] *= c0;
            o[nt][1] *= c0;
            o[nt][2] *= c1;
            o[nt][3] *= c1;
            const int n = warp * 32 + nt * 8 + g;
            const uint32_t b0 = pack_bf16x2_v21_sm120(sv[(2 * t) * V21_ATTN_STRIDE + n], sv[(2 * t + 1) * V21_ATTN_STRIDE + n]);
            const uint32_t b1 = pack_bf16x2_v21_sm120(sv[(2 * t + 8) * V21_ATTN_STRIDE + n], sv[(2 * t + 9) * V21_ATTN_STRIDE + n]);
            mma_m16n8k16_bf16_v17_sm120(pa0, pa1, pa2, pa3, b0, b1, o[nt]);
        }
    }

    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);

    const int qh = kvh * 8 + g;
    const int tok0 = slot_idx * block_size + qb0;
    const size_t r0 = (size_t)tok0 * 16 + qh;
    const size_t r1 = r0 + 16;
    const size_t idx0 = r0 * num_splits + split;
    const size_t idx1 = r1 * num_splits + split;
    if (partial_out != nullptr) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int d = warp * 32 + nt * 8 + 2 * t;
            *reinterpret_cast<float2*>(&partial_out[idx0 * 128 + d]) = make_float2(o[nt][0], o[nt][1]);
            if (has_qb1) {
                *reinterpret_cast<float2*>(&partial_out[idx1 * 128 + d]) = make_float2(o[nt][2], o[nt][3]);
            }
        }
        if (warp == 0 && t == 0) {
            partial_m[idx0] = m0;
            partial_l[idx0] = l0;
            if (has_qb1) {
                partial_m[idx1] = m1;
                partial_l[idx1] = l1;
            }
        }
    }
    if (num_splits == 1 && out != nullptr) {
        const float inv0 = (l0 > 0.0f) ? 1.0f / l0 : 0.0f;
        const float inv1 = (l1 > 0.0f) ? 1.0f / l1 : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int d = warp * 32 + nt * 8 + 2 * t;
            *reinterpret_cast<__nv_bfloat162*>(&out[r0 * 128 + d]) = __floats2bfloat162_rn(o[nt][0] * inv0, o[nt][1] * inv0);
            if (has_qb1) {
                *reinterpret_cast<__nv_bfloat162*>(&out[r1 * 128 + d]) = __floats2bfloat162_rn(o[nt][2] * inv1, o[nt][3] * inv1);
            }
        }
    }
    pdl_launch_dependents();
}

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

// Grid: (8, 256, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 6) void moe_nvfp4_gate_up_swiglu_w4a16_v31_sm120(
    const uint8_t* __restrict__ gate_u8,         // [256, 512, 1024] e2m1
    const uint8_t* __restrict__ gate_sc,         // [256, 512, 128] ue4m3
    const float* __restrict__ gate_ts,           // [256]
    const uint8_t* __restrict__ up_u8,           // [256, 512, 1024] e2m1
    const uint8_t* __restrict__ up_sc,           // [256, 512, 128] ue4m3
    const float* __restrict__ up_ts,             // [256]
    const int32_t* __restrict__ expert_counts,   // [256]
    const int32_t* __restrict__ expert_offsets,  // [257]
    const int32_t* __restrict__ sorted_tok_slot, // [B * 8] tok * 8 + slot
    const __half* __restrict__ X_fp16,           // [B, 2048] f16
    __nv_bfloat16* __restrict__ mid_out_bf       // [B * 8, 512] bf16
) {
    __shared__ __align__(16) __half s_x[2][32][V28_X_LD];
    __shared__ int32_t s_ts[32];
    __shared__ int32_t s_tok[32];

    pdl_wait_primary();

    const int e = blockIdx.y;
    const int cnt = expert_counts[e];
    if (cnt > 0) {
        const int row0 = expert_offsets[e];
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int g = lane >> 2;
        const int tq = lane & 3;
        const int n_blk = blockIdx.x * 64;
        const float gts = gate_ts[e];
        const float uts = up_ts[e];
        const bool reuse_in_l2 = (cnt > 32);

        const int nr0 = n_blk + warp * 16 + g;
        const size_t w_base0 = ((size_t)e * 512 + nr0) * 1024 + tq * 8;
        const size_t sc_base0 = ((size_t)e * 512 + nr0) * 128;

        const int x_r0 = tid >> 3;
        const int x_r1 = 16 + x_r0;
        const int x_c = (tid & 7) << 3;

        #pragma unroll 1
        for (int m0 = 0; m0 < cnt; m0 += 32) {
            const int m_valid = min(32, cnt - m0);
            const bool has_m1 = (m_valid > 16);

            if (tid < 32) {
                const bool valid = tid < m_valid;
                const int id = valid ? sorted_tok_slot[row0 + m0 + tid] : 0;
                s_ts[tid] = valid ? id : -1;
                s_tok[tid] = id >> 3;
            }
            __syncthreads();

            const uint32_t xb0 = (x_r0 < m_valid) ? 16u : 0u;
            const uint32_t xb1 = (x_r1 < m_valid) ? 16u : 0u;
            const __half* xs0 = X_fp16 + (size_t)s_tok[x_r0] * 2048 + x_c;
            const __half* xs1 = X_fp16 + (size_t)s_tok[x_r1] * 2048 + x_c;

            auto issue_x = [&](int stage, int kt) {
                v9p_cp_async_ca_16(&s_x[stage][x_r0][x_c], xs0 + kt * 64, xb0);
                if (has_m1) {
                    v9p_cp_async_ca_16(&s_x[stage][x_r1][x_c], xs1 + kt * 64, xb1);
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

            constexpr int NUM_K_TILES = 2048 / 64;
            issue_x(0, 0);
            v9p_cp_async_commit();
            v9p_cp_async_wait<0>();
            __syncthreads();

            #pragma unroll 1
            for (int kt = 0; kt < NUM_K_TILES; ++kt) {
                const int cur = kt & 1;
                if (kt + 1 < NUM_K_TILES) {
                    issue_x(cur ^ 1, kt + 1);
                    v9p_cp_async_commit();
                }

                const size_t w_off = w_base0 + (size_t)kt * 32;
                const size_t sc_off = sc_base0 + (size_t)kt * 4;
                uint2 wg_cur[2], wu_cur[2];
                uint32_t sg_cur[2], su_cur[2];
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const size_t wo = w_off + (size_t)nt * (8 * 1024);
                    const size_t so = sc_off + (size_t)nt * (8 * 128);
                    wg_cur[nt] = ld_u2_v31(gate_u8 + wo, reuse_in_l2);
                    wu_cur[nt] = ld_u2_v31(up_u8 + wo, reuse_in_l2);
                    sg_cur[nt] = ld_u32_v31(gate_sc + so, reuse_in_l2);
                    su_cur[nt] = ld_u32_v31(up_sc + so, reuse_in_l2);
                }

                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    const int k_off = (kb << 4) + 2 * tq;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][g][k_off]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][g + 8][k_off]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][g][k_off + 8]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][g + 8][k_off + 8]);
                    uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
                    if (has_m1) {
                        b0 = *reinterpret_cast<const uint32_t*>(&s_x[cur][16 + g][k_off]);
                        b1 = *reinterpret_cast<const uint32_t*>(&s_x[cur][24 + g][k_off]);
                        b2 = *reinterpret_cast<const uint32_t*>(&s_x[cur][16 + g][k_off + 8]);
                        b3 = *reinterpret_cast<const uint32_t*>(&s_x[cur][24 + g][k_off + 8]);
                    }
                    const int src_lane = (g << 2) | kb;
                    const int b_shift = tq << 3;
                    const int s_shift = kb << 3;
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const uint32_t glo = __shfl_sync(0xffffffffu, wg_cur[nt].x, src_lane);
                        const uint32_t ghi = __shfl_sync(0xffffffffu, wg_cur[nt].y, src_lane);
                        const uint32_t ulo = __shfl_sync(0xffffffffu, wu_cur[nt].x, src_lane);
                        const uint32_t uhi = __shfl_sync(0xffffffffu, wu_cur[nt].y, src_lane);
                        const __half sg = v9p_fp8_to_half(static_cast<uint8_t>((sg_cur[nt] >> s_shift) & 0xffu));
                        const __half su = v9p_fp8_to_half(static_cast<uint8_t>((su_cur[nt] >> s_shift) & 0xffu));
                        const __half2 sg2(sg, sg);
                        const __half2 su2(su, su);
                        const uint32_t g0 = fp4x2_scaled_h2_v28(static_cast<uint8_t>((glo >> b_shift) & 0xffu), sg2);
                        const uint32_t g1 = fp4x2_scaled_h2_v28(static_cast<uint8_t>((ghi >> b_shift) & 0xffu), sg2);
                        const uint32_t u0 = fp4x2_scaled_h2_v28(static_cast<uint8_t>((ulo >> b_shift) & 0xffu), su2);
                        const uint32_t u1 = fp4x2_scaled_h2_v28(static_cast<uint8_t>((uhi >> b_shift) & 0xffu), su2);
                        v9p_mma_m16n8k16_f16(a0, a1, a2, a3, g0, g1, acc_g[0][nt][0], acc_g[0][nt][1], acc_g[0][nt][2], acc_g[0][nt][3]);
                        v9p_mma_m16n8k16_f16(a0, a1, a2, a3, u0, u1, acc_u[0][nt][0], acc_u[0][nt][1], acc_u[0][nt][2], acc_u[0][nt][3]);
                        if (has_m1) {
                            v9p_mma_m16n8k16_f16(b0, b1, b2, b3, g0, g1, acc_g[1][nt][0], acc_g[1][nt][1], acc_g[1][nt][2], acc_g[1][nt][3]);
                            v9p_mma_m16n8k16_f16(b0, b1, b2, b3, u0, u1, acc_u[1][nt][0], acc_u[1][nt][1], acc_u[1][nt][2], acc_u[1][nt][3]);
                        }
                    }
                }

                if (kt + 1 < NUM_K_TILES) {
                    v9p_cp_async_wait<0>();
                    __syncthreads();
                }
            }

            const int ts0_lo = s_ts[g];
            const int ts0_hi = s_ts[g + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = n_blk + warp * 16 + nt * 8 + 2 * tq;
                if (ts0_lo >= 0) {
                    const float y0 = silu_f(acc_g[0][nt][0] * gts) * (acc_u[0][nt][0] * uts);
                    const float y1 = silu_f(acc_g[0][nt][1] * gts) * (acc_u[0][nt][1] * uts);
                    *reinterpret_cast<__nv_bfloat162*>(mid_out_bf + (size_t)ts0_lo * 512 + col0) =
                        __floats2bfloat162_rn(y0, y1);
                }
                if (ts0_hi >= 0) {
                    const float y2 = silu_f(acc_g[0][nt][2] * gts) * (acc_u[0][nt][2] * uts);
                    const float y3 = silu_f(acc_g[0][nt][3] * gts) * (acc_u[0][nt][3] * uts);
                    *reinterpret_cast<__nv_bfloat162*>(mid_out_bf + (size_t)ts0_hi * 512 + col0) =
                        __floats2bfloat162_rn(y2, y3);
                }
            }
            if (has_m1) {
                const int ts1_lo = s_ts[16 + g];
                const int ts1_hi = s_ts[24 + g];
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int col0 = n_blk + warp * 16 + nt * 8 + 2 * tq;
                    if (ts1_lo >= 0) {
                        const float y0 = silu_f(acc_g[1][nt][0] * gts) * (acc_u[1][nt][0] * uts);
                        const float y1 = silu_f(acc_g[1][nt][1] * gts) * (acc_u[1][nt][1] * uts);
                        *reinterpret_cast<__nv_bfloat162*>(mid_out_bf + (size_t)ts1_lo * 512 + col0) =
                            __floats2bfloat162_rn(y0, y1);
                    }
                    if (ts1_hi >= 0) {
                        const float y2 = silu_f(acc_g[1][nt][2] * gts) * (acc_u[1][nt][2] * uts);
                        const float y3 = silu_f(acc_g[1][nt][3] * gts) * (acc_u[1][nt][3] * uts);
                        *reinterpret_cast<__nv_bfloat162*>(mid_out_bf + (size_t)ts1_hi * 512 + col0) =
                            __floats2bfloat162_rn(y2, y3);
                    }
                }
            }

            if (m0 + 32 < cnt) {
                __syncthreads();
            }
        }
    }

    pdl_launch_dependents();
}

// Grid: (32, 256, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void moe_nvfp4_down_w4a16_v31_sm120(
    const uint8_t* __restrict__ down_u8,         // [256, 2048, 256] e2m1
    const uint8_t* __restrict__ down_sc,         // [256, 2048, 32] ue4m3
    const float* __restrict__ down_ts,           // [256]
    const int32_t* __restrict__ expert_counts,   // [256]
    const int32_t* __restrict__ expert_offsets,  // [257]
    const int32_t* __restrict__ sorted_tok_slot, // [B * 8] tok * 8 + slot
    const float* __restrict__ topk_weights,      // [B * 8]
    const __nv_bfloat16* __restrict__ mid_in_bf, // [B * 8, 512] bf16
    __nv_bfloat16* __restrict__ slot_out_bf      // [B * 8, 2048] bf16
) {
    __shared__ __align__(16) __nv_bfloat16 s_mid[2][32][V28_X_LD];
    __shared__ int32_t s_ts[32];
    __shared__ float s_rw[32];

    pdl_wait_primary();

    const int e = blockIdx.y;
    const int cnt = expert_counts[e];
    if (cnt > 0) {
        const int row0 = expert_offsets[e];
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int g = lane >> 2;
        const int tq = lane & 3;
        const int n_blk = blockIdx.x * 64;
        const float dts = down_ts[e];
        const bool reuse_in_l2 = (cnt > 32);

        const int nr0 = n_blk + warp * 16 + g;
        const size_t w_base0 = ((size_t)e * 2048 + nr0) * 256 + tq * 8;
        const size_t sc_base0 = ((size_t)e * 2048 + nr0) * 32;

        const int x_r0 = tid >> 3;
        const int x_r1 = 16 + x_r0;
        const int x_c = (tid & 7) << 3;

        #pragma unroll 1
        for (int m0 = 0; m0 < cnt; m0 += 32) {
            const int m_valid = min(32, cnt - m0);
            const bool has_m1 = (m_valid > 16);

            if (tid < 32) {
                const bool valid = tid < m_valid;
                const int id = valid ? sorted_tok_slot[row0 + m0 + tid] : 0;
                s_ts[tid] = valid ? id : -1;
                s_rw[tid] = valid ? (topk_weights[id] * dts) : 0.0f;
            }
            __syncthreads();

            const uint32_t xb0 = (x_r0 < m_valid) ? 16u : 0u;
            const uint32_t xb1 = (x_r1 < m_valid) ? 16u : 0u;
            const __nv_bfloat16* xs0 = mid_in_bf + (size_t)max(s_ts[x_r0], 0) * 512 + x_c;
            const __nv_bfloat16* xs1 = mid_in_bf + (size_t)max(s_ts[x_r1], 0) * 512 + x_c;

            auto issue_mid = [&](int stage, int kt) {
                v9p_cp_async_ca_16(&s_mid[stage][x_r0][x_c], xs0 + kt * 64, xb0);
                if (has_m1) {
                    v9p_cp_async_ca_16(&s_mid[stage][x_r1][x_c], xs1 + kt * 64, xb1);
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

            constexpr int NUM_K_TILES = 512 / 64;
            issue_mid(0, 0);
            v9p_cp_async_commit();
            v9p_cp_async_wait<0>();
            __syncthreads();

            #pragma unroll 1
            for (int kt = 0; kt < NUM_K_TILES; ++kt) {
                const int cur = kt & 1;
                if (kt + 1 < NUM_K_TILES) {
                    issue_mid(cur ^ 1, kt + 1);
                    v9p_cp_async_commit();
                }

                const size_t w_off = w_base0 + (size_t)kt * 32;
                const size_t sc_off = sc_base0 + (size_t)kt * 4;
                uint2 w_cur[2];
                uint32_t sc_cur[2];
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    w_cur[nt] = ld_u2_v31(down_u8 + w_off + (size_t)nt * (8 * 256), reuse_in_l2);
                    sc_cur[nt] = ld_u32_v31(down_sc + sc_off + (size_t)nt * (8 * 32), reuse_in_l2);
                }

                #pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    const int k_off = (kb << 4) + 2 * tq;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][g][k_off]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][g + 8][k_off]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][g][k_off + 8]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][g + 8][k_off + 8]);
                    uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
                    if (has_m1) {
                        b0 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][16 + g][k_off]);
                        b1 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][24 + g][k_off]);
                        b2 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][16 + g][k_off + 8]);
                        b3 = *reinterpret_cast<const uint32_t*>(&s_mid[cur][24 + g][k_off + 8]);
                    }
                    const int src_lane = (g << 2) | kb;
                    const int b_shift = tq << 3;
                    const int s_shift = kb << 3;
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const uint32_t wlo = __shfl_sync(0xffffffffu, w_cur[nt].x, src_lane);
                        const uint32_t whi = __shfl_sync(0xffffffffu, w_cur[nt].y, src_lane);
                        const __nv_bfloat162 sc2 = ue4m3_to_bf16x2_v28(
                            static_cast<uint8_t>((sc_cur[nt] >> s_shift) & 0xffu));
                        const uint32_t d0 = fp4x2_scaled_bf16x2_v28(static_cast<uint8_t>((wlo >> b_shift) & 0xffu), sc2);
                        const uint32_t d1 = fp4x2_scaled_bf16x2_v28(static_cast<uint8_t>((whi >> b_shift) & 0xffu), sc2);
                        v9p_mma_m16n8k16_bf16(a0, a1, a2, a3, d0, d1, acc[0][nt][0], acc[0][nt][1], acc[0][nt][2], acc[0][nt][3]);
                        if (has_m1) {
                            v9p_mma_m16n8k16_bf16(b0, b1, b2, b3, d0, d1, acc[1][nt][0], acc[1][nt][1], acc[1][nt][2], acc[1][nt][3]);
                        }
                    }
                }

                if (kt + 1 < NUM_K_TILES) {
                    v9p_cp_async_wait<0>();
                    __syncthreads();
                }
            }

            const int ts0_lo = s_ts[g];
            const int ts0_hi = s_ts[g + 8];
            const float rw0_lo = s_rw[g];
            const float rw0_hi = s_rw[g + 8];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col0 = n_blk + warp * 16 + nt * 8 + 2 * tq;
                if (ts0_lo >= 0) {
                    *reinterpret_cast<__nv_bfloat162*>(slot_out_bf + (size_t)ts0_lo * 2048 + col0) =
                        __floats2bfloat162_rn(acc[0][nt][0] * rw0_lo, acc[0][nt][1] * rw0_lo);
                }
                if (ts0_hi >= 0) {
                    *reinterpret_cast<__nv_bfloat162*>(slot_out_bf + (size_t)ts0_hi * 2048 + col0) =
                        __floats2bfloat162_rn(acc[0][nt][2] * rw0_hi, acc[0][nt][3] * rw0_hi);
                }
            }
            if (has_m1) {
                const int ts1_lo = s_ts[16 + g];
                const int ts1_hi = s_ts[24 + g];
                const float rw1_lo = s_rw[16 + g];
                const float rw1_hi = s_rw[24 + g];
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int col0 = n_blk + warp * 16 + nt * 8 + 2 * tq;
                    if (ts1_lo >= 0) {
                        *reinterpret_cast<__nv_bfloat162*>(slot_out_bf + (size_t)ts1_lo * 2048 + col0) =
                            __floats2bfloat162_rn(acc[1][nt][0] * rw1_lo, acc[1][nt][1] * rw1_lo);
                    }
                    if (ts1_hi >= 0) {
                        *reinterpret_cast<__nv_bfloat162*>(slot_out_bf + (size_t)ts1_hi * 2048 + col0) =
                            __floats2bfloat162_rn(acc[1][nt][2] * rw1_hi, acc[1][nt][3] * rw1_hi);
                    }
                }
            }

            if (m0 + 32 < cnt) {
                __syncthreads();
            }
        }
    }

    pdl_launch_dependents();
}
