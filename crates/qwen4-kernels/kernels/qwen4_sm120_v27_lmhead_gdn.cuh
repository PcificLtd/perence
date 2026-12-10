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
// Block (vb, mb) owns token rows 32 * mb + 0..31 and vocab rows [v_beg, v_end) with
// chunk = ceil(V / num_v_blocks), v_beg = vb * chunk. The slice is swept in N tiles of 128 vocab
// rows (4 warps x 32 cols = 2 M-tiles x 4 N-tiles per warp, 32 FP32 accumulators) and BK = 128
// cp.async stages (16 per tile) flattened into one double-buffered loop, so the first stage of
// tile n + 1 streams in while tile n finishes. Weights use the default L2 policy: the
// ceil(B / 32) row blocks of one vocab slice run concurrently and share every weight tile in L2.
// Tile epilogue: logit = acc * (act_gs[row] * w_ts) -> s_tile (out-of-slice columns = -inf),
// then warp w merges rows 8w..8w+7: one ballot per 32 columns selects values above the row's
// running 32nd best (or all while the list fills) and warp_topk_insert_sm120 inserts them in
// ascending vocab id order, which makes the list exact under the (val desc, id asc) order.
// Output: out_vals / out_ids [B, num_v_blocks, 32] sorted, missing entries -inf / -1.
// Pick num_v_blocks ~ 2 * num_SMs / ceil(B / 32) (e.g. 16 for B = 256 on 170 SMs gives 128 CTAs;
// 32 gives 256 CTAs).
// Static SMEM: 45,696 B (2 CTAs per SM).
// Grid: (num_v_blocks, ceil(B / 32), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 2) void lmhead_nvfp4_w4a4_topk32_v27_sm120(
    const uint8_t* __restrict__ act_packed, // [B, 1024] e2m1 (nvfp4_quantize_rows_v26_sm120, K = 2048)
    const uint8_t* __restrict__ act_scales, // [B, 128] ue4m3
    const float* __restrict__ act_gs,       // [B]
    const uint8_t* __restrict__ w_packed,   // [V, 1024] e2m1
    const uint8_t* __restrict__ w_scales,   // [V, 128] ue4m3
    const float* __restrict__ w_ts,         // [1] lm_head tensor scale
    float* __restrict__ out_vals,           // [B, num_v_blocks, 32]
    int32_t* __restrict__ out_ids,          // [B, num_v_blocks, 32]
    int B,
    int V,
    int num_v_blocks
) {
    __shared__ __align__(16) uint8_t s_a[2][V27_LM_BM][V26_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_w[2][V27_LM_BN][V26_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_sa[2][V27_LM_BM][8];
    __shared__ __align__(16) uint8_t s_sw[2][V27_LM_BN][8];
    __shared__ __align__(16) float s_tile[V27_LM_BM][V27_LM_TILE_LD];
    __shared__ float s_rs[V27_LM_BM];

    pdl_wait_primary();

    const int vb = blockIdx.x;
    const int row0 = blockIdx.y * V27_LM_BM;
    if (vb >= num_v_blocks || row0 >= B || V <= 0) return;

    const int chunk = (V + num_v_blocks - 1) / num_v_blocks;
    const int v_beg = min(vb * chunk, V);
    const int v_end = min(v_beg + chunk, V);
    const int n_tiles = (v_end - v_beg + V27_LM_BN - 1) / V27_LM_BN;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const float neg_inf = -__int_as_float(0x7f800000);

    if (tid < V27_LM_BM) {
        const int r = row0 + tid;
        s_rs[tid] = (r < B) ? act_gs[r] * w_ts[0] : 0.0f;
    }

    const int a_r = tid >> 2;
    const int a_c = (tid & 3) << 4;
    const int a_row = min(row0 + a_r, B - 1);
    const uint32_t a_bytes = (row0 + a_r < B) ? 16u : 0u;
    const int sa_row = min(row0 + (tid & 31), B - 1);
    const uint32_t sa_bytes = (row0 + (tid & 31) < B) ? 8u : 0u;

    auto issue_stage = [&](int stage, int it) {
        const int kt = it & 15;
        const int vt = v_beg + (it >> 4) * V27_LM_BN;
        v9p_cp_async_ca_16(&s_a[stage][a_r][a_c], act_packed + (size_t)a_row * 1024 + kt * 64 + a_c, a_bytes);
        if (tid < V27_LM_BM) {
            cp_async_8_zfill_v26(&s_sa[stage][tid][0], act_scales + (size_t)sa_row * 128 + kt * 8, sa_bytes);
        }
        // Keep 286 MiB vocab shared in L2 across sibling M-slabs whenever gridDim.y > 1.
        const uint64_t w_policy = (gridDim.y > 1u)
            ? createpolicy_l2_evict_normal_sm120()
            : v9p_make_evict_first_policy();
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = tid + pass * 128;
            const int r = idx >> 2;
            const int c = (idx & 3) << 4;
            const bool ok = vt + r < v_end;
            v9p_cp_async_cg_16_zfill_evict_first(
                &s_w[stage][r][c], w_packed + (size_t)(ok ? vt + r : v_beg) * 1024 + kt * 64 + c, ok ? 16u : 0u, w_policy
            );
        }
        const bool ok_s = vt + tid < v_end;
        cp_async_8_zfill_v26(
            &s_sw[stage][tid][0], w_scales + (size_t)(ok_s ? vt + tid : v_beg) * 128 + kt * 8, ok_s ? 8u : 0u
        );
    };

    float tk_v[8];
    int32_t tk_i[8];
    float cur_min[8];
    int fill_cnt[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        tk_v[r] = neg_inf;
        tk_i[r] = 0x7fffffff;
        cur_min[r] = neg_inf;
        fill_cnt[r] = 0;
    }

    float acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;
        }
    }

    const int total = n_tiles * 16;
    if (total > 0) {
        issue_stage(0, 0);
        v9p_cp_async_commit();
    }

    #pragma unroll 1
    for (int it = 0; it < total; ++it) {
        const int cur = it & 1;
        if (it + 1 < total) {
            issue_stage(cur ^ 1, it + 1);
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
                af[mt][0] = lds_b32_v26(&s_a[cur][r][bo]);
                af[mt][1] = lds_b32_v26(&s_a[cur][r + 8][bo]);
                af[mt][2] = lds_b32_v26(&s_a[cur][r][bo + 16]);
                af[mt][3] = lds_b32_v26(&s_a[cur][r + 8][bo + 16]);
                sfa[mt] = lds_b32_v26(&s_sa[cur][r + ((tq & 1) << 3)][kk << 2]);
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n = warp * 32 + nt * 8 + g;
                const uint32_t b0 = lds_b32_v26(&s_w[cur][n][bo]);
                const uint32_t b1 = lds_b32_v26(&s_w[cur][n][bo + 16]);
                const uint32_t sb = lds_b32_v26(&s_sw[cur][n][kk << 2]);
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_nvfp4_m16n8k64_v26(af[mt][0], af[mt][1], af[mt][2], af[mt][3], b0, b1, sfa[mt], sb, acc[mt][nt]);
                }
            }
        }
        // Stage `cur` is overwritten by the prefetch issued in iteration it + 1.
        __syncthreads();

        if ((it & 15) == 15) {
            const int vt0 = v_beg + (it >> 4) * V27_LM_BN;
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r_lo = mt * 16 + g;
                const int r_hi = r_lo + 8;
                const float rs_lo = s_rs[r_lo];
                const float rs_hi = s_rs[r_hi];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int col = warp * 32 + nt * 8 + (tq << 1);
                    const bool ok0 = vt0 + col < v_end;
                    const bool ok1 = vt0 + col + 1 < v_end;
                    *reinterpret_cast<float2*>(&s_tile[r_lo][col]) = make_float2(
                        ok0 ? acc[mt][nt][0] * rs_lo : neg_inf, ok1 ? acc[mt][nt][1] * rs_lo : neg_inf
                    );
                    *reinterpret_cast<float2*>(&s_tile[r_hi][col]) = make_float2(
                        ok0 ? acc[mt][nt][2] * rs_hi : neg_inf, ok1 ? acc[mt][nt][3] * rs_hi : neg_inf
                    );
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;
                }
            }
            __syncthreads();

            // s_tile is rewritten only after the 16 barriers of the next tile.
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int lr = warp * 8 + r;
                if (row0 + lr < B) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = j * 32 + lane;
                        const int32_t vid = vt0 + col;
                        const float val = s_tile[lr][col];
                        const bool cand = (vid < v_end) && (val == val) &&
                                          (fill_cnt[r] < V27_TOPK || val > cur_min[r]);
                        unsigned mask = __ballot_sync(0xffffffffu, cand);
                        while (mask != 0u) {
                            const int src = __ffs(mask) - 1;
                            mask &= mask - 1u;
                            const float cv = __shfl_sync(0xffffffffu, val, src);
                            const int32_t ci = __shfl_sync(0xffffffffu, vid, src);
                            warp_topk_insert_sm120(cv, ci, V27_TOPK, lane, tk_v[r], tk_i[r], cur_min[r], fill_cnt[r]);
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int row = row0 + warp * 8 + r;
        if (row < B) {
            float v = (lane < fill_cnt[r]) ? tk_v[r] : neg_inf;
            int32_t id = (lane < fill_cnt[r]) ? tk_i[r] : 0x7fffffff;
            warp_sort32_desc_v27(v, id, lane);
            const size_t o = ((size_t)row * num_v_blocks + vb) * V27_TOPK + lane;
            out_vals[o] = v;
            out_ids[o] = (id == 0x7fffffff) ? -1 : id;
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// V27-2: chunk-16 GDN prefill prep (parallel over every (chunk, v_head)).
// ============================================================================
// Warp 0: g, beta and the inclusive cumsum G of the chunk (tail rows: g = beta = 0).
// All warps: L2-normalized FP32 q / k rows (even v_heads also store them to ws_q / ws_k, which
// are indexed by k_head). Each thread then forms 2 entries of K K^T and Q K^T in FP32, builds
// L and mqk, and lane j of warp 0 solves column j of T = (I + L)^-1 by forward substitution in
// a fully unrolled register column (T[i][j] = -sum_{m < i} L[i][m] T[m][j]).
// Static SMEM: 17,600 B.
// Grid: (num_chunks, 32, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void gdn_prefill_tc_chunk16_prep_v27_sm120(
    const float* __restrict__ qkv,             // [B, 8192] post conv1d + SiLU (2048 Q | 2048 K | 4096 V)
    const float* __restrict__ a_proj,          // [B, 32]
    const float* __restrict__ b_proj,          // [B, 32]
    const __nv_bfloat16* __restrict__ A_log,   // [32]
    const __nv_bfloat16* __restrict__ dt_bias, // [32]
    float* __restrict__ ws_q,                  // [num_chunks, 16, 16, 128] normalized q
    float* __restrict__ ws_k,                  // [num_chunks, 16, 16, 128] normalized k
    float* __restrict__ ws_g,                  // [num_chunks, 32, 16] cumulative G
    float* __restrict__ ws_solve,              // [num_chunks, 32, 16, 16] (I + L)^-1 diag(beta)
    float* __restrict__ ws_mqk,                // [num_chunks, 32, 16, 16] causal decayed Q K^T
    int B,
    int num_chunks
) {
    __shared__ __align__(16) float s_q[V27_CK][128];
    __shared__ __align__(16) float s_k[V27_CK][128];
    __shared__ float s_L[V27_CK][V27_CK + 1];
    __shared__ float s_G[V27_CK];
    __shared__ float s_beta[V27_CK];

    pdl_wait_primary();

    const int chunk = blockIdx.x;
    const int vh = blockIdx.y;
    const int t0 = chunk * V27_CK;
    const int c_len = min(V27_CK, B - t0);
    if (chunk >= num_chunks || vh >= 32 || c_len <= 0) return;

    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t hb = (size_t)chunk * 32 + vh;

    if (warp == 0) {
        float gv = 0.0f;
        float bv = 0.0f;
        if (lane < c_len) {
            const float a_exp = -__expf(__bfloat162float(A_log[vh]));
            const float xa = a_proj[(size_t)(t0 + lane) * 32 + vh] + __bfloat162float(dt_bias[vh]);
            const float sp = (xa > 20.0f) ? xa : log1pf(__expf(xa));
            gv = a_exp * sp;
            bv = sigmoid_f(b_proj[(size_t)(t0 + lane) * 32 + vh]);
        }
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float up = __shfl_up_sync(0xffffffffu, gv, off);
            if (lane >= off) gv += up;
        }
        if (lane < V27_CK) {
            s_G[lane] = gv;
            s_beta[lane] = bv;
            ws_g[hb * V27_CK + lane] = gv;
        }
    }

    const bool write_qk = (vh & 1) == 0;
    #pragma unroll 1
    for (int i = warp; i < V27_CK; i += 4) {
        float4 qn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 kn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i < c_len) {
            const float* row = qkv + (size_t)(t0 + i) * 8192;
            const float4 qr = *reinterpret_cast<const float4*>(row + kh * 128 + (lane << 2));
            const float4 kr = *reinterpret_cast<const float4*>(row + 2048 + kh * 128 + (lane << 2));
            const float inv_q = rsqrtf(warp_reduce_sum_all_sm120(
                fmaf(qr.x, qr.x, fmaf(qr.y, qr.y, fmaf(qr.z, qr.z, qr.w * qr.w)))) + 1e-6f);
            const float inv_k = rsqrtf(warp_reduce_sum_all_sm120(
                fmaf(kr.x, kr.x, fmaf(kr.y, kr.y, fmaf(kr.z, kr.z, kr.w * kr.w)))) + 1e-6f);
            qn = make_float4(qr.x * inv_q, qr.y * inv_q, qr.z * inv_q, qr.w * inv_q);
            kn = make_float4(kr.x * inv_k, kr.y * inv_k, kr.z * inv_k, kr.w * inv_k);
        }
        *reinterpret_cast<float4*>(&s_q[i][lane << 2]) = qn;
        *reinterpret_cast<float4*>(&s_k[i][lane << 2]) = kn;
        if (write_qk) {
            const size_t off = (((size_t)chunk * 16 + kh) * V27_CK + i) * 128 + (lane << 2);
            *reinterpret_cast<float4*>(ws_q + off) = qn;
            *reinterpret_cast<float4*>(ws_k + off) = kn;
        }
    }
    __syncthreads();

    {
        const int i = tid >> 3;
        const int j0 = (tid & 7) << 1;
        float kk0 = 0.0f;
        float kk1 = 0.0f;
        float qk0 = 0.0f;
        float qk1 = 0.0f;
        #pragma unroll 8
        for (int d = 0; d < 128; ++d) {
            const float ki = s_k[i][d];
            const float qi = s_q[i][d];
            const float ka = s_k[j0][d];
            const float kb = s_k[j0 + 1][d];
            kk0 = fmaf(ki, ka, kk0);
            kk1 = fmaf(ki, kb, kk1);
            qk0 = fmaf(qi, ka, qk0);
            qk1 = fmaf(qi, kb, qk1);
        }
        const float gi = s_G[i];
        const float bi = s_beta[i];
        const float ea = __expf(gi - s_G[j0]);
        const float eb = __expf(gi - s_G[j0 + 1]);
        s_L[i][j0] = (j0 < i) ? bi * ea * kk0 : 0.0f;
        s_L[i][j0 + 1] = (j0 + 1 < i) ? bi * eb * kk1 : 0.0f;
        float* mqk_row = ws_mqk + (hb * V27_CK + i) * V27_CK;
        mqk_row[j0] = (j0 <= i) ? ea * qk0 : 0.0f;
        mqk_row[j0 + 1] = (j0 + 1 <= i) ? eb * qk1 : 0.0f;
    }
    __syncthreads();

    if (warp == 0) {
        const int j = lane & 15;
        float t[16];
        #pragma unroll
        for (int i = 0; i < V27_CK; ++i) {
            float sum = 0.0f;
            #pragma unroll
            for (int m = 0; m < i; ++m) sum = fmaf(s_L[i][m], t[m], sum);
            t[i] = (i == j) ? 1.0f : ((i > j) ? -sum : 0.0f);
        }
        if (lane < V27_CK) {
            const float bj = s_beta[j];
            #pragma unroll
            for (int i = 0; i < V27_CK; ++i) ws_solve[(hb * V27_CK + i) * V27_CK + j] = t[i] * bj;
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// V27-3: chunk-16 GDN prefill recurrence + fused RMSNorm + sigmoid(z) gate, with optional
// parallel-V column tiling over gridDim.y.
// ============================================================================
// Launch contract (the 12-argument ABI is unchanged):
//   Grid: (32, gridDim.y, 1) with gridDim.y in {1, 2, 4, 8}, Block: (256, 1, 1).
//   Block (vh, by) owns value columns [dv_off, dv_off + dv_tile) of head vh, where
//   dv_tile = 128 / gridDim.y and dv_off = blockIdx.y * dv_tile: its columns of S (state), V, Y
//   and out. Warps 0 .. dv_tile / 16 - 1 run the recurrence (16 value rows each, the same
//   per-column instruction sequence as gridDim.y == 1, so every column is bit-identical across
//   tilings); the remaining warps only help stage K / Q / solve / mqk.
//   - norm_w != nullptr (requires gridDim.y == 1): out = RMSNorm(y) * norm_w * sigmoid(z), fused
//     in place exactly as before (the RMS needs all 128 columns of the head).
//   - norm_w == nullptr (any gridDim.y): out = raw y for the block's columns; z is not read.
//     Follow with `gdn_rmsnorm_silu_gate_d128` (grid (32, B, 1), block 32, in place on out) to
//     apply the per-head RMSNorm * norm_w * sigmoid(z). No inter-block barriers or atomics.
//   Any other configuration (gridDim.y not in {1, 2, 4, 8}, or gridDim.y > 1 with norm_w set)
//   returns without writing.
//   Recommended prefill launch: (32, 4, 1) x 256 with norm_w = nullptr (128 CTAs), then
//   gdn_rmsnorm_silu_gate_d128.
// The head's state lives transposed in FP32 registers for the whole prefill: warp w owns value
// rows v = 16w + g, 16w + g + 8 and every key column, s_acc[n][0..3] = S[8n + 2tq (+1)][v_lo / v_hi]
// (64 registers, the m16n8 accumulator layout of S^T). That layout is also the m16n8k16 A-operand
// layout, so P^T = S^T K^T and (Q S)^T = S^T Q^T read S straight from registers, and the
// per-warp 16 x 16 tiles R^T, Delta^T are reused as A operands the same way. Only K / Q (row
// and transposed), solve, mqk and the output tile go through shared memory. Per chunk:
//   P^T, QS^T (8 k-steps x 2 t-tiles), R^T = V^T - P^T diag(exp(G)),
//   Delta^T = R^T solve^T, Y^T = QS^T diag(exp(G)) + Delta^T mqk^T,
//   S^T = exp(G_15) S^T + (Delta^T diag(exp(G_15 - G))) K (16 k-tiles),
// all in split-BF16 (3 MMAs each), then 16 rows of y / sqrt(128) -> RMSNorm * norm_w * sigmoid(z)
// with float4 loads / stores (warp w finalizes rows 2w, 2w + 1). The final state is stored as BF16.
// Static SMEM: 41,280 B.
extern "C" __global__ __launch_bounds__(256, 1) void gdn_prefill_tc_chunk16_recur_v27_sm120(
    const float* __restrict__ ws_q,            // [num_chunks, 16, 16, 128]
    const float* __restrict__ ws_k,            // [num_chunks, 16, 16, 128]
    const float* __restrict__ ws_g,            // [num_chunks, 32, 16]
    const float* __restrict__ ws_solve,        // [num_chunks, 32, 16, 16]
    const float* __restrict__ ws_mqk,          // [num_chunks, 32, 16, 16]
    const float* __restrict__ qkv,             // [B, 8192] (V at 4096 + vh * 128)
    const float* __restrict__ z,               // [B, 32, 128]
    const __nv_bfloat16* __restrict__ norm_w,  // [128] (non-shifted), nullptr -> raw y out
    __nv_bfloat16* __restrict__ ssm_state,     // [32, 128, 128] bf16 [k][v] (in / out)
    float* __restrict__ out,                   // [B, 32, 128]
    int B,
    int num_chunks
) {
    __shared__ __align__(16) __nv_bfloat16 s_kh[V27_CK][V27_GDN_LD];
    __shared__ __align__(16) __nv_bfloat16 s_kl[V27_CK][V27_GDN_LD];
    __shared__ __align__(16) __nv_bfloat16 s_qh[V27_CK][V27_GDN_LD];
    __shared__ __align__(16) __nv_bfloat16 s_ql[V27_CK][V27_GDN_LD];
    __shared__ __align__(16) __nv_bfloat16 s_kth[128][V27_GDN_TLD];
    __shared__ __align__(16) __nv_bfloat16 s_ktl[128][V27_GDN_TLD];
    __shared__ __align__(16) __nv_bfloat16 s_solh[V27_CK][V27_GDN_TLD];
    __shared__ __align__(16) __nv_bfloat16 s_soll[V27_CK][V27_GDN_TLD];
    __shared__ __align__(16) __nv_bfloat16 s_mqkh[V27_CK][V27_GDN_TLD];
    __shared__ __align__(16) __nv_bfloat16 s_mqkl[V27_CK][V27_GDN_TLD];
    __shared__ __align__(16) float s_y[V27_CK][V27_GDN_YLD];
    __shared__ float s_G[V27_CK];

    pdl_wait_primary();

    const int vh = blockIdx.x;
    const bool fused_norm = norm_w != nullptr;
    if (vh >= 32 || B <= 0 || num_chunks <= 0 || (128 % (int)gridDim.y) != 0 || gridDim.y > 8 || (gridDim.y > 1 && fused_norm)) return;

    const int dv_tile = 128 / (int)gridDim.y;
    const int dv_off = (int)blockIdx.y * dv_tile;
    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const bool mma_warp = warp < (dv_tile >> 4);
    const int v_lo = dv_off + warp * 16 + g;
    const int v_hi = v_lo + 8;
    const float q_scale = rsqrtf(128.0f);
    __nv_bfloat16* head_state = ssm_state + (size_t)vh * (128 * 128);

    float s_acc[16][4];
    if (mma_warp) {
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            const int k0 = n * 8 + (tq << 1);
            s_acc[n][0] = __bfloat162float(head_state[(size_t)k0 * 128 + v_lo]);
            s_acc[n][1] = __bfloat162float(head_state[(size_t)(k0 + 1) * 128 + v_lo]);
            s_acc[n][2] = __bfloat162float(head_state[(size_t)k0 * 128 + v_hi]);
            s_acc[n][3] = __bfloat162float(head_state[(size_t)(k0 + 1) * 128 + v_hi]);
        }
    }
    float2 nw01 = make_float2(0.0f, 0.0f);
    float2 nw23 = nw01;
    if (fused_norm) {
        const uint2 nw_raw = *reinterpret_cast<const uint2*>(norm_w + (lane << 2));
        nw01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw_raw.x));
        nw23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&nw_raw.y));
    }

    #pragma unroll 1
    for (int c = 0; c < num_chunks; ++c) {
        const int t0 = c * V27_CK;
        const int c_len = min(V27_CK, B - t0);
        if (c_len <= 0) break;
        const size_t kq_base = ((size_t)c * 16 + kh) * (V27_CK * 128);
        const size_t hb = (size_t)c * 32 + vh;

        // V^T in the accumulator layout: vr[nt][e] = V[t = 8nt + 2tq + (e & 1)][e < 2 ? v_lo : v_hi].
        float vr[2][4];
        if (mma_warp) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int t = nt * 8 + (tq << 1) + (e & 1);
                    const int v = (e < 2) ? v_lo : v_hi;
                    vr[nt][e] = (t < c_len) ? qkv[(size_t)(t0 + t) * 8192 + 4096 + vh * 128 + v] : 0.0f;
                }
            }
        }

        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 256;
            const int t = idx >> 5;
            const int d = (idx & 31) << 2;
            const float4 kv = *reinterpret_cast<const float4*>(ws_k + kq_base + (size_t)t * 128 + d);
            const float4 qv = *reinterpret_cast<const float4*>(ws_q + kq_base + (size_t)t * 128 + d);
            uint32_t h0, l0, h1, l1;
            split_pack_bf16x2_v27(kv.x, kv.y, h0, l0);
            split_pack_bf16x2_v27(kv.z, kv.w, h1, l1);
            *reinterpret_cast<uint2*>(&s_kh[t][d]) = make_uint2(h0, h1);
            *reinterpret_cast<uint2*>(&s_kl[t][d]) = make_uint2(l0, l1);
            split_pack_bf16x2_v27(qv.x, qv.y, h0, l0);
            split_pack_bf16x2_v27(qv.z, qv.w, h1, l1);
            *reinterpret_cast<uint2*>(&s_qh[t][d]) = make_uint2(h0, h1);
            *reinterpret_cast<uint2*>(&s_ql[t][d]) = make_uint2(l0, l1);
            split_bf16_v27(kv.x, s_kth[d][kt_swz_v27(d, t)], s_ktl[d][kt_swz_v27(d, t)]);
            split_bf16_v27(kv.y, s_kth[d + 1][kt_swz_v27(d + 1, t)], s_ktl[d + 1][kt_swz_v27(d + 1, t)]);
            split_bf16_v27(kv.z, s_kth[d + 2][kt_swz_v27(d + 2, t)], s_ktl[d + 2][kt_swz_v27(d + 2, t)]);
            split_bf16_v27(kv.w, s_kth[d + 3][kt_swz_v27(d + 3, t)], s_ktl[d + 3][kt_swz_v27(d + 3, t)]);
        }
        {
            const int i = tid >> 4;
            const int j = tid & 15;
            split_bf16_v27(ws_solve[(hb * V27_CK + i) * V27_CK + j], s_solh[i][j], s_soll[i][j]);
            split_bf16_v27(ws_mqk[(hb * V27_CK + i) * V27_CK + j], s_mqkh[i][j], s_mqkl[i][j]);
        }
        if (tid < V27_CK) s_G[tid] = ws_g[hb * V27_CK + tid];
        __syncthreads();

        if (mma_warp) {
            // P^T = S^T K^T and (Q S)^T = S^T Q^T.
            float pacc[2][4];
            float qacc[2][4];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    pacc[nt][e] = 0.0f;
                    qacc[nt][e] = 0.0f;
                }
            }
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                uint32_t ah[4];
                uint32_t al[4];
                split_pack_bf16x2_v27(s_acc[2 * ks][0], s_acc[2 * ks][1], ah[0], al[0]);
                split_pack_bf16x2_v27(s_acc[2 * ks][2], s_acc[2 * ks][3], ah[1], al[1]);
                split_pack_bf16x2_v27(s_acc[2 * ks + 1][0], s_acc[2 * ks + 1][1], ah[2], al[2]);
                split_pack_bf16x2_v27(s_acc[2 * ks + 1][2], s_acc[2 * ks + 1][3], ah[3], al[3]);
                const int kc = ks * 16 + (tq << 1);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int t = nt * 8 + g;
                    mma_bf16x3_v27(ah, al,
                                   ld_bf16x2_v27(&s_kh[t][kc]), ld_bf16x2_v27(&s_kh[t][kc + 8]),
                                   ld_bf16x2_v27(&s_kl[t][kc]), ld_bf16x2_v27(&s_kl[t][kc + 8]), pacc[nt]);
                    mma_bf16x3_v27(ah, al,
                                   ld_bf16x2_v27(&s_qh[t][kc]), ld_bf16x2_v27(&s_qh[t][kc + 8]),
                                   ld_bf16x2_v27(&s_ql[t][kc]), ld_bf16x2_v27(&s_ql[t][kc + 8]), qacc[nt]);
                }
            }

            const float g_last = s_G[V27_CK - 1];
            float pre[2][2];
            float suf[2][2];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float gt = s_G[nt * 8 + (tq << 1) + h];
                    pre[nt][h] = __expf(gt);
                    suf[nt][h] = __expf(g_last - gt);
                }
            }

            // R^T = V^T - P^T diag(exp(G)), Delta^T = R^T solve^T.
            uint32_t ah[4];
            uint32_t al[4];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) pacc[nt][e] = vr[nt][e] - pre[nt][e & 1] * pacc[nt][e];
            }
            split_pack_bf16x2_v27(pacc[0][0], pacc[0][1], ah[0], al[0]);
            split_pack_bf16x2_v27(pacc[0][2], pacc[0][3], ah[1], al[1]);
            split_pack_bf16x2_v27(pacc[1][0], pacc[1][1], ah[2], al[2]);
            split_pack_bf16x2_v27(pacc[1][2], pacc[1][3], ah[3], al[3]);
            float dacc[2][4];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int t = nt * 8 + g;
                #pragma unroll
                for (int e = 0; e < 4; ++e) dacc[nt][e] = 0.0f;
                mma_bf16x3_v27(ah, al,
                               ld_bf16x2_v27(&s_solh[t][tq << 1]), ld_bf16x2_v27(&s_solh[t][(tq << 1) + 8]),
                               ld_bf16x2_v27(&s_soll[t][tq << 1]), ld_bf16x2_v27(&s_soll[t][(tq << 1) + 8]), dacc[nt]);
            }

            // Y^T = QS^T diag(exp(G)) + Delta^T mqk^T -> s_y[t][v] (scaled by 1 / sqrt(128)).
            split_pack_bf16x2_v27(dacc[0][0], dacc[0][1], ah[0], al[0]);
            split_pack_bf16x2_v27(dacc[0][2], dacc[0][3], ah[1], al[1]);
            split_pack_bf16x2_v27(dacc[1][0], dacc[1][1], ah[2], al[2]);
            split_pack_bf16x2_v27(dacc[1][2], dacc[1][3], ah[3], al[3]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int t = nt * 8 + g;
                #pragma unroll
                for (int e = 0; e < 4; ++e) qacc[nt][e] *= pre[nt][e & 1];
                mma_bf16x3_v27(ah, al,
                               ld_bf16x2_v27(&s_mqkh[t][tq << 1]), ld_bf16x2_v27(&s_mqkh[t][(tq << 1) + 8]),
                               ld_bf16x2_v27(&s_mqkl[t][tq << 1]), ld_bf16x2_v27(&s_mqkl[t][(tq << 1) + 8]), qacc[nt]);
                const int ty = nt * 8 + (tq << 1);
                s_y[ty][v_lo] = qacc[nt][0] * q_scale;
                s_y[ty + 1][v_lo] = qacc[nt][1] * q_scale;
                s_y[ty][v_hi] = qacc[nt][2] * q_scale;
                s_y[ty + 1][v_hi] = qacc[nt][3] * q_scale;
            }

            // S^T = exp(G_15) S^T + (Delta^T diag(exp(G_15 - G))) K.
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) dacc[nt][e] *= suf[nt][e & 1];
            }
            split_pack_bf16x2_v27(dacc[0][0], dacc[0][1], ah[0], al[0]);
            split_pack_bf16x2_v27(dacc[0][2], dacc[0][3], ah[1], al[1]);
            split_pack_bf16x2_v27(dacc[1][0], dacc[1][1], ah[2], al[2]);
            split_pack_bf16x2_v27(dacc[1][2], dacc[1][3], ah[3], al[3]);
            const float dec_last = __expf(g_last);
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                const int kr = n * 8 + g;
                #pragma unroll
                for (int e = 0; e < 4; ++e) s_acc[n][e] *= dec_last;
                const int k0c = kt_swz_v27(kr, tq << 1);
                const int k1c = kt_swz_v27(kr, (tq << 1) + 8);
                mma_bf16x3_v27(ah, al,
                               ld_bf16x2_v27(&s_kth[kr][k0c]), ld_bf16x2_v27(&s_kth[kr][k1c]),
                               ld_bf16x2_v27(&s_ktl[kr][k0c]), ld_bf16x2_v27(&s_ktl[kr][k1c]), s_acc[n]);
            }
        }
        __syncthreads();

        // The next chunk rewrites s_y only after its staging barrier, which every warp reaches
        // after finishing these rows.
        if (fused_norm) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int t = warp * 2 + h;
                if (t < c_len) {
                    const float4 y = *reinterpret_cast<const float4*>(&s_y[t][lane << 2]);
                    const float ss = warp_reduce_sum_all_sm120(fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w))));
                    const float inv_rms = rsqrtf(ss * (1.0f / 128.0f) + 1e-6f);
                    const size_t o = (size_t)(t0 + t) * 4096 + (size_t)vh * 128 + (lane << 2);
                    const float4 zv = *reinterpret_cast<const float4*>(z + o);
                    float4 res;
                    res.x = y.x * inv_rms * nw01.x * sigmoid_f(zv.x);
                    res.y = y.y * inv_rms * nw01.y * sigmoid_f(zv.y);
                    res.z = y.z * inv_rms * nw23.x * sigmoid_f(zv.z);
                    res.w = y.w * inv_rms * nw23.y * sigmoid_f(zv.w);
                    *reinterpret_cast<float4*>(out + o) = res;
                }
            }
        } else {
            // Raw y for this block's columns: dv_tile / 4 float4 per row, 16 rows.
            const int row_f4 = dv_tile >> 2;
            for (int idx = tid; idx < V27_CK * row_f4; idx += 256) {
                const int t = idx / row_f4;
                const int v = dv_off + ((idx - t * row_f4) << 2);
                if (t < c_len) {
                    *reinterpret_cast<float4*>(out + (size_t)(t0 + t) * 4096 + (size_t)vh * 128 + v) =
                        *reinterpret_cast<const float4*>(&s_y[t][v]);
                }
            }
        }
    }

    if (mma_warp) {
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            const int k0 = n * 8 + (tq << 1);
            head_state[(size_t)k0 * 128 + v_lo] = __float2bfloat16_rn(s_acc[n][0]);
            head_state[(size_t)(k0 + 1) * 128 + v_lo] = __float2bfloat16_rn(s_acc[n][1]);
            head_state[(size_t)k0 * 128 + v_hi] = __float2bfloat16_rn(s_acc[n][2]);
            head_state[(size_t)(k0 + 1) * 128 + v_hi] = __float2bfloat16_rn(s_acc[n][3]);
        }
    }

    pdl_launch_dependents();
}
