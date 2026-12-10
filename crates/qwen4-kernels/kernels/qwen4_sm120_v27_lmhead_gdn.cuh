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
