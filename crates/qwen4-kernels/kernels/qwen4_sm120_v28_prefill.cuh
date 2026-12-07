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
// V28-1: chunk-16 GDN prefill recurrence, full-warp parallel-V (raw y out).
// ============================================================================
// Launch contract (the 12-argument ABI of gdn_prefill_tc_chunk16_recur_v27_sm120):
//   Grid: (32, 4, 1) = 128 CTAs, Block: (128, 1, 1), norm_w = nullptr (z is not read).
//   CTA (vh, by) owns value columns dv_off = by * 32 .. +31 of head vh; warp w owns the 8 columns
//   dv_off + 8w .. +7, the N = 8 of one m16n8k16, so all 4 warps run every GEMM. It writes raw
//   y = S^T q / sqrt(128) for its columns into out [B, 32, 128] and its columns of the final
//   state into ssm_state; follow with `gdn_rmsnorm_silu_gate_d128` (grid (32, B, 1), block 32, in
//   place on out). Any other launch shape, or norm_w != nullptr, returns without writing.
// The state slice S[k = 0..127][8 columns] lives in FP32 registers for the whole prefill in the
// m16n8 accumulator layout: s_acc[mt][0..3] = S[16mt + g (+8)][col 2tq (+1)], 32 registers.
// Per chunk (all GEMMs split-BF16, 3 MMAs each, same chunk algebra as V27 untransposed):
//   P = K S0, QS = Q S0          (8 k-steps; S0 tile mt = k-step mt as the B operand)
//   R = V - diag(exp(G)) P, Delta = solve R, Y = diag(exp(G)) QS + mqk Delta,
//   S = exp(G_15) S + K^T (diag(exp(G_15 - G)) Delta)   (8 m-tiles of key rows).
// R, Delta and diag(suf) Delta are accumulator tiles turned into B operands by movmatrix.trans
// (acc_to_bfrag_bf16x3_v28). Y leaves straight from the accumulators as float2 stores.
// Static SMEM: 32,832 B.
extern "C" __global__ __launch_bounds__(128, 2) void gdn_prefill_tc_chunk16_recur_v28_sm120(
    const float* __restrict__ ws_q,            // [num_chunks, 16, 16, 128]
    const float* __restrict__ ws_k,            // [num_chunks, 16, 16, 128]
    const float* __restrict__ ws_g,            // [num_chunks, 32, 16]
    const float* __restrict__ ws_solve,        // [num_chunks, 32, 16, 16]
    const float* __restrict__ ws_mqk,          // [num_chunks, 32, 16, 16]
    const float* __restrict__ qkv,             // [B, 8192] (V at 4096 + vh * 128)
    const float* __restrict__ z,               // [B, 32, 128] (not read: raw y out)
    const __nv_bfloat16* __restrict__ norm_w,  // must be nullptr
    __nv_bfloat16* __restrict__ ssm_state,     // [32, 128, 128] bf16 [k][v] (in / out)
    float* __restrict__ out,                   // [B, 32, 128] raw y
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
    __shared__ float s_G[V27_CK];

    pdl_wait_primary();

    const int vh = blockIdx.x;
    if (vh >= 32 || B <= 0 || num_chunks <= 0 || (gridDim.y != 3u && gridDim.y != 4u) || blockDim.x != 128u || norm_w != nullptr) return;

    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int tile_beg = (gridDim.y == 3u)
        ? ((blockIdx.y == 0u) ? 0 : ((blockIdx.y == 1u) ? 48 : 96))
        : ((int)blockIdx.y * V28_GDN_DV_TILE);
    const int tile_end = (gridDim.y == 3u)
        ? ((blockIdx.y == 0u) ? 48 : ((blockIdx.y == 1u) ? 96 : 128))
        : (tile_beg + V28_GDN_DV_TILE);
    const int v_col0 = tile_beg + warp * 8 + (tq << 1);
    const int v_col1 = tile_beg + 32 + warp * 8 + (tq << 1);
    // Block-uniform pass count so every warp enters __syncthreads() together while keeping
    // only a single s_acc[8][4] register tile (0 bytes stack / 0 spills on sm_121a!).
    const int max_sub = (gridDim.y == 3u && blockIdx.y < 2u) ? 2 : 1;
    const float q_scale = rsqrtf(128.0f);
    __nv_bfloat16* head_state = ssm_state + (size_t)vh * (128 * 128);

    for (int sub = 0; sub < max_sub; ++sub) {
        const int vc = (sub == 0) ? v_col0 : v_col1;
        const bool active = (vc < tile_end);
        const float* v_head = qkv + 4096 + vh * 128 + vc;
        float* out_head = out + (size_t)vh * 128 + vc;

        float s_acc[8][4];
        if (active) {
            #pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                const int k0 = mt * 16 + g;
                const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(head_state + (size_t)k0 * 128 + vc));
                const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(head_state + (size_t)(k0 + 8) * 128 + vc));
                s_acc[mt][0] = lo.x;
                s_acc[mt][1] = lo.y;
                s_acc[mt][2] = hi.x;
                s_acc[mt][3] = hi.y;
            }
        }

        #pragma unroll 1
        for (int c = 0; c < num_chunks; ++c) {
            const int t0 = c * V27_CK;
            const int c_len = min(V27_CK, B - t0);
            if (c_len <= 0) break;
            const size_t kq_base = ((size_t)c * 16 + kh) * (V27_CK * 128);
            const size_t hb = (size_t)c * 32 + vh;

            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int idx = tid + pass * 128;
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
            #pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int idx = tid + pass * 128;
                const int i = idx >> 4;
                const int j = idx & 15;
                split_bf16_v27(ws_solve[(hb * V27_CK + i) * V27_CK + j], s_solh[i][j], s_soll[i][j]);
                split_bf16_v27(ws_mqk[(hb * V27_CK + i) * V27_CK + j], s_mqkh[i][j], s_mqkl[i][j]);
            }
            if (tid < V27_CK) s_G[tid] = ws_g[hb * V27_CK + tid];
            __syncthreads();

            if (active) {
                const float g_last = s_G[V27_CK - 1];
                const float g_lo = s_G[g];
                const float g_hi = s_G[g + 8];
                const float pre_lo = __expf(g_lo);
                const float pre_hi = __expf(g_hi);
                const float suf_lo = __expf(g_last - g_lo);
                const float suf_hi = __expf(g_last - g_hi);
                const float dec_last = __expf(g_last);

                float2 v_lo = make_float2(0.0f, 0.0f);
                float2 v_hi = v_lo;
                if (g < c_len) v_lo = *reinterpret_cast<const float2*>(v_head + (size_t)(t0 + g) * 8192);
                if (g + 8 < c_len) v_hi = *reinterpret_cast<const float2*>(v_head + (size_t)(t0 + g + 8) * 8192);

                uint32_t ah[4];
                uint32_t al[4];
                uint32_t bh0, bh1, bl0, bl1;

                // P = K S0 and QS = Q S0.
                float pacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float qacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    acc_to_bfrag_bf16x3_v28(s_acc[ks], bh0, bh1, bl0, bl1);
                    lds_afrag_bf16x3_v28(&s_kh[0][0], &s_kl[0][0], V27_GDN_LD, 0, ks * 16, g, tq, ah, al);
                    mma_bf16x3_v27(ah, al, bh0, bh1, bl0, bl1, pacc);
                    lds_afrag_bf16x3_v28(&s_qh[0][0], &s_ql[0][0], V27_GDN_LD, 0, ks * 16, g, tq, ah, al);
                    mma_bf16x3_v27(ah, al, bh0, bh1, bl0, bl1, qacc);
                }

                // R = V - diag(exp(G)) P, Delta = solve R.
                pacc[0] = v_lo.x - pre_lo * pacc[0];
                pacc[1] = v_lo.y - pre_lo * pacc[1];
                pacc[2] = v_hi.x - pre_hi * pacc[2];
                pacc[3] = v_hi.y - pre_hi * pacc[3];
                acc_to_bfrag_bf16x3_v28(pacc, bh0, bh1, bl0, bl1);
                lds_afrag_bf16x3_v28(&s_solh[0][0], &s_soll[0][0], V27_GDN_TLD, 0, 0, g, tq, ah, al);
                float dacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                mma_bf16x3_v27(ah, al, bh0, bh1, bl0, bl1, dacc);

                // Y = diag(exp(G)) QS + mqk Delta, scaled by 1 / sqrt(128).
                acc_to_bfrag_bf16x3_v28(dacc, bh0, bh1, bl0, bl1);
                lds_afrag_bf16x3_v28(&s_mqkh[0][0], &s_mqkl[0][0], V27_GDN_TLD, 0, 0, g, tq, ah, al);
                qacc[0] *= pre_lo;
                qacc[1] *= pre_lo;
                qacc[2] *= pre_hi;
                qacc[3] *= pre_hi;
                mma_bf16x3_v27(ah, al, bh0, bh1, bl0, bl1, qacc);
                if (g < c_len) {
                    *reinterpret_cast<float2*>(out_head + (size_t)(t0 + g) * 4096) =
                        make_float2(qacc[0] * q_scale, qacc[1] * q_scale);
                }
                if (g + 8 < c_len) {
                    *reinterpret_cast<float2*>(out_head + (size_t)(t0 + g + 8) * 4096) =
                        make_float2(qacc[2] * q_scale, qacc[3] * q_scale);
                }

                // S = exp(G_15) S + K^T (diag(exp(G_15 - G)) Delta).
                dacc[0] *= suf_lo;
                dacc[1] *= suf_lo;
                dacc[2] *= suf_hi;
                dacc[3] *= suf_hi;
                acc_to_bfrag_bf16x3_v28(dacc, bh0, bh1, bl0, bl1);
                #pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    lds_afrag_bf16x3_v28<true>(&s_kth[0][0], &s_ktl[0][0], V27_GDN_TLD, mt * 16, 0, g, tq, ah, al);
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) s_acc[mt][e] *= dec_last;
                    mma_bf16x3_v27(ah, al, bh0, bh1, bl0, bl1, s_acc[mt]);
                }
            }
            // The next chunk restages shared memory only after every warp finished reading it.
            __syncthreads();
        }

        if (active) {
            #pragma unroll
            for (int mt = 0; mt < 8; ++mt) {
                const int k0 = mt * 16 + g;
                *reinterpret_cast<__nv_bfloat162*>(head_state + (size_t)k0 * 128 + vc) =
                    __floats2bfloat162_rn(s_acc[mt][0], s_acc[mt][1]);
                *reinterpret_cast<__nv_bfloat162*>(head_state + (size_t)(k0 + 8) * 128 + vc) =
                    __floats2bfloat162_rn(s_acc[mt][2], s_acc[mt][3]);
            }
        }
    }

    pdl_launch_dependents();
}
