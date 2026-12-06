// V28 (Wave 4A-2, Blackwell sm_120a / sm_121a): two prefill bottleneck kernels rebuilt so every
// warp does Tensor Core work.
//
//   1. gdn_prefill_tc_chunk16_recur_v28_sm120: the V27 chunk-16 Gated DeltaNet recurrence
//      (same 12-argument ABI, same ws_* inputs from gdn_prefill_tc_chunk16_prep_v27_sm120) with
//      the value columns split so that each of the 4 warps owns exactly 8 = the N width of one
//      mma.m16n8k16. V27 at gridDim.y = 4 runs 2 of its 8 warps on math; here all 4 are.
//   2. qsa_indexer_score_topk_union_v28_sm120 + full_attn_flash_fp8_qsa_union_prefill_v28_sm120:
//      QSA sparse prefill where 16 adjacent queries share one top-512 block selection (the tile
//      max of the per-query V26 scores, with the tile's own local blocks forced), scored on BF16
//      m16n8k16 Tensor Cores, and attention in which each dequantized 16-token FP8 K / V tile
//      serves 16 queries x 2 query heads (32 MMA rows) instead of 1 query x 8 heads.
//
// Included at the bottom of `qwen4_sm120.cu` after `qwen4_sm120_v27_lmhead_gdn.cuh`, so it reuses
// that translation unit's helpers (pdl_wait_primary / pdl_launch_dependents, sigmoid_f,
// v9p_mma_m16n8k16_bf16 via mma_bf16x3_v27, mma_m16n8k16_bf16_v17_sm120,
// mma_m16n8k16_f16_acc_v20_sm120, mma_m16n8k16_f16_v17_sm120, lds_u32_v20_sm120,
// pack_h2_v20_sm120, kv_tile_st_v20_sm120, ld_bf16x2_v27, split_bf16_v27, split_pack_bf16x2_v27,
// qsa_tile_kp_v26, qsa_kv_row_v26, qsa_kv_tile_ld_v26, qsa_kv_scale_ld_v26, and the macros
// V20_KV_STRIDE, V20_P_STRIDE, V26_QSA_SEL, V26_QSA_DENSE_LEN, V27_CK, V27_GDN_LD, V27_GDN_TLD)
// and includes no headers of its own.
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
#define V28_QT 16
#define V28_SC_LD 24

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
__device__ __forceinline__ void lds_afrag_bf16x3_v28(
    const __nv_bfloat16* hi, const __nv_bfloat16* lo, int ld, int r0, int c0, int g, int tq,
    uint32_t (&ah)[4], uint32_t (&al)[4]
) {
    const int o0 = (r0 + g) * ld + c0 + (tq << 1);
    const int o1 = o0 + 8 * ld;
    ah[0] = ld_bf16x2_v27(hi + o0);
    ah[1] = ld_bf16x2_v27(hi + o1);
    ah[2] = ld_bf16x2_v27(hi + o0 + 8);
    ah[3] = ld_bf16x2_v27(hi + o1 + 8);
    al[0] = ld_bf16x2_v27(lo + o0);
    al[1] = ld_bf16x2_v27(lo + o1);
    al[2] = ld_bf16x2_v27(lo + o0 + 8);
    al[3] = ld_bf16x2_v27(lo + o1 + 8);
}

__device__ __forceinline__ uint32_t pack_bf16x2_v28(float2 v) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(v.x, v.y);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Block-wide exclusive prefix count of `flag` (128 threads), plus the block total.
__device__ __forceinline__ void block_count_scan128_v28(bool flag, int32_t* s_w, int& excl, int& total) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const unsigned bal = __ballot_sync(0xffffffffu, flag);
    const int in_warp = __popc(bal & ((1u << lane) - 1u));
    if (lane == 0) s_w[warp] = __popc(bal);
    __syncthreads();
    int before = 0;
    int tot = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int c = s_w[w];
        before += (w < warp) ? c : 0;
        tot += c;
    }
    __syncthreads();
    excl = before + in_warp;
    total = tot;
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
    if (vh >= 32 || B <= 0 || num_chunks <= 0 || gridDim.y != 4u || blockDim.x != 128u || norm_w != nullptr) return;

    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int v_col = (int)blockIdx.y * V28_GDN_DV_TILE + warp * 8 + (tq << 1);
    const float q_scale = rsqrtf(128.0f);
    __nv_bfloat16* head_state = ssm_state + (size_t)vh * (128 * 128);
    const float* v_head = qkv + 4096 + vh * 128 + v_col;
    float* out_head = out + (size_t)vh * 128 + v_col;

    float s_acc[8][4];
    #pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        const int k0 = mt * 16 + g;
        const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(head_state + (size_t)k0 * 128 + v_col));
        const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(head_state + (size_t)(k0 + 8) * 128 + v_col));
        s_acc[mt][0] = lo.x;
        s_acc[mt][1] = lo.y;
        s_acc[mt][2] = hi.x;
        s_acc[mt][3] = hi.y;
    }

    #pragma unroll 1
    for (int c = 0; c < num_chunks; ++c) {
        const int t0 = c * V27_CK;
        const int c_len = min(V27_CK, B - t0);
        if (c_len <= 0) break;
        const size_t kq_base = ((size_t)c * 16 + kh) * (V27_CK * 128);
        const size_t hb = (size_t)c * 32 + vh;

        // V in the accumulator layout: rows t = g / g + 8, cols v_col, v_col + 1.
        float2 v_lo = make_float2(0.0f, 0.0f);
        float2 v_hi = v_lo;
        if (g < c_len) v_lo = *reinterpret_cast<const float2*>(v_head + (size_t)(t0 + g) * 8192);
        if (g + 8 < c_len) v_hi = *reinterpret_cast<const float2*>(v_head + (size_t)(t0 + g + 8) * 8192);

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
            split_bf16_v27(kv.x, s_kth[d][t], s_ktl[d][t]);
            split_bf16_v27(kv.y, s_kth[d + 1][t], s_ktl[d + 1][t]);
            split_bf16_v27(kv.z, s_kth[d + 2][t], s_ktl[d + 2][t]);
            split_bf16_v27(kv.w, s_kth[d + 3][t], s_ktl[d + 3][t]);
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

        const float g_last = s_G[V27_CK - 1];
        const float g_lo = s_G[g];
        const float g_hi = s_G[g + 8];
        const float pre_lo = __expf(g_lo);
        const float pre_hi = __expf(g_hi);
        const float suf_lo = __expf(g_last - g_lo);
        const float suf_hi = __expf(g_last - g_hi);

        // R = V - diag(exp(G)) P, Delta = solve R.
        pacc[0] = v_lo.x - pre_lo * pacc[0];
        pacc[1] = v_lo.y - pre_lo * pacc[1];
        pacc[2] = v_hi.x - pre_hi * pacc[2];
        pacc[3] = v_hi.y - pre_hi * pacc[3];
        acc_to_bfrag_bf16x3_v28(pacc, bh0, bh1, bl0, bl1);
        lds_afrag_bf16x3_v28(&s_solh[0][0], &s_soll[0][0], V27_GDN_TLD, 0, 0, g, tq, ah, al);
        float dacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_bf16x3_v27(ah, al, bh0, bh1, bl0, bl1, dacc);

        // Y = diag(exp(G)) QS + mqk Delta, scaled by 1 / sqrt(128), rows t0 + g and t0 + g + 8.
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
        const float dec_last = __expf(g_last);
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            lds_afrag_bf16x3_v28(&s_kth[0][0], &s_ktl[0][0], V27_GDN_TLD, mt * 16, 0, g, tq, ah, al);
            #pragma unroll
            for (int e = 0; e < 4; ++e) s_acc[mt][e] *= dec_last;
            mma_bf16x3_v27(ah, al, bh0, bh1, bl0, bl1, s_acc[mt]);
        }
        // The next chunk restages shared memory only after every warp finished reading it.
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < 8; ++mt) {
        const int k0 = mt * 16 + g;
        *reinterpret_cast<__nv_bfloat162*>(head_state + (size_t)k0 * 128 + v_col) =
            __floats2bfloat162_rn(s_acc[mt][0], s_acc[mt][1]);
        *reinterpret_cast<__nv_bfloat162*>(head_state + (size_t)(k0 + 8) * 128 + v_col) =
            __floats2bfloat162_rn(s_acc[mt][2], s_acc[mt][3]);
    }

    pdl_launch_dependents();
}

// ============================================================================
// V28-2: QSA indexer, one top-512 block selection per 16-query tile (BF16 Tensor Core scoring).
// ============================================================================
// Query tile qt covers rows q0 = 16 qt .. q_end - 1 (q_end = min(q0 + 16, B)) at positions
// start_pos + q0 .. p_last = start_pos + q_end - 1; L = min(p_last + 1, 4 max_blocks),
// nb = ceil(L / 4).
//   L <= 2048: selected_blocks[qt] = 0 .. nb-1 then -1 padding, num_selected = nb.
//   L >  2048: blocks blk_lo = min(start_pos + q0, L - 1) / 4 .. nb-1 hold the tile's own
//   positions and are forced (score 1e9). Every other block (visible to every query of the
//   tile) scores tile_score(blk) = max over live rows q of sum_h relu(bf16(q_h) . bf16(pk[blk]))
//   (FP32 accumulate), so a block important to any query of the tile survives. The exact 8-bit
//   radix top-512 of V26 then picks every block with key > T plus the lowest-index blocks with
//   key == T, written in ascending block order.
// Scoring: A = the tile's 4 heads x 16 queries in BF16 shared memory (head h = m-tile h), B = 8
// pooled keys per n-tile read straight from global (each element once per CTA), warp w takes
// n-tiles w, w + 4, ...: 32 MMAs per 8 blocks.
// Grid: (min(ceil(B / 16), 2 * num_SMs), 1, 1) grid-striding over tiles, Block: (128, 1, 1).
// Static SMEM: 18,472 B.
extern "C" __global__ __launch_bounds__(128, 2) void qsa_indexer_score_topk_union_v28_sm120(
    const float* __restrict__ idx_q,          // [B, 4, 128] f32 (qsa_indexer_prep_pool_v26_sm120)
    const float* __restrict__ pooled_k_cache, // [max_blocks, 128] f32 (the prefill slot)
    uint32_t* __restrict__ score_scratch,     // [gridDim.x, max_blocks] u32
    int32_t* __restrict__ selected_blocks,    // [ceil(B / 16), 512]
    int32_t* __restrict__ num_selected,       // [ceil(B / 16)]
    int start_pos,
    int max_blocks,
    int B
) {
    __shared__ __align__(16) __nv_bfloat16 s_q[4 * V28_QT][V27_GDN_LD];
    __shared__ uint32_t s_hist[256];
    __shared__ int32_t s_scan[2][4];
    __shared__ int32_t s_pick[2];

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int num_tiles = (B + V28_QT - 1) / V28_QT;
    uint32_t* keys = score_scratch + (size_t)blockIdx.x * max_blocks;

    #pragma unroll 1
    for (int qt = blockIdx.x; qt < num_tiles; qt += gridDim.x) {
        __syncthreads();
        const int q0 = qt * V28_QT;
        const int q_len = min(V28_QT, B - q0);
        const int p_last = start_pos + q0 + q_len - 1;
        const int seq_len = max(1, min(p_last + 1, max_blocks * 4));
        const int nb = (seq_len + 3) >> 2;
        int32_t* sel = selected_blocks + (size_t)qt * V26_QSA_SEL;

        if (seq_len <= V26_QSA_DENSE_LEN) {
            for (int j = tid; j < V26_QSA_SEL; j += 128) sel[j] = (j < nb) ? j : -1;
            if (tid == 0) num_selected[qt] = nb;
            continue;
        }

        const int blk_lo = min(start_pos + q0, seq_len - 1) >> 2;

        for (int i = tid; i < 4 * V28_QT * 64; i += 128) {
            const int row = i >> 6;
            const int d = (i & 63) << 1;
            const int qi = row & 15;
            float2 v = make_float2(0.0f, 0.0f);
            if (qi < q_len) v = *reinterpret_cast<const float2*>(idx_q + ((size_t)(q0 + qi) * 4 + (row >> 4)) * 128 + d);
            *reinterpret_cast<uint32_t*>(&s_q[row][d]) = pack_bf16x2_v28(v);
        }
        __syncthreads();

        const bool live_lo = g < q_len;
        const bool live_hi = g + 8 < q_len;
        #pragma unroll 1
        for (int n0 = warp * 8; n0 < blk_lo; n0 += 32) {
            const int blk_b = n0 + g;
            const float* kb = pooled_k_cache + (size_t)blk_b * 128 + (tq << 1);
            float acc[4][4];
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) acc[h][e] = 0.0f;
            }
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                float2 k0 = make_float2(0.0f, 0.0f);
                float2 k1 = k0;
                if (blk_b < blk_lo) {
                    k0 = __ldg(reinterpret_cast<const float2*>(kb + ks * 16));
                    k1 = __ldg(reinterpret_cast<const float2*>(kb + ks * 16 + 8));
                }
                const uint32_t b0 = pack_bf16x2_v28(k0);
                const uint32_t b1 = pack_bf16x2_v28(k1);
                const int kc = ks * 16 + (tq << 1);
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const int r = h * 16 + g;
                    mma_m16n8k16_bf16_v17_sm120(ld_bf16x2_v27(&s_q[r][kc]), ld_bf16x2_v27(&s_q[r + 8][kc]),
                                                ld_bf16x2_v27(&s_q[r][kc + 8]), ld_bf16x2_v27(&s_q[r + 8][kc + 8]),
                                                b0, b1, acc[h]);
                }
            }
            // acc[h][0, 1] = query g, blocks n0 + 2tq (+1); acc[h][2, 3] = query g + 8.
            const float s00 = fmaxf(acc[0][0], 0.0f) + fmaxf(acc[1][0], 0.0f) + fmaxf(acc[2][0], 0.0f) + fmaxf(acc[3][0], 0.0f);
            const float s01 = fmaxf(acc[0][1], 0.0f) + fmaxf(acc[1][1], 0.0f) + fmaxf(acc[2][1], 0.0f) + fmaxf(acc[3][1], 0.0f);
            const float s10 = fmaxf(acc[0][2], 0.0f) + fmaxf(acc[1][2], 0.0f) + fmaxf(acc[2][2], 0.0f) + fmaxf(acc[3][2], 0.0f);
            const float s11 = fmaxf(acc[0][3], 0.0f) + fmaxf(acc[1][3], 0.0f) + fmaxf(acc[2][3], 0.0f) + fmaxf(acc[3][3], 0.0f);
            float m0 = fmaxf(live_lo ? s00 : 0.0f, live_hi ? s10 : 0.0f);
            float m1 = fmaxf(live_lo ? s01 : 0.0f, live_hi ? s11 : 0.0f);
            #pragma unroll
            for (int off = 4; off < 32; off <<= 1) {
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, off));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, off));
            }
            if (g == 0) {
                // + 0 maps a -0 score to +0, so the u32 keys stay order-preserving.
                const int blk = n0 + (tq << 1);
                if (blk < blk_lo) keys[blk] = __float_as_uint(__fadd_rn(m0, 0.0f));
                if (blk + 1 < blk_lo) keys[blk + 1] = __float_as_uint(__fadd_rn(m1, 0.0f));
            }
        }
        for (int blk = blk_lo + tid; blk < nb; blk += 128) keys[blk] = __float_as_uint(1e9f);
        __syncthreads();

        uint32_t prefix = 0u;
        uint32_t mask = 0u;
        int remaining = V26_QSA_SEL;
        #pragma unroll 1
        for (int shift = 24; shift >= 0; shift -= 8) {
            s_hist[tid] = 0u;
            s_hist[tid + 128] = 0u;
            __syncthreads();
            for (int blk = tid; blk < nb; blk += 128) {
                const uint32_t key = keys[blk];
                if ((key & mask) == prefix) atomicAdd(&s_hist[(key >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                int cum = 0;
                int digit = 255;
                for (; digit > 0; --digit) {
                    const int cnt = (int)s_hist[digit];
                    if (cum + cnt >= remaining) break;
                    cum += cnt;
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
        for (int base = 0; base < nb; base += 128) {
            const int blk = base + tid;
            const uint32_t key = (blk < nb) ? keys[blk] : 0u;
            const bool gt = (blk < nb) && key > prefix;
            const bool eq = (blk < nb) && key == prefix;
            int eq_excl;
            int eq_tot;
            block_count_scan128_v28(eq, s_scan[0], eq_excl, eq_tot);
            const bool take = gt || (eq && (run_eq + eq_excl) < remaining);
            int tk_excl;
            int tk_tot;
            block_count_scan128_v28(take, s_scan[1], tk_excl, tk_tot);
            if (take) sel[run_take + tk_excl] = blk;
            run_eq += eq_tot;
            run_take += tk_tot;
        }
        if (tid == 0) num_selected[qt] = V26_QSA_SEL;
    }

    pdl_launch_dependents();
}

// ============================================================================
// V28-3: block-union sparse causal FP8 attention for prefill (FP16 m16n8k16 Tensor Cores).
// ============================================================================
// CTA (kvh, qt, hg): query rows q0 = 16 qt .. q0 + q_len - 1 (positions start_pos + q0 + qi) x
// query heads qh = 8 kvh + 2 hg + hl (hl = 0, 1) = 32 MMA rows m = 16 hl + qi, against the tile's
// shared selection selected_blocks[qt, 0 .. num_selected[qt]). Each 16-token K / V tile (4
// selected blocks, rows past p_last zero) is dequantized FP8 -> FP16 once for all 32 rows.
//   Q: per row FP16 with the V26 range guard (rows with |q| > 16384 are scaled into range and
//      the factor applied to the score), held in registers as A fragments (64 registers / thread)
//      after a two-pass stage through the K / V tile buffer.
//   S = Q K^T: warp w computes m-tile w >> 1 x n-tile w & 1 over the full 256 (16 k-steps), no
//      cross-warp reduction; scores pass through s_sc to the softmax rows.
//   Softmax: 4 threads per row x 4 columns; score = acc * q_scale_row * k_scale_tok; a column is
//      live when kv_pos >= 0 and kv_pos <= q_pos of that row (exact per-query causal mask inside
//      the tile's forced local blocks); online max / sum and the V26 per-row P * v_scale
//      normalization into FP16.
//   O += P V: warp w owns head dims 64w .. 64w + 63 (8 n-tiles) for both m-tiles, 64 FP32
//      accumulators.
// Output (V26 contract): out[((q0 + qi) * 16 + qh) * 256 + d] = softmax(q k^T) v * sigmoid(gate_in)
// over the same index; rows without a live key write 0. q_rot is pre-scaled by 1/sqrt(256).
// Grid: (2, ceil(B / 16), 4), Block: (128, 1, 1).
// Static SMEM: 13,760 B.
extern "C" __global__ __launch_bounds__(128, 2) void full_attn_flash_fp8_qsa_union_prefill_v28_sm120(
    const float* __restrict__ q_rot,             // [B, 16, 256] f32 (pre-scaled by 1/sqrt(256))
    const float* __restrict__ gate_in,           // [B, 16, 256] f32
    const uint8_t* __restrict__ k_cache_fp8,     // [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,          // [max_seq, 2] f32
    const uint8_t* __restrict__ v_cache_fp8,     // [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,          // [max_seq, 2] f32
    const int32_t* __restrict__ selected_blocks, // [ceil(B / 16), 512]
    const int32_t* __restrict__ num_selected,    // [ceil(B / 16)]
    float* __restrict__ out,                     // [B, 16, 256] f32
    int start_pos,
    int B
) {
    __shared__ __align__(16) __half s_kv[16 * V20_KV_STRIDE];
    __shared__ __align__(16) __half s_p[2 * V28_QT * V20_P_STRIDE];
    __shared__ __align__(16) float s_sc[2 * V28_QT][V28_SC_LD];
    __shared__ float s_qsc[2 * V28_QT];
    __shared__ float s_ksc[16];
    __shared__ float s_vsc[16];
    __shared__ int32_t s_kpos[16];
    __shared__ float s_alpha[2 * V28_QT];
    __shared__ float s_pvs[2 * V28_QT];
    __shared__ float s_lsum[2 * V28_QT];

    pdl_wait_primary();

    const int kvh = blockIdx.x;
    const int qt = blockIdx.y;
    const int hg = blockIdx.z;
    if (kvh < 2 && hg < 4 && qt * V28_QT < B) {
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int g = lane >> 2;
        const int t = lane & 3;
        const int q0 = qt * V28_QT;
        const int q_len = min(V28_QT, B - q0);
        const int p_last = start_pos + q0 + q_len - 1;
        const int ns = min(num_selected[qt], V26_QSA_SEL);
        const int32_t* sel_row = selected_blocks + (size_t)qt * V26_QSA_SEL;
        const int qh0 = kvh * 8 + hg * 2;

        uint32_t qf[16][4];
        #pragma unroll
        for (int hl = 0; hl < 2; ++hl) {
            #pragma unroll 1
            for (int r = 0; r < 4; ++r) {
                const int qi = (warp << 2) + r;
                float4 qa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 qb = qa;
                if (qi < q_len) {
                    const float4* src =
                        reinterpret_cast<const float4*>(q_rot + ((size_t)(q0 + qi) * 16 + qh0 + hl) * 256 + (lane << 3));
                    qa = src[0];
                    qb = src[1];
                }
                float qmax = fmaxf(fmaxf(fmaxf(fabsf(qa.x), fabsf(qa.y)), fmaxf(fabsf(qa.z), fabsf(qa.w))),
                                   fmaxf(fmaxf(fabsf(qb.x), fabsf(qb.y)), fmaxf(fabsf(qb.z), fabsf(qb.w))));
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) qmax = fmaxf(qmax, __shfl_xor_sync(0xffffffffu, qmax, off));
                const float inv = (qmax > 16384.0f) ? (16384.0f / qmax) : 1.0f;
                if (lane == 0) s_qsc[hl * V28_QT + qi] = (qmax > 16384.0f) ? (qmax / 16384.0f) : 1.0f;
                const __half2_raw h0 = __floats2half2_rn(qa.x * inv, qa.y * inv);
                const __half2_raw h1 = __floats2half2_rn(qa.z * inv, qa.w * inv);
                const __half2_raw h2 = __floats2half2_rn(qb.x * inv, qb.y * inv);
                const __half2_raw h3 = __floats2half2_rn(qb.z * inv, qb.w * inv);
                *reinterpret_cast<uint4*>(&s_kv[qi * V20_KV_STRIDE + (lane << 3)]) = make_uint4(
                    static_cast<uint32_t>(h0.x) | (static_cast<uint32_t>(h0.y) << 16),
                    static_cast<uint32_t>(h1.x) | (static_cast<uint32_t>(h1.y) << 16),
                    static_cast<uint32_t>(h2.x) | (static_cast<uint32_t>(h2.y) << 16),
                    static_cast<uint32_t>(h3.x) | (static_cast<uint32_t>(h3.y) << 16)
                );
            }
            __syncthreads();
            if ((warp >> 1) == hl) {
                #pragma unroll
                for (int ks = 0; ks < 16; ++ks) {
                    const int kc = (ks << 4) + 2 * t;
                    qf[ks][0] = lds_u32_v20_sm120(&s_kv[g * V20_KV_STRIDE + kc]);
                    qf[ks][1] = lds_u32_v20_sm120(&s_kv[(g + 8) * V20_KV_STRIDE + kc]);
                    qf[ks][2] = lds_u32_v20_sm120(&s_kv[g * V20_KV_STRIDE + kc + 8]);
                    qf[ks][3] = lds_u32_v20_sm120(&s_kv[(g + 8) * V20_KV_STRIDE + kc + 8]);
                }
            }
            __syncthreads();
        }

        const int mt_s = warp >> 1;
        const int nt_s = warp & 1;
        const int sm_row = tid >> 2;
        const int j0 = (tid & 3) << 2;
        const int sm_qi = sm_row & 15;
        const bool row_live = sm_qi < q_len;
        const int row_pos = start_pos + q0 + sm_qi;
        const float row_qsc = s_qsc[sm_row];
        float m_max = -3.402823466e+38f;
        float l_sum = 0.0f;

        float o_acc[2][8][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) o_acc[mt][nt][e] = 0.0f;
            }
        }

        const int num_tiles = (ns + 3) >> 2;
        const int ld_j = tid >> 3;
        uint4 kr0, kr1, vr0, vr1;
        qsa_kv_tile_ld_v26(k_cache_fp8, v_cache_fp8,
                           qsa_kv_row_v26(nullptr, qsa_tile_kp_v26(sel_row, ns, 0, ld_j, p_last), 0),
                           kvh, tid, kr0, kr1, vr0, vr1);
        int kp_pref = qsa_tile_kp_v26(sel_row, ns, 0, tid & 15, p_last);
        float sc_pref = qsa_kv_scale_ld_v26(k_scales, v_scales, nullptr, 0, kp_pref, kvh, tid);

        #pragma unroll 1
        for (int tile = 0; tile < num_tiles; ++tile) {
            kv_tile_st_v20_sm120(s_kv, tid, kr0, kr1);
            if (tid < 16) {
                s_ksc[tid] = sc_pref;
                s_kpos[tid] = kp_pref;
            } else if (tid < 32) {
                s_vsc[tid - 16] = sc_pref;
            }
            __syncthreads();

            // S tile (m-tile mt_s, n-tile nt_s) over the full head dim.
            float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const int kc = (ks << 4) + 2 * t;
                const uint32_t b0 = lds_u32_v20_sm120(&s_kv[(nt_s * 8 + g) * V20_KV_STRIDE + kc]);
                const uint32_t b1 = lds_u32_v20_sm120(&s_kv[(nt_s * 8 + g) * V20_KV_STRIDE + kc + 8]);
                mma_m16n8k16_f16_acc_v20_sm120(qf[ks][0], qf[ks][1], qf[ks][2], qf[ks][3], b0, b1, sc);
            }
            *reinterpret_cast<float2*>(&s_sc[mt_s * 16 + g][nt_s * 8 + 2 * t]) = make_float2(sc[0], sc[1]);
            *reinterpret_cast<float2*>(&s_sc[mt_s * 16 + g + 8][nt_s * 8 + 2 * t]) = make_float2(sc[2], sc[3]);
            __syncthreads();

            kv_tile_st_v20_sm120(s_kv, tid, vr0, vr1);
            qsa_kv_tile_ld_v26(k_cache_fp8, v_cache_fp8,
                               qsa_kv_row_v26(nullptr, qsa_tile_kp_v26(sel_row, ns, tile + 1, ld_j, p_last), 0),
                               kvh, tid, kr0, kr1, vr0, vr1);
            const int kp_next = qsa_tile_kp_v26(sel_row, ns, tile + 1, tid & 15, p_last);
            sc_pref = qsa_kv_scale_ld_v26(k_scales, v_scales, nullptr, 0, kp_next, kvh, tid);
            kp_pref = kp_next;

            const float4 w = *reinterpret_cast<const float4*>(&s_sc[sm_row][j0]);
            const int kp0 = s_kpos[j0];
            const int kp1 = s_kpos[j0 + 1];
            const int kp2 = s_kpos[j0 + 2];
            const int kp3 = s_kpos[j0 + 3];
            const bool ok0 = row_live && kp0 >= 0 && kp0 <= row_pos;
            const bool ok1 = row_live && kp1 >= 0 && kp1 <= row_pos;
            const bool ok2 = row_live && kp2 >= 0 && kp2 <= row_pos;
            const bool ok3 = row_live && kp3 >= 0 && kp3 <= row_pos;
            const float s0 = w.x * row_qsc * s_ksc[j0];
            const float s1 = w.y * row_qsc * s_ksc[j0 + 1];
            const float s2 = w.z * row_qsc * s_ksc[j0 + 2];
            const float s3 = w.w * row_qsc * s_ksc[j0 + 3];
            int any = (ok0 || ok1 || ok2 || ok3) ? 1 : 0;
            any |= __shfl_xor_sync(0xffffffffu, any, 1);
            any |= __shfl_xor_sync(0xffffffffu, any, 2);
            float row_max = fmaxf(fmaxf(ok0 ? s0 : -3.402823466e+38f, ok1 ? s1 : -3.402823466e+38f),
                                  fmaxf(ok2 ? s2 : -3.402823466e+38f, ok3 ? s3 : -3.402823466e+38f));
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 1));
            row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, 2));
            const float new_m = (l_sum > 0.0f) ? fmaxf(m_max, row_max) : row_max;
            const float alpha_raw = (l_sum > 0.0f) ? __expf(m_max - new_m) : 0.0f;
            const float p0 = ok0 ? __expf(s0 - new_m) : 0.0f;
            const float p1 = ok1 ? __expf(s1 - new_m) : 0.0f;
            const float p2 = ok2 ? __expf(s2 - new_m) : 0.0f;
            const float p3 = ok3 ? __expf(s3 - new_m) : 0.0f;
            float tile_l = (p0 + p1) + (p2 + p3);
            tile_l += __shfl_xor_sync(0xffffffffu, tile_l, 1);
            tile_l += __shfl_xor_sync(0xffffffffu, tile_l, 2);
            const float pv0 = p0 * s_vsc[j0];
            const float pv1 = p1 * s_vsc[j0 + 1];
            const float pv2 = p2 * s_vsc[j0 + 2];
            const float pv3 = p3 * s_vsc[j0 + 3];
            float pv_max = fmaxf(fmaxf(fabsf(pv0), fabsf(pv1)), fmaxf(fabsf(pv2), fabsf(pv3)));
            pv_max = fmaxf(pv_max, __shfl_xor_sync(0xffffffffu, pv_max, 1));
            pv_max = fmaxf(pv_max, __shfl_xor_sync(0xffffffffu, pv_max, 2));
            const float inv_pv = (pv_max > 0.0f) ? (1.0f / pv_max) : 0.0f;
            float alpha = 1.0f;
            float pvs = 0.0f;
            __half2_raw ph01;
            __half2_raw ph23;
            ph01.x = 0;
            ph01.y = 0;
            ph23.x = 0;
            ph23.y = 0;
            if (any != 0) {
                alpha = alpha_raw;
                pvs = pv_max;
                l_sum = l_sum * alpha_raw + tile_l;
                m_max = new_m;
                ph01 = __floats2half2_rn(pv0 * inv_pv, pv1 * inv_pv);
                ph23 = __floats2half2_rn(pv2 * inv_pv, pv3 * inv_pv);
            }
            *reinterpret_cast<uint2*>(&s_p[sm_row * V20_P_STRIDE + j0]) = make_uint2(
                static_cast<uint32_t>(ph01.x) | (static_cast<uint32_t>(ph01.y) << 16),
                static_cast<uint32_t>(ph23.x) | (static_cast<uint32_t>(ph23.y) << 16));
            if ((tid & 3) == 0) {
                s_alpha[sm_row] = alpha;
                s_pvs[sm_row] = pvs;
            }
            __syncthreads();

            // O = O * alpha + (P' V) * pv_max for both m-tiles; this warp's 64 head dims.
            uint32_t pa[2][4];
            float al_lo[2];
            float al_hi[2];
            float pv_lo[2];
            float pv_hi[2];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r = mt * 16 + g;
                pa[mt][0] = lds_u32_v20_sm120(&s_p[r * V20_P_STRIDE + 2 * t]);
                pa[mt][1] = lds_u32_v20_sm120(&s_p[(r + 8) * V20_P_STRIDE + 2 * t]);
                pa[mt][2] = lds_u32_v20_sm120(&s_p[r * V20_P_STRIDE + 2 * t + 8]);
                pa[mt][3] = lds_u32_v20_sm120(&s_p[(r + 8) * V20_P_STRIDE + 2 * t + 8]);
                al_lo[mt] = s_alpha[r];
                al_hi[mt] = s_alpha[r + 8];
                pv_lo[mt] = s_pvs[r];
                pv_hi[mt] = s_pvs[r + 8];
            }
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int n = (warp << 6) + (nt << 3) + g;
                const uint32_t b0 = pack_h2_v20_sm120(s_kv[(2 * t) * V20_KV_STRIDE + n], s_kv[(2 * t + 1) * V20_KV_STRIDE + n]);
                const uint32_t b1 = pack_h2_v20_sm120(s_kv[(2 * t + 8) * V20_KV_STRIDE + n], s_kv[(2 * t + 9) * V20_KV_STRIDE + n]);
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    float d0, d1, d2, d3;
                    mma_m16n8k16_f16_v17_sm120(pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3], b0, b1, d0, d1, d2, d3);
                    o_acc[mt][nt][0] = fmaf(d0, pv_lo[mt], o_acc[mt][nt][0] * al_lo[mt]);
                    o_acc[mt][nt][1] = fmaf(d1, pv_lo[mt], o_acc[mt][nt][1] * al_lo[mt]);
                    o_acc[mt][nt][2] = fmaf(d2, pv_hi[mt], o_acc[mt][nt][2] * al_hi[mt]);
                    o_acc[mt][nt][3] = fmaf(d3, pv_hi[mt], o_acc[mt][nt][3] * al_hi[mt]);
                }
            }
            __syncthreads();
        }

        if ((tid & 3) == 0) s_lsum[sm_row] = l_sum;
        __syncthreads();

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int qh = qh0 + mt;
            const float l_lo = fmaxf(s_lsum[mt * 16 + g], 1e-6f);
            const float l_hi = fmaxf(s_lsum[mt * 16 + g + 8], 1e-6f);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int d = (warp << 6) + (nt << 3) + 2 * t;
                if (g < q_len) {
                    const size_t o = ((size_t)(q0 + g) * 16 + qh) * 256 + d;
                    *reinterpret_cast<float2*>(&out[o]) = make_float2(
                        (o_acc[mt][nt][0] / l_lo) * sigmoid_f(gate_in[o]),
                        (o_acc[mt][nt][1] / l_lo) * sigmoid_f(gate_in[o + 1]));
                }
                if (g + 8 < q_len) {
                    const size_t o = ((size_t)(q0 + g + 8) * 16 + qh) * 256 + d;
                    *reinterpret_cast<float2*>(&out[o]) = make_float2(
                        (o_acc[mt][nt][2] / l_hi) * sigmoid_f(gate_in[o]),
                        (o_acc[mt][nt][3] / l_hi) * sigmoid_f(gate_in[o + 1]));
                }
            }
        }
    }

    pdl_launch_dependents();
}
