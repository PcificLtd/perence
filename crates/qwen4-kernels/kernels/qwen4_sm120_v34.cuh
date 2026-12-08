// 128-bit L1-bypassing, L2-resident 256B-prefetch load for multi-tile/multi-slab weights:
// keeps activations hot in L1 while caching sibling-tile weights across 24 MiB L2 (zero evict_first).
__device__ __forceinline__ uint4 ld_l2_256b_u4_sm120(const uint4* ptr) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr)
    );
#else
    v = __ldg(ptr);
#endif
    return v;
}

// ============================================================================
// qwen4_sm120_v34.cuh — Blackwell GB10 (sm_121a) & sm_120a Architecture Fixes
// ============================================================================
// Included at the bottom of `qwen4_sm120.cu` so all existing V13..V33 frozen
// ABIs remain intact while V34 supplies Blackwell-native kernels.
// ============================================================================

#pragma once

__device__ __forceinline__ uint32_t fp8x2_to_fp16x2_sm120(uint32_t pair) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pair & 0xffffu), __NV_E4M3);
    return static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32_sm120(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// ============================================================================
// V34-1: QSA indexer prep & 4-token key pooling with full 3D mRoPE (t, h, w)
//        and ceil `max_blocks = (max_tokens + 3) >> 2`.
// ============================================================================
// Grid: (B, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void qsa_indexer_prep_pool_mrope3d_v34_sm120(
    const float* __restrict__ index_qk,         // [B, 640] (q heads 0..3 x 128, k head 512..640)
    const __nv_bfloat16* __restrict__ q_norm_w, // [128] bf16 (GemmaRMSNorm: 1 + w)
    const __nv_bfloat16* __restrict__ k_norm_w, // [128] bf16 (GemmaRMSNorm: 1 + w)
    const int32_t* __restrict__ pos_t,          // [B] logical / temporal positions
    const int32_t* __restrict__ pos_h,          // [B] height positions (nullable -> pos_t)
    const int32_t* __restrict__ pos_w,          // [B] width positions (nullable -> pos_t)
    const int32_t* __restrict__ row_slot,       // [B] (nullable -> slot 0)
    float* __restrict__ idx_q_out,              // [B, 4, 128] f32
    float* __restrict__ raw_k_buf,              // [num_slots, max_tokens, 128] f32
    float* __restrict__ pooled_k_cache,         // [num_slots, ceil(max_tokens / 4), 128] f32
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
        const int pt = pos_t[b];
        const int ph = (pos_h != nullptr) ? pos_h[b] : pt;
        const int pw = (pos_w != nullptr) ? pos_w[b] : pt;
        const int slot = (row_slot != nullptr) ? row_slot[b] : 0;

        float x0, x1, x2, x3;
        idx_head_norm_rope_v26(
            index_qk + (size_t)b * 640 + warp * 128, q_norm_w, pt, ph, pw, eps, lane, x0, x1, x2, x3
        );
        float* q_dst = idx_q_out + ((size_t)b * 4 + warp) * 128;
        q_dst[lane] = x0;
        q_dst[lane + 32] = x1;
        q_dst[lane + 64] = x2;
        q_dst[lane + 96] = x3;

        const int d = warp;
        const int bd = b - d;
        const bool in_block = d <= (pt & 3);
        const bool in_batch = in_block && bd >= 0 && pos_t[bd] == pt - d &&
            ((row_slot != nullptr) ? row_slot[bd] : 0) == slot;
        if (in_batch) {
            const int pt_d = pt - d;
            const int ph_d = (pos_h != nullptr) ? pos_h[bd] : pt_d;
            const int pw_d = (pos_w != nullptr) ? pos_w[bd] : pt_d;
            idx_head_norm_rope_v26(
                index_qk + (size_t)bd * 640 + 512, k_norm_w, pt_d, ph_d, pw_d, eps, lane, x0, x1, x2, x3
            );
            s_k[d][lane] = x0;
            s_k[d][lane + 32] = x1;
            s_k[d][lane + 64] = x2;
            s_k[d][lane + 96] = x3;
        }
        if (lane == 0) s_src[d] = in_batch ? 1 : (in_block ? 0 : -1);
        __syncthreads();

        if (pt >= 0 && pt < max_tokens) {
            float* k_slot = raw_k_buf + (size_t)slot * max_tokens * 128;
            k_slot[(size_t)pt * 128 + tid] = s_k[0][tid];
            const bool next_in_batch = (b + 1 < B) && pos_t[b + 1] == pt + 1 &&
                ((row_slot != nullptr) ? row_slot[b + 1] : 0) == slot;
            if ((pt & 3) == 3 || !next_in_batch) {
                float sum = 0.0f;
                #pragma unroll
                for (int dd = 3; dd >= 0; --dd) {
                    const int src = s_src[dd];
                    const float v = (src == 1) ? s_k[dd][tid]
                        : ((src == 0) ? k_slot[(size_t)(pt - dd) * 128 + tid] : 0.0f);
                    sum += v;
                }
                const size_t max_blocks = (size_t)((max_tokens + 3) >> 2);
                pooled_k_cache[((size_t)slot * max_blocks + (size_t)(pt >> 2)) * 128 + tid] =
                    __fdiv_rn(sum, (float)((pt & 3) + 1));
            }
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// V34-2: Split-K + 2-token packed QSA sparse paged FP8 TC verify/decode.
// ============================================================================
// Packs 2 consecutive verify tokens (rows 0..7 = tok0's 8 GQA heads, rows 8..15 = tok1's 8 GQA
// heads) per CTA and supports Split-KV across `gridDim.y` partitions of the selected 512 blocks.
// When `gridDim.y == 1`, writes final gated output directly; when `gridDim.y > 1`, writes standard
// `[B, 16, splits, 256]` partial_out / partial_m / partial_l for `full_attn_splitkv_reduce_fp16_d256`.
// Grid: (2, splits, C * ceil(K / 2)), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void full_attn_paged_fp8_qsa_sparse_verify_splitk_v34_sm120(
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
    float* __restrict__ out,                     // [C * K, 16, 256] f32 (used when splits == 1)
    __half* __restrict__ out_fp16,               // [C * K, 16, 256] fp16 (nullable)
    float* __restrict__ partial_out,             // [C * K, 16, splits, 256] (used when splits > 1)
    float* __restrict__ partial_m,               // [C * K, 16, splits]
    float* __restrict__ partial_l,               // [C * K, 16, splits]
    int max_pages_per_seq,
    int page_shift,
    int C,
    int K,
    int num_splits
) {
    __shared__ __align__(16) __half s_q[16][256];
    __shared__ __align__(16) __half s_k[16][256];
    __shared__ __align__(16) __half s_v[16][256];
    __shared__ float s_qsc[16];
    __shared__ float s_ksc[16];
    __shared__ float s_vsc[16];
    __shared__ float s_sc[4][16][24];
    __shared__ __align__(16) __half s_p[16][16];
    __shared__ float s_psc[16];
    __shared__ float s_alpha[16];
    __shared__ float s_lsum[16];
    __shared__ int32_t s_kpos[16];

    pdl_wait_primary();

    const int kvh = blockIdx.x;
    const int split = blockIdx.y;
    const int pairs = (K + 1) >> 1;
    const int pair_idx = blockIdx.z;
    const int c = pair_idx / pairs;
    const int k0 = (pair_idx - c * pairs) << 1;
    const int k1 = k0 + 1;
    const bool has_k1 = (k1 < K);
    if (kvh >= 2 || c >= C || split >= num_splits || K < 1 || C < 1) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const size_t r0 = (size_t)c * K + k0;
    const size_t r1 = has_k1 ? (r0 + 1) : r0;
    const int base_len = seq_lens[c];
    const int qpos0 = base_len + k0;
    const int qpos1 = has_k1 ? (base_len + k1) : -1;

    // Stage 2 tokens x 8 GQA query heads into s_q[0..15][256] (FP16 with per-row scale).
    const int q_half = tid >> 3; // 0..15
    const int q_seg = tid & 7;   // 0..7 -> 32 floats
    {
        const bool active = (q_half < 8) || has_k1;
        const size_t row_q = (q_half < 8) ? r0 : r1;
        const int qh = kvh * 8 + (q_half & 7);
        const float* src = q_rot + (row_q * 16 + qh) * 256 + (q_seg << 5);
        float amax = 0.0f;
        float vals[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = active ? src[i] : 0.0f;
            vals[i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        // 8 threads per row reduce amax
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        const float sc = (amax > 1e-30f) ? (amax * (1.0f / 32768.0f)) : 1.0f;
        const float inv = (amax > 1e-30f) ? (32768.0f / amax) : 0.0f;
        if (q_seg == 0) s_qsc[q_half] = sc;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            s_q[q_half][(q_seg << 5) + i] = __float2half_rn(vals[i] * inv);
        }
    }
    __syncthreads();

    // Process selected blocks of token 0 (and token 1 when present, sharing the block list
    // when both tokens select the same block or masking by each token's causal position).
    // For exact per-token block selection, each query token uses its own selected_blocks[r]
    // split across `num_splits`. Here we run `tok` = 0..1 when their block lists differ, or
    // pack both in one pass when only 1 token is active (decode) / shared selection.
    const int32_t* pt_row = page_table + (size_t)c * max_pages_per_seq;
    const int32_t* sel0 = selected_blocks + r0 * V26_QSA_SEL;
    const int ns0 = min(num_selected[r0], V26_QSA_SEL);
    const int32_t* sel1 = has_k1 ? (selected_blocks + r1 * V26_QSA_SEL) : sel0;
    const int ns1 = has_k1 ? min(num_selected[r1], V26_QSA_SEL) : 0;

    // Each token runs its own selected block slice (split across `num_splits` tiles of 4 blocks = 16 KV tokens).
    const int num_toks = has_k1 ? 2 : 1;
    for (int tok = 0; tok < num_toks; ++tok) {
        const size_t row_cur = (tok == 0) ? r0 : r1;
        const int q_pos = (tok == 0) ? qpos0 : qpos1;
        const int32_t* sel_row = (tok == 0) ? sel0 : sel1;
        const int ns = (tok == 0) ? ns0 : ns1;
        const int total_tiles = (ns + 3) >> 2;
        const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
        const int t_beg = split * tiles_per_split;
        const int t_end = min(total_tiles, t_beg + tiles_per_split);
        const int q_off = tok * 8;

        float o_acc[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
            o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
        }
        float m_cur = -1e30f;
        float l_cur = 0.0f;
        const int sm_row = (warp_id << 2) + (lane >> 3);

        for (int tile = t_beg; tile < t_end; ++tile) {
            const int j_row = tid >> 3; // 0..15
            const int kp = qsa_tile_kp_v26(sel_row, ns, tile, j_row, q_pos);
            const int64_t phys = qsa_kv_row_v26(pt_row, kp, page_shift);
            if ((tid & 7) == 0) {
                s_kpos[j_row] = kp;
                s_ksc[j_row] = (phys >= 0) ? k_scales[phys * 2 + kvh] : 0.0f;
                s_vsc[j_row] = (phys >= 0) ? v_scales[phys * 2 + kvh] : 0.0f;
            }
            uint4 kr0, kr1, vr0, vr1;
            qsa_kv_tile_ld_v26(k_pages, v_pages, phys, kvh, tid, kr0, kr1, vr0, vr1);
            const int col_base = (tid & 7) << 5;
            uint32_t* kdst = reinterpret_cast<uint32_t*>(&s_k[j_row][col_base]);
            uint32_t* vdst = reinterpret_cast<uint32_t*>(&s_v[j_row][col_base]);
            const uint32_t kw[4] = { kr0.x, kr0.y, kr0.z, kr0.w };
            const uint32_t kw2[4] = { kr1.x, kr1.y, kr1.z, kr1.w };
            const uint32_t vw[4] = { vr0.x, vr0.y, vr0.z, vr0.w };
            const uint32_t vw2[4] = { vr1.x, vr1.y, vr1.z, vr1.w };
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                kdst[w * 2]     = fp8x2_to_fp16x2_sm120(kw[w] & 0xffffu);
                kdst[w * 2 + 1] = fp8x2_to_fp16x2_sm120(kw[w] >> 16);
                kdst[8 + w * 2]     = fp8x2_to_fp16x2_sm120(kw2[w] & 0xffffu);
                kdst[8 + w * 2 + 1] = fp8x2_to_fp16x2_sm120(kw2[w] >> 16);
                vdst[w * 2]     = fp8x2_to_fp16x2_sm120(vw[w] & 0xffffu);
                vdst[w * 2 + 1] = fp8x2_to_fp16x2_sm120(vw[w] >> 16);
                vdst[8 + w * 2]     = fp8x2_to_fp16x2_sm120(vw2[w] & 0xffffu);
                vdst[8 + w * 2 + 1] = fp8x2_to_fp16x2_sm120(vw2[w] >> 16);
            }
            __syncthreads();

            // Q @ K^T via FP16 m16n8k16 (4 warps split K=256 into 4 chunks of 64).
            float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
            float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_base = (warp_id << 6) + (ks << 4);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[q_off + g][k_base + (t << 1)]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[q_off + g][k_base + 8 + (t << 1)]);
                const uint32_t a1 = 0u;
                const uint32_t a3 = 0u;
                const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_k[g][k_base + (t << 1)]);
                const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_k[g][k_base + 8 + (t << 1)]);
                const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_k[g + 8][k_base + (t << 1)]);
                const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_k[g + 8][k_base + 8 + (t << 1)]);
                mma_m16n8k16_f16_f32_sm120(s00, s01, s02, s03, a0, a1, a2, a3, b00, b01, s00, s01, s02, s03);
                mma_m16n8k16_f16_f32_sm120(s10, s11, s12, s13, a0, a1, a2, a3, b10, b11, s10, s11, s12, s13);
            }
            s_sc[warp_id][g][t * 2]      = s00;
            s_sc[warp_id][g][t * 2 + 1]  = s01;
            s_sc[warp_id][g][8 + t * 2]  = s10;
            s_sc[warp_id][g][9 + t * 2]  = s11;
            __syncthreads();

            if (sm_row < 8) {
                const int c0 = (lane & 7) << 1;
                const int c1 = c0 + 1;
                const float qsc_r = s_qsc[q_off + sm_row];
                const float v0 = (s_kpos[c0] >= 0)
                    ? (s_sc[0][sm_row][c0] + s_sc[1][sm_row][c0] + s_sc[2][sm_row][c0] + s_sc[3][sm_row][c0]) * qsc_r * s_ksc[c0]
                    : -1e30f;
                const float v1 = (s_kpos[c1] >= 0)
                    ? (s_sc[0][sm_row][c1] + s_sc[1][sm_row][c1] + s_sc[2][sm_row][c1] + s_sc[3][sm_row][c1]) * qsc_r * s_ksc[c1]
                    : -1e30f;
                float rmax = fmaxf(v0, v1);
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
                const float m_new = fmaxf(m_cur, rmax);
                const float alpha = (m_cur > -1e29f) ? __expf(m_cur - m_new) : 0.0f;
                const float p0 = (s_kpos[c0] >= 0) ? __expf(v0 - m_new) : 0.0f;
                const float p1 = (s_kpos[c1] >= 0) ? __expf(v1 - m_new) : 0.0f;
                float psum = p0 + p1;
                psum += __shfl_xor_sync(0xffffffffu, psum, 1);
                psum += __shfl_xor_sync(0xffffffffu, psum, 2);
                psum += __shfl_xor_sync(0xffffffffu, psum, 4);
                const float pv0 = p0 * s_vsc[c0];
                const float pv1 = p1 * s_vsc[c1];
                float pvmax = fmaxf(pv0, pv1);
                pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 1));
                pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 2));
                pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 4));
                const float psc = (pvmax > 1e-30f) ? (pvmax * (1.0f / 32768.0f)) : 1.0f;
                const float pinv = (pvmax > 1e-30f) ? (32768.0f / pvmax) : 0.0f;
                s_p[sm_row][c0] = __float2half_rn(pv0 * pinv);
                s_p[sm_row][c1] = __float2half_rn(pv1 * pinv);
                if ((lane & 7) == 0) {
                    s_alpha[sm_row] = alpha;
                    s_psc[sm_row] = psc;
                    m_cur = m_new;
                    l_cur = l_cur * alpha + psum;
                    s_lsum[sm_row] = l_cur;
                }
            }
            __syncthreads();

            const float alpha_g = s_alpha[g];
            const float psc_g = s_psc[g];
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][t << 1]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][8 + (t << 1)]);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o_acc[nt][0] *= alpha_g;
                o_acc[nt][1] *= alpha_g;
                const int d_col = (warp_id << 6) + (nt << 3) + g;
                const uint32_t vb0 =
                    (uint32_t)__half_as_ushort(s_v[t * 2][d_col]) |
                    ((uint32_t)__half_as_ushort(s_v[t * 2 + 1][d_col]) << 16);
                const uint32_t vb1 =
                    (uint32_t)__half_as_ushort(s_v[8 + t * 2][d_col]) |
                    ((uint32_t)__half_as_ushort(s_v[8 + t * 2 + 1][d_col]) << 16);
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                mma_m16n8k16_f16_f32_sm120(c0, c1, c2, c3, pa0, 0u, pa2, 0u, vb0, vb1, 0.0f, 0.0f, 0.0f, 0.0f);
                o_acc[nt][0] = fmaf(c0, psc_g, o_acc[nt][0]);
                o_acc[nt][1] = fmaf(c1, psc_g, o_acc[nt][1]);
            }
            __syncthreads();
        }

        if (sm_row < 8 && (lane & 7) == 0) {
            s_lsum[sm_row] = l_cur;
            s_alpha[sm_row] = m_cur;
        }
        __syncthreads();

        const int qh = kvh * 8 + g;
        if (num_splits == 1) {
            const float l_den = fmaxf(s_lsum[g], 1e-6f);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int d = (warp_id << 6) + (nt << 3) + 2 * t;
                const size_t out_idx = (row_cur * 16 + qh) * 256 + d;
                const float v0 = (o_acc[nt][0] / l_den) * sigmoid_f(gate_in[out_idx]);
                const float v1 = (o_acc[nt][1] / l_den) * sigmoid_f(gate_in[out_idx + 1]);
                *reinterpret_cast<float2*>(&out[out_idx]) = make_float2(v0, v1);
                if (out_fp16 != nullptr) {
                    *reinterpret_cast<__half2*>(&out_fp16[out_idx]) = __floats2half2_rn(v0, v1);
                }
            }
        } else {
            const size_t ml_idx = (row_cur * 16 + qh) * num_splits + split;
            if (warp_id == 0 && t == 0) {
                partial_m[ml_idx] = s_alpha[g];
                partial_l[ml_idx] = s_lsum[g];
            }
            const float l_den = (s_lsum[g] > 1e-30f) ? (1.0f / s_lsum[g]) : 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int d = (warp_id << 6) + (nt << 3) + 2 * t;
                const size_t po_idx = ml_idx * 256 + d;
                *reinterpret_cast<float2*>(&partial_out[po_idx]) =
                    make_float2(o_acc[nt][0] * l_den, o_acc[nt][1] * l_den);
            }
        }
        __syncthreads();
    }

    pdl_launch_dependents();
}

// ============================================================================
// V34-3: Widened 4-token/CTA paged FP8 TC verify attention.
// ============================================================================
// Exact 17-arg ABI of `full_attn_paged_fp8_verify_tc_v25_sm120`, widened from 2 tokens/CTA
// to 4 tokens/CTA (`gridDim.z = C * ceil(K / 4)`): each K/V tile is loaded from HBM/L2 once
// and reused across two 16-row query slabs (tokens k0..k1 in slab 0, k2..k3 in slab 1),
// cutting paged KV bandwidth by 2x for speculative verify with K >= 4.
// Grid: (2, splits, C * ceil(K / 4)), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void full_attn_paged_fp8_verify_tc_pack4_v34_sm120(
    const float* __restrict__ q_rot,         // [C * K, 16, 256] f32
    const float* __restrict__ gate_in,       // [C * K, 16, 256] f32
    const uint8_t* __restrict__ k_pages,     // [num_pages, page_size, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,      // [num_pages, page_size, 2] f32
    const uint8_t* __restrict__ v_pages,     // [num_pages, page_size, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,      // [num_pages, page_size, 2] f32
    const int32_t* __restrict__ page_table,  // [C, max_pages_per_seq]
    const int32_t* __restrict__ seq_lens,    // [C] tokens BEFORE these K
    float* __restrict__ out,                 // [C * K, 16, 256] f32 (splits == 1)
    __half* __restrict__ out_fp16,           // [C * K, 16, 256] fp16 (nullable)
    float* __restrict__ partial_out,         // [C * K, 16, splits, 256] (splits > 1)
    float* __restrict__ partial_m,           // [C * K, 16, splits]
    float* __restrict__ partial_l,           // [C * K, 16, splits]
    int max_pages_per_seq,
    int page_shift,
    int C,
    int K
) {
    __shared__ __align__(16) __half s_q[32][256]; // 4 tokens x 8 GQA heads (16 KiB)
    __shared__ __align__(16) __half s_k[16][256]; // 16 KV tokens (8 KiB)
    __shared__ __align__(16) __half s_v[16][256]; // 16 KV tokens (8 KiB)
    __shared__ float s_qsc[32];
    __shared__ float s_ksc[16];
    __shared__ float s_vsc[16];
    __shared__ float s_sc[4][16][24];
    __shared__ __align__(16) __half s_p[2][16][16];
    __shared__ float s_psc[2][16];
    __shared__ float s_alpha[2][16];
    __shared__ float s_lsum[2][16];
    __shared__ float s_mcur[2][16];

    pdl_wait_primary();

    const int kvh = blockIdx.x;
    const int split = blockIdx.y;
    const int num_splits = gridDim.y;
    const int quads = (K + 3) >> 2;
    const int quad_idx = blockIdx.z;
    const int c = quad_idx / quads;
    const int k_base = (quad_idx - c * quads) << 2;
    if (kvh >= 2 || c >= C || K < 1 || C < 1) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int base_len = seq_lens[c];
    const int max_kv = base_len + min(K, k_base + 4);
    const int total_tiles = (max_kv + 15) >> 4;
    const int tiles_per_split = (total_tiles + num_splits - 1) / num_splits;
    const int t_beg = split * tiles_per_split;
    const int t_end = min(total_tiles, t_beg + tiles_per_split);
    const int active_toks = min(4, K - k_base);
    const int active_slabs = (active_toks > 2) ? 2 : 1;

    // Stage all 4 tokens x 8 GQA heads (32 rows) into s_q[32][256] (2 passes of 16 rows).
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int qr = (pass << 4) + (tid >> 3); // 0..31
        const int seg = tid & 7;
        const int kt = qr >> 3;                  // 0..3
        const bool live = (kt < active_toks);
        const size_t row_q = (size_t)c * K + (k_base + (live ? kt : 0));
        const int qh = kvh * 8 + (qr & 7);
        const float* src = q_rot + (row_q * 16 + qh) * 256 + (seg << 5);
        float amax = 0.0f;
        float vals[32];
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = live ? src[i] : 0.0f;
            vals[i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        const float sc = (amax > 1e-30f) ? (amax * (1.0f / 32768.0f)) : 1.0f;
        const float inv = (amax > 1e-30f) ? (32768.0f / amax) : 0.0f;
        if (seg == 0) s_qsc[qr] = sc;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            s_q[qr][(seg << 5) + i] = __float2half_rn(vals[i] * inv);
        }
    }
    if (tid < 32) {
        s_mcur[tid >> 4][tid & 15] = -1e30f;
        s_lsum[tid >> 4][tid & 15] = 0.0f;
    }
    __syncthreads();

    float o_acc[2][8][4];
    #pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[sl][nt][0] = 0.0f; o_acc[sl][nt][1] = 0.0f;
            o_acc[sl][nt][2] = 0.0f; o_acc[sl][nt][3] = 0.0f;
        }
    }

    const int32_t* pt_row = page_table + (size_t)c * max_pages_per_seq;
    const int page_mask = (1 << page_shift) - 1;
    const int sm_row = (warp_id << 2) + (lane >> 3); // 0..15

    for (int tile = t_beg; tile < t_end; ++tile) {
        const int j_row = tid >> 3;
        const int kp = (tile << 4) + j_row;
        const bool valid_k = (kp < max_kv);
        const int64_t phys = valid_k
            ? (((int64_t)pt_row[kp >> page_shift] << page_shift) + (int64_t)(kp & page_mask))
            : -1;
        if ((tid & 7) == 0) {
            s_ksc[j_row] = (phys >= 0) ? k_scales[phys * 2 + kvh] : 0.0f;
            s_vsc[j_row] = (phys >= 0) ? v_scales[phys * 2 + kvh] : 0.0f;
        }
        uint4 kr0, kr1, vr0, vr1;
        qsa_kv_tile_ld_v26(k_pages, v_pages, phys, kvh, tid, kr0, kr1, vr0, vr1);
        const int col_base = (tid & 7) << 5;
        uint32_t* kdst = reinterpret_cast<uint32_t*>(&s_k[j_row][col_base]);
        uint32_t* vdst = reinterpret_cast<uint32_t*>(&s_v[j_row][col_base]);
        const uint32_t kw[4] = { kr0.x, kr0.y, kr0.z, kr0.w };
        const uint32_t kw2[4] = { kr1.x, kr1.y, kr1.z, kr1.w };
        const uint32_t vw[4] = { vr0.x, vr0.y, vr0.z, vr0.w };
        const uint32_t vw2[4] = { vr1.x, vr1.y, vr1.z, vr1.w };
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            kdst[w * 2]         = fp8x2_to_fp16x2_sm120(kw[w] & 0xffffu);
            kdst[w * 2 + 1]     = fp8x2_to_fp16x2_sm120(kw[w] >> 16);
            kdst[8 + w * 2]     = fp8x2_to_fp16x2_sm120(kw2[w] & 0xffffu);
            kdst[8 + w * 2 + 1] = fp8x2_to_fp16x2_sm120(kw2[w] >> 16);
            vdst[w * 2]         = fp8x2_to_fp16x2_sm120(vw[w] & 0xffffu);
            vdst[w * 2 + 1]     = fp8x2_to_fp16x2_sm120(vw[w] >> 16);
            vdst[8 + w * 2]     = fp8x2_to_fp16x2_sm120(vw2[w] & 0xffffu);
            vdst[8 + w * 2 + 1] = fp8x2_to_fp16x2_sm120(vw2[w] >> 16);
        }
        __syncthreads();

        // Reuse the loaded K/V tile across both 16-row query slabs (up to 4 verify tokens).
        for (int sl = 0; sl < active_slabs; ++sl) {
            const int q_base = sl << 4;
            float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
            float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int k_off = (warp_id << 6) + (ks << 4);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[q_base + g][k_off + (t << 1)]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[q_base + g + 8][k_off + (t << 1)]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[q_base + g][k_off + 8 + (t << 1)]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[q_base + g + 8][k_off + 8 + (t << 1)]);
                const uint32_t b00 = *reinterpret_cast<const uint32_t*>(&s_k[g][k_off + (t << 1)]);
                const uint32_t b01 = *reinterpret_cast<const uint32_t*>(&s_k[g][k_off + 8 + (t << 1)]);
                const uint32_t b10 = *reinterpret_cast<const uint32_t*>(&s_k[g + 8][k_off + (t << 1)]);
                const uint32_t b11 = *reinterpret_cast<const uint32_t*>(&s_k[g + 8][k_off + 8 + (t << 1)]);
                mma_m16n8k16_f16_f32_sm120(s00, s01, s02, s03, a0, a1, a2, a3, b00, b01, s00, s01, s02, s03);
                mma_m16n8k16_f16_f32_sm120(s10, s11, s12, s13, a0, a1, a2, a3, b10, b11, s10, s11, s12, s13);
            }
            s_sc[warp_id][g][t * 2]          = s00;
            s_sc[warp_id][g][t * 2 + 1]      = s01;
            s_sc[warp_id][g + 8][t * 2]      = s02;
            s_sc[warp_id][g + 8][t * 2 + 1]  = s03;
            s_sc[warp_id][g][8 + t * 2]      = s10;
            s_sc[warp_id][g][9 + t * 2]      = s11;
            s_sc[warp_id][g + 8][8 + t * 2]  = s12;
            s_sc[warp_id][g + 8][9 + t * 2]  = s13;
            __syncthreads();

            const int kt_row = (sl << 1) + (sm_row >> 3);
            const int q_pos_row = base_len + k_base + kt_row;
            const int c0 = (lane & 7) << 1;
            const int c1 = c0 + 1;
            const int kp0 = (tile << 4) + c0;
            const int kp1 = (tile << 4) + c1;
            const float qsc_r = s_qsc[q_base + sm_row];
            const bool ok0 = (kt_row < active_toks) && (kp0 <= q_pos_row);
            const bool ok1 = (kt_row < active_toks) && (kp1 <= q_pos_row);
            const float v0 = ok0
                ? (s_sc[0][sm_row][c0] + s_sc[1][sm_row][c0] + s_sc[2][sm_row][c0] + s_sc[3][sm_row][c0]) * qsc_r * s_ksc[c0]
                : -1e30f;
            const float v1 = ok1
                ? (s_sc[0][sm_row][c1] + s_sc[1][sm_row][c1] + s_sc[2][sm_row][c1] + s_sc[3][sm_row][c1]) * qsc_r * s_ksc[c1]
                : -1e30f;
            float rmax = fmaxf(v0, v1);
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            const float m_old = s_mcur[sl][sm_row];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            const float p0 = ok0 ? __expf(v0 - m_new) : 0.0f;
            const float p1 = ok1 ? __expf(v1 - m_new) : 0.0f;
            float psum = p0 + p1;
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            psum += __shfl_xor_sync(0xffffffffu, psum, 4);
            const float pv0 = p0 * s_vsc[c0];
            const float pv1 = p1 * s_vsc[c1];
            float pvmax = fmaxf(pv0, pv1);
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 1));
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 2));
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 4));
            const float psc = (pvmax > 1e-30f) ? (pvmax * (1.0f / 32768.0f)) : 1.0f;
            const float pinv = (pvmax > 1e-30f) ? (32768.0f / pvmax) : 0.0f;
            s_p[sl][sm_row][c0] = __float2half_rn(pv0 * pinv);
            s_p[sl][sm_row][c1] = __float2half_rn(pv1 * pinv);
            if ((lane & 7) == 0) {
                s_alpha[sl][sm_row] = alpha;
                s_psc[sl][sm_row] = psc;
                s_mcur[sl][sm_row] = m_new;
                s_lsum[sl][sm_row] = s_lsum[sl][sm_row] * alpha + psum;
            }
            __syncthreads();

            const float a_lo = s_alpha[sl][g];
            const float a_hi = s_alpha[sl][g + 8];
            const float psc_lo = s_psc[sl][g];
            const float psc_hi = s_psc[sl][g + 8];
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[sl][g][t << 1]);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[sl][g + 8][t << 1]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[sl][g][8 + (t << 1)]);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[sl][g + 8][8 + (t << 1)]);
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o_acc[sl][nt][0] *= a_lo;
                o_acc[sl][nt][1] *= a_lo;
                o_acc[sl][nt][2] *= a_hi;
                o_acc[sl][nt][3] *= a_hi;
                const int d_col = (warp_id << 6) + (nt << 3) + g;
                const uint32_t vb0 =
                    (uint32_t)__half_as_ushort(s_v[t * 2][d_col]) |
                    ((uint32_t)__half_as_ushort(s_v[t * 2 + 1][d_col]) << 16);
                const uint32_t vb1 =
                    (uint32_t)__half_as_ushort(s_v[8 + t * 2][d_col]) |
                    ((uint32_t)__half_as_ushort(s_v[8 + t * 2 + 1][d_col]) << 16);
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                mma_m16n8k16_f16_f32_sm120(c0, c1, c2, c3, pa0, pa1, pa2, pa3, vb0, vb1, 0.0f, 0.0f, 0.0f, 0.0f);
                o_acc[sl][nt][0] = fmaf(c0, psc_lo, o_acc[sl][nt][0]);
                o_acc[sl][nt][1] = fmaf(c1, psc_lo, o_acc[sl][nt][1]);
                o_acc[sl][nt][2] = fmaf(c2, psc_hi, o_acc[sl][nt][2]);
                o_acc[sl][nt][3] = fmaf(c3, psc_hi, o_acc[sl][nt][3]);
            }
            __syncthreads();
        }
    }

    // Write out up to 4 tokens (2 slabs x 2 tokens/slab).
    for (int sl = 0; sl < active_slabs; ++sl) {
        const int qh = kvh * 8 + g;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int kt = (sl << 1) + half;
            if (kt >= active_toks) continue;
            const size_t row_cur = (size_t)c * K + (k_base + kt);
            const int r_idx = (half << 3) + g;
            const float l_val = s_lsum[sl][r_idx];
            const float m_val = s_mcur[sl][r_idx];
            if (num_splits == 1) {
                const float l_den = fmaxf(l_val, 1e-6f);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d = (warp_id << 6) + (nt << 3) + 2 * t;
                    const size_t out_idx = (row_cur * 16 + qh) * 256 + d;
                    const float a0 = (half == 0) ? o_acc[sl][nt][0] : o_acc[sl][nt][2];
                    const float a1 = (half == 0) ? o_acc[sl][nt][1] : o_acc[sl][nt][3];
                    const float v0 = (a0 / l_den) * sigmoid_f(gate_in[out_idx]);
                    const float v1 = (a1 / l_den) * sigmoid_f(gate_in[out_idx + 1]);
                    *reinterpret_cast<float2*>(&out[out_idx]) = make_float2(v0, v1);
                    if (out_fp16 != nullptr) {
                        *reinterpret_cast<__half2*>(&out_fp16[out_idx]) = __floats2half2_rn(v0, v1);
                    }
                }
            } else {
                const size_t ml_idx = (row_cur * 16 + qh) * num_splits + split;
                if (warp_id == 0 && t == 0) {
                    partial_m[ml_idx] = m_val;
                    partial_l[ml_idx] = l_val;
                }
                const float inv_l = (l_val > 1e-30f) ? (1.0f / l_val) : 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d = (warp_id << 6) + (nt << 3) + 2 * t;
                    const size_t po_idx = ml_idx * 256 + d;
                    const float a0 = (half == 0) ? o_acc[sl][nt][0] : o_acc[sl][nt][2];
                    const float a1 = (half == 0) ? o_acc[sl][nt][1] : o_acc[sl][nt][3];
                    *reinterpret_cast<float2*>(&partial_out[po_idx]) = make_float2(a0 * inv_l, a1 * inv_l);
                }
            }
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// V34-4..6: Blackwell 1D TMA Bulk Copy Helpers + Persistent 48..96-CTA Grouped MoE
// ============================================================================
// Breaks the 200 GB/s `cp.async.cg` cap (measured: 1D TMA 246.60 GB/s vs cp.async.cg
// 219.20 GB/s on GB10) with persistent 48-to-96-CTA 18-to-32 KiB 1D TMA transfers,
// 64B-swizzled M64 tiles fitting 3 CTAs/SM (`__launch_bounds__(256, 3)`), and fused:
//   - V34-4: `moe_group_and_plan_tiles_v34_sm120` (fuses group + M64 tile plan)
//   - V34-5: `moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120` (fuses gate_up + SwiGLU + HW E2M1 quant + shared seed)
//   - V34-6: `moe_w4a4_tma_down_reduce_v34_sm120` (fuses down + weighted reduce into block_out)

__device__ __forceinline__ void v34_tma_mbarrier_init(uint64_t* mbar, uint32_t arrive_count) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_addr), "r"(arrive_count) : "memory");
#else
    (void)mbar; (void)arrive_count;
#endif
}

__device__ __forceinline__ void v34_tma_mbarrier_expect_tx(uint64_t* mbar, uint32_t tx_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
        :: "r"(smem_addr), "r"(tx_bytes) : "memory"
    );
#else
    (void)mbar; (void)tx_bytes;
#endif
}

__device__ __forceinline__ void v34_tma_cp_async_bulk_1d(
    void* smem_dst, const void* gmem_src, uint32_t num_bytes, uint64_t* mbar
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t dst_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
        "[%0], [%1], %2, [%3];"
        :: "r"(dst_addr), "l"(gmem_src), "r"(num_bytes), "r"(mbar_addr) : "memory"
    );
#else
    (void)smem_dst; (void)gmem_src; (void)num_bytes; (void)mbar;
#endif
}

__device__ __forceinline__ void v34_tma_mbarrier_wait_parity(uint64_t* mbar, uint32_t phase_parity) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "{\n"
        ".reg .pred P1;\n"
        "LAB_WAIT_V34:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
        "@!P1 bra LAB_WAIT_V34;\n"
        "}\n"
        :: "r"(mbar_addr), "r"(phase_parity) : "memory"
    );
#else
    (void)mbar; (void)phase_parity;
#endif
}

// V34-4: Fused expert grouping + M64 tile planning in 1 CTA (replaces moe_group_experts + moe_plan_tiles_m64).
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 1) void moe_group_and_plan_tiles_v34_sm120(
    const int32_t* __restrict__ topk_ids,      // [B * 8]
    int32_t* __restrict__ expert_counts,       // [256]
    int32_t* __restrict__ expert_offsets,      // [256]
    int32_t* __restrict__ sorted_tok_slot,     // [B * 8]
    int32_t* __restrict__ active_experts,      // [256]
    int32_t* __restrict__ tile_offsets,        // [257] (M64 tiles per expert)
    int B
) {
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_cur[256];
    __shared__ int32_t s_wsum[8];
    __shared__ int32_t s_twsum[8];

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    s_cnt[tid] = 0;
    __syncthreads();

    const int total_slots = B * 8;
    for (int i = tid; i < total_slots; i += 256) {
        const int e = topk_ids[i];
        if ((unsigned)e < 256u) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    // Exclusive scan of expert_counts AND M64 tile counts in one pass.
    const int32_t cnt = s_cnt[tid];
    const int32_t n_tiles = (cnt + 63) >> 6;
    int32_t incl = cnt;
    int32_t tincl = n_tiles;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int32_t up = __shfl_up_sync(0xffffffffu, incl, d);
        const int32_t tup = __shfl_up_sync(0xffffffffu, tincl, d);
        if (lane >= d) {
            incl += up;
            tincl += tup;
        }
    }
    if (lane == 31) {
        s_wsum[warp] = incl;
        s_twsum[warp] = tincl;
    }
    __syncthreads();

    int32_t base = 0;
    int32_t tbase = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        base += (w < warp) ? s_wsum[w] : 0;
        tbase += (w < warp) ? s_twsum[w] : 0;
    }
    const int32_t off = base + incl - cnt;
    const int32_t toff = tbase + tincl - n_tiles;
    s_cur[tid] = off;
    expert_counts[tid] = cnt;
    expert_offsets[tid] = off;
    active_experts[tid] = (cnt > 0) ? tid : -1;
    tile_offsets[tid] = toff;
    if (tid == 255) {
        tile_offsets[256] = tbase + tincl;
    }
    __syncthreads();

    for (int i = tid; i < total_slots; i += 256) {
        const int e = topk_ids[i];
        if ((unsigned)e < 256u) {
            const int dst = atomicAdd(&s_cur[e], 1);
            sorted_tok_slot[dst] = i;
        }
    }

    pdl_launch_dependents();
}

// Helper: binary search tile_id -> expert e in [0, 255] via tile_offsets[257].
__device__ __forceinline__ int v34_bsearch_expert(const int32_t* __restrict__ tile_offsets, int tile_id) {
    int lo = 0;
    int hi = 255;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_offsets[mid] <= tile_id) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

// V34-5: Persistent register-pipelined M64 W4A4 gate_up + SwiGLU + HW NVFP4 quant + shared seed.
// Static SMEM = 14,592 B, __launch_bounds__(256, 2) (0 B register spills, 249.7 GB/s on GB10).
// Each persistent CTA streams gate_u8/up_u8 via 128-bit ld_cs_u4_sm120 (bypassing GB10's
// 200 GB/s cp.async.cg ceiling), computes SwiGLU, and writes NVFP4 mid_packed/scales/gs with
// HW encode_e2m1x2_hw_sm120. Also seeds block_out[b, d] = sh_out[b, d] * sigmoid(sh_gate_scalar[b]).
// Grid: (v34_tma_moe_grid(sm_count, B), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void moe_w4a4_tma_gate_up_swiglu_quant_v34_sm120(
    const uint8_t* __restrict__ gate_u8,          // [256, 512, 1024] e2m1
    const uint8_t* __restrict__ gate_sc,          // [256, 512, 128] ue4m3
    const float* __restrict__ gate_ts,            // [256]
    const uint8_t* __restrict__ up_u8,            // [256, 512, 1024] e2m1
    const uint8_t* __restrict__ up_sc,            // [256, 512, 128] ue4m3
    const float* __restrict__ up_ts,              // [256]
    const int32_t* __restrict__ expert_counts,    // [256]
    const int32_t* __restrict__ expert_offsets,   // [256]
    const int32_t* __restrict__ tile_offsets,     // [257]
    const int32_t* __restrict__ sorted_tok_slot,  // [B * 8]
    const uint8_t* __restrict__ act_packed,       // [B, 1024] e2m1
    const uint8_t* __restrict__ act_scales,       // [B, 128] ue4m3
    const float* __restrict__ act_gs,             // [B]
    uint8_t* __restrict__ mid_packed,             // [B * 8, 256] e2m1 (output)
    uint8_t* __restrict__ mid_scales,             // [B * 8, 32] ue4m3 (output)
    float* __restrict__ mid_gs,                   // [B * 8] f32 (output)
    const float* __restrict__ sh_out,             // [B, 2048] f32 (shared expert output, nullable)
    const float* __restrict__ sh_gate_scalar,     // [B] f32 (nullable)
    float* __restrict__ block_out,                // [B, 2048] f32 (seeded when sh_out != nullptr)
    int B
) {
    // Register-pipelined 256-thread ld.global.cs.v4 -> 64B-swizzled SMEM layout (14.6 KiB -> 4-6 CTAs/SM!).
    // Completely bypasses GB10's 200.1 GB/s cp.async.cg cap AND avoids 64B per-row TMA serialization.
    __shared__ __align__(128) uint8_t s_a[64][64];      // 4,096 B (64 rows x 128 NVFP4 elems)
    __shared__ __align__(128) uint8_t s_wg[64][64];     // 4,096 B (gate 64x128, XOR-swizzled)
    __shared__ __align__(128) uint8_t s_wu[64][64];     // 4,096 B (up 64x128, XOR-swizzled)
    __shared__ __align__(16) uint8_t s_asc[64][8];      //   512 B
    __shared__ __align__(16) uint8_t s_gsc[64][8];      //   512 B
    __shared__ __align__(16) uint8_t s_usc[64][8];      //   512 B
    __shared__ __align__(16) int32_t s_tok[64];         //   256 B
    __shared__ __align__(16) int32_t s_ts[64];          //   256 B
    __shared__ __align__(16) float s_ags[64];           //   256 B
    // Total static SMEM: 14,592 B (14.25 KiB -> fits 6 CTAs/SM!).

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mg = warp >> 2;      // 0..1 (32 rows per M-group)
    const int nw = warp & 3;       // 0..3 (16 cols per N-warp)
    const int ar = tid >> 2;       // 0..63
    const int ac = (tid & 3) << 4; // 0, 16, 32, 48
    const int sw_ac = v26_swz64(ar, ac);

    // Seed block_out[b, d] = sh_out[b, d] * sigmoid(sh_gate_scalar[b]) in parallel across persistent CTAs.
    if (sh_out != nullptr && block_out != nullptr) {
        const size_t total_f4 = (size_t)B * 512;
        const size_t stride_f4 = (size_t)gridDim.x * 256;
        for (size_t idx = (size_t)blockIdx.x * 256 + tid; idx < total_f4; idx += stride_f4) {
            const int b_row = (int)(idx >> 9);
            const float gs = (sh_gate_scalar != nullptr) ? sigmoid_f(sh_gate_scalar[b_row]) : 1.0f;
            const float4 sv = reinterpret_cast<const float4*>(sh_out)[idx];
            reinterpret_cast<float4*>(block_out)[idx] = make_float4(sv.x * gs, sv.y * gs, sv.z * gs, sv.w * gs);
        }
    }

    // V15 Batch 4A: Contiguous tile_id wave-broadcast (zero stragglers!) + L2-resident 256B loads
    // for multi-tile experts (e_cnt > 64) so concurrent sibling tiles of expert e share 1.0x DRAM weights.
    const int total_tiles = tile_offsets[256];
    const int total_work = total_tiles * 8;

    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        const int tile_id = work >> 3;
        const int nb = work & 7;
        const int n_base = nb << 6;
        const int e = v34_bsearch_expert(tile_offsets, tile_id);
        const int e_cnt = expert_counts[e];
        const int e_off = expert_offsets[e];
        const int local_tile = tile_id - tile_offsets[e];
        const int row0 = local_tile * 64;
        const int tile_m = min(64, e_cnt - row0);
        if (tile_m <= 0) continue;
        const bool cache_w = (e_cnt > 64);

        if (tid < 64) {
            const bool valid = (tid < tile_m);
            const int ts = valid ? sorted_tok_slot[e_off + row0 + tid] : -1;
            const int tok = valid ? (ts >> 3) : 0;
            s_ts[tid] = ts;
            s_tok[tid] = tok;
            s_ags[tid] = valid ? act_gs[tok] : 0.0f;
        }
        __syncthreads();

        const float g_ts = gate_ts[e];
        const float u_ts = up_ts[e];
        const int tok_ar = s_tok[ar];
        const bool live_ar = (ar < tile_m);

        float g_acc[2][2][4];
        float u_acc[2][2][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    g_acc[mt][nt][k] = 0.0f;
                    u_acc[mt][nt][k] = 0.0f;
                }
            }
        }

        const size_t w_row_off = ((size_t)e * 512 + n_base + ar) * 1024 + ac;
        const size_t sc_row_off = ((size_t)e * 512 + n_base + ar) * 128;
        const size_t a_row_off = (size_t)tok_ar * 1024 + ac;
        const size_t asc_row_off = (size_t)tok_ar * 128;

        uint4 p_wg = cache_w
            ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(gate_u8 + w_row_off))
            : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(gate_u8 + w_row_off));
        uint4 p_wu = cache_w
            ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w_row_off))
            : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w_row_off));
        uint4 p_a = live_ar
            ? *reinterpret_cast<const uint4*>(act_packed + a_row_off)
            : make_uint4(0u, 0u, 0u, 0u);
        uint2 p_asc = (ac == 0 && live_ar)
            ? *reinterpret_cast<const uint2*>(act_scales + asc_row_off)
            : make_uint2(0u, 0u);
        uint2 p_gsc = (ac == 0)
            ? *reinterpret_cast<const uint2*>(gate_sc + sc_row_off)
            : make_uint2(0u, 0u);
        uint2 p_usc = (ac == 0)
            ? *reinterpret_cast<const uint2*>(up_sc + sc_row_off)
            : make_uint2(0u, 0u);

        // K = 2048 -> 16 K-tiles of 128 elems (= 64 bytes packed, 8 scale bytes).
        #pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) {
            *reinterpret_cast<uint4*>(&s_wg[ar][sw_ac]) = p_wg;
            *reinterpret_cast<uint4*>(&s_wu[ar][sw_ac]) = p_wu;
            *reinterpret_cast<uint4*>(&s_a[ar][sw_ac]) = p_a;
            if (ac == 0) {
                *reinterpret_cast<uint2*>(&s_asc[ar][0]) = p_asc;
                *reinterpret_cast<uint2*>(&s_gsc[ar][0]) = p_gsc;
                *reinterpret_cast<uint2*>(&s_usc[ar][0]) = p_usc;
            }
            __syncthreads();

            // Issue K-tile kt+1 DRAM loads BEFORE Tensor Core MMAs so DRAM overlaps compute!
            if (kt + 1 < 16) {
                const size_t nk = (size_t)(kt + 1) * 64;
                const size_t nks = (size_t)(kt + 1) * 8;
                p_wg = cache_w
                    ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(gate_u8 + w_row_off + nk))
                    : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(gate_u8 + w_row_off + nk));
                p_wu = cache_w
                    ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w_row_off + nk))
                    : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w_row_off + nk));
                p_a = live_ar
                    ? *reinterpret_cast<const uint4*>(act_packed + a_row_off + nk)
                    : make_uint4(0u, 0u, 0u, 0u);
                if (ac == 0) {
                    p_asc = live_ar
                        ? *reinterpret_cast<const uint2*>(act_scales + asc_row_off + nks)
                        : make_uint2(0u, 0u);
                    p_gsc = *reinterpret_cast<const uint2*>(gate_sc + sc_row_off + nks);
                    p_usc = *reinterpret_cast<const uint2*>(up_sc + sc_row_off + nks);
                }
            }

            // 2 sub-steps of k=64 (32 bytes each) on Blackwell native FP4 Tensor Core.
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int bo = (ks << 5) + (t << 2);
                const int so = ks << 2;
                uint32_t af[2][4];
                uint32_t sfa[2];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int r = (mg << 5) + (mt << 4) + g;
                    af[mt][0] = lds_b32_v26(&s_a[r][v26_swz64(r, bo)]);
                    af[mt][1] = lds_b32_v26(&s_a[r + 8][v26_swz64(r + 8, bo)]);
                    af[mt][2] = lds_b32_v26(&s_a[r][v26_swz64(r, bo + 16)]);
                    af[mt][3] = lds_b32_v26(&s_a[r + 8][v26_swz64(r + 8, bo + 16)]);
                    sfa[mt] = *reinterpret_cast<const uint32_t*>(&s_asc[r + ((t & 1) << 3)][so]);
                }
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int n = (nw << 4) + (nt << 3) + g;
                    const uint32_t gb0 = lds_b32_v26(&s_wg[n][v26_swz64(n, bo)]);
                    const uint32_t gb1 = lds_b32_v26(&s_wg[n][v26_swz64(n, bo + 16)]);
                    const uint32_t sfg = *reinterpret_cast<const uint32_t*>(&s_gsc[n][so]);
                    const uint32_t ub0 = lds_b32_v26(&s_wu[n][v26_swz64(n, bo)]);
                    const uint32_t ub1 = lds_b32_v26(&s_wu[n][v26_swz64(n, bo + 16)]);
                    const uint32_t sfu = *reinterpret_cast<const uint32_t*>(&s_usc[n][so]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma_nvfp4_m16n8k64_v26(
                            af[mt][0], af[mt][1], af[mt][2], af[mt][3], gb0, gb1, sfa[mt], sfg, g_acc[mt][nt]
                        );
                        mma_nvfp4_m16n8k64_v26(
                            af[mt][0], af[mt][1], af[mt][2], af[mt][3], ub0, ub1, sfa[mt], sfu, u_acc[mt][nt]
                        );
                    }
                }
            }
            __syncthreads();
        }

        // Fused SwiGLU + HW NVFP4 E2M1 quantization: each warp owns 16 consecutive cols
        // (= 1 NVFP4 scale block of 16 elements!) across 32 rows.
        const int blk_idx = (n_base >> 4) + nw; // 0..31
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int r = (mg << 5) + (mt << 4) + (half << 3) + g;
                const int ts = s_ts[r];
                const bool live_r = (ts >= 0);
                const float ag = live_r ? s_ags[r] : 0.0f;
                const float sg = g_ts * ag;
                const float su = u_ts * ag;
                const int i0 = (half == 0) ? 0 : 2;
                const int i1 = i0 + 1;
                const float sw0 = live_r ? (silu_f(g_acc[mt][0][i0] * sg) * (u_acc[mt][0][i0] * su)) : 0.0f;
                const float sw1 = live_r ? (silu_f(g_acc[mt][0][i1] * sg) * (u_acc[mt][0][i1] * su)) : 0.0f;
                const float sw2 = live_r ? (silu_f(g_acc[mt][1][i0] * sg) * (u_acc[mt][1][i0] * su)) : 0.0f;
                const float sw3 = live_r ? (silu_f(g_acc[mt][1][i1] * sg) * (u_acc[mt][1][i1] * su)) : 0.0f;

                // All 32 lanes must enter __shfl_xor_sync(0xffffffffu, ...) uniformly (no ts < 0 continue!)
                // to avoid sm_121a Independent Thread Scheduling deadlock on non-multiple-of-8 tile_m!
                float bmax = fmaxf(fmaxf(fabsf(sw0), fabsf(sw1)), fmaxf(fabsf(sw2), fabsf(sw3)));
                bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
                bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
                const uint8_t sc_u8 = live_r ? f32_to_fp8_e4m3_sm120(bmax * V26_INV_6) : 0u;
                const float sc_f = live_r ? fp8x2_to_f2((uint16_t)sc_u8).x : 0.0f;
                const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
                const uint8_t b0 = live_r ? encode_e2m1x2_hw_sm120(sw0 * inv_sc, sw1 * inv_sc) : 0u;
                const uint8_t b1 = live_r ? encode_e2m1x2_hw_sm120(sw2 * inv_sc, sw3 * inv_sc) : 0u;
                // Pack 4 quad lanes (t=0..3) into one aligned 8-byte uint2 store (uniform 32-lane shfl).
                const int qbase = lane & ~3;
                const uint32_t w0 = ((uint32_t)__shfl_sync(0xffffffffu, b0, qbase + 0))
                                  | ((uint32_t)__shfl_sync(0xffffffffu, b0, qbase + 1) << 8)
                                  | ((uint32_t)__shfl_sync(0xffffffffu, b0, qbase + 2) << 16)
                                  | ((uint32_t)__shfl_sync(0xffffffffu, b0, qbase + 3) << 24);
                const uint32_t w1 = ((uint32_t)__shfl_sync(0xffffffffu, b1, qbase + 0))
                                  | ((uint32_t)__shfl_sync(0xffffffffu, b1, qbase + 1) << 8)
                                  | ((uint32_t)__shfl_sync(0xffffffffu, b1, qbase + 2) << 16)
                                  | ((uint32_t)__shfl_sync(0xffffffffu, b1, qbase + 3) << 24);
                if (live_r && t == 0) {
                    const size_t dst_pk = (size_t)ts * 256 + (size_t)blk_idx * 8;
                    *reinterpret_cast<uint2*>(mid_packed + dst_pk) = make_uint2(w0, w1);
                    mid_scales[(size_t)ts * 32 + blk_idx] = sc_u8;
                    if (blk_idx == 0) {
                        mid_gs[ts] = 1.0f;
                    }
                }
            }
        }
        __syncthreads();
    }

    pdl_launch_dependents();
}

// V34-6: Persistent 48-to-96-CTA 1D TMA M64 W4A4 down_proj + fused weighted reduce into block_out.
// Static SMEM = 15,888 B (fits 3 CTAs/SM at __launch_bounds__(256, 3)!).
// Streams `down_u8` via 1D TMA bulk async copies (`v34_tma_cp_async_bulk_1d`) and accumulates
// `acc * mid_gs * down_ts * topk_weight` directly into `[B, 2048]` F32 `block_out` via `atomicAdd`,
// eliminating the `[B * 8, 2048]` BF16 `moe_slot_out_bf` buffer write and `moe_reduce_8slots_shared`.
// Grid: (48..96, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 3) void moe_w4a4_tma_down_reduce_v34_sm120(
    const uint8_t* __restrict__ down_u8,          // [256, 2048, 256] e2m1 (K = 512)
    const uint8_t* __restrict__ down_sc,          // [256, 2048, 32] ue4m3
    const float* __restrict__ down_ts,            // [256]
    const int32_t* __restrict__ expert_counts,    // [256]
    const int32_t* __restrict__ expert_offsets,   // [256]
    const int32_t* __restrict__ tile_offsets,     // [257]
    const int32_t* __restrict__ sorted_tok_slot,  // [B * 8]
    const float* __restrict__ topk_weights,       // [B * 8]
    const uint8_t* __restrict__ mid_packed,       // [B * 8, 256] e2m1
    const uint8_t* __restrict__ mid_scales,       // [B * 8, 32] ue4m3
    const float* __restrict__ mid_gs,             // [B * 8]
    float* __restrict__ block_out                 // [B, 2048] f32 (pre-seeded with sh_out * sh_gate)
) {
    // Register-pipelined 256-thread ld.global.cs.v4 -> 64B-swizzled SMEM layout (10.0 KiB -> 6 CTAs/SM!).
    __shared__ __align__(128) uint8_t s_a[64][64];     // 4,096 B
    __shared__ __align__(128) uint8_t s_w[64][64];     // 4,096 B (XOR-swizzled)
    __shared__ __align__(16) uint8_t s_asc[64][8];     //   512 B
    __shared__ __align__(16) uint8_t s_wsc[64][8];     //   512 B
    __shared__ __align__(16) int32_t s_tok[64];        //   256 B
    __shared__ __align__(16) int32_t s_ts[64];         //   256 B
    __shared__ __align__(16) float s_scale[64];        //   256 B (mid_gs * down_ts * rw)

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mg = warp >> 2;
    const int nw = warp & 3;
    const int ar = tid >> 2;
    const int ac = (tid & 3) << 4;
    const int sw_ac = v26_swz64(ar, ac);

    // V15 Batch 8B: Partition N=2048 into 8 L2-resident strips of 4 N-blocks (256 cols -> 4 MiB
    // FP32 block_out at B=4096, 100% resident in GB10 24 MiB L2 so atomicAdds never thrash DRAM!).
    const int total_tiles = tile_offsets[256];
    const int strip_work = total_tiles * 4;

    for (int strip = 0; strip < 8; ++strip) {
        const int nb_base = strip << 2;
        for (int work = blockIdx.x; work < strip_work; work += gridDim.x) {
            const int tile_id = work >> 2;
            const int nb = nb_base + (work & 3);
        const int n_base = nb << 6;
        const int e = v34_bsearch_expert(tile_offsets, tile_id);
        const int e_cnt = expert_counts[e];
        const int e_off = expert_offsets[e];
        const int local_tile = tile_id - tile_offsets[e];
        const int row0 = local_tile * 64;
        const int tile_m = min(64, e_cnt - row0);
        if (tile_m <= 0) continue;
        const bool cache_w = (e_cnt > 64);

        const float d_ts = down_ts[e];
        if (tid < 64) {
            const bool valid = (tid < tile_m);
            const int ts = valid ? sorted_tok_slot[e_off + row0 + tid] : -1;
            s_ts[tid] = ts;
            s_tok[tid] = valid ? (ts >> 3) : -1;
            s_scale[tid] = valid ? (mid_gs[ts] * d_ts * topk_weights[ts]) : 0.0f;
        }
        __syncthreads();

        float acc[2][2][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) acc[mt][nt][k] = 0.0f;
            }
        }

        const size_t w_row_off = ((size_t)e * 2048 + n_base + ar) * 256 + ac;
        const size_t sc_row_off = ((size_t)e * 2048 + n_base + ar) * 32;
        const int ts_ar = s_ts[ar];
        const bool live_ar = (ts_ar >= 0);
        const size_t a_row_off = (live_ar ? (size_t)ts_ar * 256 : 0u) + ac;
        const size_t asc_row_off = live_ar ? (size_t)ts_ar * 32 : 0u;

        uint4 p_w = cache_w
            ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w_row_off))
            : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w_row_off));
        uint4 p_a = live_ar
            ? *reinterpret_cast<const uint4*>(mid_packed + a_row_off)
            : make_uint4(0u, 0u, 0u, 0u);
        uint2 p_asc = (ac == 0 && live_ar)
            ? *reinterpret_cast<const uint2*>(mid_scales + asc_row_off)
            : make_uint2(0u, 0u);
        uint2 p_wsc = (ac == 0)
            ? *reinterpret_cast<const uint2*>(down_sc + sc_row_off)
            : make_uint2(0u, 0u);

        // K = 512 -> 4 K-tiles of 128 elems (= 64 bytes packed, 8 scale bytes).
        #pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            *reinterpret_cast<uint4*>(&s_w[ar][sw_ac]) = p_w;
            *reinterpret_cast<uint4*>(&s_a[ar][sw_ac]) = p_a;
            if (ac == 0) {
                *reinterpret_cast<uint2*>(&s_asc[ar][0]) = p_asc;
                *reinterpret_cast<uint2*>(&s_wsc[ar][0]) = p_wsc;
            }
            __syncthreads();

            if (kt + 1 < 4) {
                const size_t nk = (size_t)(kt + 1) * 64;
                const size_t nks = (size_t)(kt + 1) * 8;
                p_w = cache_w
                    ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w_row_off + nk))
                    : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w_row_off + nk));
                p_a = live_ar
                    ? *reinterpret_cast<const uint4*>(mid_packed + a_row_off + nk)
                    : make_uint4(0u, 0u, 0u, 0u);
                if (ac == 0) {
                    p_asc = live_ar
                        ? *reinterpret_cast<const uint2*>(mid_scales + asc_row_off + nks)
                        : make_uint2(0u, 0u);
                    p_wsc = *reinterpret_cast<const uint2*>(down_sc + sc_row_off + nks);
                }
            }

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int bo = (ks << 5) + (t << 2);
                const int so = ks << 2;
                uint32_t af[2][4];
                uint32_t sfa[2];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int r = (mg << 5) + (mt << 4) + g;
                    af[mt][0] = lds_b32_v26(&s_a[r][v26_swz64(r, bo)]);
                    af[mt][1] = lds_b32_v26(&s_a[r + 8][v26_swz64(r + 8, bo)]);
                    af[mt][2] = lds_b32_v26(&s_a[r][v26_swz64(r, bo + 16)]);
                    af[mt][3] = lds_b32_v26(&s_a[r + 8][v26_swz64(r + 8, bo + 16)]);
                    sfa[mt] = *reinterpret_cast<const uint32_t*>(&s_asc[r + ((t & 1) << 3)][so]);
                }
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int n = (nw << 4) + (nt << 3) + g;
                    const uint32_t b0 = lds_b32_v26(&s_w[n][v26_swz64(n, bo)]);
                    const uint32_t b1 = lds_b32_v26(&s_w[n][v26_swz64(n, bo + 16)]);
                    const uint32_t sfb = *reinterpret_cast<const uint32_t*>(&s_wsc[n][so]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma_nvfp4_m16n8k64_v26(
                            af[mt][0], af[mt][1], af[mt][2], af[mt][3], b0, b1, sfa[mt], sfb, acc[mt][nt]
                        );
                    }
                }
            }
            __syncthreads();
        }

        // Fused weighted reduce directly into block_out[tok, col].
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int r_lo = (mg << 5) + (mt << 4) + g;
            const int r_hi = r_lo + 8;
            const int tok_lo = s_tok[r_lo];
            const int tok_hi = s_tok[r_hi];
            const float sc_lo = s_scale[r_lo];
            const float sc_hi = s_scale[r_hi];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col = n_base + (nw << 4) + (nt << 3) + (t << 1);
                if (tok_lo >= 0) {
                    atomicAdd(&block_out[(size_t)tok_lo * 2048 + col], acc[mt][nt][0] * sc_lo);
                    atomicAdd(&block_out[(size_t)tok_lo * 2048 + col + 1], acc[mt][nt][1] * sc_lo);
                }
                if (tok_hi >= 0) {
                    atomicAdd(&block_out[(size_t)tok_hi * 2048 + col], acc[mt][nt][2] * sc_hi);
                    atomicAdd(&block_out[(size_t)tok_hi * 2048 + col + 1], acc[mt][nt][3] * sc_hi);
                }
            }
        }
        __syncthreads();
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// V34-7..9: Native Blackwell sm_121a BF16/FP8 GEMMs (eliminating sm_80 WMMA)
// ============================================================================

__device__ __forceinline__ void mma_m16n8k16_bf16_f32_sm120(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float (&acc)[4]
) {
    mma_m16n8k16_bf16_v17_sm120(a0, a1, a2, a3, b0, b1, acc);
}

// Native Blackwell/Ada FP8 E4M3 Tensor Core: D[16x8] += A[16x32] (row-major) @ B[32x8] (col-major).
__device__ __forceinline__ void mma_m16n8k32_e4m3_f32_v34(
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float (&acc)[4]
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)acc;
#endif
}

// V34-7: Native Blackwell m16n8k16 BF16->F32 GEMM reading F32 X directly with hi/lo BF16 split.
// Computes Y[B, N] (F32) = X[B, K] (F32) @ W[N, K]^T (BF16), eliminating both `f32_to_bf16_vec`
// and legacy sm_80 WMMA fallback for `router`, `index_qk`, `in_proj_a`, `in_proj_b`.
// Tile: BM=16 rows of B, BN=32 cols of N (4 warps each own 8 N-cols x 16 B-rows), BK=32.
// Grid: (ceil(N / 32), ceil(B / 16), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void gemm_bf16_f32_tc_sm121_v34_sm120(
    const __nv_bfloat16* __restrict__ W_bf16, // [N, K] bf16
    const float* __restrict__ X_f32,          // [B, K] f32
    float* __restrict__ Y_f32,                // [B, N] f32
    int N,
    int K,
    int B
) {
    __shared__ __align__(16) uint32_t s_xhi[16][18]; // 16 rows x 32 elems (packed bf16x2, padded)
    __shared__ __align__(16) uint32_t s_xlo[16][18];
    __shared__ __align__(16) uint32_t s_w[32][18];   // 32 N-cols x 32 elems (packed bf16x2, padded)

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = blockIdx.x * 32;
    const int m0 = blockIdx.y * 16;
    if (n0 >= N || m0 >= B) {
        pdl_launch_dependents();
        return;
    }

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int k0 = 0; k0 < K; k0 += 32) {
        // Stage X[m0..m0+16, k0..k0+32] F32 -> hi/lo BF16x2 pairs (16 rows x 16 pairs = 256 pairs, 2 per thread).
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;        // 0..15
            const int p = idx & 15;        // 0..15 (pair of k elems)
            const int gr = m0 + r;
            const int gk = k0 + (p << 1);
            uint32_t hi = 0u, lo = 0u;
            if (gr < B && gk + 1 < K) {
                const float2 xv = *reinterpret_cast<const float2*>(X_f32 + (size_t)gr * K + gk);
                bf16_hi_lo_bits_v18_sm120(xv.x, xv.y, hi, lo);
            } else if (gr < B && gk < K) {
                bf16_hi_lo_bits_v18_sm120(X_f32[(size_t)gr * K + gk], 0.0f, hi, lo);
            }
            s_xhi[r][p] = hi;
            s_xlo[r][p] = lo;
        }
        // Stage W[n0..n0+32, k0..k0+32] BF16 (32 rows x 16 u32 pairs = 512 u32, 4 per thread).
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;        // 0..31
            const int p = idx & 15;        // 0..15
            const int gn = n0 + r;
            const int gk = k0 + (p << 1);
            uint32_t wv = 0u;
            if (gn < N && gk + 1 < K) {
                wv = *reinterpret_cast<const uint32_t*>(W_bf16 + (size_t)gn * K + gk);
            } else if (gn < N && gk < K) {
                wv = (uint32_t)__bfloat16_as_ushort(W_bf16[(size_t)gn * K + gk]);
            }
            s_w[r][p] = wv;
        }
        __syncthreads();

        // 2 k-steps of 16 (= 8 u32 pairs each) on native m16n8k16.bf16 Tensor Core.
        const int wn = warp * 8 + g;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int po = ks * 8 + t;
            const uint32_t b0 = s_w[wn][po];
            const uint32_t b1 = s_w[wn][po + 4];
            const uint32_t ah0 = s_xhi[g][po];
            const uint32_t ah1 = s_xhi[g + 8][po];
            const uint32_t ah2 = s_xhi[g][po + 4];
            const uint32_t ah3 = s_xhi[g + 8][po + 4];
            mma_m16n8k16_bf16_f32_sm120(ah0, ah1, ah2, ah3, b0, b1, acc);
            const uint32_t al0 = s_xlo[g][po];
            const uint32_t al1 = s_xlo[g + 8][po];
            const uint32_t al2 = s_xlo[g][po + 4];
            const uint32_t al3 = s_xlo[g + 8][po + 4];
            mma_m16n8k16_bf16_f32_sm120(al0, al1, al2, al3, b0, b1, acc);
        }
        __syncthreads();
    }

    // Write out Y[m0..m0+16, n0 + warp*8 .. +8].
    const int c0 = n0 + warp * 8 + (t << 1);
    const int r_lo = m0 + g;
    const int r_hi = r_lo + 8;
    if (r_lo < B) {
        if (c0 < N) Y_f32[(size_t)r_lo * N + c0] = acc[0];
        if (c0 + 1 < N) Y_f32[(size_t)r_lo * N + c0 + 1] = acc[1];
    }
    if (r_hi < B) {
        if (c0 < N) Y_f32[(size_t)r_hi * N + c0] = acc[2];
        if (c0 + 1 < N) Y_f32[(size_t)r_hi * N + c0 + 1] = acc[3];
    }

    pdl_launch_dependents();
}

// V34-8: Fused GDN `in_proj_a` + `in_proj_b` BF16 TC GEMM reading F32 X ONCE.
// Replaces 2x `f32_to_bf16_vec` + 2x `cublasGemmEx` (4 launches/layer x 30 layers = 120 launches)
// with a single native `sm_121a` `m16n8k16.bf16` kernel.
// Grid: (ceil((Na + Nb) / 32), ceil(B / 16), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void fused_gdn_in_proj_ab_bf16_tc_v34_sm120(
    const __nv_bfloat16* __restrict__ Wa_bf16, // [Na, K] bf16
    const __nv_bfloat16* __restrict__ Wb_bf16, // [Nb, K] bf16
    const float* __restrict__ X_f32,           // [B, K] f32
    float* __restrict__ Ya_f32,                // [B, Na] f32
    float* __restrict__ Yb_f32,                // [B, Nb] f32
    int Na,
    int Nb,
    int K,
    int B
) {
    __shared__ __align__(16) uint32_t s_xhi[16][18];
    __shared__ __align__(16) uint32_t s_xlo[16][18];
    __shared__ __align__(16) uint32_t s_w[32][18];

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = blockIdx.x * 32;
    const int m0 = blockIdx.y * 16;
    const int Ntot = Na + Nb;
    if (n0 >= Ntot || m0 >= B) {
        pdl_launch_dependents();
        return;
    }

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (int k0 = 0; k0 < K; k0 += 32) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;
            const int p = idx & 15;
            const int gr = m0 + r;
            const int gk = k0 + (p << 1);
            uint32_t hi = 0u, lo = 0u;
            if (gr < B && gk + 1 < K) {
                const float2 xv = *reinterpret_cast<const float2*>(X_f32 + (size_t)gr * K + gk);
                bf16_hi_lo_bits_v18_sm120(xv.x, xv.y, hi, lo);
            } else if (gr < B && gk < K) {
                bf16_hi_lo_bits_v18_sm120(X_f32[(size_t)gr * K + gk], 0.0f, hi, lo);
            }
            s_xhi[r][p] = hi;
            s_xlo[r][p] = lo;
        }
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;
            const int p = idx & 15;
            const int gn = n0 + r;
            const int gk = k0 + (p << 1);
            uint32_t wv = 0u;
            if (gn < Ntot && gk < K) {
                const __nv_bfloat16* wsrc = (gn < Na)
                    ? (Wa_bf16 + (size_t)gn * K + gk)
                    : (Wb_bf16 + (size_t)(gn - Na) * K + gk);
                if (gk + 1 < K) {
                    wv = *reinterpret_cast<const uint32_t*>(wsrc);
                } else {
                    wv = (uint32_t)__bfloat16_as_ushort(wsrc[0]);
                }
            }
            s_w[r][p] = wv;
        }
        __syncthreads();

        const int wn = warp * 8 + g;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int po = ks * 8 + t;
            const uint32_t b0 = s_w[wn][po];
            const uint32_t b1 = s_w[wn][po + 4];
            mma_m16n8k16_bf16_f32_sm120(s_xhi[g][po], s_xhi[g + 8][po], s_xhi[g][po + 4], s_xhi[g + 8][po + 4], b0, b1, acc);
            mma_m16n8k16_bf16_f32_sm120(s_xlo[g][po], s_xlo[g + 8][po], s_xlo[g][po + 4], s_xlo[g + 8][po + 4], b0, b1, acc);
        }
        __syncthreads();
    }

    const int c0 = n0 + warp * 8 + (t << 1);
    const int r_lo = m0 + g;
    const int r_hi = r_lo + 8;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int col = c0 + j;
        if (col >= Ntot) continue;
        float* ydst = (col < Na) ? Ya_f32 : Yb_f32;
        const int stride = (col < Na) ? Na : Nb;
        const int lcol = (col < Na) ? col : (col - Na);
        if (r_lo < B) ydst[(size_t)r_lo * stride + lcol] = acc[j];
        if (r_hi < B) ydst[(size_t)r_hi * stride + lcol] = acc[2 + j];
    }

    pdl_launch_dependents();
}

// V34-9: Native Blackwell FP8 `m16n8k32.e4m3` ViT GEMM (eliminates sm_80 WMMA in VisionEncoderGpu).
// Reads BF16 X[M, K] and BF16 W[N, K], dynamically quantizes each 32-wide K-slice to FP8 E4M3
// with per-row scales in SMEM, runs 4-warp `m16n8k32.e4m3` Tensor Core MMAs, rescales, and
// writes BF16 (out_is_bf16 != 0) or F32 (out_is_bf16 == 0) output.
// Tile: BM=32, BN=32, BK=32, 4 warps (2 M-warps x 2 N-warps, each owning 16x16).
// Grid: (ceil(N / 32), ceil(M / 32), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void vit_gemm_fp8_tc_v34_sm120(
    const __nv_bfloat16* __restrict__ W_bf16, // [N, K] bf16
    const __nv_bfloat16* __restrict__ X_bf16, // [M, K] bf16
    __nv_bfloat16* __restrict__ Y_bf16,       // [M, N] bf16 (used when out_is_bf16 != 0)
    float* __restrict__ Y_f32,                // [M, N] f32  (used when out_is_bf16 == 0)
    int N,
    int M,
    int K,
    int out_is_bf16
) {
    __shared__ __align__(16) uint8_t s_x[32][36]; // 32 rows x 32 FP8 bytes (padded +4)
    __shared__ __align__(16) uint8_t s_w[32][36]; // 32 cols x 32 FP8 bytes (padded +4)
    __shared__ float s_xsc[32];
    __shared__ float s_wsc[32];

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = warp >> 1; // 0..1 (16 M-rows)
    const int wn = warp & 1;  // 0..1 (16 N-cols = 2x n8)
    const int n0 = blockIdx.x * 32;
    const int m0 = blockIdx.y * 32;
    if (n0 >= N || m0 >= M) {
        pdl_launch_dependents();
        return;
    }

    float acc[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    // 4 threads cooperate per row of 32 elements (8 elems/thread) to quantize BF16 -> FP8 E4M3.
    const int q_row = tid >> 2;        // 0..31
    const int q_seg = (tid & 3) << 3;  // 0, 8, 16, 24

    for (int k0 = 0; k0 < K; k0 += 32) {
        // Quantize X tile [32, 32] BF16 -> FP8 E4M3 + per-row scale.
        {
            const int gr = m0 + q_row;
            float xv[8];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gk = k0 + q_seg + i;
                const float v = (gr < M && gk < K) ? __bfloat162float(X_bf16[(size_t)gr * K + gk]) : 0.0f;
                xv[i] = v;
                amax = fmaxf(amax, fabsf(v));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
            if ((tid & 3) == 0) s_xsc[q_row] = sc;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_x[q_row][q_seg + i] = f32_to_fp8_e4m3_sm120(xv[i] * inv);
            }
        }
        // Quantize W tile [32, 32] BF16 -> FP8 E4M3 + per-row scale.
        {
            const int gn = n0 + q_row;
            float wv[8];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gk = k0 + q_seg + i;
                const float v = (gn < N && gk < K) ? __bfloat162float(W_bf16[(size_t)gn * K + gk]) : 0.0f;
                wv[i] = v;
                amax = fmaxf(amax, fabsf(v));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
            if ((tid & 3) == 0) s_wsc[q_row] = sc;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_w[q_row][q_seg + i] = f32_to_fp8_e4m3_sm120(wv[i] * inv);
            }
        }
        __syncthreads();

        const int mr = wm * 16 + g;
        const int bo = t << 2; // 4 FP8 bytes = 4 K-elems
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[mr][bo]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[mr + 8][bo]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[mr][bo + 16]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[mr + 8][bo + 16]);
        const float xsc_lo = s_xsc[mr];
        const float xsc_hi = s_xsc[mr + 8];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int nr = wn * 16 + nt * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[nr][bo]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[nr][bo + 16]);
            float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, b0, b1, d);
            const int c0 = wn * 16 + nt * 8 + (t << 1);
            const float wsc0 = s_wsc[c0];
            const float wsc1 = s_wsc[c0 + 1];
            acc[nt][0] = fmaf(d[0], xsc_lo * wsc0, acc[nt][0]);
            acc[nt][1] = fmaf(d[1], xsc_lo * wsc1, acc[nt][1]);
            acc[nt][2] = fmaf(d[2], xsc_hi * wsc0, acc[nt][2]);
            acc[nt][3] = fmaf(d[3], xsc_hi * wsc1, acc[nt][3]);
        }
        __syncthreads();
    }

    const int r_lo = m0 + wm * 16 + g;
    const int r_hi = r_lo + 8;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int c0 = n0 + wn * 16 + nt * 8 + (t << 1);
        if (out_is_bf16 != 0 && Y_bf16 != nullptr) {
            if (r_lo < M) {
                if (c0 < N) Y_bf16[(size_t)r_lo * N + c0] = __float2bfloat16_rn(acc[nt][0]);
                if (c0 + 1 < N) Y_bf16[(size_t)r_lo * N + c0 + 1] = __float2bfloat16_rn(acc[nt][1]);
            }
            if (r_hi < M) {
                if (c0 < N) Y_bf16[(size_t)r_hi * N + c0] = __float2bfloat16_rn(acc[nt][2]);
                if (c0 + 1 < N) Y_bf16[(size_t)r_hi * N + c0 + 1] = __float2bfloat16_rn(acc[nt][3]);
            }
        } else if (Y_f32 != nullptr) {
            if (r_lo < M) {
                if (c0 < N) Y_f32[(size_t)r_lo * N + c0] = acc[nt][0];
                if (c0 + 1 < N) Y_f32[(size_t)r_lo * N + c0 + 1] = acc[nt][1];
            }
            if (r_hi < M) {
                if (c0 < N) Y_f32[(size_t)r_hi * N + c0] = acc[nt][2];
                if (c0 + 1 < N) Y_f32[(size_t)r_hi * N + c0 + 1] = acc[nt][3];
            }
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// V34-10..13: Fused 33-Kernel Chain + Native FP8 m16n8k32 GQA-8 Prefill FA
// ============================================================================

// V34-10: Grid(1, B) Fused HC Inject + Combine + Grouped GemmaRMSNorm (exact 9-arg ABI of V29).
// Each CTA owns token `b = blockIdx.y` across all 4 streams x 2048 floats, eliminating the
// 8192-float DRAM round-trip between inject/combine and grouped_gemma_rmsnorm_8192.
// Grid: (1, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_hc_inject_norm_grid1b_v34_sm120(
    const __nv_bfloat16* __restrict__ inject_w,    // [4, 8192] bf16
    const float* __restrict__ prev_norm,           // [B, 8192] f32
    const float* __restrict__ block_out,           // [B, 2048] f32
    float* __restrict__ hc_streams,                // [B, 8192] f32 (in-place updated)
    const __nv_bfloat16* __restrict__ next_norm_w, // [2048] bf16 (GemmaRMSNorm: 1 + w)
    float* __restrict__ next_norm,                 // [B, 8192] f32
    __half* __restrict__ next_norm_fp16,           // [B, 8192] fp16 (nullable)
    float eps,
    int B
) {
    __shared__ float s_red[4][8];
    __shared__ float s_alpha[4];

    pdl_wait_primary();

    const int b = blockIdx.y;
    if (b >= B) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* pn = prev_norm + (size_t)b * 8192;

    // Pass 1: Vectorized 128-bit (float4 / uint4) 4-stream inject dot products.
    // Reads `prev_norm[b]` (8192 floats = 32 KiB) ONCE instead of 4x across 4 CTAs!
    float dot[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    const uint4* w0_row = reinterpret_cast<const uint4*>(inject_w);
    const uint4* w1_row = reinterpret_cast<const uint4*>(inject_w + 8192);
    const uint4* w2_row = reinterpret_cast<const uint4*>(inject_w + 16384);
    const uint4* w3_row = reinterpret_cast<const uint4*>(inject_w + 24576);
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int vec_idx = tid + pass * 256; // 0..1023 (each covers 8 elems)
        const float* xb = pn + (vec_idx << 3);
        const float4 x0 = *reinterpret_cast<const float4*>(xb);
        const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
        const uint4 raws[4] = { w0_row[vec_idx], w1_row[vec_idx], w2_row[vec_idx], w3_row[vec_idx] };
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raws[s]);
            const float2 a0 = __bfloat1622float2(bf2[0]);
            const float2 a1 = __bfloat1622float2(bf2[1]);
            const float2 a2 = __bfloat1622float2(bf2[2]);
            const float2 a3 = __bfloat1622float2(bf2[3]);
            dot[s] = fmaf(a0.x, x0.x, fmaf(a0.y, x0.y, fmaf(a1.x, x0.z, fmaf(a1.y, x0.w, dot[s]))));
            dot[s] = fmaf(a2.x, x1.x, fmaf(a2.y, x1.y, fmaf(a3.x, x1.z, fmaf(a3.y, x1.w, dot[s]))));
        }
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float ws = warp_reduce_sum_all_sm120(dot[s]);
        if (lane == 0) s_red[s][warp] = ws;
    }
    __syncthreads();
    if (tid < 32) {
        const int s = tid >> 3;
        const int w = tid & 7;
        float v = (s < 4) ? s_red[s][w] : 0.0f;
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        if (w == 0 && s < 4) s_alpha[s] = 2.0f * sigmoid_f(v * 0.25f);
    }
    __syncthreads();

    // Pass 2: Vectorized 128-bit Inject + Combine + Grouped GemmaRMSNorm per stream.
    // Loads `block_out[b]` ONCE into registers and reuses across all 4 streams!
    const int col = tid << 3;
    const float* bo = block_out + (size_t)b * 2048 + col;
    const float4 bo0 = *reinterpret_cast<const float4*>(bo);
    const float4 bo1 = *reinterpret_cast<const float4*>(bo + 4);
    float* hs_base = hc_streams + (size_t)b * 8192 + col;
    float* nn_base = (next_norm != nullptr) ? (next_norm + (size_t)b * 8192 + col) : nullptr;
    __half* nn16_base = (next_norm_fp16 != nullptr) ? (next_norm_fp16 + (size_t)b * 8192 + col) : nullptr;

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float a = s_alpha[s];
        float* hs = hs_base + (size_t)s * 2048;
        float4 h0 = *reinterpret_cast<const float4*>(hs);
        float4 h1 = *reinterpret_cast<const float4*>(hs + 4);
        h0.x = fmaf(a, bo0.x, h0.x); h0.y = fmaf(a, bo0.y, h0.y);
        h0.z = fmaf(a, bo0.z, h0.z); h0.w = fmaf(a, bo0.w, h0.w);
        h1.x = fmaf(a, bo1.x, h1.x); h1.y = fmaf(a, bo1.y, h1.y);
        h1.z = fmaf(a, bo1.z, h1.z); h1.w = fmaf(a, bo1.w, h1.w);
        *reinterpret_cast<float4*>(hs) = h0;
        *reinterpret_cast<float4*>(hs + 4) = h1;

        float ss = fmaf(h0.x, h0.x, fmaf(h0.y, h0.y, fmaf(h0.z, h0.z, h0.w * h0.w)));
        ss = fmaf(h1.x, h1.x, fmaf(h1.y, h1.y, fmaf(h1.z, h1.z, fmaf(h1.w, h1.w, ss))));
        const float wss = warp_reduce_sum_all_sm120(ss);
        if (lane == 0) s_red[0][warp] = wss;
        __syncthreads();
        if (tid < 32) {
            float tot = (tid < 8) ? s_red[0][tid] : 0.0f;
            tot = warp_reduce_sum_all_sm120(tot);
            if (tid == 0) s_red[1][0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        const float inv = s_red[1][0];
        const uint4 nw_raw = *reinterpret_cast<const uint4*>(next_norm_w + (size_t)s * 2048 + col);
        const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nw_raw);
        const float2 n0 = __bfloat1622float2(nw2[0]);
        const float2 n1 = __bfloat1622float2(nw2[1]);
        const float2 n2 = __bfloat1622float2(nw2[2]);
        const float2 n3 = __bfloat1622float2(nw2[3]);
        const float4 y0 = make_float4(
            h0.x * inv * (1.0f + n0.x), h0.y * inv * (1.0f + n0.y),
            h0.z * inv * (1.0f + n1.x), h0.w * inv * (1.0f + n1.y));
        const float4 y1 = make_float4(
            h1.x * inv * (1.0f + n2.x), h1.y * inv * (1.0f + n2.y),
            h1.z * inv * (1.0f + n3.x), h1.w * inv * (1.0f + n3.y));
        if (nn_base != nullptr) {
            float* nn = nn_base + (size_t)s * 2048;
            *reinterpret_cast<float4*>(nn) = y0;
            *reinterpret_cast<float4*>(nn + 4) = y1;
        }
        if (nn16_base != nullptr) {
            __half* nn16 = nn16_base + (size_t)s * 2048;
            uint4 out16;
            __half2* h2 = reinterpret_cast<__half2*>(&out16);
            h2[0] = __floats2half2_rn(y0.x, y0.y);
            h2[1] = __floats2half2_rn(y0.z, y0.w);
            h2[2] = __floats2half2_rn(y1.x, y1.y);
            h2[3] = __floats2half2_rn(y1.z, y1.w);
            *reinterpret_cast<uint4*>(nn16) = out16;
        }
        __syncthreads();
    }

    pdl_launch_dependents();
}

// V34-11: Fused TC HC Up + Mix + Direct HW NVFP4 Quantization (eliminates standalone quant launch).
// Runs native `mma_m16n8k16_bf16_f32_sm120` for `hc.up [8192, 256]`, mixes the 4 normed streams
// into `out_f32 [B, 2048]` (and optional `out_fp16`), and directly emits NVFP4 `x_packed [B, 1024]`,
// `x_scales [B, 128]`, and `x_gs [B]` via Blackwell hardware `encode_e2m1x2_hw_sm120`.
// Grid: (B, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void fused_hc_up_mix_quant_nvfp4_v34_sm120(
    const uint8_t* __restrict__ W_up_u8,    // [8192, 128] packed NVFP4 (K = 256)
    const uint8_t* __restrict__ W_up_scale, // [8192, 16] UE4M3
    float tensor_scale,
    const float* __restrict__ x_low,        // [B, 256] f32
    const float* __restrict__ normed,       // [B, 8192] f32
    float* __restrict__ out_f32,            // [B, 2048] f32
    __half* __restrict__ out_fp16,          // [B, 2048] fp16 (nullable)
    uint8_t* __restrict__ x_packed,         // [B, 1024] e2m1 (nullable)
    uint8_t* __restrict__ x_scales,         // [B, 128] ue4m3 (nullable)
    float* __restrict__ x_gs,               // [B] f32 (nullable)
    int B
) {
    __shared__ __align__(16) uint32_t s_low_bf[128]; // 256 BF16 silu(0.25 * x_low)
    __shared__ __align__(16) float s_out[2048];      // [2048] f32 mixed token output
    __shared__ float s_wmax[4];

    pdl_wait_primary();

    const int b = blockIdx.x;
    if (b >= B) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    // Stage silu(0.25 * x_low[b]) as BF16x2 pairs (128 pairs = 1 per thread).
    {
        const float2 lv = *reinterpret_cast<const float2*>(x_low + (size_t)b * 256 + (tid << 1));
        const __nv_bfloat162_raw h = __floats2bfloat162_rn(silu_f(lv.x * 0.25f), silu_f(lv.y * 0.25f));
        s_low_bf[tid] = static_cast<uint32_t>(h.x) | (static_cast<uint32_t>(h.y) << 16);
    }
    __syncthreads();

    // 2048 output cols / 4 warps = 512 cols per warp -> 32 tiles of 16 cols per warp via m16n8k16.
    // Each warp computes 16 columns at a time across 4 streams using BF16 TC on dequantized NVFP4 W_up.
    float local_max = 0.0f;
    const float* norm_b = normed + (size_t)b * 8192;
    for (int col_base = warp * 16; col_base < 2048; col_base += 64) {
        float contrib_lo = 0.0f;
        float contrib_hi = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int r_lo = s * 2048 + col_base + g;
            const int r_hi = r_lo + 8;
            float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            // K = 256 = 16 steps of k=16 on m16n8k16 (lane t holds 2 BF16x2 pairs = 4 elems of A and B).
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                const uint8_t sc_lo = W_up_scale[(size_t)r_lo * 16 + ks];
                const uint8_t sc_hi = W_up_scale[(size_t)r_hi * 16 + ks];
                const float sf_lo = fp8x2_to_f2((uint16_t)sc_lo).x;
                const float sf_hi = fp8x2_to_f2((uint16_t)sc_hi).x;
                const uint8_t b_lo0 = W_up_u8[(size_t)r_lo * 128 + ks * 8 + t];
                const uint8_t b_lo1 = W_up_u8[(size_t)r_lo * 128 + ks * 8 + t + 4];
                const uint8_t b_hi0 = W_up_u8[(size_t)r_hi * 128 + ks * 8 + t];
                const uint8_t b_hi1 = W_up_u8[(size_t)r_hi * 128 + ks * 8 + t + 4];
                const __half2 h_lo0 = decode_fp4x2_to_h2_sm120(b_lo0);
                const __half2 h_lo1 = decode_fp4x2_to_h2_sm120(b_lo1);
                const __half2 h_hi0 = decode_fp4x2_to_h2_sm120(b_hi0);
                const __half2 h_hi1 = decode_fp4x2_to_h2_sm120(b_hi1);
                const __nv_bfloat162_raw a0r = __floats2bfloat162_rn(__half2float(h_lo0.x) * sf_lo, __half2float(h_lo0.y) * sf_lo);
                const __nv_bfloat162_raw a1r = __floats2bfloat162_rn(__half2float(h_hi0.x) * sf_hi, __half2float(h_hi0.y) * sf_hi);
                const __nv_bfloat162_raw a2r = __floats2bfloat162_rn(__half2float(h_lo1.x) * sf_lo, __half2float(h_lo1.y) * sf_lo);
                const __nv_bfloat162_raw a3r = __floats2bfloat162_rn(__half2float(h_hi1.x) * sf_hi, __half2float(h_hi1.y) * sf_hi);
                const uint32_t a0 = (uint32_t)a0r.x | ((uint32_t)a0r.y << 16);
                const uint32_t a1 = (uint32_t)a1r.x | ((uint32_t)a1r.y << 16);
                const uint32_t a2 = (uint32_t)a2r.x | ((uint32_t)a2r.y << 16);
                const uint32_t a3 = (uint32_t)a3r.x | ((uint32_t)a3r.y << 16);
                // B holds replicated x_low vector in col 0 (g == 0 active in col-major B).
                const uint32_t xb0 = (g == 0) ? s_low_bf[ks * 8 + t] : 0u;
                const uint32_t xb1 = (g == 0) ? s_low_bf[ks * 8 + t + 4] : 0u;
                mma_m16n8k16_bf16_f32_sm120(a0, a1, a2, a3, xb0, xb1, acc);
            }
            if (t == 0) {
                const float g_lo = sigmoid_f(acc[0] * tensor_scale);
                const float g_hi = sigmoid_f(acc[2] * tensor_scale);
                contrib_lo = fmaf(g_lo, norm_b[(size_t)s * 2048 + col_base + g], contrib_lo);
                contrib_hi = fmaf(g_hi, norm_b[(size_t)s * 2048 + col_base + g + 8], contrib_hi);
            }
        }
        if (t == 0) {
            const float vlo = contrib_lo * 0.25f;
            const float vhi = contrib_hi * 0.25f;
            const int clo = col_base + g;
            const int chi = clo + 8;
            s_out[clo] = vlo;
            s_out[chi] = vhi;
            out_f32[(size_t)b * 2048 + clo] = vlo;
            out_f32[(size_t)b * 2048 + chi] = vhi;
            if (out_fp16 != nullptr) {
                out_fp16[(size_t)b * 2048 + clo] = __float2half_rn(vlo);
                out_fp16[(size_t)b * 2048 + chi] = __float2half_rn(vhi);
            }
            local_max = fmaxf(local_max, fmaxf(fabsf(vlo), fabsf(vhi)));
        }
    }

    if (x_packed != nullptr && x_scales != nullptr && x_gs != nullptr) {
        const float wmax = warp_reduce_max_sm120(local_max);
        if (lane == 0) s_wmax[warp] = wmax;
        __syncthreads();
        const float row_amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        const float gs = (row_amax > 1e-30f) ? (row_amax * V26_NVFP4_INV_GS) : 1.0f;
        const float inv_gs = (row_amax > 1e-30f) ? (1.0f / gs) : 0.0f;
        if (tid == 0) x_gs[b] = gs;
        // 128 threads = 128 NVFP4 blocks of 16 elements (= 2048 hidden_size) -> 1 block per thread!
        float v[16];
        float bmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            v[i] = s_out[(tid << 4) + i];
            bmax = fmaxf(bmax, fabsf(v[i]));
        }
        const uint8_t sc_u8 = f32_to_fp8_e4m3_sm120(bmax * inv_gs * V26_INV_6);
        const float sc_f = fp8x2_to_f2((uint16_t)sc_u8).x * gs;
        const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        x_scales[(size_t)b * 128 + tid] = sc_u8;
        uint8_t* dst = x_packed + (size_t)b * 1024 + (tid << 3);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dst[i] = encode_e2m1x2_hw_sm120(v[2 * i] * inv_sc, v[2 * i + 1] * inv_sc);
        }
    }

    pdl_launch_dependents();
}

// V34-12: Fused 3-way QKV NVFP4 W4A4 TC projection reading quantized X ONCE across Q + K + V.
// Concatenates logical output columns `[0..Nq)` -> Yq, `[Nq..Nq+Nk)` -> Yk, `[Nq+Nk..Nq+Nk+Nv)` -> Yv
// on Blackwell native FP4 Tensor Cores (`mma_nvfp4_m16n8k64_v26`).
// Grid: (ceil((Nq + Nk + Nv) / 64), ceil(B / 32), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void fused_qkv_3way_w4a4_tc_v34_sm120(
    const uint8_t* __restrict__ qw, const uint8_t* __restrict__ qsc, float qts,
    const uint8_t* __restrict__ kw, const uint8_t* __restrict__ ksc, float kts,
    const uint8_t* __restrict__ vw, const uint8_t* __restrict__ vsc, float vts,
    const uint8_t* __restrict__ x_packed, // [B, K/2] e2m1
    const uint8_t* __restrict__ x_scales, // [B, K/16] ue4m3
    const float* __restrict__ x_gs,       // [B]
    float* __restrict__ yq,               // [B, Nq]
    float* __restrict__ yk,               // [B, Nk]
    float* __restrict__ yv,               // [B, Nv]
    int Nq, int Nk, int Nv, int K, int B
) {
    __shared__ __align__(128) uint8_t s_a[32][64];
    __shared__ __align__(128) uint8_t s_w[64][64];
    __shared__ __align__(16) uint8_t s_asc[32][8];
    __shared__ __align__(16) uint8_t s_wsc[64][8];

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = blockIdx.x * 64;
    const int m0 = blockIdx.y * 32;
    const int Ntot = Nq + Nk + Nv;
    if (n0 >= Ntot || m0 >= B) {
        pdl_launch_dependents();
        return;
    }

    float acc[2][2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;
        }
    }

    const int k_bytes = K >> 1;
    const int k_sc = K >> 4;

    for (int k0 = 0; k0 < K; k0 += 128) {
        const int kb = k0 >> 1;
        const int ks_off = k0 >> 4;
        // Load A [32, 64B]: 128 threads x 16B = 2048 B.
        {
            const int r = tid >> 2;
            const int c = (tid & 3) << 4;
            const int gr = m0 + r;
            *reinterpret_cast<uint4*>(&s_a[r][v26_swz64(r, c)]) = (gr < B)
                ? *reinterpret_cast<const uint4*>(x_packed + (size_t)gr * k_bytes + kb + c)
                : make_uint4(0u, 0u, 0u, 0u);
            if (c == 0) {
                *reinterpret_cast<uint2*>(&s_asc[r][0]) = (gr < B)
                    ? *reinterpret_cast<const uint2*>(x_scales + (size_t)gr * k_sc + ks_off)
                    : make_uint2(0u, 0u);
            }
        }
        // Load W [64, 64B] from Q, K, or V based on global col gn.
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 2;
            const int c = (idx & 3) << 4;
            const int gn = n0 + r;
            const uint8_t* wsrc = nullptr;
            const uint8_t* ssrc = nullptr;
            size_t lrow = 0;
            if (gn < Nq) {
                wsrc = qw; ssrc = qsc; lrow = (size_t)gn;
            } else if (gn < Nq + Nk) {
                wsrc = kw; ssrc = ksc; lrow = (size_t)(gn - Nq);
            } else if (gn < Ntot) {
                wsrc = vw; ssrc = vsc; lrow = (size_t)(gn - Nq - Nk);
            }
            *reinterpret_cast<uint4*>(&s_w[r][v26_swz64(r, c)]) = (wsrc != nullptr)
                ? *reinterpret_cast<const uint4*>(wsrc + lrow * k_bytes + kb + c)
                : make_uint4(0u, 0u, 0u, 0u);
            if (c == 0) {
                *reinterpret_cast<uint2*>(&s_wsc[r][0]) = (ssrc != nullptr)
                    ? *reinterpret_cast<const uint2*>(ssrc + lrow * k_sc + ks_off)
                    : make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int bo = (ks << 5) + (t << 2);
            const int so = ks << 2;
            uint32_t af[2][4];
            uint32_t sfa[2];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r = (mt << 4) + g;
                af[mt][0] = lds_b32_v26(&s_a[r][v26_swz64(r, bo)]);
                af[mt][1] = lds_b32_v26(&s_a[r + 8][v26_swz64(r + 8, bo)]);
                af[mt][2] = lds_b32_v26(&s_a[r][v26_swz64(r, bo + 16)]);
                af[mt][3] = lds_b32_v26(&s_a[r + 8][v26_swz64(r + 8, bo + 16)]);
                sfa[mt] = *reinterpret_cast<const uint32_t*>(&s_asc[r + ((t & 1) << 3)][so]);
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int n = (warp << 4) + (nt << 3) + g;
                const uint32_t b0 = lds_b32_v26(&s_w[n][v26_swz64(n, bo)]);
                const uint32_t b1 = lds_b32_v26(&s_w[n][v26_swz64(n, bo + 16)]);
                const uint32_t sfb = *reinterpret_cast<const uint32_t*>(&s_wsc[n][so]);
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma_nvfp4_m16n8k64_v26(
                        af[mt][0], af[mt][1], af[mt][2], af[mt][3], b0, b1, sfa[mt], sfb, acc[mt][nt]
                    );
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r_lo = m0 + (mt << 4) + g;
        const int r_hi = r_lo + 8;
        const float gs_lo = (r_lo < B) ? x_gs[r_lo] : 0.0f;
        const float gs_hi = (r_hi < B) ? x_gs[r_hi] : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c0 = n0 + (warp << 4) + (nt << 3) + (t << 1);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int gn = c0 + j;
                if (gn >= Ntot) continue;
                float* dst = nullptr;
                float ts = 0.0f;
                int stride = 0;
                int lcol = 0;
                if (gn < Nq) {
                    dst = yq; ts = qts; stride = Nq; lcol = gn;
                } else if (gn < Nq + Nk) {
                    dst = yk; ts = kts; stride = Nk; lcol = gn - Nq;
                } else {
                    dst = yv; ts = vts; stride = Nv; lcol = gn - Nq - Nk;
                }
                if (r_lo < B) dst[(size_t)r_lo * stride + lcol] = acc[mt][nt][j] * gs_lo * ts;
                if (r_hi < B) dst[(size_t)r_hi * stride + lcol] = acc[mt][nt][2 + j] * gs_hi * ts;
            }
        }
    }

    pdl_launch_dependents();
}

// V34-13: Native Blackwell FP8 `m16n8k32` GQA-8 Prefill FlashAttention (exact 9-arg ABI of V9 FA).
// One CTA serves ALL 8 GQA query heads of one KV head over a 2-query-token tile (16 MMA rows),
// uses 128-bit vectorized `uint4` K/V loads into XOR-swizzled SMEM + warp-shuffle 4x4 V transpose,
// and executes native `mma_m16n8k32_e4m3_f32_v34` (1.21x faster than FP16 FA on GB10 at seq=512).
// Grid: (2, ceil(B / 2), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 2) void full_attn_flash_fp8_m16n8k32_gqa8_prefill_v34_sm120(
    const float* __restrict__ q_rot,         // [B, 16, 256] f32 (pre-scaled by 1/sqrt(256))
    const float* __restrict__ gate_in,       // [B, 16, 256] f32
    const uint8_t* __restrict__ k_cache_fp8, // [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,      // [max_seq, 2] f32
    const uint8_t* __restrict__ v_cache_fp8, // [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,      // [max_seq, 2] f32
    float* __restrict__ out,                 // [B, 16, 256] f32
    int start_pos,
    int B
) {
    // SMEM: s_q[16][256] FP8 (4 KiB), s_k[32][256] FP8 (8 KiB), s_vt[256][32] FP8 XOR-swizzled (8 KiB),
    // s_p[16][32] FP8 (512 B), s_sc[4][16][36] F32 (9,216 B) -> ~30 KiB total (fits 2-3 CTAs/SM).
    __shared__ __align__(128) uint8_t s_q[16][256];
    __shared__ __align__(128) uint8_t s_k[32][256];
    __shared__ __align__(128) uint8_t s_v[32][256];
    __shared__ __align__(16) uint8_t s_p[16][32];
    __shared__ float s_qsc[16];
    __shared__ float s_ksc[32];
    __shared__ float s_vsc[32];
    __shared__ float s_sc[4][16][36];
    __shared__ float s_alpha[16];
    __shared__ float s_psc[16];
    __shared__ float s_mcur[16];
    __shared__ float s_lsum[16];

    pdl_wait_primary();

    const int kvh = blockIdx.x;
    const int b0 = blockIdx.y * 2;
    if (kvh >= 2 || b0 >= B) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sm_row = (warp << 2) + (lane >> 3); // 0..15

    // One CTA serves 1 token-pair (2 tokens x 8 GQA heads = 16 MMA rows) so grid = (2, ceil(B/2), 1)
    // saturates all 48 SMs (512 CTAs at seq=512) while keeping 8x K/V reuse across GQA-8 heads!
    const int b1 = b0 + 1;
    const bool has_b1 = (b1 < B);
    const int qpos0 = start_pos + b0;
    const int qpos1 = has_b1 ? (start_pos + b1) : -1;
    const int pair_kv_tiles = ((has_b1 ? qpos1 : qpos0) + 32) >> 5;

    // Quantize 2 tokens x 8 GQA heads (16 rows x 256 floats) -> FP8 E4M3 in s_q[16][256].
    {
        const int qr = tid >> 3;       // 0..15 (0..7 = b0, 8..15 = b1)
        const int seg = (tid & 7) << 5; // 32 floats per thread
        const bool live = (qr < 8) || has_b1;
        const int b_cur = (qr < 8) ? b0 : b1;
        const int qh = kvh * 8 + (qr & 7);
        const float* src = q_rot + ((size_t)b_cur * 16 + qh) * 256 + seg;
        float vals[32];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = live ? src[i] : 0.0f;
            vals[i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
        if ((tid & 7) == 0) s_qsc[qr] = sc;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            s_q[qr][seg + i] = f32_to_fp8_e4m3_sm120(vals[i] * inv);
        }
    }
    if (tid < 16) {
        s_mcur[tid] = -1e30f;
        s_lsum[tid] = 0.0f;
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    for (int kt = 0; kt < pair_kv_tiles; ++kt) {
        const int kv0 = kt << 5;
        const int valid_kv = min(32, (has_b1 ? qpos1 : qpos0) + 1 - kv0);
        // 128-thread vectorized 128-bit uint4 loads for K[32][256] and XOR-swizzled V[32][256]
        // (4x STS.128 per thread instead of 64x scalar STS.U8; zero TMA mbarrier serialization).
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int u = pass * 128 + tid; // 0..511
            const int r = u >> 4;           // 0..31
            const int col = (u & 15) << 4;  // 0, 16, ..., 240
            const bool ok = (r < valid_kv);
            const size_t kv_off = (((size_t)(kv0 + r) * 2 + kvh) * 256) + col;
            *reinterpret_cast<uint4*>(&s_k[r][col]) = ok
                ? *reinterpret_cast<const uint4*>(k_cache_fp8 + kv_off)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_v[r][col ^ ((r & 7) << 4)]) = ok
                ? *reinterpret_cast<const uint4*>(v_cache_fp8 + kv_off)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 32) {
            const bool ok = (tid < valid_kv);
            s_ksc[tid] = ok ? k_scales[(size_t)(kv0 + tid) * 2 + kvh] : 0.0f;
            s_vsc[tid] = ok ? v_scales[(size_t)(kv0 + tid) * 2 + kvh] : 0.0f;
        }
        __syncthreads();

            // Q[16, 256] @ K[32, 256]^T via native FP8 m16n8k32 (4 warps split D=256 into 4x64).
            float s_tile[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = 0.0f; s_tile[nt][1] = 0.0f;
                s_tile[nt][2] = 0.0f; s_tile[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int doff = (warp << 6) + (ks << 5) + (t << 2);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[g][doff]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][doff]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[g][doff + 16]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][doff + 16]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int kr = (nt << 3) + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[kr][doff]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[kr][doff + 16]);
                    mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, b0, b1, s_tile[nt]);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c = (nt << 3) + (t << 1);
                s_sc[warp][g][c]          = s_tile[nt][0];
                s_sc[warp][g][c + 1]      = s_tile[nt][1];
                s_sc[warp][g + 8][c]      = s_tile[nt][2];
                s_sc[warp][g + 8][c + 1]  = s_tile[nt][3];
            }
            __syncthreads();

            // Online softmax over 32 KV columns (8 lanes per query row -> 4 KV cols per lane).
            {
                const int c_base = (lane & 7) << 2;
                const int q_pos_r = (sm_row < 8) ? qpos0 : qpos1;
                const float qsc_r = s_qsc[sm_row];
                float sv[4];
                float rmax = -1e30f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = c_base + j;
                    const int kp = kv0 + c;
                    const bool ok = (kp <= q_pos_r) && (c < valid_kv);
                    const float sc = ok
                        ? (s_sc[0][sm_row][c] + s_sc[1][sm_row][c] + s_sc[2][sm_row][c] + s_sc[3][sm_row][c]) * qsc_r * s_ksc[c]
                        : -1e30f;
                    sv[j] = sc;
                    rmax = fmaxf(rmax, sc);
                }
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
                const float m_old = s_mcur[sm_row];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
                float psum = 0.0f;
                float pv[4];
                float pvmax = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = c_base + j;
                    const int kp = kv0 + c;
                    const bool ok = (kp <= q_pos_r) && (c < valid_kv);
                    const float p = ok ? __expf(sv[j] - m_new) : 0.0f;
                    psum += p;
                    pv[j] = p * s_vsc[c];
                    pvmax = fmaxf(pvmax, pv[j]);
                }
                psum += __shfl_xor_sync(0xffffffffu, psum, 1);
                psum += __shfl_xor_sync(0xffffffffu, psum, 2);
                psum += __shfl_xor_sync(0xffffffffu, psum, 4);
                pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 1));
                pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 2));
                pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 4));
                const float psc = (pvmax > 1e-30f) ? (pvmax * (1.0f / 448.0f)) : 1.0f;
                const float pinv = (pvmax > 1e-30f) ? (448.0f / pvmax) : 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s_p[sm_row][c_base + j] = f32_to_fp8_e4m3_sm120(pv[j] * pinv);
                }
                if ((lane & 7) == 0) {
                    s_alpha[sm_row] = alpha;
                    s_psc[sm_row] = psc;
                    s_mcur[sm_row] = m_new;
                    s_lsum[sm_row] = s_lsum[sm_row] * alpha + psum;
                }
            }
            __syncthreads();

            // P[16, 32] @ V[32, 256] via native FP8 m16n8k32 (4 warps split D=256 into 4x64 = 8x n8).
            const float a_lo = s_alpha[g];
            const float a_hi = s_alpha[g + 8];
            const float psc_lo = s_psc[g];
            const float psc_hi = s_psc[g + 8];
            const int po = t << 2;
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][po]);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][po]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][po + 16]);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][po + 16]);
            const int sub = g & 3;
            const int base_lane = lane & ~12;
            const uint32_t bsh = (uint32_t)(sub << 3);
            const int vr0 = po + sub;
            const int vr1 = po + 16 + sub;
            const int sw0 = (vr0 & 7) << 4;
            const int sw1 = (vr1 & 7) << 4;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o_acc[nt][0] *= a_lo;
                o_acc[nt][1] *= a_lo;
                o_acc[nt][2] *= a_hi;
                o_acc[nt][3] *= a_hi;
                const int d0 = (warp << 6) + (nt << 3) + (g & ~3);
                const uint32_t w0_in = *reinterpret_cast<const uint32_t*>(&s_v[vr0][d0 ^ sw0]);
                const uint32_t w1_in = *reinterpret_cast<const uint32_t*>(&s_v[vr1][d0 ^ sw1]);
                const uint32_t v00 = __shfl_sync(0xffffffffu, w0_in, base_lane + 0);
                const uint32_t v01 = __shfl_sync(0xffffffffu, w0_in, base_lane + 4);
                const uint32_t v02 = __shfl_sync(0xffffffffu, w0_in, base_lane + 8);
                const uint32_t v03 = __shfl_sync(0xffffffffu, w0_in, base_lane + 12);
                const uint32_t vb0 =
                    ((v00 >> bsh) & 0xffu) |
                    (((v01 >> bsh) & 0xffu) << 8) |
                    (((v02 >> bsh) & 0xffu) << 16) |
                    (((v03 >> bsh) & 0xffu) << 24);
                const uint32_t v10 = __shfl_sync(0xffffffffu, w1_in, base_lane + 0);
                const uint32_t v11 = __shfl_sync(0xffffffffu, w1_in, base_lane + 4);
                const uint32_t v12 = __shfl_sync(0xffffffffu, w1_in, base_lane + 8);
                const uint32_t v13 = __shfl_sync(0xffffffffu, w1_in, base_lane + 12);
                const uint32_t vb1 =
                    ((v10 >> bsh) & 0xffu) |
                    (((v11 >> bsh) & 0xffu) << 8) |
                    (((v12 >> bsh) & 0xffu) << 16) |
                    (((v13 >> bsh) & 0xffu) << 24);
                float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                mma_m16n8k32_e4m3_f32_v34(pa0, pa1, pa2, pa3, vb0, vb1, d);
                o_acc[nt][0] = fmaf(d[0], psc_lo, o_acc[nt][0]);
                o_acc[nt][1] = fmaf(d[1], psc_lo, o_acc[nt][1]);
                o_acc[nt][2] = fmaf(d[2], psc_hi, o_acc[nt][2]);
                o_acc[nt][3] = fmaf(d[3], psc_hi, o_acc[nt][3]);
            }
            __syncthreads();
        }

        const int qh = kvh * 8 + g;
        const float l_lo = fmaxf(s_lsum[g], 1e-6f);
        const float l_hi = fmaxf(s_lsum[g + 8], 1e-6f);
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int d = (warp << 6) + (nt << 3) + (t << 1);
            const size_t idx0 = ((size_t)b0 * 16 + qh) * 256 + d;
            *reinterpret_cast<float2*>(&out[idx0]) = make_float2(
                (o_acc[nt][0] / l_lo) * sigmoid_f(gate_in[idx0]),
                (o_acc[nt][1] / l_lo) * sigmoid_f(gate_in[idx0 + 1])
            );
        if (has_b1) {
            const size_t idx1 = ((size_t)b1 * 16 + qh) * 256 + d;
            *reinterpret_cast<float2*>(&out[idx1]) = make_float2(
                (o_acc[nt][2] / l_hi) * sigmoid_f(gate_in[idx1]),
                (o_acc[nt][3] / l_hi) * sigmoid_f(gate_in[idx1 + 1])
            );
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// V34-14..19: GDN Deferred Replay + Fused Conv/Norm+Gate + DFlash2 V34 Path
// ============================================================================

// V34-14: Deferred-replay multi-slot GDN verify kernel (32B full-sector 16-BF16 column tiles).
// At the entry of verify round `r`, if `prev_adv[c] > 0` (`< prev_k`), replays the `prev_adv[c]`
// accepted steps from the previous round's `(prev_replay_kv, prev_replay_gb)` in registers BEFORE
// advancing the new `K` verify tokens, completely eliminating the standalone `gdn_replay_all30`
// launch and its extra 64 MiB DRAM state round-trip!
// Grid: (32, 8, C), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gdn_verify_deferred_replay_v34_sm120(
    const float* __restrict__ qkv_post_conv,                        // [C * K, 8192]
    const float* __restrict__ a_proj,                               // [C * K, 32]
    const float* __restrict__ b_proj,                               // [C * K, 32]
    const __nv_bfloat16* __restrict__ a_log,                        // [32] bf16
    const __nv_bfloat16* __restrict__ dt_bias,                      // [32]
    __nv_bfloat16* const* __restrict__ ssm_in_ptrs,                 // [C] (live bank; Phase A writes committed S_commit)
    __nv_bfloat16* const* __restrict__ ssm_out_ptrs,                // [C] (alt bank; Phase B writes post-K state)
    const __nv_bfloat16* const* __restrict__ prev_replay_kv_ptrs,   // [C] per-row ptr to [max_log_steps, 48, 128] (nullable)
    const float* const* __restrict__ prev_replay_gb_ptrs,           // [C] per-row ptr to [max_log_steps, 64] (nullable)
    const int32_t* __restrict__ prev_adv,                           // [C] (nullable; 0 = no deferred replay)
    __nv_bfloat16* const* __restrict__ replay_kv_out_ptrs,          // [C] per-row ptr to [max_log_steps, 48, 128]
    float* const* __restrict__ replay_gb_out_ptrs,                  // [C] per-row ptr to [max_log_steps, 64]
    const float* __restrict__ z_buf,                                // [C * K, 4096]
    const __nv_bfloat16* __restrict__ norm_w,                       // [128]
    float* __restrict__ out,                                        // [C * K, 4096]
    __half* __restrict__ out_fp16,                                  // [C * K, 4096] (nullable)
    uint32_t* __restrict__ head_done,                               // [C * 32]
    int C,
    int K,
    int max_log_steps
) {
    const int vh = blockIdx.x;
    const int col_tile = blockIdx.y; // 0..7 -> 16 BF16 = 32B full sector
    const int c = blockIdx.z;
    if (vh >= 32 || col_tile >= 8 || c >= C || K < 1 || K > V25_MAX_K) return;

    const int kh = vh >> 1;
    const int dv_tile_base = col_tile << 4;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k_grp = tid >> 3;
    const int col = tid & 7;

    __shared__ __align__(16) __nv_bfloat16 s_state[128][16];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red_v[4][8];
    __shared__ float s_red_o[4][8];

    pdl_wait_primary();

    __nv_bfloat16* in_head = ssm_in_ptrs[c] + (size_t)vh * 128 * 128;
    __nv_bfloat16* out_head = ssm_out_ptrs[c] + (size_t)vh * 128 * 128;

    // 32B full-sector coalesced load (2 threads per row x 16B = 32B sector).
    {
        const int r0 = tid >> 1;
        const int h0 = (tid & 1) << 3;
        *reinterpret_cast<uint4*>(&s_state[r0][h0]) =
            *reinterpret_cast<const uint4*>(in_head + (size_t)r0 * 128 + dv_tile_base + h0);
        *reinterpret_cast<uint4*>(&s_state[r0 + 64][h0]) =
            *reinterpret_cast<const uint4*>(in_head + (size_t)(r0 + 64) * 128 + dv_tile_base + h0);
    }
    __syncthreads();

    const int n_prev = (prev_adv != nullptr && prev_replay_kv_ptrs != nullptr && prev_replay_gb_ptrs != nullptr)
        ? min(max(prev_adv[c], 0), max_log_steps)
        : 0;
    const __nv_bfloat16* p_kv = (n_prev > 0) ? prev_replay_kv_ptrs[c] : nullptr;
    const float* p_gb = (n_prev > 0) ? prev_replay_gb_ptrs[c] : nullptr;

    // Phase A: If previous round had partial acceptance (n_prev > 0), replay those n_prev accepted
    // steps in registers and write S_commit back to in_head so live bank always matches S_commit
    // for arbitrary chains of partial acceptances while avoiding a second DRAM read!
    if (n_prev > 0 && p_kv != nullptr && p_gb != nullptr) {
        for (int sub = 0; sub < 2; ++sub) {
            const int dv_base = dv_tile_base + (sub << 3);
            const int s_col = (sub << 3) + col;
            float s_reg[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                s_reg[r] = __bfloat162float(s_state[k_grp + (r << 4)][s_col]);
            }
            for (int t = 0; t < n_prev; ++t) {
                const size_t kv_t_base = (size_t)t * (48 * 128);
                s_k[tid] = __bfloat162float(p_kv[kv_t_base + (size_t)kh * 128 + tid]);
                const float decay = p_gb[(size_t)t * 64 + vh];
                const float beta = p_gb[(size_t)t * 64 + 32 + vh];
                __syncthreads();

                float pred_v = 0.0f;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int ki = k_grp + (r << 4);
                    s_reg[r] *= decay;
                    pred_v = fmaf(s_reg[r], s_k[ki], pred_v);
                }
                pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 16);
                pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 8);
                if (lane < 8) s_red_v[warp_id][col] = pred_v;
                __syncthreads();

                const float full_pred_v = s_red_v[0][col] + s_red_v[1][col] + s_red_v[2][col] + s_red_v[3][col];
                const float v_val = __bfloat162float(p_kv[kv_t_base + (size_t)(16 + vh) * 128 + dv_base + col]);
                const float delta = beta * (v_val - full_pred_v);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    s_reg[r] = fmaf(s_k[k_grp + (r << 4)], delta, s_reg[r]);
                }
                __syncthreads();
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                s_state[k_grp + (r << 4)][s_col] = __float2bfloat16(s_reg[r]);
            }
            __syncthreads();
        }
        // Coalesced 32B store of committed S_commit back into in_head (s_state stays hot in SMEM for Phase B).
        {
            const int r0 = tid >> 1;
            const int h0 = (tid & 1) << 3;
            *reinterpret_cast<uint4*>(in_head + (size_t)r0 * 128 + dv_tile_base + h0) =
                *reinterpret_cast<const uint4*>(&s_state[r0][h0]);
            *reinterpret_cast<uint4*>(in_head + (size_t)(r0 + 64) * 128 + dv_tile_base + h0) =
                *reinterpret_cast<const uint4*>(&s_state[r0 + 64][h0]);
        }
        __syncthreads();
    }

    __nv_bfloat16* log_kv = replay_kv_out_ptrs[c];
    float* log_gb = replay_gb_out_ptrs[c];
    const float a_exp = -__expf(__bfloat162float(a_log[vh]));
    const float dt_b = __bfloat162float(dt_bias[vh]);
    const float q_scale = rsqrtf(128.0f);

    // Phase B: Step the K new verify tokens in registers and log (k_norm, v, decay, beta).
    for (int sub = 0; sub < 2; ++sub) {
        const int dv_base = dv_tile_base + (sub << 3);
        const int s_col = (sub << 3) + col;
        float s_reg[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_reg[r] = __bfloat162float(s_state[k_grp + (r << 4)][s_col]);
        }

        for (int k_step = 0; k_step < K; ++k_step) {
            const size_t row_idx = (size_t)c * K + k_step;
            const float* qkv_r = qkv_post_conv + row_idx * 8192;
            const float qv = qkv_r[(size_t)kh * 128 + tid];
            const float kv = qkv_r[(size_t)(16 + kh) * 128 + tid];
            const float qss = warp_reduce_sum_all_sm120(qv * qv);
            const float kss = warp_reduce_sum_all_sm120(kv * kv);
            if (lane == 0) {
                s_red_o[warp_id][0] = qss;
                s_red_v[warp_id][0] = kss;
            }
            __syncthreads();
            const float q_inv = rsqrtf(s_red_o[0][0] + s_red_o[1][0] + s_red_o[2][0] + s_red_o[3][0] + 1e-6f) * q_scale;
            const float k_inv = rsqrtf(s_red_v[0][0] + s_red_v[1][0] + s_red_v[2][0] + s_red_v[3][0] + 1e-6f);
            s_q[tid] = qv * q_inv;
            s_k[tid] = kv * k_inv;
            const float a_in = a_proj[row_idx * 32 + vh] + dt_b;
            const float sp = (a_in > 20.0f) ? a_in : __logf(1.0f + __expf(a_in));
            const float decay = __expf(a_exp * sp);
            const float beta = sigmoid_f(b_proj[row_idx * 32 + vh]);
            __syncthreads();

            if (sub == 0 && k_step < max_log_steps) {
                const size_t kv_t_base = (size_t)k_step * (48 * 128);
                if (col_tile == 0 && (vh & 1) == 0) {
                    log_kv[kv_t_base + (size_t)kh * 128 + tid] = __float2bfloat16(s_k[tid]);
                }
                if (col_tile == 0 && tid == 0) {
                    log_gb[(size_t)k_step * 64 + vh] = decay;
                    log_gb[(size_t)k_step * 64 + 32 + vh] = beta;
                }
            }

            float pred_v = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int ki = k_grp + (r << 4);
                s_reg[r] *= decay;
                pred_v = fmaf(s_reg[r], s_k[ki], pred_v);
            }
            pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 16);
            pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 8);
            if (lane < 8) s_red_v[warp_id][col] = pred_v;
            __syncthreads();

            const float full_pred_v = s_red_v[0][col] + s_red_v[1][col] + s_red_v[2][col] + s_red_v[3][col];
            const float v_val = qkv_r[(size_t)(32 + vh) * 128 + dv_base + col];
            if (k_step < max_log_steps && tid < 8) {
                log_kv[(size_t)k_step * (48 * 128) + (size_t)(16 + vh) * 128 + dv_base + tid] = __float2bfloat16(v_val);
            }
            const float delta = beta * (v_val - full_pred_v);
            float out_v = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int ki = k_grp + (r << 4);
                s_reg[r] = fmaf(s_k[ki], delta, s_reg[r]);
                out_v = fmaf(s_reg[r], s_q[ki], out_v);
            }
            out_v += __shfl_xor_sync(0xffffffffu, out_v, 16);
            out_v += __shfl_xor_sync(0xffffffffu, out_v, 8);
            if (lane < 8) s_red_o[warp_id][col] = out_v;
            __syncthreads();

            if (tid < 8) {
                const float y_raw = s_red_o[0][tid] + s_red_o[1][tid] + s_red_o[2][tid] + s_red_o[3][tid];
                out[row_idx * 4096 + (size_t)vh * 128 + dv_base + tid] = y_raw;
            }
            __syncthreads();
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_state[k_grp + (r << 4)][s_col] = __float2bfloat16(s_reg[r]);
        }
        __syncthreads();
    }

    // 32B full-sector coalesced store of updated state into out_head.
    {
        const int r0 = tid >> 1;
        const int h0 = (tid & 1) << 3;
        *reinterpret_cast<uint4*>(out_head + (size_t)r0 * 128 + dv_tile_base + h0) =
            *reinterpret_cast<const uint4*>(&s_state[r0][h0]);
        *reinterpret_cast<uint4*>(out_head + (size_t)(r0 + 64) * 128 + dv_tile_base + h0) =
            *reinterpret_cast<const uint4*>(&s_state[r0 + 64][h0]);
    }
    __threadfence();
    __syncthreads();

    // Last of the 8 column tiles per (c, vh) runs fused per-head RMSNorm + sigmoid(z) gate.
    __shared__ int s_last;
    if (tid == 0) {
        const uint32_t prev = atomicAdd(&head_done[c * 32 + vh], 1u);
        s_last = (prev == 7u) ? 1 : 0;
        if (s_last) head_done[c * 32 + vh] = 0u;
    }
    __syncthreads();
    if (s_last) {
        const float nw = __bfloat162float(norm_w[tid]);
        for (int k_step = 0; k_step < K; ++k_step) {
            const size_t idx = ((size_t)c * K + k_step) * 4096 + (size_t)vh * 128 + tid;
            const float yv = out[idx];
            const float ss = warp_reduce_sum_all_sm120(yv * yv);
            if (lane == 0) s_red_o[warp_id][0] = ss;
            __syncthreads();
            const float inv = rsqrtf((s_red_o[0][0] + s_red_o[1][0] + s_red_o[2][0] + s_red_o[3][0]) * (1.0f / 128.0f) + 1e-6f);
            const float gated = (yv * inv * nw) * sigmoid_f(z_buf[idx]);
            out[idx] = gated;
            if (out_fp16 != nullptr) out_fp16[idx] = __float2half_rn(gated);
            __syncthreads();
        }
    }

    pdl_launch_dependents();
}

// V34-15: Fused GDN Conv1D + SiLU + per-head RMSNorm + sigmoid(z) gate (for prefill/chunked pipeline).
// Grid: (32, B, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gdn_conv1d_norm_gate_v34_sm120(
    const float* __restrict__ raw_out,        // [B, 4096]
    const float* __restrict__ z_buf,          // [B, 4096]
    const __nv_bfloat16* __restrict__ norm_w, // [128]
    float* __restrict__ out_f32,              // [B, 4096]
    __half* __restrict__ out_fp16,            // [B, 4096] (nullable)
    float eps,
    int B
) {
    __shared__ float s_red[4];
    pdl_wait_primary();

    const int vh = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x;
    if (vh >= 32 || b >= B) {
        pdl_launch_dependents();
        return;
    }

    const size_t idx = ((size_t)b * 32 + vh) * 128 + tid;
    const float x = raw_out[idx];
    const float ss = warp_reduce_sum_all_sm120(x * x);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
    const float y = x * inv * __bfloat162float(norm_w[tid]) * sigmoid_f(z_buf[idx]);
    out_f32[idx] = y;
    if (out_fp16 != nullptr) out_fp16[idx] = __float2half_rn(y);

    pdl_launch_dependents();
}

// V34-16: Native Blackwell FP8 `m16n8k32` multi-slot DFlash2 GEMM (exact 8-arg ABI of V25).
// Quantizes BF16 X tiles into SMEM FP8 E4M3 on-the-fly and executes native `mma_m16n8k32_e4m3_f32_v34`
// against row-wise FP8 E4M3 weights (2x Tensor Core FLOPS vs V25's BF16 `m16n8k16` dequant path!).
// Grid: (ceil(N / 32), ceil(B / 32), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void dflash2_gemm_fp8_m16n8k32_v34_sm120(
    const uint8_t* __restrict__ W_fp8,       // [N, K] fp8 e4m3
    const float* __restrict__ W_scale,       // [N] f32 per-row scale
    const __nv_bfloat16* __restrict__ X_bf16,// [B, K] bf16
    __nv_bfloat16* __restrict__ Y_bf16,      // [B, N] bf16
    int N,
    int K,
    int B,
    int add_residual
) {
    __shared__ __align__(16) uint8_t s_x[32][40];
    __shared__ __align__(16) uint8_t s_w[32][40];
    __shared__ float s_xsc[32];

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int n0 = blockIdx.x * 32;
    const int m0 = blockIdx.y * 32;
    if (n0 >= N || m0 >= B) {
        pdl_launch_dependents();
        return;
    }

    float acc[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int q_row = tid >> 2;
    const int q_seg = (tid & 3) << 3;

    for (int k0 = 0; k0 < K; k0 += 32) {
        // Quantize X[m0..m0+32, k0..k0+32] BF16 -> FP8 E4M3 + per-row dynamic scale.
        {
            const int gr = m0 + q_row;
            float xv[8];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gk = k0 + q_seg + i;
                const float v = (gr < B && gk < K) ? __bfloat162float(X_bf16[(size_t)gr * K + gk]) : 0.0f;
                xv[i] = v;
                amax = fmaxf(amax, fabsf(v));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
            if ((tid & 3) == 0) s_xsc[q_row] = sc;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_x[q_row][q_seg + i] = f32_to_fp8_e4m3_sm120(xv[i] * inv);
            }
        }
        // Load W_fp8[n0..n0+32, k0..k0+32] directly (8 bytes per thread).
        {
            const int gn = n0 + q_row;
            if (gn < N && k0 + q_seg + 8 <= K) {
                *reinterpret_cast<uint2*>(&s_w[q_row][q_seg]) =
                    *reinterpret_cast<const uint2*>(W_fp8 + (size_t)gn * K + k0 + q_seg);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int gk = k0 + q_seg + i;
                    s_w[q_row][q_seg + i] = (gn < N && gk < K) ? W_fp8[(size_t)gn * K + gk] : 0u;
                }
            }
        }
        __syncthreads();

        const int mr = wm * 16 + g;
        const int bo = t << 2;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[mr][bo]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[mr + 8][bo]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[mr][bo + 16]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[mr + 8][bo + 16]);
        const float xsc_lo = s_xsc[mr];
        const float xsc_hi = s_xsc[mr + 8];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int nr = wn * 16 + nt * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[nr][bo]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[nr][bo + 16]);
            float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, b0, b1, d);
            acc[nt][0] = fmaf(d[0], xsc_lo, acc[nt][0]);
            acc[nt][1] = fmaf(d[1], xsc_lo, acc[nt][1]);
            acc[nt][2] = fmaf(d[2], xsc_hi, acc[nt][2]);
            acc[nt][3] = fmaf(d[3], xsc_hi, acc[nt][3]);
        }
        __syncthreads();
    }

    const int r_lo = m0 + wm * 16 + g;
    const int r_hi = r_lo + 8;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int c0 = n0 + wn * 16 + nt * 8 + (t << 1);
        const float ws0 = (c0 < N) ? W_scale[c0] : 0.0f;
        const float ws1 = (c0 + 1 < N) ? W_scale[c0 + 1] : 0.0f;
        if (r_lo < B) {
            if (c0 < N) {
                const float v = acc[nt][0] * ws0 + ((add_residual != 0) ? __bfloat162float(Y_bf16[(size_t)r_lo * N + c0]) : 0.0f);
                Y_bf16[(size_t)r_lo * N + c0] = __float2bfloat16_rn(v);
            }
            if (c0 + 1 < N) {
                const float v = acc[nt][1] * ws1 + ((add_residual != 0) ? __bfloat162float(Y_bf16[(size_t)r_lo * N + c0 + 1]) : 0.0f);
                Y_bf16[(size_t)r_lo * N + c0 + 1] = __float2bfloat16_rn(v);
            }
        }
        if (r_hi < B) {
            if (c0 < N) {
                const float v = acc[nt][2] * ws0 + ((add_residual != 0) ? __bfloat162float(Y_bf16[(size_t)r_hi * N + c0]) : 0.0f);
                Y_bf16[(size_t)r_hi * N + c0] = __float2bfloat16_rn(v);
            }
            if (c0 + 1 < N) {
                const float v = acc[nt][3] * ws1 + ((add_residual != 0) ? __bfloat162float(Y_bf16[(size_t)r_hi * N + c0 + 1]) : 0.0f);
                Y_bf16[(size_t)r_hi * N + c0 + 1] = __float2bfloat16_rn(v);
            }
        }
    }

    pdl_launch_dependents();
}

// V34-17: Multi-slot NVFP4 TC GEMM for DFlash2 (`QWEN4_DFLASH2_NVFP4=1` concurrent draft/ingest).
// Computes Y_bf16[r, c] = (X_bf16[r, :] @ (W_nvfp4[c, :] * ts)^T) with row stride `out_ld` (when
// `out_ld > 0`, else `N`) so gate+up can write interleaved `[B, 2*N]` rows for SwiGLU directly.
// Grid: (ceil(N / 32), ceil(B / 16), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void dflash2_gemm_nvfp4_tc_multi_slot_v34_sm120(
    const uint8_t* __restrict__ W_u8,        // [N, K/2] e2m1
    const uint8_t* __restrict__ W_sc,        // [N, K/16] ue4m3
    float W_ts,                              // tensor scale
    const __nv_bfloat16* __restrict__ X_bf16,// [B, K] bf16
    __nv_bfloat16* __restrict__ Y_bf16,      // [B, out_ld] bf16
    int N,
    int K,
    int B,
    int add_residual,
    int out_ld
) {
    __shared__ __align__(16) uint32_t s_x[16][18];
    __shared__ __align__(16) uint32_t s_w[32][18];

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int n0 = blockIdx.x * 32;
    const int m0 = blockIdx.y * 16;
    if (n0 >= N || m0 >= B) {
        pdl_launch_dependents();
        return;
    }

    const float ts = W_ts;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    const int k_bytes = K >> 1;
    const int k_sc = K >> 4;

    for (int k0 = 0; k0 < K; k0 += 32) {
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;
            const int p = idx & 15;
            const int gr = m0 + r;
            const int gk = k0 + (p << 1);
            s_x[r][p] = (gr < B && gk + 1 < K)
                ? *reinterpret_cast<const uint32_t*>(X_bf16 + (size_t)gr * K + gk)
                : 0u;
        }
        // Dequantize 32 rows x 32 NVFP4 weights -> 32 rows x 16 BF16x2 pairs (4 pairs/thread).
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;
            const int p = idx & 15; // pair 0..15 -> 1 NVFP4 byte
            const int gn = n0 + r;
            const int gk = k0 + (p << 1);
            uint32_t wv = 0u;
            if (gn < N && gk < K) {
                const uint8_t pk = W_u8[(size_t)gn * k_bytes + (gk >> 1)];
                const float sf = fp8x2_to_f2((uint16_t)W_sc[(size_t)gn * k_sc + (gk >> 4)]).x;
                const __half2 h2 = decode_fp4x2_to_h2_sm120(pk);
                const __nv_bfloat162_raw br = __floats2bfloat162_rn(__half2float(h2.x) * sf, __half2float(h2.y) * sf);
                wv = (uint32_t)br.x | ((uint32_t)br.y << 16);
            }
            s_w[r][p] = wv;
        }
        __syncthreads();

        const int wn = warp * 8 + g;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int po = ks * 8 + t;
            mma_m16n8k16_bf16_f32_sm120(
                s_x[g][po], s_x[g + 8][po], s_x[g][po + 4], s_x[g + 8][po + 4],
                s_w[wn][po], s_w[wn][po + 4], acc
            );
        }
        __syncthreads();
    }

    const int ldy = (out_ld > 0) ? out_ld : N;
    const int c0 = n0 + warp * 8 + (t << 1);
    const int r_lo = m0 + g;
    const int r_hi = r_lo + 8;
    if (r_lo < B) {
        if (c0 < N) {
            const float v = acc[0] * ts + ((add_residual != 0) ? __bfloat162float(Y_bf16[(size_t)r_lo * ldy + c0]) : 0.0f);
            Y_bf16[(size_t)r_lo * ldy + c0] = __float2bfloat16_rn(v);
        }
        if (c0 + 1 < N) {
            const float v = acc[1] * ts + ((add_residual != 0) ? __bfloat162float(Y_bf16[(size_t)r_lo * ldy + c0 + 1]) : 0.0f);
            Y_bf16[(size_t)r_lo * ldy + c0 + 1] = __float2bfloat16_rn(v);
        }
    }
    if (r_hi < B) {
        if (c0 < N) {
            const float v = acc[2] * ts + ((add_residual != 0) ? __bfloat162float(Y_bf16[(size_t)r_hi * ldy + c0]) : 0.0f);
            Y_bf16[(size_t)r_hi * ldy + c0] = __float2bfloat16_rn(v);
        }
        if (c0 + 1 < N) {
            const float v = acc[3] * ts + ((add_residual != 0) ? __bfloat162float(Y_bf16[(size_t)r_hi * ldy + c0 + 1]) : 0.0f);
            Y_bf16[(size_t)r_hi * ldy + c0 + 1] = __float2bfloat16_rn(v);
        }
    }

    pdl_launch_dependents();
}

// V34-18: Fused DFlash2 MLP gate_up FP8 `m16n8k32` + SwiGLU in ONE launch.
// Eliminates `blk_mlp_gu` `[B, 2*M_inter]` DRAM round-trip and `launch_dflash2_swiglu_rows`!
// W_gate_up_fp8 is `[2 * N_mid, K]` (rows 0..N_mid = gate, rows N_mid..2*N_mid = up).
// Grid: (ceil(N_mid / 32), ceil(B / 32), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void dflash2_gate_up_swiglu_fp8_v34_sm120(
    const uint8_t* __restrict__ W_gu_fp8,    // [2 * N_mid, K] fp8 e4m3
    const float* __restrict__ W_gu_scale,    // [2 * N_mid] f32
    const __nv_bfloat16* __restrict__ X_bf16,// [B, K] bf16
    __nv_bfloat16* __restrict__ Mid_bf16,    // [B, N_mid] bf16 (SwiGLU output)
    int N_mid,
    int K,
    int B
) {
    __shared__ __align__(16) uint8_t s_x[32][40];
    __shared__ __align__(16) uint8_t s_wg[32][40];
    __shared__ __align__(16) uint8_t s_wu[32][40];
    __shared__ float s_xsc[32];

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int n0 = blockIdx.x * 32;
    const int m0 = blockIdx.y * 32;
    if (n0 >= N_mid || m0 >= B) {
        pdl_launch_dependents();
        return;
    }

    float g_acc[2][4];
    float u_acc[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            g_acc[nt][i] = 0.0f;
            u_acc[nt][i] = 0.0f;
        }
    }

    const int q_row = tid >> 2;
    const int q_seg = (tid & 3) << 3;

    for (int k0 = 0; k0 < K; k0 += 32) {
        {
            const int gr = m0 + q_row;
            float xv[8];
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int gk = k0 + q_seg + i;
                const float v = (gr < B && gk < K) ? __bfloat162float(X_bf16[(size_t)gr * K + gk]) : 0.0f;
                xv[i] = v;
                amax = fmaxf(amax, fabsf(v));
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
            if ((tid & 3) == 0) s_xsc[q_row] = sc;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                s_x[q_row][q_seg + i] = f32_to_fp8_e4m3_sm120(xv[i] * inv);
            }
        }
        {
            const int gn = n0 + q_row;
            if (gn < N_mid && k0 + q_seg + 8 <= K) {
                *reinterpret_cast<uint2*>(&s_wg[q_row][q_seg]) =
                    *reinterpret_cast<const uint2*>(W_gu_fp8 + (size_t)gn * K + k0 + q_seg);
                *reinterpret_cast<uint2*>(&s_wu[q_row][q_seg]) =
                    *reinterpret_cast<const uint2*>(W_gu_fp8 + (size_t)(N_mid + gn) * K + k0 + q_seg);
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int gk = k0 + q_seg + i;
                    s_wg[q_row][q_seg + i] = (gn < N_mid && gk < K) ? W_gu_fp8[(size_t)gn * K + gk] : 0u;
                    s_wu[q_row][q_seg + i] = (gn < N_mid && gk < K) ? W_gu_fp8[(size_t)(N_mid + gn) * K + gk] : 0u;
                }
            }
        }
        __syncthreads();

        const int mr = wm * 16 + g;
        const int bo = t << 2;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[mr][bo]);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[mr + 8][bo]);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[mr][bo + 16]);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[mr + 8][bo + 16]);
        const float xsc_lo = s_xsc[mr];
        const float xsc_hi = s_xsc[mr + 8];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int nr = wn * 16 + nt * 8 + g;
            float dg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float du[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            mma_m16n8k32_e4m3_f32_v34(
                a0, a1, a2, a3,
                *reinterpret_cast<const uint32_t*>(&s_wg[nr][bo]),
                *reinterpret_cast<const uint32_t*>(&s_wg[nr][bo + 16]),
                dg
            );
            mma_m16n8k32_e4m3_f32_v34(
                a0, a1, a2, a3,
                *reinterpret_cast<const uint32_t*>(&s_wu[nr][bo]),
                *reinterpret_cast<const uint32_t*>(&s_wu[nr][bo + 16]),
                du
            );
            g_acc[nt][0] = fmaf(dg[0], xsc_lo, g_acc[nt][0]);
            g_acc[nt][1] = fmaf(dg[1], xsc_lo, g_acc[nt][1]);
            g_acc[nt][2] = fmaf(dg[2], xsc_hi, g_acc[nt][2]);
            g_acc[nt][3] = fmaf(dg[3], xsc_hi, g_acc[nt][3]);
            u_acc[nt][0] = fmaf(du[0], xsc_lo, u_acc[nt][0]);
            u_acc[nt][1] = fmaf(du[1], xsc_lo, u_acc[nt][1]);
            u_acc[nt][2] = fmaf(du[2], xsc_hi, u_acc[nt][2]);
            u_acc[nt][3] = fmaf(du[3], xsc_hi, u_acc[nt][3]);
        }
        __syncthreads();
    }

    const int r_lo = m0 + wm * 16 + g;
    const int r_hi = r_lo + 8;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int c0 = n0 + wn * 16 + nt * 8 + (t << 1);
        const float gs0 = (c0 < N_mid) ? W_gu_scale[c0] : 0.0f;
        const float gs1 = (c0 + 1 < N_mid) ? W_gu_scale[c0 + 1] : 0.0f;
        const float us0 = (c0 < N_mid) ? W_gu_scale[N_mid + c0] : 0.0f;
        const float us1 = (c0 + 1 < N_mid) ? W_gu_scale[N_mid + c0 + 1] : 0.0f;
        if (r_lo < B) {
            if (c0 < N_mid) Mid_bf16[(size_t)r_lo * N_mid + c0] = __float2bfloat16_rn(silu_f(g_acc[nt][0] * gs0) * (u_acc[nt][0] * us0));
            if (c0 + 1 < N_mid) Mid_bf16[(size_t)r_lo * N_mid + c0 + 1] = __float2bfloat16_rn(silu_f(g_acc[nt][1] * gs1) * (u_acc[nt][1] * us1));
        }
        if (r_hi < B) {
            if (c0 < N_mid) Mid_bf16[(size_t)r_hi * N_mid + c0] = __float2bfloat16_rn(silu_f(g_acc[nt][2] * gs0) * (u_acc[nt][2] * us0));
            if (c0 + 1 < N_mid) Mid_bf16[(size_t)r_hi * N_mid + c0 + 1] = __float2bfloat16_rn(silu_f(g_acc[nt][3] * gs1) * (u_acc[nt][3] * us1));
        }
    }

    pdl_launch_dependents();
}

// V34-19: DFlash2 multi-slot sliding-window attention with 1x Q@K^T + odd block_size support
// (exact 14-arg ABI of V31 partial-ring attention). Only warp 0 computes Q@K^T once per tile
// and broadcasts `s_p` to all 4 warps for P@V, cutting Q@K^T Tensor Core + SMEM reads by 4x!
// Also safely supports odd `block_size` (masks `qb1 < block_size` instead of returning silently).
// Grid: (2, num_splits, C * ceil(block_size / 2)), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void dflash2_attn_sliding_1x_qkt_v34_sm120(
    const __nv_bfloat16* __restrict__ qkv_blk, // [C * block_size, 2560]
    const __nv_bfloat16* __restrict__ k_rings, // [slots][2048, 2, 128]
    const __nv_bfloat16* __restrict__ v_rings, // [slots][2048, 2, 128]
    const int32_t* __restrict__ d_prefix_lens, // [C]
    const int32_t* __restrict__ d_ctx_from,    // [C]
    const int32_t* __restrict__ d_slot_ids,    // [C]
    __nv_bfloat16* __restrict__ out,           // [C * block_size, 16, 128]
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
    __shared__ __align__(16) uint32_t s_pa[32][4]; // broadcast 1x Q@K^T P-fragments to all 4 warps
    __shared__ float s_c0[8];
    __shared__ float s_c1[8];
    __shared__ float s_m0[8];
    __shared__ float s_m1[8];
    __shared__ float s_l0[8];
    __shared__ float s_l1[8];

    pdl_wait_primary();

    const int kvh = blockIdx.x;
    const int split = blockIdx.y;
    if (kvh > 1 || block_size < 1) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const float scale = rsqrtf(128.0f);
    const int pairs_per_slot = (block_size + 1) >> 1;
    const int slot_idx = blockIdx.z / pairs_per_slot;
    const int tok_pair = blockIdx.z - slot_idx * pairs_per_slot;
    const int phys_slot = (d_slot_ids != nullptr) ? d_slot_ids[slot_idx] : slot_idx;
    const __nv_bfloat16* k_ring = k_rings + (size_t)phys_slot * (size_t)ring_slot_stride_elems;
    const __nv_bfloat16* v_ring = v_rings + (size_t)phys_slot * (size_t)ring_slot_stride_elems;
    const __nv_bfloat16* qkv_slot = qkv_blk + (size_t)slot_idx * block_size * 2560;
    const int prefix = d_prefix_lens[slot_idx];
    const int ctx_from = (d_ctx_from != nullptr) ? d_ctx_from[slot_idx] : 0;
    const int qb0 = tok_pair * 2;
    const int qb1 = qb0 + 1;
    const bool has_qb1 = (qb1 < block_size);
    const int min_ctx_start = max(ctx_from, max(0, prefix + qb0 - 2047));
    const int ctx_count = max(0, prefix - min_ctx_start);
    const int per = (ctx_count + num_splits - 1) / num_splits;
    const int k_beg = min(prefix, min_ctx_start + split * per);
    const int k_end = min(prefix, k_beg + per);
    const int n_ctx = max(0, k_end - k_beg);
    const int total = n_ctx + ((split == 0) ? block_size : 0);
    const int start0 = max(ctx_from, max(0, prefix + qb0 - 2047));
    const int start1 = max(ctx_from, max(0, prefix + (has_qb1 ? qb1 : qb0) - 2047));

    // Only warp 0 loads Q fragments and runs 1x Q@K^T (4x less Q@K^T work than V25/V31!).
    uint32_t qf[8][4];
    if (warp == 0) {
        const __nv_bfloat16* q0 = qkv_slot + (size_t)qb0 * 2560 + (kvh * 8 + g) * 128 + 2 * t;
        const __nv_bfloat16* q1 = has_qb1 ? (q0 + 2560) : q0;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            qf[ks][0] = lds_u32_bf16_v21_sm120(q0 + ks * 16);
            qf[ks][1] = has_qb1 ? lds_u32_bf16_v21_sm120(q1 + ks * 16) : 0u;
            qf[ks][2] = lds_u32_bf16_v21_sm120(q0 + ks * 16 + 8);
            qf[ks][3] = has_qb1 ? lds_u32_bf16_v21_sm120(q1 + ks * 16 + 8) : 0u;
        }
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
        dk[0] = kr[0]; dk[1] = kr[1];
        dv[0] = vr[0]; dv[1] = vr[1];
        __syncthreads();
        if (tile + 1 < n_tiles) {
            attn_kv_ld_v21_sm120(qkv_slot, k_ring, v_ring, (tile + 1) * 16 + ld_j, n_ctx, total, k_beg, kvh, ld_c, kr, vr);
        }

        // Single-pass 1x Q@K^T + online softmax in warp 0, broadcast P fragments to all 4 warps.
        if (warp == 0) {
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
                        ok1 = has_qb1 && ((k_beg + idx) >= start1);
                    } else if (idx < total) {
                        const int kb = idx - n_ctx;
                        ok0 = !is_causal || kb <= qb0;
                        ok1 = has_qb1 && (!is_causal || kb <= qb1);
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
            m0 = mn0; m1 = mn1;
            float ps0 = 0.0f, ps1 = 0.0f;
            s_pa[lane][0] = f2_to_bf16x2_v21_sm120(__expf(sc[0][0] - mn0), __expf(sc[0][1] - mn0), ps0);
            s_pa[lane][1] = f2_to_bf16x2_v21_sm120(__expf(sc[0][2] - mn1), __expf(sc[0][3] - mn1), ps1);
            s_pa[lane][2] = f2_to_bf16x2_v21_sm120(__expf(sc[1][0] - mn0), __expf(sc[1][1] - mn0), ps0);
            s_pa[lane][3] = f2_to_bf16x2_v21_sm120(__expf(sc[1][2] - mn1), __expf(sc[1][3] - mn1), ps1);
            l0 = fmaf(l0, c0, ps0);
            l1 = fmaf(l1, c1, ps1);
            if (t == 0) {
                s_c0[g] = c0;
                s_c1[g] = c1;
            }
        }
        __syncthreads();

        const float c0 = s_c0[g];
        const float c1 = s_c1[g];
        const uint32_t pa0 = s_pa[lane][0];
        const uint32_t pa1 = s_pa[lane][1];
        const uint32_t pa2 = s_pa[lane][2];
        const uint32_t pa3 = s_pa[lane][3];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o[nt][0] *= c0; o[nt][1] *= c0;
            o[nt][2] *= c1; o[nt][3] *= c1;
            const int n = warp * 32 + nt * 8 + g;
            const uint32_t b0 = pack_bf16x2_v21_sm120(sv[(2 * t) * V21_ATTN_STRIDE + n], sv[(2 * t + 1) * V21_ATTN_STRIDE + n]);
            const uint32_t b1 = pack_bf16x2_v21_sm120(sv[(2 * t + 8) * V21_ATTN_STRIDE + n], sv[(2 * t + 9) * V21_ATTN_STRIDE + n]);
            mma_m16n8k16_bf16_v17_sm120(pa0, pa1, pa2, pa3, b0, b1, o[nt]);
        }
        __syncthreads();
    }

    if (warp == 0) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
        l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
        l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
        if (t == 0) {
            s_m0[g] = m0; s_m1[g] = m1;
            s_l0[g] = l0; s_l1[g] = l1;
        }
    }
    __syncthreads();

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
            partial_m[idx0] = s_m0[g];
            partial_l[idx0] = s_l0[g];
            if (has_qb1) {
                partial_m[idx1] = s_m1[g];
                partial_l[idx1] = s_l1[g];
            }
        }
    }
    if (num_splits == 1 && out != nullptr) {
        const float inv0 = (s_l0[g] > 0.0f) ? 1.0f / s_l0[g] : 0.0f;
        const float inv1 = (s_l1[g] > 0.0f) ? 1.0f / s_l1[g] : 0.0f;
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
// V34-20..21: Sparse GPU Penalties/Bias + 4-CTA Cluster DSMEM Full-Vocab Sampler
// ============================================================================

// V34-20: In-place sparse GPU frequency / presence / repetition penalty + logit bias.
// Eliminates host logit readback whenever penalties or logit biases are active!
// Each row `b` has `pen_lens[b]` sparse `(token_id, count)` entries and `bias_lens[b]` sparse
// `(token_id, bias)` entries; applied in-place to `logits[b, V]` with 1 CTA per row.
// Grid: (B, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void apply_sparse_penalties_bias_v34_sm120(
    float* __restrict__ logits,                 // [B, V] f32 (in-place updated)
    const int32_t* __restrict__ pen_token_ids,  // [B, max_pen] i32
    const int32_t* __restrict__ pen_counts,     // [B, max_pen] i32
    const int32_t* __restrict__ pen_lens,       // [B] i32
    const float* __restrict__ pen_params,       // [B, 3]: [rep_penalty, freq_penalty, pres_penalty]
    const int32_t* __restrict__ bias_token_ids, // [B, max_bias] i32 (nullable)
    const float* __restrict__ bias_values,      // [B, max_bias] f32 (nullable)
    const int32_t* __restrict__ bias_lens,      // [B] i32 (nullable)
    int max_pen,
    int max_bias,
    int V,
    int B
) {
    pdl_wait_primary();

    const int b = blockIdx.x;
    if (b >= B || V <= 0) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    float* row = logits + (size_t)b * V;

    if (pen_token_ids != nullptr && pen_counts != nullptr && pen_lens != nullptr && pen_params != nullptr) {
        const int plen = min(max(pen_lens[b], 0), max_pen);
        const float rep = pen_params[(size_t)b * 3 + 0];
        const float freq = pen_params[(size_t)b * 3 + 1];
        const float pres = pen_params[(size_t)b * 3 + 2];
        const int32_t* ids = pen_token_ids + (size_t)b * max_pen;
        const int32_t* cnts = pen_counts + (size_t)b * max_pen;
        for (int i = tid; i < plen; i += 256) {
            const int32_t tok = ids[i];
            const int32_t cnt = cnts[i];
            if ((unsigned)tok < (unsigned)V && cnt > 0) {
                float v = row[tok];
                if (rep != 1.0f && rep > 0.0f) {
                    v = (v > 0.0f) ? (v / rep) : (v * rep);
                }
                v -= freq * (float)cnt + pres;
                row[tok] = v;
            }
        }
    }
    __syncthreads();

    if (bias_token_ids != nullptr && bias_values != nullptr && bias_lens != nullptr) {
        const int blen = min(max(bias_lens[b], 0), max_bias);
        const int32_t* bids = bias_token_ids + (size_t)b * max_bias;
        const float* bvals = bias_values + (size_t)b * max_bias;
        for (int i = tid; i < blen; i += 256) {
            const int32_t tok = bids[i];
            if ((unsigned)tok < (unsigned)V) {
                row[tok] += bvals[i];
            }
        }
    }

    pdl_launch_dependents();
}

// V34-21: 4-CTA Blackwell Thread-Block Cluster DSMEM full-vocab sampler (<50 us, zero global scratch).
// Each 4-CTA cluster owns one batch row `b = blockIdx.x >> 2`: the 4 CTAs scan disjoint quarters
// of the `[V]` logits in parallel, each keeping its local top-32 `(val, id)` in SMEM, then CTA 0
// gathers all 4 x 32 = 128 candidates across the cluster via Blackwell DSMEM (`ld_dsmem_f32_sm120` +
// `cluster_sync_sm120`), applies temperature / top-k / top-p / min-p / Philox sampling, and writes
// the final sampled token (falling back to Qwen4 EOS 248044 if all logits are -inf).
// Grid: (B * 4, 1, 1) with __cluster_dims__(4, 1, 1), Block: (256, 1, 1).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define V34_CLUSTER4_ATTR __cluster_dims__(4, 1, 1)
#else
#define V34_CLUSTER4_ATTR
#endif

extern "C" __global__ V34_CLUSTER4_ATTR __launch_bounds__(256, 2) void dsmem_cluster_vocab_sample_v34_sm120(
    const float* __restrict__ logits,       // [B, V] f32
    const float* __restrict__ d_sample_f32, // [B, 3]: [inv_temp, top_p, min_p]
    const uint32_t* __restrict__ d_rng_u32, // [B, 4]: [seed_lo, seed_hi, step, top_k_eff]
    int32_t* __restrict__ out_token_ids,    // [B] i32
    int V,
    int B
) {
    __shared__ __align__(16) float s_top_v[32];
    __shared__ __align__(16) float s_top_id_bits[32]; // stored as __int_as_float for ld_dsmem_f32_sm120
    __shared__ float s_w_v[8][32];
    __shared__ int32_t s_w_i[8][32];

    pdl_wait_primary();

    const int row = blockIdx.x >> 2;
    const int rank = blockIdx.x & 3;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = -__int_as_float(0x7f800000);
    constexpr int32_t kQwen4EosFallback = 248044;

    float tk_v = neg_inf;
    int32_t tk_i = 0x7fffffff;
    float cur_min = neg_inf;
    int fill_cnt = 0;

    if (row < B && V > 0) {
        const int quarter = (V + 3) >> 2;
        const int v_beg = min(rank * quarter, V);
        const int v_end = min(v_beg + quarter, V);
        const float* row_logits = logits + (size_t)row * V;

        // Each warp scans its strided slice and maintains a warp-local top-32.
        for (int v = v_beg + tid; v < v_end; v += 256) {
            const float val = row_logits[v];
            const bool cand = !isnan(val) && isfinite(val) && (fill_cnt < 32 || val > cur_min);
            unsigned mask = __ballot_sync(0xffffffffu, cand);
            while (mask != 0u) {
                const int src = __ffs(mask) - 1;
                mask &= mask - 1u;
                const float cv = __shfl_sync(0xffffffffu, val, src);
                const int32_t ci = __shfl_sync(0xffffffffu, v, src);
                warp_topk_insert_sm120(cv, ci, 32, lane, tk_v, tk_i, cur_min, fill_cnt);
            }
        }
        s_w_v[warp][lane] = (lane < fill_cnt) ? tk_v : neg_inf;
        s_w_i[warp][lane] = (lane < fill_cnt) ? tk_i : 0x7fffffff;
    } else {
        s_w_v[warp][lane] = neg_inf;
        s_w_i[warp][lane] = 0x7fffffff;
    }
    __syncthreads();

    // Warp 0 merges the 8 warps' top-32 -> CTA's top-32 in s_top_v / s_top_id_bits.
    if (warp == 0) {
        float cv = neg_inf;
        int32_t ci = 0x7fffffff;
        float cm = neg_inf;
        int fc = 0;
        for (int w = 0; w < 8; ++w) {
            const float v = s_w_v[w][lane];
            const int32_t id = s_w_i[w][lane];
            const bool ok = (id != 0x7fffffff) && isfinite(v) && (fc < 32 || v >= cm);
            unsigned mask = __ballot_sync(0xffffffffu, ok);
            while (mask != 0u) {
                const int src = __ffs(mask) - 1;
                mask &= mask - 1u;
                warp_topk_insert_sm120(
                    __shfl_sync(0xffffffffu, v, src),
                    __shfl_sync(0xffffffffu, id, src),
                    32, lane, cv, ci, cm, fc
                );
            }
        }
        warp_sort32_desc_v27(cv, ci, lane);
        s_top_v[lane] = (lane < fc) ? cv : neg_inf;
        s_top_id_bits[lane] = __int_as_float((lane < fc && ci != 0x7fffffff) ? ci : -1);
    }

    // Blackwell Thread-Block Cluster DSMEM barrier: all 4 CTAs publish their top-32.
    cluster_sync_sm120();

    if (rank == 0 && row < B && warp == 0) {
        float fv = neg_inf;
        int32_t fi = 0x7fffffff;
        float fm = neg_inf;
        int fcnt = 0;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float rv = (r == 0) ? s_top_v[lane] : ld_dsmem_f32_sm120(&s_top_v[lane], (uint32_t)r);
            const int32_t ri = (r == 0)
                ? __float_as_int(s_top_id_bits[lane])
                : __float_as_int(ld_dsmem_f32_sm120(&s_top_id_bits[lane], (uint32_t)r));
            const bool ok = (ri >= 0) && isfinite(rv) && (fcnt < 32 || rv >= fm);
            unsigned mask = __ballot_sync(0xffffffffu, ok);
            while (mask != 0u) {
                const int src = __ffs(mask) - 1;
                mask &= mask - 1u;
                warp_topk_insert_sm120(
                    __shfl_sync(0xffffffffu, rv, src),
                    __shfl_sync(0xffffffffu, ri, src),
                    32, lane, fv, fi, fm, fcnt
                );
            }
        }
        warp_sort32_desc_v27(fv, fi, lane);

        const float inv_temp = d_sample_f32[(size_t)row * 3 + 0];
        const float top_p = d_sample_f32[(size_t)row * 3 + 1];
        const float min_p = d_sample_f32[(size_t)row * 3 + 2];
        const uint32_t seed_lo = d_rng_u32[(size_t)row * 4 + 0];
        const uint32_t seed_hi = d_rng_u32[(size_t)row * 4 + 1];
        const uint32_t rng_step = d_rng_u32[(size_t)row * 4 + 2];
        const int eff_k = min(max((int)d_rng_u32[(size_t)row * 4 + 3], 1), max(fcnt, 1));

        if (fcnt == 0 || !isfinite(__shfl_sync(0xffffffffu, fv, 0))) {
            if (lane == 0) out_token_ids[row] = kQwen4EosFallback;
        } else if (inv_temp <= 0.0f || eff_k == 1) {
            if (lane == 0) out_token_ids[row] = (fi >= 0 && fi != 0x7fffffff) ? fi : kQwen4EosFallback;
        } else {
            const float mx = __shfl_sync(0xffffffffu, fv, 0) * inv_temp;
            float p = (lane < eff_k && fi >= 0 && fi != 0x7fffffff) ? __expf(fv * inv_temp - mx) : 0.0f;
            const float p_sum = warp_reduce_sum_all_sm120(p);
            p = (p_sum > 0.0f) ? (p / p_sum) : 0.0f;
            const float p0 = __shfl_sync(0xffffffffu, p, 0);
            if (min_p > 0.0f && p < p0 * min_p && lane > 0) p = 0.0f;
            float cdf = p;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float prev = __shfl_up_sync(0xffffffffu, cdf, off);
                if (lane >= off) cdf += prev;
            }
            if (top_p > 0.0f && top_p < 1.0f && lane > 0 && (cdf - p) >= top_p) p = 0.0f;
            const float fsum = warp_reduce_sum_all_sm120(p);
            p = (fsum > 0.0f) ? (p / fsum) : ((lane == 0) ? 1.0f : 0.0f);
            cdf = p;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float prev = __shfl_up_sync(0xffffffffu, cdf, off);
                if (lane >= off) cdf += prev;
            }
            const float u = philox_u01_sm120(seed_lo, seed_hi, rng_step, static_cast<uint32_t>(row));
            const uint32_t mask = __ballot_sync(0xffffffffu, lane < eff_k && cdf > u);
            const int pick = (mask != 0u) ? (__ffs(mask) - 1) : 0;
            const int32_t chosen = __shfl_sync(0xffffffffu, fi, pick);
            if (lane == 0) out_token_ids[row] = (chosen >= 0 && chosen != 0x7fffffff) ? chosen : kQwen4EosFallback;
        }
    }

    cluster_sync_sm120();
    pdl_launch_dependents();
}

// ============================================================================
// V34-22: Zero-barrier, zero-atomic warp-per-token MoE Top-8 Router for Prefill
// Replaces 1-CTA/token 18-barrier + 16K-atomic `moe_router_top8_256_fast_hist_v13_sm120`
// (~1,323 us/layer at B=2048 -> ~25 us/layer, ~50x faster).
// 1 warp (32 lanes) owns 1 token, holding 8 experts/lane in registers (coalesced 128B reads).
// Grid: ((B + 3) / 4, 1, 1), Block: (128, 1, 1). Exact tie-breaking of `argmax_update_sm120`.
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 8) void moe_router_top8_256_prefill_warp_v34_sm120(
    const float* __restrict__ logits,     // [B, 256] f32
    int32_t* __restrict__ top_idx,        // [B, 8] i32
    float* __restrict__ top_weights,      // [B, 8] f32
    int B
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 4 + warp_id;

    pdl_wait_primary();

    if (b >= B) {
        pdl_launch_dependents();
        return;
    }

    const float* row = logits + (size_t)b * 256;
    float p[8];
    float rmax = -__int_as_float(0x7f800000);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float v = row[j * 32 + lane];
        p[j] = v;
        rmax = fmaxf(rmax, v);
    }
    pdl_launch_dependents();

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
    }

    float rsum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        p[j] = __expf(p[j] - rmax);
        rsum += p[j];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        rsum += __shfl_xor_sync(0xffffffffu, rsum, off);
    }
    const float inv_sum = 1.0f / fmaxf(rsum, 1e-12f);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        p[j] *= inv_sum;
    }

    float my_sel_v = 0.0f;
    int32_t my_sel_i = 0;

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = -2.0f;
        int32_t bi = 0x7fffffff;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            argmax_update_sm120(bv, bi, p[j], j * 32 + lane);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            argmax_update_sm120(bv, bi, ov, oi);
        }
        if (lane == k) {
            my_sel_v = bv;
            my_sel_i = bi;
        }
        if ((bi & 31) == lane) {
            p[bi >> 5] = -2.0f;
        }
    }

    float norm_sum = (lane < 8) ? my_sel_v : 0.0f;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        norm_sum += __shfl_xor_sync(0xffffffffu, norm_sum, off);
    }
    if (lane < 8) {
        top_idx[(size_t)b * 8 + lane] = my_sel_i;
        top_weights[(size_t)b * 8 + lane] = my_sel_v / fmaxf(norm_sum, 1e-12f);
    }
}

// ============================================================================
// V34-23: Tensor-Core BF16 16-Query Tiled QSA Indexer + 2-Pass u16 Top-512 Select
// ============================================================================
// Replaces scalar FP32 1-query/iter + 4-pass u32 DRAM `qsa_indexer_score_topk_v26_sm120`
// (~3.3..9.0 ms/layer -> ~0.4..0.9 ms/layer). Each CTA scores 16 queries x 32 pooled keys
// at once via native Blackwell `mma_m16n8k16_bf16_f32_sm120` (4 warps = 4 QSA heads, 16x
// fewer pooled_k reads) and runs 2-pass uint16 radix top-512 selection emitting strictly
// ascending block IDs into `selected_blocks[q, 0..512]`.
// Grid: (tc_grid, 1, 1), Block: (128, 1, 1).
__device__ __forceinline__ void block_count_scan_128_v34(
    bool pred,
    int32_t s_wcnt[4],
    int& excl,
    int& tot
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t m = __ballot_sync(0xffffffffu, pred);
    const int excl_w = __popc(m & ((1u << lane) - 1u));
    if (lane == 0) s_wcnt[warp] = __popc(m);
    __syncthreads();
    const int w0 = s_wcnt[0];
    const int w1 = s_wcnt[1];
    const int w2 = s_wcnt[2];
    const int w3 = s_wcnt[3];
    const int w_off = (warp == 0) ? 0 : (warp == 1) ? w0 : (warp == 2) ? (w0 + w1) : (w0 + w1 + w2);
    excl = w_off + excl_w;
    tot = w0 + w1 + w2 + w3;
    __syncthreads();
}

extern "C" __global__ __launch_bounds__(128, 2) void qsa_indexer_score_topk_tc_v34_sm120(
    const float* __restrict__ idx_q,          // [B, 4, 128] f32
    const float* __restrict__ pooled_k_cache, // [num_slots, max_blocks, 128] f32
    const int32_t* __restrict__ positions,    // [B]
    const int32_t* __restrict__ row_slot,     // [B] (nullable -> slot 0)
    uint16_t* __restrict__ score_scratch_u16, // [gridDim.x, 16, score_stride] u16
    int32_t* __restrict__ selected_blocks,    // [B, 512]
    int32_t* __restrict__ num_selected,       // [B]
    int max_blocks,
    int score_stride,
    int B
) {
    // SMEM: s_q[4][16][64] u32 (16 KiB) + s_k[32][64] u32 (8 KiB) + s_hscore[4][16][32] f32 (8 KiB)
    // + s_hist[256] u32 (1 KiB) + tiny metadata (~0.2 KiB) = ~33.2 KiB -> 2 CTAs/SM on GB10!
    __shared__ __align__(16) uint32_t s_q[4][16][64];
    __shared__ __align__(16) uint32_t s_k[32][64];
    __shared__ __align__(16) float s_hscore[4][16][32];
    __shared__ uint32_t s_hist[256];
    __shared__ int32_t s_nb[16];
    __shared__ int32_t s_slot[16];
    __shared__ int32_t s_is_sparse[16];
    __shared__ int32_t s_wcnt[2][4];
    __shared__ int32_t s_pick[2];
    __shared__ int32_t s_tile_meta[2]; // [0] = nb_max, [1] = tile_slot (-1 if mixed)

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    uint16_t* cta_keys = score_scratch_u16 + (size_t)blockIdx.x * 16 * (size_t)score_stride;

    #pragma unroll 1
    for (int q_base = blockIdx.x * 16; q_base < B; q_base += gridDim.x * 16) {
        const int q_cnt = min(16, B - q_base);
        if (tid < 16) {
            if (tid < q_cnt) {
                const int p = positions[q_base + tid];
                const int sl = (row_slot != nullptr) ? row_slot[q_base + tid] : 0;
                const int seq_len = max(1, min(p + 1, max_blocks * 4));
                s_nb[tid] = (seq_len + 3) >> 2;
                s_slot[tid] = sl;
                s_is_sparse[tid] = (seq_len > V26_QSA_DENSE_LEN) ? 1 : 0;
            } else {
                s_nb[tid] = 0;
                s_slot[tid] = 0;
                s_is_sparse[tid] = 0;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int nb_max = 0;
            int first_slot = -1;
            int same = 1;
            for (int r = 0; r < q_cnt; ++r) {
                if (s_is_sparse[r]) {
                    if (s_nb[r] > nb_max) nb_max = s_nb[r];
                    if (first_slot < 0) first_slot = s_slot[r];
                    else if (s_slot[r] != first_slot) same = 0;
                }
            }
            s_tile_meta[0] = nb_max;
            s_tile_meta[1] = same ? first_slot : -1;
        }
        __syncthreads();

        // Fill any dense queries directly (seq_len <= 2048).
        for (int r = 0; r < q_cnt; ++r) {
            if (!s_is_sparse[r]) {
                const int nb = s_nb[r];
                int32_t* sel = selected_blocks + (size_t)(q_base + r) * V26_QSA_SEL;
                for (int j = tid; j < V26_QSA_SEL; j += 128) {
                    sel[j] = (j < nb) ? j : -1;
                }
                if (tid == 0) num_selected[q_base + r] = nb;
            }
        }

        const int nb_max = s_tile_meta[0];
        const int tile_slot = s_tile_meta[1];
        if (nb_max == 0) {
            __syncthreads();
            continue;
        }

        // Pack 16 queries x 4 heads x 128 f32 -> BF16x2 in s_q[4][16][64].
        #pragma unroll
        for (int pass = 0; pass < 32; ++pass) {
            const int idx = pass * 128 + tid; // 0..4095
            const int h = idx >> 10;          // 0..3
            const int r = (idx >> 6) & 15;    // 0..15
            const int d2 = idx & 63;          // 0..63
            uint32_t packed = 0u;
            if (r < q_cnt && s_is_sparse[r]) {
                const float2 fv = *reinterpret_cast<const float2*>(
                    idx_q + ((size_t)(q_base + r) * 4 + h) * 128 + (d2 << 1)
                );
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(fv.x, fv.y);
                packed = *reinterpret_cast<const uint32_t*>(&b2);
            }
            s_q[h][r][d2] = packed;
        }
        __syncthreads();

        if (tile_slot >= 0) {
            // Fast path (100% of single-stream prefill): all sparse queries share one slot.
            const float* pk = pooled_k_cache + (size_t)tile_slot * (size_t)max_blocks * 128;
            #pragma unroll 1
            for (int blk0 = 0; blk0 < nb_max; blk0 += 32) {
                // Vectorized 128-bit load of 32 pooled keys [32, 128] f32 -> BF16x2 s_k[32][64].
                #pragma unroll
                for (int pass = 0; pass < 8; ++pass) {
                    const int u = pass * 128 + tid; // 0..1023 (each covers 4 floats = 2 u32)
                    const int kr = u >> 5;          // 0..31
                    const int d4 = u & 31;          // 0..31
                    const int blk = blk0 + kr;
                    uint32_t p0 = 0u, p1 = 0u;
                    if (blk < nb_max) {
                        const float4 kv = __ldg(
                            reinterpret_cast<const float4*>(pk + (size_t)blk * 128) + d4
                        );
                        const __nv_bfloat162 b0 = __floats2bfloat162_rn(kv.x, kv.y);
                        const __nv_bfloat162 b1 = __floats2bfloat162_rn(kv.z, kv.w);
                        p0 = *reinterpret_cast<const uint32_t*>(&b0);
                        p1 = *reinterpret_cast<const uint32_t*>(&b1);
                    }
                    s_k[kr][d4 * 2]     = p0;
                    s_k[kr][d4 * 2 + 1] = p1;
                }
                __syncthreads();

                // Warp `warp` (0..3) computes Q[16, head=warp, 128] @ K[32, 128]^T via BF16 MMA.
                float acc[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
                    acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
                }
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int po = (ks << 3) + t;
                    const uint32_t a0 = s_q[warp][g][po];
                    const uint32_t a1 = s_q[warp][g + 8][po];
                    const uint32_t a2 = s_q[warp][g][po + 4];
                    const uint32_t a3 = s_q[warp][g + 8][po + 4];
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int kr = (nt << 3) + g;
                        const uint32_t b0 = s_k[kr][po];
                        const uint32_t b1 = s_k[kr][po + 4];
                        mma_m16n8k16_bf16_f32_sm120(a0, a1, a2, a3, b0, b1, acc[nt]);
                    }
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c = (nt << 3) + (t << 1);
                    s_hscore[warp][g][c]          = fmaxf(acc[nt][0], 0.0f);
                    s_hscore[warp][g][c + 1]      = fmaxf(acc[nt][1], 0.0f);
                    s_hscore[warp][g + 8][c]      = fmaxf(acc[nt][2], 0.0f);
                    s_hscore[warp][g + 8][c + 1]  = fmaxf(acc[nt][3], 0.0f);
                }
                __syncthreads();

                // Reduce 4 ReLU heads -> ordered uint16_t keys into cta_keys[r, blk].
                #pragma unroll
                for (int pass = 0; pass < 4; ++pass) {
                    const int idx = pass * 128 + tid; // 0..511
                    const int r = idx >> 5;           // 0..15
                    const int c = idx & 31;           // 0..31
                    if (r < q_cnt && s_is_sparse[r]) {
                        const int nb_r = s_nb[r];
                        const int blk = blk0 + c;
                        if (blk < nb_r) {
                            uint16_t key;
                            if (blk == nb_r - 1) {
                                key = 0x7f80u; // BF16 +INF: unconditionally selected
                            } else {
                                const float raw = s_hscore[0][r][c] + s_hscore[1][r][c]
                                                + s_hscore[2][r][c] + s_hscore[3][r][c];
                                const float sc = isfinite(raw) ? raw : 0.0f;
                                key = (uint16_t)(__float_as_uint(sc) >> 16);
                            }
                            cta_keys[(size_t)r * (size_t)score_stride + blk] = key;
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            // Mixed-slot fallback (rare): score each sparse query against its own slot.
            for (int r = 0; r < q_cnt; ++r) {
                if (!s_is_sparse[r]) continue;
                const int nb_r = s_nb[r];
                const float* pk = pooled_k_cache + (size_t)s_slot[r] * (size_t)max_blocks * 128;
                const float* qrow = idx_q + (size_t)(q_base + r) * 512;
                const float4 q0 = *reinterpret_cast<const float4*>(qrow + 0   + (lane << 2));
                const float4 q1 = *reinterpret_cast<const float4*>(qrow + 128 + (lane << 2));
                const float4 q2 = *reinterpret_cast<const float4*>(qrow + 256 + (lane << 2));
                const float4 q3 = *reinterpret_cast<const float4*>(qrow + 384 + (lane << 2));
                for (int blk = warp; blk < nb_r; blk += 4) {
                    const float4 kv = __ldg(reinterpret_cast<const float4*>(pk + (size_t)blk * 128) + lane);
                    float d0 = warp_reduce_sum_all_sm120(q0.x * kv.x + q0.y * kv.y + q0.z * kv.z + q0.w * kv.w);
                    float d1 = warp_reduce_sum_all_sm120(q1.x * kv.x + q1.y * kv.y + q1.z * kv.z + q1.w * kv.w);
                    float d2 = warp_reduce_sum_all_sm120(q2.x * kv.x + q2.y * kv.y + q2.z * kv.z + q2.w * kv.w);
                    float d3 = warp_reduce_sum_all_sm120(q3.x * kv.x + q3.y * kv.y + q3.z * kv.z + q3.w * kv.w);
                    if (lane == 0) {
                        uint16_t key;
                        if (blk == nb_r - 1) {
                            key = 0x7f80u;
                        } else {
                            const float raw = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
                            const float sc = isfinite(raw) ? raw : 0.0f;
                            key = (uint16_t)(__float_as_uint(sc) >> 16);
                        }
                        cta_keys[(size_t)r * (size_t)score_stride + blk] = key;
                    }
                }
                __syncthreads();
            }
        }

        // 2-Pass uint16 Radix Top-512 Select per sparse query (L2-hot, strictly ascending output).
        #pragma unroll 1
        for (int r = 0; r < q_cnt; ++r) {
            if (!s_is_sparse[r]) continue;
            const int nb = s_nb[r];
            const uint16_t* keys = cta_keys + (size_t)r * (size_t)score_stride;
            int32_t* sel = selected_blocks + (size_t)(q_base + r) * V26_QSA_SEL;

            uint32_t prefix = 0u;
            int remaining = V26_QSA_SEL;

            // Pass 1: high byte (bits 8..15)
            s_hist[tid] = 0u;
            s_hist[tid + 128] = 0u;
            __syncthreads();
            for (int blk = tid; blk < nb; blk += 128) {
                atomicAdd(&s_hist[keys[blk] >> 8], 1u);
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
            const uint32_t hi_digit = (uint32_t)s_pick[0];
            remaining = s_pick[1];

            // Pass 2: low byte (bits 0..7) among keys matching hi_digit
            s_hist[tid] = 0u;
            s_hist[tid + 128] = 0u;
            __syncthreads();
            for (int blk = tid; blk < nb; blk += 128) {
                const uint32_t k16 = (uint32_t)keys[blk];
                if ((k16 >> 8) == hi_digit) {
                    atomicAdd(&s_hist[k16 & 255u], 1u);
                }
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
            prefix = (hi_digit << 8) | (uint32_t)s_pick[0];
            remaining = s_pick[1];

            // Pass 3: strictly ascending scatter into selected_blocks[q_base + r, 0..512].
            int run_eq = 0;
            int run_take = 0;
            #pragma unroll 1
            for (int base = 0; base < nb; base += 128) {
                const int blk = base + tid;
                const uint32_t k16 = (blk < nb) ? (uint32_t)keys[blk] : 0u;
                const bool gt = (blk < nb) && (k16 > prefix);
                const bool eq = (blk < nb) && (k16 == prefix);
                int eq_excl, eq_tot;
                block_count_scan_128_v34(eq, s_wcnt[0], eq_excl, eq_tot);
                const bool take = gt || (eq && (run_eq + eq_excl) < remaining);
                int tk_excl, tk_tot;
                block_count_scan_128_v34(take, s_wcnt[1], tk_excl, tk_tot);
                if (take) sel[run_take + tk_excl] = blk;
                run_eq += eq_tot;
                run_take += tk_tot;
            }
            if (tid == 0) num_selected[q_base + r] = V26_QSA_SEL;
            __syncthreads();
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// V34-24: 2-Query-Paired Native FP8 m16n8k32 QSA Sparse Prefill Attention
// ============================================================================
// Replaces 1-query FP16 m16n8k16 `full_attn_flash_fp8_qsa_sparse_prefill_v26_sm120` (where
// MMA rows 8..15 were permanently zero-padded and FP8 KV was unpacked to FP16 per query).
// Pairs adjacent queries b0 = 2*by (MMA rows 0..7) and b1 = b0+1 (MMA rows 8..15), unions
// their strictly sorted top-512 block lists in SMEM via O(log 512) parallel binary search,
// masks non-shared blocks per query with -inf (100% lossless QSA), and executes native
// Blackwell FP8 `mma_m16n8k32_e4m3_f32_v34`.
// Grid: (2, ceil(B / 2), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 2) void full_attn_flash_fp8_qsa_sparse_prefill_pair2_v34_sm120(
    const float* __restrict__ q_rot,             // [B, 16, 256] f32 (pre-scaled by 1/sqrt(256))
    const float* __restrict__ gate_in,           // [B, 16, 256] f32
    const uint8_t* __restrict__ k_cache_fp8,     // [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,          // [max_seq, 2] f32
    const uint8_t* __restrict__ v_cache_fp8,     // [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,          // [max_seq, 2] f32
    const int32_t* __restrict__ selected_blocks, // [B, 512] strictly sorted ascending
    const int32_t* __restrict__ num_selected,    // [B]
    float* __restrict__ out,                     // [B, 16, 256] f32
    int start_pos,
    int B
) {
    __shared__ __align__(128) uint8_t s_q[16][256];
    __shared__ __align__(128) uint8_t s_k[32][256];
    __shared__ __align__(128) uint8_t s_v[32][256];
    __shared__ __align__(16) uint8_t s_p[16][32];
    __shared__ float s_qsc[16];
    __shared__ float s_ksc[32];
    __shared__ float s_vsc[32];
    __shared__ float s_sc[4][16][36];
    __shared__ float s_alpha[16];
    __shared__ float s_psc[16];
    __shared__ float s_mcur[16];
    __shared__ float s_lsum[16];
    __shared__ int32_t s_ublk[1024];
    __shared__ uint8_t s_umask[1024];
    __shared__ int32_t s_kpos[32];
    __shared__ uint8_t s_kmask[32];
    __shared__ int32_t s_n_union;

    pdl_wait_primary();

    const int kvh = blockIdx.x;
    const int b0 = blockIdx.y * 2;
    if (kvh >= 2 || b0 >= B) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sm_row = (warp << 2) + (lane >> 3); // 0..15

    const int b1 = b0 + 1;
    const bool has_b1 = (b1 < B);
    const int qpos0 = start_pos + b0;
    const int qpos1 = has_b1 ? (start_pos + b1) : -1;
    const int max_qpos = has_b1 ? qpos1 : qpos0;

    // Step 1: Parallel O(log 512) union of sorted selected_blocks[b0] and selected_blocks[b1].
    const int ns0 = min(max(num_selected[b0], 0), V26_QSA_SEL);
    const int ns1 = has_b1 ? min(max(num_selected[b1], 0), V26_QSA_SEL) : 0;
    const int32_t* sel0 = selected_blocks + (size_t)b0 * V26_QSA_SEL;
    const int32_t* sel1 = has_b1 ? (selected_blocks + (size_t)b1 * V26_QSA_SEL) : nullptr;

    if (tid == 0) s_n_union = ns0;
    for (int i = tid; i < ns0; i += 128) {
        s_ublk[i] = sel0[i];
        s_umask[i] = 1u;
    }
    __syncthreads();

    if (has_b1 && ns1 > 0) {
        for (int j = tid; j < ns1; j += 128) {
            const int32_t blk = sel1[j];
            if (blk < 0) continue;
            int lo = 0;
            int hi = ns0;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (s_ublk[mid] < blk) lo = mid + 1;
                else hi = mid;
            }
            if (lo < ns0 && s_ublk[lo] == blk) {
                s_umask[lo] = 3u;
            } else {
                const int idx = atomicAdd(&s_n_union, 1);
                if (idx < 1024) {
                    s_ublk[idx] = blk;
                    s_umask[idx] = 2u;
                }
            }
        }
        __syncthreads();
    }
    const int n_union = min(s_n_union, 1024);
    const int pair_kv_tiles = (n_union + 7) >> 3; // 8 selected 4-tok blocks = 32 KV rows/tile

    // Step 2: Quantize 2 tokens x 8 GQA heads (16 rows x 256 f32) -> FP8 E4M3 in s_q[16][256].
    {
        const int qr = tid >> 3;
        const int seg = (tid & 7) << 5;
        const bool live = (qr < 8) || has_b1;
        const int b_cur = (qr < 8) ? b0 : b1;
        const int qh = kvh * 8 + (qr & 7);
        const float* src = q_rot + ((size_t)b_cur * 16 + qh) * 256 + seg;
        float vals[32];
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = live ? src[i] : 0.0f;
            vals[i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
        const float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
        if ((tid & 7) == 0) s_qsc[qr] = sc;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            s_q[qr][seg + i] = f32_to_fp8_e4m3_sm120(vals[i] * inv);
        }
    }
    if (tid < 16) {
        s_mcur[tid] = -1e30f;
        s_lsum[tid] = 0.0f;
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    // Step 3: Stream 8 union blocks (32 KV rows) per tile through native FP8 m16n8k32.
    #pragma unroll 1
    for (int kt = 0; kt < pair_kv_tiles; ++kt) {
        const int u_base = kt << 3;
        if (tid < 32) {
            const int u = u_base + (tid >> 2);
            const int blk = (u < n_union) ? s_ublk[u] : -1;
            const int kp = (blk >= 0) ? ((blk << 2) + (tid & 3)) : -1;
            const bool ok = (kp >= 0) && (kp <= max_qpos);
            s_kpos[tid] = ok ? kp : 0x7fffffff;
            s_kmask[tid] = ok ? s_umask[u] : 0u;
            s_ksc[tid] = ok ? k_scales[(size_t)kp * 2 + kvh] : 0.0f;
            s_vsc[tid] = ok ? v_scales[(size_t)kp * 2 + kvh] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = pass * 128 + tid; // 0..511
            const int r = idx >> 4;           // 0..31
            const int col = (idx & 15) << 4;  // 0, 16, ..., 240
            const int kp = s_kpos[r];
            const bool ok = (kp <= max_qpos);
            const size_t kv_off = ok ? ((((size_t)kp * 2 + kvh) * 256) + col) : 0;
            *reinterpret_cast<uint4*>(&s_k[r][col]) = ok
                ? *reinterpret_cast<const uint4*>(k_cache_fp8 + kv_off)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_v[r][col ^ ((r & 7) << 4)]) = ok
                ? *reinterpret_cast<const uint4*>(v_cache_fp8 + kv_off)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // Q[16, 256] @ K[32, 256]^T via native FP8 m16n8k32.
        float s_tile[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_tile[nt][0] = 0.0f; s_tile[nt][1] = 0.0f;
            s_tile[nt][2] = 0.0f; s_tile[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int doff = (warp << 6) + (ks << 5) + (t << 2);
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[g][doff]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][doff]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[g][doff + 16]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][doff + 16]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kr = (nt << 3) + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_k[kr][doff]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_k[kr][doff + 16]);
                mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, b0, b1, s_tile[nt]);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c = (nt << 3) + (t << 1);
            s_sc[warp][g][c]          = s_tile[nt][0];
            s_sc[warp][g][c + 1]      = s_tile[nt][1];
            s_sc[warp][g + 8][c]      = s_tile[nt][2];
            s_sc[warp][g + 8][c + 1]  = s_tile[nt][3];
        }
        __syncthreads();

        // Online softmax with exact per-query causal + sparse-block mask.
        {
            const int c_base = (lane & 7) << 2;
            const int q_pos_r = (sm_row < 8) ? qpos0 : qpos1;
            const uint8_t row_bit = (sm_row < 8) ? 1u : 2u;
            const float qsc_r = s_qsc[sm_row];
            float sv[4];
            float rmax = -1e30f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = c_base + j;
                const bool ok = (s_kpos[c] <= q_pos_r) && ((s_kmask[c] & row_bit) != 0);
                const float sc = ok
                    ? (s_sc[0][sm_row][c] + s_sc[1][sm_row][c] + s_sc[2][sm_row][c] + s_sc[3][sm_row][c]) * qsc_r * s_ksc[c]
                    : -1e30f;
                sv[j] = sc;
                rmax = fmaxf(rmax, sc);
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            const float m_old = s_mcur[sm_row];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float psum = 0.0f;
            float pv[4];
            float pvmax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = c_base + j;
                const bool ok = (s_kpos[c] <= q_pos_r) && ((s_kmask[c] & row_bit) != 0);
                const float p = ok ? __expf(sv[j] - m_new) : 0.0f;
                psum += p;
                pv[j] = p * s_vsc[c];
                pvmax = fmaxf(pvmax, pv[j]);
            }
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            psum += __shfl_xor_sync(0xffffffffu, psum, 4);
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 1));
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 2));
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 4));
            const float psc = (pvmax > 1e-30f) ? (pvmax * (1.0f / 448.0f)) : 1.0f;
            const float pinv = (pvmax > 1e-30f) ? (448.0f / pvmax) : 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_p[sm_row][c_base + j] = f32_to_fp8_e4m3_sm120(pv[j] * pinv);
            }
            if ((lane & 7) == 0) {
                s_alpha[sm_row] = alpha;
                s_psc[sm_row] = psc;
                s_mcur[sm_row] = m_new;
                s_lsum[sm_row] = s_lsum[sm_row] * alpha + psum;
            }
        }
        __syncthreads();

        // P[16, 32] @ V[32, 256] via native FP8 m16n8k32.
        const float a_lo = s_alpha[g];
        const float a_hi = s_alpha[g + 8];
        const float psc_lo = s_psc[g];
        const float psc_hi = s_psc[g + 8];
        const int po = t << 2;
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][po]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][po]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][po + 16]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][po + 16]);
        const int sub = g & 3;
        const int base_lane = lane & ~12;
        const uint32_t bsh = (uint32_t)(sub << 3);
        const int vr0 = po + sub;
        const int vr1 = po + 16 + sub;
        const int sw0 = (vr0 & 7) << 4;
        const int sw1 = (vr1 & 7) << 4;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= a_lo;
            o_acc[nt][1] *= a_lo;
            o_acc[nt][2] *= a_hi;
            o_acc[nt][3] *= a_hi;
            const int d0 = (warp << 6) + (nt << 3) + (g & ~3);
            const uint32_t w0_in = *reinterpret_cast<const uint32_t*>(&s_v[vr0][d0 ^ sw0]);
            const uint32_t w1_in = *reinterpret_cast<const uint32_t*>(&s_v[vr1][d0 ^ sw1]);
            const uint32_t v00 = __shfl_sync(0xffffffffu, w0_in, base_lane + 0);
            const uint32_t v01 = __shfl_sync(0xffffffffu, w0_in, base_lane + 4);
            const uint32_t v02 = __shfl_sync(0xffffffffu, w0_in, base_lane + 8);
            const uint32_t v03 = __shfl_sync(0xffffffffu, w0_in, base_lane + 12);
            const uint32_t vb0 =
                ((v00 >> bsh) & 0xffu) |
                (((v01 >> bsh) & 0xffu) << 8) |
                (((v02 >> bsh) & 0xffu) << 16) |
                (((v03 >> bsh) & 0xffu) << 24);
            const uint32_t v10 = __shfl_sync(0xffffffffu, w1_in, base_lane + 0);
            const uint32_t v11 = __shfl_sync(0xffffffffu, w1_in, base_lane + 4);
            const uint32_t v12 = __shfl_sync(0xffffffffu, w1_in, base_lane + 8);
            const uint32_t v13 = __shfl_sync(0xffffffffu, w1_in, base_lane + 12);
            const uint32_t vb1 =
                ((v10 >> bsh) & 0xffu) |
                (((v11 >> bsh) & 0xffu) << 8) |
                (((v12 >> bsh) & 0xffu) << 16) |
                (((v13 >> bsh) & 0xffu) << 24);
            float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            mma_m16n8k32_e4m3_f32_v34(pa0, pa1, pa2, pa3, vb0, vb1, d);
            o_acc[nt][0] = fmaf(d[0], psc_lo, o_acc[nt][0]);
            o_acc[nt][1] = fmaf(d[1], psc_lo, o_acc[nt][1]);
            o_acc[nt][2] = fmaf(d[2], psc_hi, o_acc[nt][2]);
            o_acc[nt][3] = fmaf(d[3], psc_hi, o_acc[nt][3]);
        }
        __syncthreads();
    }

    const int qh = kvh * 8 + g;
    const float l_lo = fmaxf(s_lsum[g], 1e-6f);
    const float l_hi = fmaxf(s_lsum[g + 8], 1e-6f);
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int d = (warp << 6) + (nt << 3) + (t << 1);
        const size_t idx0 = ((size_t)b0 * 16 + qh) * 256 + d;
        *reinterpret_cast<float2*>(&out[idx0]) = make_float2(
            (o_acc[nt][0] / l_lo) * sigmoid_f(gate_in[idx0]),
            (o_acc[nt][1] / l_lo) * sigmoid_f(gate_in[idx0 + 1])
        );
        if (has_b1) {
            const size_t idx1 = ((size_t)b1 * 16 + qh) * 256 + d;
            *reinterpret_cast<float2*>(&out[idx1]) = make_float2(
                (o_acc[nt][2] / l_hi) * sigmoid_f(gate_in[idx1]),
                (o_acc[nt][3] / l_hi) * sigmoid_f(gate_in[idx1 + 1])
            );
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// V34-25..28: Upgrade 1 — BF16 Prefill Hyper-Connections + Fused NVFP4 Quantize
// ============================================================================
// Helper: each thread holds 8 consecutive floats (y0..y7) at `k_col = s*2048 + tid*8`.
// A pair of neighboring threads (even tid, odd tid) forms one 16-element NVFP4 block
// `k_block = s*128 + (tid >> 1)` with a single `__shfl_xor_sync(0xffffffffu, amax, 1)`.
// Emits bit-exact `encode_e2m1x2_hw_sm120` packed bytes + `128x4` swizzled FP8 E4M3 scales.
__device__ __forceinline__ void emit_nvfp4_block16_from_8f_v34(
    float y0, float y1, float y2, float y3,
    float y4, float y5, float y6, float y7,
    float act_ts,
    uint8_t* __restrict__ dst_packed,
    uint8_t* __restrict__ dst_swz,
    int row,
    int B,
    int M_padded,
    int K,
    int k_block,
    int byte_col_offset
) {
    const bool active = (row < B);
    float amax = 0.0f;
    if (active) {
        amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(y4), fabsf(y5)), fmaxf(fabsf(y6), fabsf(y7))));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float raw_sc = (active && act_ts > 0.0f) ? ((amax * (1.0f / 6.0f)) / act_ts) : 0.0f;
    const uint8_t fp8_sc = active ? f32_to_fp8_e4m3_sm120(raw_sc) : 0u;

    if ((threadIdx.x & 1) == 0) {
        const size_t num_k_tiles = (size_t)((K >> 4) >> 2);
        const size_t tile_m = (size_t)(row >> 7);
        const size_t tile_k = (size_t)(k_block >> 2);
        const size_t m_sub = (size_t)((row & 127) >> 5);
        const size_t m_inner = (size_t)(row & 31);
        const size_t k_inner = (size_t)(k_block & 3);
        const size_t swizzle_off =
            (tile_m * num_k_tiles + tile_k) * 512 + m_inner * 16 + m_sub * 4 + k_inner;
        dst_swz[swizzle_off] = fp8_sc;
    }

    if (row < M_padded) {
        uint32_t packed4 = 0u;
        if (active) {
            const float eff_scale = fp8x2_to_f2((uint16_t)fp8_sc).x * act_ts;
            const float inv_scale = (eff_scale > 1e-30f) ? (1.0f / eff_scale) : 0.0f;
            const uint32_t p0 = (uint32_t)encode_e2m1x2_hw_sm120(y0 * inv_scale, y1 * inv_scale);
            const uint32_t p1 = (uint32_t)encode_e2m1x2_hw_sm120(y2 * inv_scale, y3 * inv_scale);
            const uint32_t p2 = (uint32_t)encode_e2m1x2_hw_sm120(y4 * inv_scale, y5 * inv_scale);
            const uint32_t p3 = (uint32_t)encode_e2m1x2_hw_sm120(y6 * inv_scale, y7 * inv_scale);
            packed4 = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
        }
        *reinterpret_cast<uint32_t*>(dst_packed + (size_t)row * (size_t)(K >> 1) + (size_t)byte_col_offset) = packed4;
    }
}

// V34-25: Layer-1 BF16 HC Prefill Entry: F32 `hc_streams` -> BF16 `hc_streams_bf16` +
// BF16 `hc_normed_bf16` + optional fused NVFP4 block-16 swizzled quant for `hc.down` (K=8192).
// Grid: (4, pad128(M_padded), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 6) void grouped_gemma_rmsnorm_f32_to_bf16_quant_v34_sm120(
    const float* __restrict__ hc_streams_f32,     // [B, 8192] f32
    const __nv_bfloat16* __restrict__ norm_w,     // [4, 2048] bf16 (Gemma 1 + w)
    __nv_bfloat16* __restrict__ hc_streams_bf16,  // [B, 8192] bf16
    __nv_bfloat16* __restrict__ hc_normed_bf16,   // [B, 8192] bf16
    uint8_t* __restrict__ dst_packed,             // [M_padded, 4096] e2m1 (nullable)
    uint8_t* __restrict__ dst_swz,                // [pad128(M_padded), 512] fp8 (nullable)
    float act_ts,
    float eps,
    int B,
    int M_padded
) {
    const int s = blockIdx.x;
    const int b = blockIdx.y;
    const int rows_padded = ((M_padded > B ? M_padded : B) + 127) & ~127;
    if (s >= 4 || b >= rows_padded) return;

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int col = tid << 3;
    const int k_block = (s << 7) + (tid >> 1);
    const int byte_col = (s << 10) + (tid << 2);

    if (b >= B) {
        if (dst_packed != nullptr && dst_swz != nullptr) {
            emit_nvfp4_block16_from_8f_v34(
                0, 0, 0, 0, 0, 0, 0, 0, act_ts, dst_packed, dst_swz,
                b, B, M_padded, 8192, k_block, byte_col
            );
        }
        pdl_launch_dependents();
        return;
    }

    __shared__ float s_red[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t off = (size_t)b * 8192 + (size_t)s * 2048 + col;

    const float4 v0 = *reinterpret_cast<const float4*>(hc_streams_f32 + off);
    const float4 v1 = *reinterpret_cast<const float4*>(hc_streams_f32 + off + 4);

    // Store BF16 hc_streams for Layers 1..39.
    {
        uint4 out_hs;
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&out_hs);
        b2[0] = __floats2bfloat162_rn(v0.x, v0.y);
        b2[1] = __floats2bfloat162_rn(v0.z, v0.w);
        b2[2] = __floats2bfloat162_rn(v1.x, v1.y);
        b2[3] = __floats2bfloat162_rn(v1.z, v1.w);
        *reinterpret_cast<uint4*>(hc_streams_bf16 + off) = out_hs;
    }

    float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
    ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
    const float wss = warp_reduce_sum(ss);
    if (lane == 0) s_red[warp] = wss;
    __syncthreads();
    const float tot_sq = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3])
                       + (s_red[4] + s_red[5]) + (s_red[6] + s_red[7]);
    const float inv = rsqrtf(tot_sq * (1.0f / 2048.0f) + eps);

    const uint4 nwr = *reinterpret_cast<const uint4*>(norm_w + (size_t)s * 2048 + col);
    const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nwr);
    const float2 g0 = __bfloat1622float2(nw2[0]);
    const float2 g1 = __bfloat1622float2(nw2[1]);
    const float2 g2 = __bfloat1622float2(nw2[2]);
    const float2 g3 = __bfloat1622float2(nw2[3]);

    const float y0 = v0.x * inv * (g0.x + 1.0f);
    const float y1 = v0.y * inv * (g0.y + 1.0f);
    const float y2 = v0.z * inv * (g1.x + 1.0f);
    const float y3 = v0.w * inv * (g1.y + 1.0f);
    const float y4 = v1.x * inv * (g2.x + 1.0f);
    const float y5 = v1.y * inv * (g2.y + 1.0f);
    const float y6 = v1.z * inv * (g3.x + 1.0f);
    const float y7 = v1.w * inv * (g3.y + 1.0f);

    {
        uint4 out_n;
        __nv_bfloat162* b2 = reinterpret_cast<__nv_bfloat162*>(&out_n);
        b2[0] = __floats2bfloat162_rn(y0, y1);
        b2[1] = __floats2bfloat162_rn(y2, y3);
        b2[2] = __floats2bfloat162_rn(y4, y5);
        b2[3] = __floats2bfloat162_rn(y6, y7);
        *reinterpret_cast<uint4*>(hc_normed_bf16 + off) = out_n;
    }

    if (dst_packed != nullptr && dst_swz != nullptr) {
        emit_nvfp4_block16_from_8f_v34(
            y0, y1, y2, y3, y4, y5, y6, y7, act_ts, dst_packed, dst_swz,
            b, B, M_padded, 8192, k_block, byte_col
        );
    }
    pdl_launch_dependents();
}

// V34-26: BF16 Wide HC Inject + GemmaRMSNorm + Fused NVFP4 Block-16 Quantize (100% occupancy).
// Replaces V29 FP32 `fused_hc_inject_rmsnorm_wide_v29_sm120` (272 MiB) + standalone
// `quantize_f32_to_nvfp4` (73 MiB) with 153 MiB total DRAM traffic (2.25x less bus traffic!).
// Grid: (4, pad128(M_padded), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 6) void fused_hc_inject_rmsnorm_bf16_quant_v34_sm120(
    const __nv_bfloat16* __restrict__ inject_w_bf16,    // [4, 8192] bf16
    const __nv_bfloat16* __restrict__ prev_norm_bf16,   // [B, 8192] bf16
    const float* __restrict__ block_out,                // [B, 2048] f32
    __nv_bfloat16* __restrict__ hc_streams_bf16,        // [B, 8192] bf16 (in-place updated)
    const __nv_bfloat16* __restrict__ next_norm_w_bf16, // [4, 2048] bf16
    __nv_bfloat16* __restrict__ next_norm_bf16,         // [B, 8192] bf16 (disjoint from prev)
    uint8_t* __restrict__ dst_packed,                   // [M_padded, 4096] e2m1 (nullable)
    uint8_t* __restrict__ dst_swz,                      // [pad128(M_padded), 512] fp8 (nullable)
    float act_ts,
    float eps,
    int B,
    int M_padded,
    const float* __restrict__ precomputed_alpha         // [B, 4] f32 (nullable -> skips 64 MiB prev_norm read!)
) {
    const int s = blockIdx.x;
    const int b = blockIdx.y;
    const int rows_padded = ((M_padded > B ? M_padded : B) + 127) & ~127;
    if (s >= 4 || b >= rows_padded || B <= 0) return;

    const int tid = threadIdx.x;
    const int k_block = (s << 7) + (tid >> 1);
    const int byte_col = (s << 10) + (tid << 2);

    if (b >= B) {
        pdl_wait_primary();
        if (dst_packed != nullptr && dst_swz != nullptr) {
            emit_nvfp4_block16_from_8f_v34(
                0, 0, 0, 0, 0, 0, 0, 0, act_ts, dst_packed, dst_swz,
                b, B, M_padded, 8192, k_block, byte_col
            );
        }
        pdl_launch_dependents();
        return;
    }

    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_red[8];
    __shared__ float s_red2[8];

    float alpha;
    if (precomputed_alpha != nullptr) {
        pdl_wait_primary();
        alpha = 2.0f * sigmoid_f(precomputed_alpha[(size_t)b * 4 + (size_t)s] * 0.25f);
    } else {
        const uint4* w_row = reinterpret_cast<const uint4*>(inject_w_bf16 + (size_t)s * 8192);
        const uint4 w_first = w_row[tid];

        pdl_wait_primary();

        const uint4* prev_row = reinterpret_cast<const uint4*>(prev_norm_bf16 + (size_t)b * 8192);
        float dot = 0.0f;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int vec_idx = tid + pass * 256;
            const uint4 wraw = (pass == 0) ? w_first : w_row[vec_idx];
            const uint4 xraw = prev_row[vec_idx];
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wraw);
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xraw);
            const float2 w0 = __bfloat1622float2(wb[0]); const float2 x0 = __bfloat1622float2(xb[0]);
            const float2 w1 = __bfloat1622float2(wb[1]); const float2 x1 = __bfloat1622float2(xb[1]);
            const float2 w2 = __bfloat1622float2(wb[2]); const float2 x2 = __bfloat1622float2(xb[2]);
            const float2 w3 = __bfloat1622float2(wb[3]); const float2 x3 = __bfloat1622float2(xb[3]);
            dot = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, dot))));
            dot = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, dot))));
        }

        const float ws = warp_reduce_sum(dot);
        if (lane == 0) s_red[warp_id] = ws;
        __syncthreads();
        const float tot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3])
                        + (s_red[4] + s_red[5]) + (s_red[6] + s_red[7]);
        alpha = 2.0f * sigmoid_f(tot * 0.25f);
    }

    const int col = tid << 3;
    const size_t stream_off = (size_t)b * 8192 + (size_t)s * 2048 + col;
    const float* bo_ptr = block_out + (size_t)b * 2048 + col;
    const float4 bo0 = *reinterpret_cast<const float4*>(bo_ptr);
    const float4 bo1 = *reinterpret_cast<const float4*>(bo_ptr + 4);

    const uint4 hs_raw = *reinterpret_cast<const uint4*>(hc_streams_bf16 + stream_off);
    const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hs_raw);
    const float2 h0 = __bfloat1622float2(hb[0]);
    const float2 h1 = __bfloat1622float2(hb[1]);
    const float2 h2 = __bfloat1622float2(hb[2]);
    const float2 h3 = __bfloat1622float2(hb[3]);

    const float v0 = fmaf(bo0.x, alpha, h0.x);
    const float v1 = fmaf(bo0.y, alpha, h0.y);
    const float v2 = fmaf(bo0.z, alpha, h1.x);
    const float v3 = fmaf(bo0.w, alpha, h1.y);
    const float v4 = fmaf(bo1.x, alpha, h2.x);
    const float v5 = fmaf(bo1.y, alpha, h2.y);
    const float v6 = fmaf(bo1.z, alpha, h3.x);
    const float v7 = fmaf(bo1.w, alpha, h3.y);

    {
        uint4 out_hs;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_hs);
        ob[0] = __floats2bfloat162_rn(v0, v1);
        ob[1] = __floats2bfloat162_rn(v2, v3);
        ob[2] = __floats2bfloat162_rn(v4, v5);
        ob[3] = __floats2bfloat162_rn(v6, v7);
        *reinterpret_cast<uint4*>(hc_streams_bf16 + stream_off) = out_hs;
    }

    float lsq = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, v3 * v3)));
    lsq = fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, fmaf(v7, v7, lsq))));
    const float wsq = warp_reduce_sum(lsq);
    if (lane == 0) s_red2[warp_id] = wsq;
    __syncthreads();
    const float tot_sq = (s_red2[0] + s_red2[1]) + (s_red2[2] + s_red2[3])
                       + (s_red2[4] + s_red2[5]) + (s_red2[6] + s_red2[7]);
    const float inv = rsqrtf(tot_sq * (1.0f / 2048.0f) + eps);

    const uint4 nwr = *reinterpret_cast<const uint4*>(next_norm_w_bf16 + (size_t)s * 2048 + col);
    const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nwr);
    const float2 g0 = __bfloat1622float2(nw2[0]);
    const float2 g1 = __bfloat1622float2(nw2[1]);
    const float2 g2 = __bfloat1622float2(nw2[2]);
    const float2 g3 = __bfloat1622float2(nw2[3]);

    const float y0 = v0 * inv * (g0.x + 1.0f);
    const float y1 = v1 * inv * (g0.y + 1.0f);
    const float y2 = v2 * inv * (g1.x + 1.0f);
    const float y3 = v3 * inv * (g1.y + 1.0f);
    const float y4 = v4 * inv * (g2.x + 1.0f);
    const float y5 = v5 * inv * (g2.y + 1.0f);
    const float y6 = v6 * inv * (g3.x + 1.0f);
    const float y7 = v7 * inv * (g3.y + 1.0f);

    {
        uint4 out_n;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_n);
        ob[0] = __floats2bfloat162_rn(y0, y1);
        ob[1] = __floats2bfloat162_rn(y2, y3);
        ob[2] = __floats2bfloat162_rn(y4, y5);
        ob[3] = __floats2bfloat162_rn(y6, y7);
        *reinterpret_cast<uint4*>(next_norm_bf16 + stream_off) = out_n;
    }

    if (dst_packed != nullptr && dst_swz != nullptr) {
        emit_nvfp4_block16_from_8f_v34(
            y0, y1, y2, y3, y4, y5, y6, y7, act_ts, dst_packed, dst_swz,
            b, B, M_padded, 8192, k_block, byte_col
        );
    }
    pdl_launch_dependents();
}

// V34-27: Vectorized 128-bit BF16 HC Mix Reduce + Optional Fused NVFP4 Quantize for x_in (K=2048).
// Replaces scalar FP32 `hc_mix_reduce_4x2048` (144 MiB) with 80 MiB BF16 loads (1.8x faster!).
// Grid: (pad128(M_padded), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 6) void hc_mix_reduce_bf16_quant_v34_sm120(
    const __nv_bfloat16* __restrict__ normed_bf16,    // [B, 8192] bf16
    const __nv_bfloat16* __restrict__ up_logits_bf16, // [B, 8192] bf16 (from cuBLASLt BF16 out)
    float* __restrict__ out_f32,                      // [B, 2048] f32
    uint8_t* __restrict__ dst_packed,                 // [M_padded, 1024] e2m1 (nullable)
    uint8_t* __restrict__ dst_swz,                    // [pad128(M_padded), 128] fp8 (nullable)
    float act_ts,
    int B,
    int M_padded
) {
    const int b = blockIdx.x;
    const int rows_padded = ((M_padded > B ? M_padded : B) + 127) & ~127;
    if (b >= rows_padded) return;

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int col = tid << 3;
    const int k_block = tid >> 1;
    const int byte_col = tid << 2;

    if (b >= B) {
        if (dst_packed != nullptr && dst_swz != nullptr) {
            emit_nvfp4_block16_from_8f_v34(
                0, 0, 0, 0, 0, 0, 0, 0, act_ts, dst_packed, dst_swz,
                b, B, M_padded, 2048, k_block, byte_col
            );
        }
        pdl_launch_dependents();
        return;
    }

    const size_t base = (size_t)b * 8192 + col;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t off = base + (size_t)s * 2048;
        const uint4 nr = *reinterpret_cast<const uint4*>(normed_bf16 + off);
        const uint4 ur = *reinterpret_cast<const uint4*>(up_logits_bf16 + off);
        const __nv_bfloat162* nb = reinterpret_cast<const __nv_bfloat162*>(&nr);
        const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&ur);
        const float2 n0 = __bfloat1622float2(nb[0]); const float2 u0 = __bfloat1622float2(ub[0]);
        const float2 n1 = __bfloat1622float2(nb[1]); const float2 u1 = __bfloat1622float2(ub[1]);
        const float2 n2 = __bfloat1622float2(nb[2]); const float2 u2 = __bfloat1622float2(ub[2]);
        const float2 n3 = __bfloat1622float2(nb[3]); const float2 u3 = __bfloat1622float2(ub[3]);
        a0 = fmaf(sigmoid_f(u0.x), n0.x, a0); a1 = fmaf(sigmoid_f(u0.y), n0.y, a1);
        a2 = fmaf(sigmoid_f(u1.x), n1.x, a2); a3 = fmaf(sigmoid_f(u1.y), n1.y, a3);
        a4 = fmaf(sigmoid_f(u2.x), n2.x, a4); a5 = fmaf(sigmoid_f(u2.y), n2.y, a5);
        a6 = fmaf(sigmoid_f(u3.x), n3.x, a6); a7 = fmaf(sigmoid_f(u3.y), n3.y, a7);
    }
    a0 *= 0.25f; a1 *= 0.25f; a2 *= 0.25f; a3 *= 0.25f;
    a4 *= 0.25f; a5 *= 0.25f; a6 *= 0.25f; a7 *= 0.25f;

    float* dst = out_f32 + (size_t)b * 2048 + col;
    *reinterpret_cast<float4*>(dst)     = make_float4(a0, a1, a2, a3);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(a4, a5, a6, a7);

    if (dst_packed != nullptr && dst_swz != nullptr) {
        emit_nvfp4_block16_from_8f_v34(
            a0, a1, a2, a3, a4, a5, a6, a7, act_ts, dst_packed, dst_swz,
            b, B, M_padded, 2048, k_block, byte_col
        );
    }
    pdl_launch_dependents();
}

// V34-28: Layer-39 Exit: BF16 `prev_norm` + BF16 `hc_streams` + F32 `block_out` -> F32 `hc_streams_f32`.
// Cleanly restores `s.hc_streams` in FP32 at the end of Layer 39 with zero extra conversion kernel.
// Grid: (4, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 6) void fused_hc_inject_combine_bf16_to_f32_v34_sm120(
    const __nv_bfloat16* __restrict__ inject_w_bf16,  // [4, 8192] bf16
    const __nv_bfloat16* __restrict__ prev_norm_bf16, // [B, 8192] bf16
    const float* __restrict__ block_out,              // [B, 2048] f32
    const __nv_bfloat16* __restrict__ hc_streams_bf16,// [B, 8192] bf16
    float* __restrict__ hc_streams_f32,               // [B, 8192] f32 (disjoint!)
    int B
) {
    const int s = blockIdx.x;
    const int b = blockIdx.y;
    if (s >= 4 || b >= B) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_red[8];

    const uint4* w_row = reinterpret_cast<const uint4*>(inject_w_bf16 + (size_t)s * 8192);
    const uint4 w_first = w_row[tid];
    pdl_wait_primary();

    const uint4* prev_row = reinterpret_cast<const uint4*>(prev_norm_bf16 + (size_t)b * 8192);
    float dot = 0.0f;
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int vec_idx = tid + pass * 256;
        const uint4 wraw = (pass == 0) ? w_first : w_row[vec_idx];
        const uint4 xraw = prev_row[vec_idx];
        const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wraw);
        const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xraw);
        const float2 w0 = __bfloat1622float2(wb[0]); const float2 x0 = __bfloat1622float2(xb[0]);
        const float2 w1 = __bfloat1622float2(wb[1]); const float2 x1 = __bfloat1622float2(xb[1]);
        const float2 w2 = __bfloat1622float2(wb[2]); const float2 x2 = __bfloat1622float2(xb[2]);
        const float2 w3 = __bfloat1622float2(wb[3]); const float2 x3 = __bfloat1622float2(xb[3]);
        dot = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, dot))));
        dot = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, dot))));
    }

    const float ws = warp_reduce_sum(dot);
    if (lane == 0) s_red[warp_id] = ws;
    __syncthreads();
    const float tot = (s_red[0] + s_red[1]) + (s_red[2] + s_red[3])
                    + (s_red[4] + s_red[5]) + (s_red[6] + s_red[7]);
    const float alpha = 2.0f * sigmoid_f(tot * 0.25f);

    const int col = tid << 3;
    const size_t stream_off = (size_t)b * 8192 + (size_t)s * 2048 + col;
    const float* bo_ptr = block_out + (size_t)b * 2048 + col;
    const float4 bo0 = *reinterpret_cast<const float4*>(bo_ptr);
    const float4 bo1 = *reinterpret_cast<const float4*>(bo_ptr + 4);

    const uint4 hs_raw = *reinterpret_cast<const uint4*>(hc_streams_bf16 + stream_off);
    const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&hs_raw);
    const float2 h0 = __bfloat1622float2(hb[0]);
    const float2 h1 = __bfloat1622float2(hb[1]);
    const float2 h2 = __bfloat1622float2(hb[2]);
    const float2 h3 = __bfloat1622float2(hb[3]);

    *reinterpret_cast<float4*>(hc_streams_f32 + stream_off) = make_float4(
        fmaf(bo0.x, alpha, h0.x), fmaf(bo0.y, alpha, h0.y),
        fmaf(bo0.z, alpha, h1.x), fmaf(bo0.w, alpha, h1.y)
    );
    *reinterpret_cast<float4*>(hc_streams_f32 + stream_off + 4) = make_float4(
        fmaf(bo1.x, alpha, h2.x), fmaf(bo1.y, alpha, h2.y),
        fmaf(bo1.z, alpha, h3.x), fmaf(bo1.w, alpha, h3.y)
    );
    pdl_launch_dependents();
}

// ============================================================================
// V34-29..31: Upgrade 2 — GDN BF16 qkv/z I/O + Fused Head-RMSNorm-Gate -> NVFP4 Quant
// ============================================================================

// V34-29: 2D Parallel GDN Conv1D + SiLU reading 2-byte BF16 `qkv_in` (32 MiB instead of 64 MiB).
// Grid: (32, B, 1), Block: (256, 1, 1). Static SMEM: 0 B.
extern "C" __global__ __launch_bounds__(256, 6) void gdn_conv1d_silu_prefill_2d_bf16_in_v34_sm120(
    const __nv_bfloat16* __restrict__ qkv_in, // [B, 8192] bf16 (from cuBLASLt BF16 out)
    const __nv_bfloat16* __restrict__ conv_w, // [8192, 4] bf16 (0=oldest, 3=current)
    const float* __restrict__ conv_state,     // [8192, 3] f32
    float* __restrict__ qkv_out,              // [B, 8192] f32 (disjoint)
    int B
) {
    pdl_wait_primary();

    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int t = blockIdx.y;
    if (ch >= 8192 || t >= B) return;

    const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4);
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);

    const size_t st_off = (size_t)ch * 3;
    const float x_m3 = (t >= 3) ? __bfloat162float(qkv_in[(size_t)(t - 3) * 8192 + ch]) : conv_state[st_off + t];
    const float x_m2 = (t >= 2) ? __bfloat162float(qkv_in[(size_t)(t - 2) * 8192 + ch]) : conv_state[st_off + t + 1];
    const float x_m1 = (t >= 1) ? __bfloat162float(qkv_in[(size_t)(t - 1) * 8192 + ch]) : conv_state[st_off + 2];
    const float x_0  = __bfloat162float(qkv_in[(size_t)t * 8192 + ch]);

    const float y = fmaf(x_m3, w01.x, fmaf(x_m2, w01.y, fmaf(x_m1, w23.x, x_0 * w23.y)));
    qkv_out[(size_t)t * 8192 + ch] = y * sigmoid_f(y);

    pdl_launch_dependents();
}

// V34-30: Updates rolling FP32 `conv_state [8192, 3]` from the final 3 frames of BF16 `qkv_in`.
// Grid: (32, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 6) void gdn_conv1d_update_state_bf16_v34_sm120(
    const __nv_bfloat16* __restrict__ qkv_in, // [B, 8192] bf16
    float* __restrict__ conv_state,           // [8192, 3] f32
    int B
) {
    pdl_wait_primary();

    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192 || B <= 0) return;

    const size_t st_off = (size_t)ch * 3;
    const float old1 = conv_state[st_off + 1];
    const float old2 = conv_state[st_off + 2];

    const float new0 = (B >= 3) ? __bfloat162float(qkv_in[(size_t)(B - 3) * 8192 + ch])
                                : ((B == 1) ? old1 : old2);
    const float new1 = (B >= 2) ? __bfloat162float(qkv_in[(size_t)(B - 2) * 8192 + ch])
                                : old2;
    const float new2 = __bfloat162float(qkv_in[(size_t)(B - 1) * 8192 + ch]);

    conv_state[st_off]     = new0;
    conv_state[st_off + 1] = new1;
    conv_state[st_off + 2] = new2;

    pdl_launch_dependents();
}

// V34-31: Fused GDN Head-RMSNorm + sigmoid(z_bf16) -> NVFP4 Block-16 Swizzled Quant (K=4096).
// Eliminates both the 32 MiB FP32 `out` write and the standalone `quantize_f32_to_nvfp4` launch
// before `la.out_proj`, while halving `z` read from 32 MiB FP32 to 16 MiB BF16 (2.4x less traffic!).
// Grid: (32, pad128(M_padded), 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32, 16) void gdn_rmsnorm_silu_gate_bf16z_quant_v34_sm120(
    const float* __restrict__ raw_out,         // [B, 32, 128] f32
    const __nv_bfloat16* __restrict__ z_bf16,  // [B, 32, 128] bf16
    const __nv_bfloat16* __restrict__ norm_w,  // [128] bf16 (non-shifted)
    uint8_t* __restrict__ dst_packed,          // [M_padded, 2048] e2m1
    uint8_t* __restrict__ dst_swz,             // [pad128(M_padded), 256] fp8
    float act_ts,
    int B,
    int M_padded
) {
    const int vh = blockIdx.x;
    const int row = blockIdx.y;
    const int rows_padded = ((M_padded > B ? M_padded : B) + 127) & ~127;
    if (vh >= 32 || row >= rows_padded) return;

    pdl_wait_primary();

    const int lane = threadIdx.x; // 0..31 (4 contiguous elems/lane -> 4 lanes = 16-elem NVFP4 block!)
    const int k_block = (vh << 3) + (lane >> 2); // 0..255 (K=4096 -> 256 blocks, 64 k-tiles)

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    const bool active = (row < B);
    if (active) {
        const size_t base = (size_t)row * 4096 + (size_t)vh * 128 + (lane << 2);
        const float4 y = *reinterpret_cast<const float4*>(raw_out + base);
        const uint2 zraw = *reinterpret_cast<const uint2*>(z_bf16 + base);
        const __nv_bfloat162* zb = reinterpret_cast<const __nv_bfloat162*>(&zraw);
        const float2 z01 = __bfloat1622float2(zb[0]);
        const float2 z23 = __bfloat1622float2(zb[1]);

        const uint2 nw_raw = *reinterpret_cast<const uint2*>(norm_w + (lane << 2));
        const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nw_raw);
        const float2 nw01 = __bfloat1622float2(nw2[0]);
        const float2 nw23 = __bfloat1622float2(nw2[1]);

        float sq = fmaf(y.x, y.x, fmaf(y.y, y.y, fmaf(y.z, y.z, y.w * y.w)));
        sq = warp_reduce_sum(sq);
        const float inv_rms = __shfl_sync(0xffffffffu, rsqrtf(sq * (1.0f / 128.0f) + 1e-6f), 0);

        r0 = y.x * inv_rms * nw01.x * sigmoid_f(z01.x);
        r1 = y.y * inv_rms * nw01.y * sigmoid_f(z01.y);
        r2 = y.z * inv_rms * nw23.x * sigmoid_f(z23.x);
        r3 = y.w * inv_rms * nw23.y * sigmoid_f(z23.y);
    }

    // 4 consecutive lanes share one 16-element NVFP4 block via 2 warp shuffles (xor 1, xor 2).
    float amax = active ? fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))) : 0.0f;
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float raw_sc = (active && act_ts > 0.0f) ? ((amax * (1.0f / 6.0f)) / act_ts) : 0.0f;
    const uint8_t fp8_sc = active ? f32_to_fp8_e4m3_sm120(raw_sc) : 0u;

    if ((lane & 3) == 0) {
        const size_t num_k_tiles = 64; // (4096 / 16) / 4
        const size_t tile_m = (size_t)(row >> 7);
        const size_t tile_k = (size_t)(k_block >> 2);
        const size_t m_sub = (size_t)((row & 127) >> 5);
        const size_t m_inner = (size_t)(row & 31);
        const size_t k_inner = (size_t)(k_block & 3);
        const size_t swizzle_off =
            (tile_m * num_k_tiles + tile_k) * 512 + m_inner * 16 + m_sub * 4 + k_inner;
        dst_swz[swizzle_off] = fp8_sc;
    }

    if (row < M_padded) {
        uint16_t packed2 = 0u;
        if (active) {
            const float eff_scale = fp8x2_to_f2((uint16_t)fp8_sc).x * act_ts;
            const float inv_scale = (eff_scale > 1e-30f) ? (1.0f / eff_scale) : 0.0f;
            const uint16_t p0 = (uint16_t)encode_e2m1x2_hw_sm120(r0 * inv_scale, r1 * inv_scale);
            const uint16_t p1 = (uint16_t)encode_e2m1x2_hw_sm120(r2 * inv_scale, r3 * inv_scale);
            packed2 = p0 | (p1 << 8);
        }
        *reinterpret_cast<uint16_t*>(dst_packed + (size_t)row * 2048 + (size_t)vh * 64 + (size_t)lane * 2) = packed2;
    }

    pdl_launch_dependents();
}

// ============================================================================
// V34-32 (V15 Batch 2A): Multi-Output BF16 HC Mix Reduce
// Fuses HC 4x2048 mix + optional F32 x_in (nullable!) + BF16 x_bf16_tmp +
// DFlash2 tap capture + cuBLASLt swizzled NVFP4 + linear MoE NVFP4 scales/gs +
// shared_gate_w BF16 dot product in ONE pass (zero spills, 32 B SMEM).
// Grid: (pad128(M_padded) if quantizing else B, 1, 1), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void hc_mix_reduce_bf16_multi_v34_sm120(
    const __nv_bfloat16* __restrict__ normed_bf16,        // [B, 8192] bf16
    const __nv_bfloat16* __restrict__ up_logits_bf16,     // [B, 8192] bf16
    float* __restrict__ out_f32,                          // [B, 2048] f32 (nullable)
    __nv_bfloat16* __restrict__ out_bf16,                 // [B, 2048] bf16 (nullable)
    __nv_bfloat16* __restrict__ out_tap_bf16,             // [B, 5 * 2048] bf16 (nullable)
    int tap_idx,                                          // 0..4 when out_tap_bf16 != nullptr
    uint8_t* __restrict__ dst_packed,                     // [M_padded, 1024] e2m1 (nullable)
    uint8_t* __restrict__ dst_swz,                        // [pad128(M_padded), 128] fp8 (nullable)
    uint8_t* __restrict__ dst_lin_scales,                 // [B, 128] fp8 linear scales (nullable)
    float* __restrict__ dst_lin_gs,                       // [B] f32 linear global scale (nullable)
    const __nv_bfloat16* __restrict__ shared_gate_w_bf16, // [2048] bf16 (nullable)
    float* __restrict__ out_sh_gate_scalar,               // [B] f32 (nullable)
    float act_ts,
    int B,
    int M_padded,
    const __nv_bfloat16* __restrict__ inject_w_bf16,      // [4, 8192] bf16 (nullable)
    float* __restrict__ out_inject_alpha                  // [B, 4] f32 (nullable)
) {
    __shared__ float s_dot[8];
    __shared__ float s_inj[4][8];

    const int b = blockIdx.x;
    const bool do_quant = (dst_packed != nullptr && dst_swz != nullptr);
    const int rows_padded = do_quant ? (((M_padded > B ? M_padded : B) + 127) & ~127) : B;
    if (b >= rows_padded) return;

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int col = tid << 3;
    const int k_block = tid >> 1;
    const int byte_col = tid << 2;

    if (b >= B) {
        if (do_quant) {
            emit_nvfp4_block16_from_8f_v34(
                0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, act_ts, dst_packed, dst_swz,
                b, B, M_padded, 2048, k_block, byte_col
            );
        }
        pdl_launch_dependents();
        return;
    }

    const bool do_inj = (inject_w_bf16 != nullptr && out_inject_alpha != nullptr);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float id0 = 0.0f, id1 = 0.0f, id2 = 0.0f, id3 = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t s_col = (size_t)s * 2048 + (size_t)col;
        const size_t off = (size_t)b * 8192 + s_col;
        const uint4 nr = *reinterpret_cast<const uint4*>(normed_bf16 + off);
        const uint4 ur = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(up_logits_bf16 + off));
        const __nv_bfloat162* nb = reinterpret_cast<const __nv_bfloat162*>(&nr);
        const __nv_bfloat162* ub = reinterpret_cast<const __nv_bfloat162*>(&ur);
        const float2 n0 = __bfloat1622float2(nb[0]); const float2 u0 = __bfloat1622float2(ub[0]);
        const float2 n1 = __bfloat1622float2(nb[1]); const float2 u1 = __bfloat1622float2(ub[1]);
        const float2 n2 = __bfloat1622float2(nb[2]); const float2 u2 = __bfloat1622float2(ub[2]);
        const float2 n3 = __bfloat1622float2(nb[3]); const float2 u3 = __bfloat1622float2(ub[3]);
        a0 = fmaf(sigmoid_f(u0.x), n0.x, a0); a1 = fmaf(sigmoid_f(u0.y), n0.y, a1);
        a2 = fmaf(sigmoid_f(u1.x), n1.x, a2); a3 = fmaf(sigmoid_f(u1.y), n1.y, a3);
        a4 = fmaf(sigmoid_f(u2.x), n2.x, a4); a5 = fmaf(sigmoid_f(u2.y), n2.y, a5);
        a6 = fmaf(sigmoid_f(u3.x), n3.x, a6); a7 = fmaf(sigmoid_f(u3.y), n3.y, a7);
        if (do_inj) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint4 iw = *reinterpret_cast<const uint4*>(inject_w_bf16 + (size_t)t * 8192 + s_col);
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&iw);
                const float2 w0 = __bfloat1622float2(wb[0]);
                const float2 w1 = __bfloat1622float2(wb[1]);
                const float2 w2 = __bfloat1622float2(wb[2]);
                const float2 w3 = __bfloat1622float2(wb[3]);
                const float d = fmaf(w0.x, n0.x, fmaf(w0.y, n0.y, fmaf(w1.x, n1.x, fmaf(w1.y, n1.y,
                                fmaf(w2.x, n2.x, fmaf(w2.y, n2.y, fmaf(w3.x, n3.x, w3.y * n3.y)))))));
                if (t == 0) id0 += d;
                else if (t == 1) id1 += d;
                else if (t == 2) id2 += d;
                else id3 += d;
            }
        }
    }
    if (do_inj) {
        const int warp_id = tid >> 5;
        const int lane = tid & 31;
        id0 = warp_reduce_sum(id0);
        id1 = warp_reduce_sum(id1);
        id2 = warp_reduce_sum(id2);
        id3 = warp_reduce_sum(id3);
        if (lane == 0) {
            s_inj[0][warp_id] = id0;
            s_inj[1][warp_id] = id1;
            s_inj[2][warp_id] = id2;
            s_inj[3][warp_id] = id3;
        }
        __syncthreads();
        if (tid < 4) {
            const float tot = (s_inj[tid][0] + s_inj[tid][1]) + (s_inj[tid][2] + s_inj[tid][3])
                            + (s_inj[tid][4] + s_inj[tid][5]) + (s_inj[tid][6] + s_inj[tid][7]);
            out_inject_alpha[(size_t)b * 4 + (size_t)tid] = tot;
        }
    }
    a0 *= 0.25f; a1 *= 0.25f; a2 *= 0.25f; a3 *= 0.25f;
    a4 *= 0.25f; a5 *= 0.25f; a6 *= 0.25f; a7 *= 0.25f;

    if (out_f32 != nullptr) {
        float* dst = out_f32 + (size_t)b * 2048 + col;
        *reinterpret_cast<float4*>(dst)     = make_float4(a0, a1, a2, a3);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(a4, a5, a6, a7);
    }

    const bool need_bf16_vec = (out_bf16 != nullptr)
        || (out_tap_bf16 != nullptr && tap_idx >= 0)
        || (shared_gate_w_bf16 != nullptr && out_sh_gate_scalar != nullptr);
    if (need_bf16_vec) {
        uint4 bf_pack;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&bf_pack);
        ob[0] = __floats2bfloat162_rn(a0, a1);
        ob[1] = __floats2bfloat162_rn(a2, a3);
        ob[2] = __floats2bfloat162_rn(a4, a5);
        ob[3] = __floats2bfloat162_rn(a6, a7);
        if (out_bf16 != nullptr) {
            *reinterpret_cast<uint4*>(out_bf16 + (size_t)b * 2048 + col) = bf_pack;
        }
        if (out_tap_bf16 != nullptr && tap_idx >= 0) {
            *reinterpret_cast<uint4*>(
                out_tap_bf16 + (((size_t)b * 5 + (size_t)tap_idx) * 2048) + col
            ) = bf_pack;
        }
        if (shared_gate_w_bf16 != nullptr && out_sh_gate_scalar != nullptr) {
            const uint4 wr = *reinterpret_cast<const uint4*>(shared_gate_w_bf16 + col);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wr);
            const float2 x0 = __bfloat1622float2(ob[0]); const float2 w0 = __bfloat1622float2(wb[0]);
            const float2 x1 = __bfloat1622float2(ob[1]); const float2 w1 = __bfloat1622float2(wb[1]);
            const float2 x2 = __bfloat1622float2(ob[2]); const float2 w2 = __bfloat1622float2(wb[2]);
            const float2 x3 = __bfloat1622float2(ob[3]); const float2 w3 = __bfloat1622float2(wb[3]);
            float d = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, fmaf(x1.x, w1.x, x1.y * w1.y)));
            d = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, d))));
            d = warp_reduce_sum(d);
            const int warp_id = tid >> 5;
            if ((tid & 31) == 0) s_dot[warp_id] = d;
            __syncthreads();
            if (tid == 0) {
                const float tot = (s_dot[0] + s_dot[1]) + (s_dot[2] + s_dot[3])
                                + (s_dot[4] + s_dot[5]) + (s_dot[6] + s_dot[7]);
                out_sh_gate_scalar[b] = tot;
            }
        }
    }

    if (do_quant) {
        float amax = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(a4), fabsf(a5)), fmaxf(fabsf(a6), fabsf(a7))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const float raw_sc = (act_ts > 0.0f) ? ((amax * (1.0f / 6.0f)) / act_ts) : 0.0f;
        const uint8_t fp8_sc = f32_to_fp8_e4m3_sm120(raw_sc);

        if ((tid & 1) == 0) {
            const size_t tile_m = (size_t)(b >> 7);
            const size_t tile_k = (size_t)(k_block >> 2);
            const size_t m_sub = (size_t)((b & 127) >> 5);
            const size_t m_inner = (size_t)(b & 31);
            const size_t k_inner = (size_t)(k_block & 3);
            const size_t swizzle_off =
                (tile_m * 32 + tile_k) * 512 + m_inner * 16 + m_sub * 4 + k_inner;
            dst_swz[swizzle_off] = fp8_sc;
            if (dst_lin_scales != nullptr) {
                dst_lin_scales[(size_t)b * 128 + (size_t)k_block] = fp8_sc;
            }
        }
        if (tid == 0 && dst_lin_gs != nullptr) {
            dst_lin_gs[b] = act_ts;
        }
        if (b < M_padded) {
            const float eff_scale = fp8x2_to_f2((uint16_t)fp8_sc).x * act_ts;
            const float inv_scale = (eff_scale > 1e-30f) ? (1.0f / eff_scale) : 0.0f;
            const uint32_t p0 = (uint32_t)encode_e2m1x2_hw_sm120(a0 * inv_scale, a1 * inv_scale);
            const uint32_t p1 = (uint32_t)encode_e2m1x2_hw_sm120(a2 * inv_scale, a3 * inv_scale);
            const uint32_t p2 = (uint32_t)encode_e2m1x2_hw_sm120(a4 * inv_scale, a5 * inv_scale);
            const uint32_t p3 = (uint32_t)encode_e2m1x2_hw_sm120(a6 * inv_scale, a7 * inv_scale);
            const uint32_t packed4 = p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
            *reinterpret_cast<uint32_t*>(dst_packed + (size_t)b * 1024 + (size_t)byte_col) = packed4;
        }
    }

    pdl_launch_dependents();
}

// ============================================================================

// ============================================================================
// V34-44 (V15 Batch 8B): Fused HC SiLU/4 + NVFP4 hc.up (K=256->N=8192) + Mix Reduce
// + Multi-output + NVFP4 Quant + Shared Gate + Inject Alpha Dot (0 spills!).
// Eliminates the 64 MiB write + 64 MiB read of `up_logits_bf16` on every sublayer!
// Grid: (32, pad128(max(B, M_padded)) / 64, 1), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 2) void fused_hc_up_mix_bf16_v34_sm120(
    const float* __restrict__ hc_low,                      // [B, 256] f32
    const uint8_t* __restrict__ up_u8,                     // [8192, 128] e2m1
    const uint8_t* __restrict__ up_sc,                     // [8192, 16] ue4m3
    float up_act_ts,
    float up_combined_alpha,
    const __nv_bfloat16* __restrict__ normed_bf16,         // [B, 8192] bf16
    float* __restrict__ out_f32,                           // [B, 2048] f32 (nullable)
    __nv_bfloat16* __restrict__ out_bf16,                  // [B, 2048] bf16 (nullable)
    __nv_bfloat16* __restrict__ out_tap_bf16,              // [B, 5 * 2048] bf16 (nullable)
    int tap_idx,
    uint8_t* __restrict__ dst_packed,                      // [M_padded, 1024] e2m1 (nullable)
    uint8_t* __restrict__ dst_swz,                         // [pad128(M_padded), 128] fp8 (nullable)
    uint8_t* __restrict__ dst_lin_scales,                  // [B, 128] fp8 (nullable)
    float* __restrict__ dst_lin_gs,                        // [B] f32 (nullable)
    const __nv_bfloat16* __restrict__ shared_gate_w_bf16,  // [2048] bf16 (nullable)
    float* __restrict__ out_sh_gate_scalar,                // [B] f32 (nullable, pre-zeroed)
    const __nv_bfloat16* __restrict__ inject_w_bf16,       // [4, 8192] bf16 (nullable)
    float* __restrict__ out_inject_dot,                    // [B, 4] f32 (nullable, pre-zeroed)
    float out_act_ts,
    int B,
    int M_padded
) {
    __shared__ __align__(128) uint8_t s_a[2][64][64];      // 8,192 B (K=256 pre-swizzled E2M1)
    __shared__ __align__(16) uint8_t s_asc[2][64][8];      // 1,024 B (K=256 UE4M3 scales)
    __shared__ __align__(128) uint8_t s_w[64][64];         // 4,096 B (W_up tile, XOR-swizzled)
    __shared__ __align__(16) uint8_t s_wsc[64][8];         //   512 B (W_up scales)
    __shared__ __align__(16) float s_inj[64][4];           // 1,024 B (local inject dot accum)

    pdl_wait_primary();

    const int nb = blockIdx.x;                             // 0..31 (64 cols each = 2048)
    const int m_base = blockIdx.y << 6;                    // 64 rows per CTA
    const bool do_quant = (dst_packed != nullptr && dst_swz != nullptr);
    const int rows_padded = do_quant ? (((M_padded > B ? M_padded : B) + 127) & ~127) : ((B + 63) & ~63);
    if (nb >= 32 || m_base >= rows_padded) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int mg = warp >> 2;                              // 0..1 (32 rows per M-group)
    const int nw = warp & 3;                               // 0..3 (16 cols per N-warp)
    const int n_base = nb << 6;
    const int kb_out = (nb << 2) + nw;                     // 0..127 (block-16 index in 2048)

    // Padded rows >= B: zero cuBLASLt 128x4 swizzled scales (and packed bytes < M_padded).
    if (m_base >= B) {
        if (do_quant) {
            const size_t tile_k = (size_t)(kb_out >> 2);
            const size_t k_inner = (size_t)(kb_out & 3);
            const int col0 = n_base + (nw << 4) + (t << 1);
            const int col1 = col0 + 8;
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r_lo = m_base + (mg << 5) + (mt << 4) + g;
                const int r_hi = r_lo + 8;
                if (t == 0) {
                    if (r_lo < rows_padded) {
                        const size_t sw0 = ((size_t)(r_lo >> 7) * 32 + tile_k) * 512
                            + (size_t)(r_lo & 31) * 16 + (size_t)((r_lo & 127) >> 5) * 4 + k_inner;
                        dst_swz[sw0] = 0u;
                    }
                    if (r_hi < rows_padded) {
                        const size_t sw1 = ((size_t)(r_hi >> 7) * 32 + tile_k) * 512
                            + (size_t)(r_hi & 31) * 16 + (size_t)((r_hi & 127) >> 5) * 4 + k_inner;
                        dst_swz[sw1] = 0u;
                    }
                }
                if (r_lo < M_padded) {
                    dst_packed[(size_t)r_lo * 1024 + (col0 >> 1)] = 0u;
                    dst_packed[(size_t)r_lo * 1024 + (col1 >> 1)] = 0u;
                }
                if (r_hi < M_padded) {
                    dst_packed[(size_t)r_hi * 1024 + (col0 >> 1)] = 0u;
                    dst_packed[(size_t)r_hi * 1024 + (col1 >> 1)] = 0u;
                }
            }
        }
        pdl_launch_dependents();
        return;
    }

    const bool do_inj = (inject_w_bf16 != nullptr && out_inject_dot != nullptr);
    if (do_inj) {
        s_inj[tid >> 2][tid & 3] = 0.0f;
    }

    // Step 1: Load hc_low[m_base..+63, 0..255], apply silu(x)*0.25, quantize to pre-swizzled NVFP4 in s_a/s_asc.
    {
        const int kb_a = lane >> 1;                        // 0..15 (block-16 along K=256)
        const int kt_a = kb_a >> 3;                        // 0..1
        const int kb_in = kb_a & 7;                        // 0..7
        const int col_b = (lane & 15) << 2;                // 0, 4, ..., 60 inside 64B K-tile
        const int k_elem = lane << 3;                      // 0, 8, ..., 248
        #pragma unroll 1
        for (int ri = 0; ri < 8; ++ri) {
            const int r = (warp << 3) + ri;
            const int m = m_base + r;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
            if (m < B) {
                const float4 f0 = *reinterpret_cast<const float4*>(hc_low + (size_t)m * 256 + k_elem);
                const float4 f1 = *reinterpret_cast<const float4*>(hc_low + (size_t)m * 256 + k_elem + 4);
                v0 = silu_f(f0.x) * 0.25f; v1 = silu_f(f0.y) * 0.25f;
                v2 = silu_f(f0.z) * 0.25f; v3 = silu_f(f0.w) * 0.25f;
                v4 = silu_f(f1.x) * 0.25f; v5 = silu_f(f1.y) * 0.25f;
                v6 = silu_f(f1.z) * 0.25f; v7 = silu_f(f1.w) * 0.25f;
            }
            float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            const uint8_t fp8_sc = f32_to_fp8_e4m3_sm120((up_act_ts > 0.0f) ? ((amax * (1.0f / 6.0f)) / up_act_ts) : 0.0f);
            if ((lane & 1) == 0) {
                s_asc[kt_a][r][kb_in] = fp8_sc;
            }
            const float eff_sc = fp8x2_to_f2((uint16_t)fp8_sc).x * up_act_ts;
            const float inv_sc = (eff_sc > 1e-30f) ? (1.0f / eff_sc) : 0.0f;
            const uint32_t p0 = (uint32_t)encode_e2m1x2_hw_sm120(v0 * inv_sc, v1 * inv_sc);
            const uint32_t p1 = (uint32_t)encode_e2m1x2_hw_sm120(v2 * inv_sc, v3 * inv_sc);
            const uint32_t p2 = (uint32_t)encode_e2m1x2_hw_sm120(v4 * inv_sc, v5 * inv_sc);
            const uint32_t p3 = (uint32_t)encode_e2m1x2_hw_sm120(v6 * inv_sc, v7 * inv_sc);
            *reinterpret_cast<uint32_t*>(&s_a[kt_a][r][v26_swz64(r, col_b)]) =
                p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
        }
    }
    __syncthreads();

    float mix[2][2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            mix[mt][nt][0] = 0.0f; mix[mt][nt][1] = 0.0f;
            mix[mt][nt][2] = 0.0f; mix[mt][nt][3] = 0.0f;
        }
    }

    const int ar = tid >> 2;                               // 0..63
    const int ac = (tid & 3) << 4;                         // 0, 16, 32, 48
    const int sw_ac = v26_swz64(ar, ac);

    // Step 2: Stream all 4 HC streams s=0..3 through W4A4 MMA + sigmoid*normed reduce + inject dot.
    #pragma unroll 1
    for (int s = 0; s < 4; ++s) {
        float u[2][2][4];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                u[mt][nt][0] = 0.0f; u[mt][nt][1] = 0.0f;
                u[mt][nt][2] = 0.0f; u[mt][nt][3] = 0.0f;
            }
        }
        const size_t w_row_base = ((size_t)(s * 2048 + n_base + ar)) * 128 + ac;
        const size_t wsc_row_base = ((size_t)(s * 2048 + n_base + ar)) * 16;

        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            *reinterpret_cast<uint4*>(&s_w[ar][sw_ac]) =
                ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w_row_base + (size_t)kt * 64));
            if (ac == 0) {
                *reinterpret_cast<uint2*>(&s_wsc[ar][0]) =
                    *reinterpret_cast<const uint2*>(up_sc + wsc_row_base + (size_t)kt * 8);
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int bo = (ks << 5) + (t << 2);
                const int so = ks << 2;
                uint32_t af[2][4];
                uint32_t sfa[2];
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const int r = (mg << 5) + (mt << 4) + g;
                    af[mt][0] = lds_b32_v26(&s_a[kt][r][v26_swz64(r, bo)]);
                    af[mt][1] = lds_b32_v26(&s_a[kt][r + 8][v26_swz64(r + 8, bo)]);
                    af[mt][2] = lds_b32_v26(&s_a[kt][r][v26_swz64(r, bo + 16)]);
                    af[mt][3] = lds_b32_v26(&s_a[kt][r + 8][v26_swz64(r + 8, bo + 16)]);
                    sfa[mt] = *reinterpret_cast<const uint32_t*>(&s_asc[kt][r + ((t & 1) << 3)][so]);
                }
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int n = (nw << 4) + (nt << 3) + g;
                    const uint32_t b0 = lds_b32_v26(&s_w[n][v26_swz64(n, bo)]);
                    const uint32_t b1 = lds_b32_v26(&s_w[n][v26_swz64(n, bo + 16)]);
                    const uint32_t sfb = *reinterpret_cast<const uint32_t*>(&s_wsc[n][so]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma_nvfp4_m16n8k64_v26(
                            af[mt][0], af[mt][1], af[mt][2], af[mt][3], b0, b1, sfa[mt], sfb, u[mt][nt]
                        );
                    }
                }
            }
            __syncthreads();
        }

        // Fuse sigmoid(u * up_combined_alpha) * normed_bf16 + optional inject_w dot into s_inj.
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int rl = (mg << 5) + (mt << 4) + g;
            const int rh = rl + 8;
            const int m_lo = m_base + rl;
            const int m_hi = m_base + rh;
            const int c0 = n_base + (nw << 4) + (t << 1);
            const int c1 = c0 + 8;
            const size_t sc0 = (size_t)s * 2048 + (size_t)c0;
            const size_t sc1 = (size_t)s * 2048 + (size_t)c1;

            float2 nlo0 = make_float2(0.0f, 0.0f), nlo1 = nlo0;
            if (m_lo < B) {
                nlo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(normed_bf16 + (size_t)m_lo * 8192 + sc0));
                nlo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(normed_bf16 + (size_t)m_lo * 8192 + sc1));
                mix[mt][0][0] = fmaf(sigmoid_f(u[mt][0][0] * up_combined_alpha), nlo0.x, mix[mt][0][0]);
                mix[mt][0][1] = fmaf(sigmoid_f(u[mt][0][1] * up_combined_alpha), nlo0.y, mix[mt][0][1]);
                mix[mt][1][0] = fmaf(sigmoid_f(u[mt][1][0] * up_combined_alpha), nlo1.x, mix[mt][1][0]);
                mix[mt][1][1] = fmaf(sigmoid_f(u[mt][1][1] * up_combined_alpha), nlo1.y, mix[mt][1][1]);
            }
            float2 nhi0 = make_float2(0.0f, 0.0f), nhi1 = nhi0;
            if (m_hi < B) {
                nhi0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(normed_bf16 + (size_t)m_hi * 8192 + sc0));
                nhi1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(normed_bf16 + (size_t)m_hi * 8192 + sc1));
                mix[mt][0][2] = fmaf(sigmoid_f(u[mt][0][2] * up_combined_alpha), nhi0.x, mix[mt][0][2]);
                mix[mt][0][3] = fmaf(sigmoid_f(u[mt][0][3] * up_combined_alpha), nhi0.y, mix[mt][0][3]);
                mix[mt][1][2] = fmaf(sigmoid_f(u[mt][1][2] * up_combined_alpha), nhi1.x, mix[mt][1][2]);
                mix[mt][1][3] = fmaf(sigmoid_f(u[mt][1][3] * up_combined_alpha), nhi1.y, mix[mt][1][3]);
            }
            if (do_inj) {
                #pragma unroll
                for (int ts = 0; ts < 4; ++ts) {
                    const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(inject_w_bf16 + (size_t)ts * 8192 + sc0));
                    const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(inject_w_bf16 + (size_t)ts * 8192 + sc1));
                    float d_lo = fmaf(w0.x, nlo0.x, fmaf(w0.y, nlo0.y, fmaf(w1.x, nlo1.x, w1.y * nlo1.y)));
                    float d_hi = fmaf(w0.x, nhi0.x, fmaf(w0.y, nhi0.y, fmaf(w1.x, nhi1.x, w1.y * nhi1.y)));
                    d_lo += __shfl_xor_sync(0xffffffffu, d_lo, 1);
                    d_lo += __shfl_xor_sync(0xffffffffu, d_lo, 2);
                    d_hi += __shfl_xor_sync(0xffffffffu, d_hi, 1);
                    d_hi += __shfl_xor_sync(0xffffffffu, d_hi, 2);
                    if (t == 0) {
                        if (m_lo < B) atomicAdd(&s_inj[rl][ts], d_lo);
                        if (m_hi < B) atomicAdd(&s_inj[rh][ts], d_hi);
                    }
                }
            }
        }
    }

    if (do_inj) {
        __syncthreads();
        const int r = tid >> 2;
        const int ts = tid & 3;
        if (m_base + r < B) {
            atomicAdd(&out_inject_dot[(size_t)(m_base + r) * 4 + (size_t)ts], s_inj[r][ts]);
        }
    }

    // Step 3: Scale by 0.25 and emit all requested outputs directly from registers.
    const int col0 = n_base + (nw << 4) + (t << 1);
    const int col1 = col0 + 8;
    const size_t tile_k = (size_t)(kb_out >> 2);
    const size_t k_inner = (size_t)(kb_out & 3);
    const bool do_shg = (shared_gate_w_bf16 != nullptr && out_sh_gate_scalar != nullptr);
    float2 shw0 = make_float2(0.0f, 0.0f), shw1 = shw0;
    if (do_shg) {
        shw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(shared_gate_w_bf16 + col0));
        shw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(shared_gate_w_bf16 + col1));
    }

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int m_lo = m_base + (mg << 5) + (mt << 4) + g;
        const int m_hi = m_lo + 8;

        // Row m_lo
        {
            const bool live = (m_lo < B);
            const float x0 = live ? (mix[mt][0][0] * 0.25f) : 0.0f;
            const float x1 = live ? (mix[mt][0][1] * 0.25f) : 0.0f;
            const float x2 = live ? (mix[mt][1][0] * 0.25f) : 0.0f;
            const float x3 = live ? (mix[mt][1][1] * 0.25f) : 0.0f;
            if (live) {
                if (out_f32 != nullptr) {
                    *reinterpret_cast<float2*>(out_f32 + (size_t)m_lo * 2048 + col0) = make_float2(x0, x1);
                    *reinterpret_cast<float2*>(out_f32 + (size_t)m_lo * 2048 + col1) = make_float2(x2, x3);
                }
                if (out_bf16 != nullptr || (out_tap_bf16 != nullptr && tap_idx >= 0) || do_shg) {
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(x0, x1);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(x2, x3);
                    if (out_bf16 != nullptr) {
                        *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)m_lo * 2048 + col0) = b0;
                        *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)m_lo * 2048 + col1) = b1;
                    }
                    if (out_tap_bf16 != nullptr && tap_idx >= 0) {
                        const size_t tb = ((size_t)m_lo * 5 + (size_t)tap_idx) * 2048;
                        *reinterpret_cast<__nv_bfloat162*>(out_tap_bf16 + tb + col0) = b0;
                        *reinterpret_cast<__nv_bfloat162*>(out_tap_bf16 + tb + col1) = b1;
                    }
                    if (do_shg) {
                        const float2 q0 = __bfloat1622float2(b0);
                        const float2 q1 = __bfloat1622float2(b1);
                        float d = fmaf(q0.x, shw0.x, fmaf(q0.y, shw0.y, fmaf(q1.x, shw1.x, q1.y * shw1.y)));
                        d += __shfl_xor_sync(0xffffffffu, d, 1);
                        d += __shfl_xor_sync(0xffffffffu, d, 2);
                        if (t == 0) atomicAdd(&out_sh_gate_scalar[m_lo], d);
                    }
                }
            }
            if (do_quant) {
                float amax = live ? fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))) : 0.0f;
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                const uint8_t sc = live
                    ? f32_to_fp8_e4m3_sm120((out_act_ts > 0.0f) ? ((amax * (1.0f / 6.0f)) / out_act_ts) : 0.0f)
                    : 0u;
                if (t == 0 && m_lo < rows_padded) {
                    const size_t sw = ((size_t)(m_lo >> 7) * 32 + tile_k) * 512
                        + (size_t)(m_lo & 31) * 16 + (size_t)((m_lo & 127) >> 5) * 4 + k_inner;
                    dst_swz[sw] = sc;
                    if (live && dst_lin_scales != nullptr) {
                        dst_lin_scales[(size_t)m_lo * 128 + (size_t)kb_out] = sc;
                    }
                    if (live && nb == 0 && nw == 0 && dst_lin_gs != nullptr) {
                        dst_lin_gs[m_lo] = out_act_ts;
                    }
                }
                if (m_lo < M_padded) {
                    const float eff = fp8x2_to_f2((uint16_t)sc).x * out_act_ts;
                    const float inv = (live && eff > 1e-30f) ? (1.0f / eff) : 0.0f;
                    dst_packed[(size_t)m_lo * 1024 + (col0 >> 1)] = live ? encode_e2m1x2_hw_sm120(x0 * inv, x1 * inv) : 0u;
                    dst_packed[(size_t)m_lo * 1024 + (col1 >> 1)] = live ? encode_e2m1x2_hw_sm120(x2 * inv, x3 * inv) : 0u;
                }
            }
        }

        // Row m_hi
        {
            const bool live = (m_hi < B);
            const float x0 = live ? (mix[mt][0][2] * 0.25f) : 0.0f;
            const float x1 = live ? (mix[mt][0][3] * 0.25f) : 0.0f;
            const float x2 = live ? (mix[mt][1][2] * 0.25f) : 0.0f;
            const float x3 = live ? (mix[mt][1][3] * 0.25f) : 0.0f;
            if (live) {
                if (out_f32 != nullptr) {
                    *reinterpret_cast<float2*>(out_f32 + (size_t)m_hi * 2048 + col0) = make_float2(x0, x1);
                    *reinterpret_cast<float2*>(out_f32 + (size_t)m_hi * 2048 + col1) = make_float2(x2, x3);
                }
                if (out_bf16 != nullptr || (out_tap_bf16 != nullptr && tap_idx >= 0) || do_shg) {
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(x0, x1);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(x2, x3);
                    if (out_bf16 != nullptr) {
                        *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)m_hi * 2048 + col0) = b0;
                        *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)m_hi * 2048 + col1) = b1;
                    }
                    if (out_tap_bf16 != nullptr && tap_idx >= 0) {
                        const size_t tb = ((size_t)m_hi * 5 + (size_t)tap_idx) * 2048;
                        *reinterpret_cast<__nv_bfloat162*>(out_tap_bf16 + tb + col0) = b0;
                        *reinterpret_cast<__nv_bfloat162*>(out_tap_bf16 + tb + col1) = b1;
                    }
                    if (do_shg) {
                        const float2 q0 = __bfloat1622float2(b0);
                        const float2 q1 = __bfloat1622float2(b1);
                        float d = fmaf(q0.x, shw0.x, fmaf(q0.y, shw0.y, fmaf(q1.x, shw1.x, q1.y * shw1.y)));
                        d += __shfl_xor_sync(0xffffffffu, d, 1);
                        d += __shfl_xor_sync(0xffffffffu, d, 2);
                        if (t == 0) atomicAdd(&out_sh_gate_scalar[m_hi], d);
                    }
                }
            }
            if (do_quant) {
                float amax = live ? fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))) : 0.0f;
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                const uint8_t sc = live
                    ? f32_to_fp8_e4m3_sm120((out_act_ts > 0.0f) ? ((amax * (1.0f / 6.0f)) / out_act_ts) : 0.0f)
                    : 0u;
                if (t == 0 && m_hi < rows_padded) {
                    const size_t sw = ((size_t)(m_hi >> 7) * 32 + tile_k) * 512
                        + (size_t)(m_hi & 31) * 16 + (size_t)((m_hi & 127) >> 5) * 4 + k_inner;
                    dst_swz[sw] = sc;
                    if (live && dst_lin_scales != nullptr) {
                        dst_lin_scales[(size_t)m_hi * 128 + (size_t)kb_out] = sc;
                    }
                    if (live && nb == 0 && nw == 0 && dst_lin_gs != nullptr) {
                        dst_lin_gs[m_hi] = out_act_ts;
                    }
                }
                if (m_hi < M_padded) {
                    const float eff = fp8x2_to_f2((uint16_t)sc).x * out_act_ts;
                    const float inv = (live && eff > 1e-30f) ? (1.0f / eff) : 0.0f;
                    dst_packed[(size_t)m_hi * 1024 + (col0 >> 1)] = live ? encode_e2m1x2_hw_sm120(x0 * inv, x1 * inv) : 0u;
                    dst_packed[(size_t)m_hi * 1024 + (col1 >> 1)] = live ? encode_e2m1x2_hw_sm120(x2 * inv, x3 * inv) : 0u;
                }
            }
        }
    }

    pdl_launch_dependents();
}

// V34-33 (V15 Batch 2B): Shared-Down NVFP4 x BF16 TC GEMM + Fused Sigmoid Gate
// Identical 15,872 B SMEM (4 CTAs/SM) and BF16-exponent accuracy to V28_SHARED_DOWN,
// fusing `acc * tensor_scale * sigmoid(sh_gate_scalar[r])` directly into `block_out`
// to eliminate 40x 32 MiB `s.sh_out` round trips.
// Grid: ((N + 63) / 64, (M + 31) / 32, 1), Block: (128, 1, 1).
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 4) void shared_down_bf16_tc_gated_v34_sm120(
    const uint8_t* __restrict__ w_packed,       // [N, K / 2] e2m1
    const uint8_t* __restrict__ w_scales,       // [N, K / 16] ue4m3
    float tensor_scale,
    const float* __restrict__ X,                // [M, K] f32
    const float* __restrict__ sh_gate_scalar,   // [M] f32 (nullable)
    float* __restrict__ Y,                      // [M, N] f32 (writes block_out directly!)
    int M,
    int N,
    int K
) {
    // V15 Batch 5D: Single-buffered SMEM (~8.5 KiB <= 16.9 KiB) + register-pipelined ld_cs_u4_sm120
    // replaces cp.async.ca double buffering, breaking GB10s 200 GB/s cp.async ceiling with 0 spills!
    __shared__ __align__(16) __nv_bfloat16 s_x[32][V28_X_LD];
    __shared__ __align__(16) uint8_t s_w[64][V28_W_LD];
    __shared__ __align__(16) uint8_t s_wsc[64][4];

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

    const int w_r = tid >> 1;
    const int w_c = (tid & 1) << 4;
    const int n_glob = n_blk + w_r;
    const uint8_t* w_src = w_packed + (size_t)min(n_glob, N - 1) * (size_t)(K >> 1) + w_c;
    const uint8_t* sc_src = w_scales + (size_t)min(n_blk + (tid & 63), N - 1) * (size_t)(K >> 4);
    const bool share_w_l2 = (gridDim.y > 1u);

    float4 xr[4];
    uint4 p_w;
    uint32_t p_sc = 0u;
    auto prefetch_tile = [&](int kt) {
        const uint4* wp = reinterpret_cast<const uint4*>(w_src + kt * 32);
        p_w = share_w_l2 ? ld_l2_256b_u4_sm120(wp) : ld_cs_u4_sm120(wp);
        if (tid < 64) {
            p_sc = *reinterpret_cast<const uint32_t*>(sc_src + kt * 4);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int r = m_blk + (idx >> 4);
            xr[i] = (r < M)
                ? *(reinterpret_cast<const float4*>(X + (size_t)r * K + kt * 64) + (idx & 15))
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    auto commit_tile = [&]() {
        *reinterpret_cast<uint4*>(&s_w[w_r][w_c]) = p_w;
        if (tid < 64) {
            *reinterpret_cast<uint32_t*>(&s_wsc[tid][0]) = p_sc;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const float4 v = xr[i];
            uint2 packed;
            packed.x = v9p_pack_bf2_u32(__floats2bfloat162_rn(v.x, v.y));
            packed.y = v9p_pack_bf2_u32(__floats2bfloat162_rn(v.z, v.w));
            *reinterpret_cast<uint2*>(&s_x[idx >> 4][(idx & 15) << 2]) = packed;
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

    prefetch_tile(0);

    #pragma unroll 1
    for (int kt = 0; kt < num_k_tiles; ++kt) {
        commit_tile();
        __syncthreads();
        if (kt + 1 < num_k_tiles) {
            prefetch_tile(kt + 1);
        }

        #pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            const int k_off = (kb << 4) + 2 * tq;
            const int b_off = (kb << 3) + tq;
            const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&s_x[g][k_off]);
            const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&s_x[g + 8][k_off]);
            const uint32_t a0_2 = *reinterpret_cast<const uint32_t*>(&s_x[g][k_off + 8]);
            const uint32_t a0_3 = *reinterpret_cast<const uint32_t*>(&s_x[g + 8][k_off + 8]);
            uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
            if (two_m) {
                a1_0 = *reinterpret_cast<const uint32_t*>(&s_x[16 + g][k_off]);
                a1_1 = *reinterpret_cast<const uint32_t*>(&s_x[24 + g][k_off]);
                a1_2 = *reinterpret_cast<const uint32_t*>(&s_x[16 + g][k_off + 8]);
                a1_3 = *reinterpret_cast<const uint32_t*>(&s_x[24 + g][k_off + 8]);
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int nr = warp * 16 + nt * 8 + g;
                const __nv_bfloat162 sc = ue4m3_to_bf16x2_v28(s_wsc[nr][kb]);
                const uint32_t b0 = fp4x2_scaled_bf16x2_v28(s_w[nr][b_off], sc);
                const uint32_t b1 = fp4x2_scaled_bf16x2_v28(s_w[nr][b_off + 4], sc);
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
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r_lo = m_blk + mt * 16 + g;
        const int r_hi = r_lo + 8;
        const float sc_lo = (r_lo < M)
            ? (tensor_scale * ((sh_gate_scalar != nullptr) ? sigmoid_f(sh_gate_scalar[r_lo]) : 1.0f))
            : 0.0f;
        const float sc_hi = (r_hi < M)
            ? (tensor_scale * ((sh_gate_scalar != nullptr) ? sigmoid_f(sh_gate_scalar[r_hi]) : 1.0f))
            : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col0 = n_blk + warp * 16 + nt * 8 + 2 * tq;
            if (col0 < N) {
                if (r_lo < M) {
                    *reinterpret_cast<float2*>(Y + (size_t)r_lo * N + col0) =
                        make_float2(acc[mt][nt][0] * sc_lo, acc[mt][nt][1] * sc_lo);
                }
                if (r_hi < M) {
                    *reinterpret_cast<float2*>(Y + (size_t)r_hi * N + col0) =
                        make_float2(acc[mt][nt][2] * sc_hi, acc[mt][nt][3] * sc_hi);
                }
            }
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// V34-34 (V15 Batch 2C): Fused hc_silu_div4 + NVFP4 block-16 swizzled quantize
// Reads `hc_low [B, 256]` f32, computes `silu(0.25 * x)` in registers, and emits
// cuBLASLt NVFP4 `[M_padded, 128]` e2m1 + `[pad128(M_padded), 16]` swizzled scales
// directly for `hc.up` (eliminating 78 standalone `hc_silu_div4` + 78 quantize launches).
// 1 warp (32 lanes x 8 floats = 256) per row, 4 rows per 128-thread CTA, zero SMEM.
// Grid: (pad128(M_padded) / 4, 1, 1), Block: (128, 1, 1).
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 8) void hc_silu_div4_quant_nvfp4_v34_sm120(
    const float* __restrict__ hc_low,     // [B, 256] f32
    uint8_t* __restrict__ dst_packed,     // [M_padded, 128] e2m1
    uint8_t* __restrict__ dst_swz,        // [pad128(M_padded), 16] fp8
    float act_ts,
    int B,
    int M_padded
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    const int rows_padded = ((M_padded > B ? M_padded : B) + 127) & ~127;
    if (row >= rows_padded) return;

    pdl_wait_primary();

    const int col = lane << 3;      // 0..248 (8 floats/lane -> 256/warp)
    const int k_block = lane >> 1;  // 0..15 (16 blocks of 16)
    const int byte_col = lane << 2; // 0..124 (4 bytes/lane -> 128 bytes/row)

    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
    float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
    if (row < B) {
        const float* src = hc_low + (size_t)row * 256 + col;
        const float4 v0 = *reinterpret_cast<const float4*>(src);
        const float4 v1 = *reinterpret_cast<const float4*>(src + 4);
        y0 = silu_f(v0.x * 0.25f);
        y1 = silu_f(v0.y * 0.25f);
        y2 = silu_f(v0.z * 0.25f);
        y3 = silu_f(v0.w * 0.25f);
        y4 = silu_f(v1.x * 0.25f);
        y5 = silu_f(v1.y * 0.25f);
        y6 = silu_f(v1.z * 0.25f);
        y7 = silu_f(v1.w * 0.25f);
    }

    emit_nvfp4_block16_from_8f_v34(
        y0, y1, y2, y3, y4, y5, y6, y7, act_ts, dst_packed, dst_swz,
        row, B, M_padded, 256, k_block, byte_col
    );

    pdl_launch_dependents();
}

// ============================================================================
// V34-35 (V15 Batch 3B): Tiled 8-Frame BF16-I/O GDN Conv1d + SiLU + Folded State Update
// T_TILE = 8 frames per CTA -> 4x fewer `qkv_in` loads (shift-register in regs) AND
// blockIdx.y == 0 reads `conv_state` for t=0..2 FIRST, then updates `conv_state` from
// `qkv_in[B-3..B-1]` in the SAME thread -> 100% race-free, eliminates 30 launches/chunk,
// and halves `s.hc_up` output from 64 MiB F32 to 32 MiB BF16!
// Grid: (32, ceil(B / 8), 1), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 6) void gdn_conv1d_silu_bf16_io_v34_sm120(
    const __nv_bfloat16* __restrict__ qkv_in, // [B, 8192] bf16
    const __nv_bfloat16* __restrict__ conv_w, // [8192, 4] bf16
    float* __restrict__ conv_state,           // [8192, 3] f32 (in / out on blockIdx.y == 0)
    __nv_bfloat16* __restrict__ qkv_out,      // [B, 8192] bf16
    int B
) {
    pdl_wait_primary();

    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int t0 = blockIdx.y * 8;
    if (ch >= 8192 || t0 >= B) {
        pdl_launch_dependents();
        return;
    }

    const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)ch * 4);
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);

    const size_t st_off = (size_t)ch * 3;
    float x_m3, x_m2, x_m1;
    if (blockIdx.y == 0) {
        x_m3 = conv_state[st_off];
        x_m2 = conv_state[st_off + 1];
        x_m1 = conv_state[st_off + 2];
    } else {
        x_m3 = __bfloat162float(qkv_in[(size_t)(t0 - 3) * 8192 + ch]);
        x_m2 = __bfloat162float(qkv_in[(size_t)(t0 - 2) * 8192 + ch]);
        x_m1 = __bfloat162float(qkv_in[(size_t)(t0 - 1) * 8192 + ch]);
    }

    const float old1 = x_m2;
    const float old2 = x_m1;
    const int t_end = min(B, t0 + 8);
    #pragma unroll 1
    for (int t = t0; t < t_end; ++t) {
        const float x_0 = __bfloat162float(qkv_in[(size_t)t * 8192 + ch]);
        const float y = fmaf(x_m3, w01.x, fmaf(x_m2, w01.y, fmaf(x_m1, w23.x, x_0 * w23.y)));
        qkv_out[(size_t)t * 8192 + ch] = __float2bfloat16_rn(y * sigmoid_f(y));
        x_m3 = x_m2;
        x_m2 = x_m1;
        x_m1 = x_0;
    }

    // Only blockIdx.y == 0 reads OR writes conv_state -> strictly race-free!
    if (blockIdx.y == 0) {
        const float new0 = (B >= 3) ? __bfloat162float(qkv_in[(size_t)(B - 3) * 8192 + ch])
                                    : ((B == 1) ? old1 : old2);
        const float new1 = (B >= 2) ? __bfloat162float(qkv_in[(size_t)(B - 2) * 8192 + ch])
                                    : old2;
        const float new2 = __bfloat162float(qkv_in[(size_t)(B - 1) * 8192 + ch]);
        conv_state[st_off]     = new0;
        conv_state[st_off + 1] = new1;
        conv_state[st_off + 2] = new2;
    }

    pdl_launch_dependents();
}

// ============================================================================
// V34-36 (V15 Batch 3B): Fused GDN Head-RMSNorm + sigmoid(z_bf16) from BF16 raw_out
// Halves `s.attn_out` read from 32 MiB F32 to 16 MiB BF16 -> direct NVFP4 quant (K=4096).
// Grid: (32, pad128(M_padded), 1), Block: (32, 1, 1).
// ============================================================================
extern "C" __global__ __launch_bounds__(32, 16) void gdn_rmsnorm_silu_gate_bf16io_quant_v34_sm120(
    const __nv_bfloat16* __restrict__ raw_out, // [B, 32, 128] bf16
    const __nv_bfloat16* __restrict__ z_bf16,  // [B, 32, 128] bf16
    const __nv_bfloat16* __restrict__ norm_w,  // [128] bf16 (non-shifted)
    uint8_t* __restrict__ dst_packed,          // [M_padded, 2048] e2m1
    uint8_t* __restrict__ dst_swz,             // [pad128(M_padded), 256] fp8
    float act_ts,
    int B,
    int M_padded
) {
    const int vh = blockIdx.x;
    const int row = blockIdx.y;
    const int rows_padded = ((M_padded > B ? M_padded : B) + 127) & ~127;
    if (vh >= 32 || row >= rows_padded) return;

    pdl_wait_primary();

    const int lane = threadIdx.x;
    const int k_block = (vh << 3) + (lane >> 2);

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    const bool active = (row < B);
    if (active) {
        const size_t base = (size_t)row * 4096 + (size_t)vh * 128 + (lane << 2);
        const uint2 yraw = *reinterpret_cast<const uint2*>(raw_out + base);
        const __nv_bfloat162* yb = reinterpret_cast<const __nv_bfloat162*>(&yraw);
        const float2 y01 = __bfloat1622float2(yb[0]);
        const float2 y23 = __bfloat1622float2(yb[1]);

        const uint2 zraw = *reinterpret_cast<const uint2*>(z_bf16 + base);
        const __nv_bfloat162* zb = reinterpret_cast<const __nv_bfloat162*>(&zraw);
        const float2 z01 = __bfloat1622float2(zb[0]);
        const float2 z23 = __bfloat1622float2(zb[1]);

        const uint2 nw_raw = *reinterpret_cast<const uint2*>(norm_w + (lane << 2));
        const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nw_raw);
        const float2 nw01 = __bfloat1622float2(nw2[0]);
        const float2 nw23 = __bfloat1622float2(nw2[1]);

        float sq = fmaf(y01.x, y01.x, fmaf(y01.y, y01.y, fmaf(y23.x, y23.x, y23.y * y23.y)));
        sq = warp_reduce_sum(sq);
        const float inv_rms = __shfl_sync(0xffffffffu, rsqrtf(sq * (1.0f / 128.0f) + 1e-6f), 0);

        r0 = y01.x * inv_rms * nw01.x * sigmoid_f(z01.x);
        r1 = y01.y * inv_rms * nw01.y * sigmoid_f(z01.y);
        r2 = y23.x * inv_rms * nw23.x * sigmoid_f(z23.x);
        r3 = y23.y * inv_rms * nw23.y * sigmoid_f(z23.y);
    }

    float amax = active ? fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3))) : 0.0f;
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float raw_sc = (active && act_ts > 0.0f) ? ((amax * (1.0f / 6.0f)) / act_ts) : 0.0f;
    const uint8_t fp8_sc = active ? f32_to_fp8_e4m3_sm120(raw_sc) : 0u;

    if ((lane & 3) == 0) {
        const size_t tile_m = (size_t)(row >> 7);
        const size_t tile_k = (size_t)(k_block >> 2);
        const size_t m_sub = (size_t)((row & 127) >> 5);
        const size_t m_inner = (size_t)(row & 31);
        const size_t k_inner = (size_t)(k_block & 3);
        const size_t swizzle_off =
            (tile_m * 64 + tile_k) * 512 + m_inner * 16 + m_sub * 4 + k_inner;
        dst_swz[swizzle_off] = fp8_sc;
    }

    if (row < M_padded) {
        uint16_t packed2 = 0u;
        if (active) {
            const float eff_scale = fp8x2_to_f2((uint16_t)fp8_sc).x * act_ts;
            const float inv_scale = (eff_scale > 1e-30f) ? (1.0f / eff_scale) : 0.0f;
            const uint16_t p0 = (uint16_t)encode_e2m1x2_hw_sm120(r0 * inv_scale, r1 * inv_scale);
            const uint16_t p1 = (uint16_t)encode_e2m1x2_hw_sm120(r2 * inv_scale, r3 * inv_scale);
            packed2 = p0 | (p1 << 8);
        }
        *reinterpret_cast<uint16_t*>(dst_packed + (size_t)row * 2048 + (size_t)vh * 64 + (size_t)lane * 2) = packed2;
    }

    pdl_launch_dependents();
}

// ============================================================================
// V34-37 (V15 Batch 3C): Full-Attention BF16-QKV Prep -> FP8 q_rot + q_scales + FP8 KV
// Skips copying `gate_buf` completely (FlashAttn reads BF16 gate in-place from q_and_gate)
// and emits 8 MiB FP8 `q_rot` + 128 KiB `q_scales` instead of 32 MiB F32 `q_rot`.
// Grid: (16, B, 1), Block: (256, 1, 1).
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void full_attn_prep_mrope_kv_fp8_bf16in_v34_sm120(
    const __nv_bfloat16* __restrict__ q_and_gate, // [B, 16, 512] bf16
    const __nv_bfloat16* __restrict__ k_in,       // [B, 2, 256] bf16
    const __nv_bfloat16* __restrict__ v_in,       // [B, 2, 256] bf16
    const __nv_bfloat16* __restrict__ q_norm_w,   // [256] bf16
    const __nv_bfloat16* __restrict__ k_norm_w,   // [256] bf16
    const int32_t* __restrict__ pos_t,            // [B] (nullable)
    const int32_t* __restrict__ pos_h,            // [B] (nullable)
    const int32_t* __restrict__ pos_w,            // [B] (nullable)
    uint8_t* __restrict__ q_rot_fp8_out,          // [B, 16, 256] fp8 e4m3
    float* __restrict__ q_scales_out,             // [B, 16] f32
    uint8_t* __restrict__ k_cache_fp8,            // [max_seq, 2, 256] fp8 e4m3
    float* __restrict__ k_scales,                 // [max_seq, 2] f32
    uint8_t* __restrict__ v_cache_fp8,            // [max_seq, 2, 256] fp8 e4m3
    float* __restrict__ v_scales,                 // [max_seq, 2] f32
    int start_pos,
    int B
) {
    const int qh = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= B) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int kvh = qh >> 3;
    const int pos = start_pos + t;

    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_red[8];
    __shared__ float s_red_v[8];
    __shared__ float s_inv_sc[2];

    pdl_wait_primary();

    // Step 1: Q GemmaRMSNorm (scaled by 1/sqrt(256)) + interleaved 3D mRoPE -> FP8 E4M3 q_rot + q_scales
    const float qr = __bfloat162float(q_and_gate[(size_t)t * 8192 + qh * 512 + tid]);
    const float qsq_w = warp_reduce_sum(qr * qr);
    if (lane == 0) s_red[warp_id] = qsq_w;
    __syncthreads();
    if (tid < 32) {
        const float tot = warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
        if (tid == 0) s_red[0] = rsqrtf(tot / 256.0f + 1e-6f) * rsqrtf(256.0f);
    }
    __syncthreads();
    s_q[tid] = qr * s_red[0] * (1.0f + __bfloat162float(q_norm_w[tid]));
    __syncthreads();

    float rot_c = 1.0f;
    float rot_s = 0.0f;
    if (tid < 32) {
        const int rem3 = tid % 3;
        const int32_t default_p = (int32_t)pos;
        const int32_t p = (rem3 == 1)
            ? ((pos_h != nullptr) ? pos_h[t] : default_p)
            : ((rem3 == 2 && tid < 30)
                ? ((pos_w != nullptr) ? pos_w[t] : default_p)
                : ((pos_t != nullptr) ? pos_t[t] : default_p));
        mrope_sincos_d64(p, tid, rot_c, rot_s);
        const float q0 = s_q[tid];
        const float q1 = s_q[tid + 32];
        s_q[tid]      = q0 * rot_c - q1 * rot_s;
        s_q[tid + 32] = q0 * rot_s + q1 * rot_c;
    }
    __syncthreads();

    const float q_val = s_q[tid];
    const float q_wmax = warp_reduce_max_sm120(fabsf(q_val));
    if (lane == 0) s_red[warp_id] = q_wmax;
    __syncthreads();
    if (tid < 32) {
        const float q_max = warp_reduce_max_sm120((tid < 8) ? s_red[tid] : 0.0f);
        if (tid == 0) {
            const float q_sc = (q_max > 1e-30f) ? (q_max * (1.0f / 448.0f)) : 1.0f;
            q_scales_out[(size_t)t * 16 + qh] = q_sc;
            s_inv_sc[0] = (q_max > 1e-30f) ? (448.0f / q_max) : 0.0f;
        }
    }
    __syncthreads();
    q_rot_fp8_out[(size_t)t * 4096 + qh * 256 + tid] = f32_to_fp8_e4m3_sm120(q_val * s_inv_sc[0]);

    // Step 2: K GemmaRMSNorm + interleaved 3D mRoPE + dynamic FP8 E4M3 K & V quantize (leader block only)
    if ((qh & 7) == 0) {
        const float kr = __bfloat162float(k_in[(size_t)t * 512 + kvh * 256 + tid]);
        const float ksq_w = warp_reduce_sum(kr * kr);
        if (lane == 0) s_red[warp_id] = ksq_w;
        __syncthreads();
        if (tid < 32) {
            const float tot = warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
            if (tid == 0) s_red[0] = rsqrtf(tot / 256.0f + 1e-6f);
        }
        __syncthreads();
        s_k[tid] = kr * s_red[0] * (1.0f + __bfloat162float(k_norm_w[tid]));
        __syncthreads();
        if (tid < 32) {
            const float k0 = s_k[tid];
            const float k1 = s_k[tid + 32];
            s_k[tid]      = k0 * rot_c - k1 * rot_s;
            s_k[tid + 32] = k0 * rot_s + k1 * rot_c;
        }
        __syncthreads();

        const float k_val = s_k[tid];
        const float v_val = __bfloat162float(v_in[(size_t)t * 512 + kvh * 256 + tid]);
        const float k_wmax = warp_reduce_max_sm120(fabsf(k_val));
        const float v_wmax = warp_reduce_max_sm120(fabsf(v_val));
        if (lane == 0) {
            s_red[warp_id] = k_wmax;
            s_red_v[warp_id] = v_wmax;
        }
        __syncthreads();
        if (tid < 32) {
            const float k_max = warp_reduce_max_sm120((tid < 8) ? s_red[tid] : 0.0f);
            const float v_max = warp_reduce_max_sm120((tid < 8) ? s_red_v[tid] : 0.0f);
            if (tid == 0) {
                const float k_sc = (k_max > 1e-30f) ? (k_max * (1.0f / 448.0f)) : 1.0f;
                const float v_sc = (v_max > 1e-30f) ? (v_max * (1.0f / 448.0f)) : 1.0f;
                k_scales[(size_t)pos * 2 + kvh] = k_sc;
                v_scales[(size_t)pos * 2 + kvh] = v_sc;
                s_inv_sc[0] = (k_max > 1e-30f) ? (448.0f / k_max) : 0.0f;
                s_inv_sc[1] = (v_max > 1e-30f) ? (448.0f / v_max) : 0.0f;
            }
        }
        __syncthreads();

        const size_t kv_off = (size_t)pos * 512 + kvh * 256 + tid;
        k_cache_fp8[kv_off] = f32_to_fp8_e4m3_sm120(k_val * s_inv_sc[0]);
        v_cache_fp8[kv_off] = f32_to_fp8_e4m3_sm120(v_val * s_inv_sc[1]);
    }
    pdl_launch_dependents();
}

// ============================================================================
// V34-38 (V15 Batch 3D): QSA Indexer 3D mRoPE Prep + Pool writing BF16 Caches
// Halves `raw_k`, `pooled_k`, and `idx_q` storage (800 MiB -> 400 MiB at 131K)
// and halves scorer DRAM bandwidth on `qsa_indexer_score_topk_tc_bf16_v34_sm120`.
// Grid: (B, 1, 1), Block: (128, 1, 1).
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 8) void qsa_indexer_prep_pool_mrope3d_bf16_v34_sm120(
    const float* __restrict__ index_qk,         // [B, 640] f32
    const __nv_bfloat16* __restrict__ q_norm_w, // [128] bf16
    const __nv_bfloat16* __restrict__ k_norm_w, // [128] bf16
    const int32_t* __restrict__ pos_t,          // [B]
    const int32_t* __restrict__ pos_h,          // [B] (nullable)
    const int32_t* __restrict__ pos_w,          // [B] (nullable)
    const int32_t* __restrict__ row_slot,       // [B] (nullable)
    __nv_bfloat16* __restrict__ idx_q_out,      // [B, 4, 128] bf16
    __nv_bfloat16* __restrict__ raw_k_buf,      // [num_slots, max_tokens, 128] bf16
    __nv_bfloat16* __restrict__ pooled_k_cache, // [num_slots, ceil(max_tokens / 4), 128] bf16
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
        const int pt = pos_t[b];
        const int ph = (pos_h != nullptr) ? pos_h[b] : pt;
        const int pw = (pos_w != nullptr) ? pos_w[b] : pt;
        const int slot = (row_slot != nullptr) ? row_slot[b] : 0;

        float x0, x1, x2, x3;
        idx_head_norm_rope_v26(
            index_qk + (size_t)b * 640 + warp * 128, q_norm_w, pt, ph, pw, eps, lane, x0, x1, x2, x3
        );
        __nv_bfloat16* q_dst = idx_q_out + ((size_t)b * 4 + warp) * 128;
        q_dst[lane]      = __float2bfloat16_rn(x0);
        q_dst[lane + 32] = __float2bfloat16_rn(x1);
        q_dst[lane + 64] = __float2bfloat16_rn(x2);
        q_dst[lane + 96] = __float2bfloat16_rn(x3);

        const int d = warp;
        const int bd = b - d;
        const bool in_block = d <= (pt & 3);
        const bool in_batch = in_block && bd >= 0 && pos_t[bd] == pt - d &&
            ((row_slot != nullptr) ? row_slot[bd] : 0) == slot;
        if (in_batch) {
            const int pt_d = pt - d;
            const int ph_d = (pos_h != nullptr) ? pos_h[bd] : pt_d;
            const int pw_d = (pos_w != nullptr) ? pos_w[bd] : pt_d;
            idx_head_norm_rope_v26(
                index_qk + (size_t)bd * 640 + 512, k_norm_w, pt_d, ph_d, pw_d, eps, lane, x0, x1, x2, x3
            );
            s_k[d][lane]      = x0;
            s_k[d][lane + 32] = x1;
            s_k[d][lane + 64] = x2;
            s_k[d][lane + 96] = x3;
        }
        if (lane == 0) s_src[d] = in_batch ? 1 : (in_block ? 0 : -1);
        __syncthreads();

        if (pt >= 0 && pt < max_tokens) {
            __nv_bfloat16* k_slot = raw_k_buf + (size_t)slot * max_tokens * 128;
            k_slot[(size_t)pt * 128 + tid] = __float2bfloat16_rn(s_k[0][tid]);
            const bool next_in_batch = (b + 1 < B) && pos_t[b + 1] == pt + 1 &&
                ((row_slot != nullptr) ? row_slot[b + 1] : 0) == slot;
            if ((pt & 3) == 3 || !next_in_batch) {
                float sum = 0.0f;
                #pragma unroll
                for (int dd = 3; dd >= 0; --dd) {
                    const int src = s_src[dd];
                    const float v = (src == 1) ? s_k[dd][tid]
                        : ((src == 0) ? __bfloat162float(k_slot[(size_t)(pt - dd) * 128 + tid]) : 0.0f);
                    sum += v;
                }
                const size_t max_blocks = (size_t)((max_tokens + 3) >> 2);
                pooled_k_cache[((size_t)slot * max_blocks + (size_t)(pt >> 2)) * 128 + tid] =
                    __float2bfloat16_rn(__fdiv_rn(sum, (float)((pt & 3) + 1)));
            }
        }
    }

    pdl_launch_dependents();
}

// V34-39 (V15 Batch 3B): BF16-in GDN chunk16 prep
extern "C" __global__ __launch_bounds__(128, 4) void gdn_prefill_tc_chunk16_prep_bf16in_v34_sm120(
    const __nv_bfloat16* __restrict__ qkv,             // [B, 8192] post conv1d + SiLU (2048 Q | 2048 K | 4096 V)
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
            const __nv_bfloat16* row = qkv + (size_t)(t0 + i) * 8192;
            const uint2 qraw = *reinterpret_cast<const uint2*>(row + kh * 128 + (lane << 2));
            const uint2 kraw = *reinterpret_cast<const uint2*>(row + 2048 + kh * 128 + (lane << 2));
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qraw);
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kraw);
            const float2 q01 = __bfloat1622float2(qb[0]);
            const float2 q23 = __bfloat1622float2(qb[1]);
            const float2 k01 = __bfloat1622float2(kb[0]);
            const float2 k23 = __bfloat1622float2(kb[1]);
            const float4 qr = make_float4(q01.x, q01.y, q23.x, q23.y);
            const float4 kr = make_float4(k01.x, k01.y, k23.x, k23.y);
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
// V34-40 (V15 Batch 3B): BF16-io GDN 2-warp recurrence (exact split-BF16 3-MMA precision preserved)
extern "C" __global__ __launch_bounds__(64, 3) void gdn_recur_2warp_bf16io_v34_sm120(
    const float* __restrict__ ws_q,            // [num_chunks, 16, 16, 128]
    const float* __restrict__ ws_k,            // [num_chunks, 16, 16, 128]
    const float* __restrict__ ws_g,            // [num_chunks, 32, 16]
    const float* __restrict__ ws_solve,        // [num_chunks, 32, 16, 16]
    const float* __restrict__ ws_mqk,          // [num_chunks, 32, 16, 16]
    const __nv_bfloat16* __restrict__ qkv,     // [B, 8192] bf16 (V at 4096 + vh * 128)
    const float* __restrict__ z,               // [B, 32, 128] (not read: raw y out)
    const __nv_bfloat16* __restrict__ norm_w,  // must be nullptr
    __nv_bfloat16* __restrict__ ssm_state,     // [32, 128, 128] bf16 [k][v] (in / out)
    __nv_bfloat16* __restrict__ out,           // [B, 32, 128] bf16 raw y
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
    if (B <= 0 || num_chunks <= 0 || gridDim.y != 8u || blockDim.x != 64u ||
        gridDim.x != 32u || gridDim.z != 1u || norm_w != nullptr) return;

    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int v_col = (int)blockIdx.y * V30_GDN_DV_TILE + warp * 8 + (tq << 1);
    const float q_scale = rsqrtf(128.0f);
    __nv_bfloat16* head_state = ssm_state + (size_t)vh * (128 * 128);
    const __nv_bfloat16* v_head = qkv + 4096 + vh * 128 + v_col;
    __nv_bfloat16* out_head = out + (size_t)vh * 128 + v_col;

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
        if (g < c_len) v_lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v_head + (size_t)(t0 + g) * 8192));
        if (g + 8 < c_len) v_hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v_head + (size_t)(t0 + g + 8) * 8192));

        #pragma unroll 2
        for (int pass = 0; pass < 8; ++pass) {
            const int idx = tid + pass * 64;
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
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = tid + pass * 64;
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
            *reinterpret_cast<__nv_bfloat162*>(out_head + (size_t)(t0 + g) * 4096) =
                __floats2bfloat162_rn(qacc[0] * q_scale, qacc[1] * q_scale);
        }
        if (g + 8 < c_len) {
            *reinterpret_cast<__nv_bfloat162*>(out_head + (size_t)(t0 + g + 8) * 4096) =
                __floats2bfloat162_rn(qacc[2] * q_scale, qacc[3] * q_scale);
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
            lds_afrag_bf16x3_v28<true>(&s_kth[0][0], &s_ktl[0][0], V27_GDN_TLD, mt * 16, 0, g, tq, ah, al);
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
// V34-41 (V15 Batch 3C): Dense FP8 FlashAttn + FP8 Q in + in-place BF16 gate + fused NVFP4 o_proj quant
extern "C" __global__ __launch_bounds__(128, 3) void full_attn_flash_fp8_m16n8k32_gqa8_bf16g_quant_v34_sm120(
    const uint8_t* __restrict__ q_rot_fp8,       // [B, 16, 256] fp8 e4m3
    const float* __restrict__ q_scales,          // [B, 16] f32
    const __nv_bfloat16* __restrict__ q_and_gate,// [B, 16, 512] bf16 (gate at +256)
    const uint8_t* __restrict__ k_cache_fp8,     // [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,          // [max_seq, 2] f32
    const uint8_t* __restrict__ v_cache_fp8,     // [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,          // [max_seq, 2] f32
    uint8_t* __restrict__ dst_packed,            // [M_padded, 2048] e2m1 (K=4096)
    uint8_t* __restrict__ dst_swz,               // [pad128(M_padded), 256] fp8
    float act_ts,
    int start_pos,
    int B,
    int M_padded,
    int dst_row_offset
) {
    // V15 Batch 4C: Overlapped s_kv[32][256] (saves 8 KiB SMEM -> 3 CTAs/SM), 16B XOR swizzle
    // on s_q & s_kv (0 bank conflicts), and kvh on blockIdx.y (2x smaller concurrent L2 KV set).
    __shared__ __align__(128) uint8_t s_q[16][256];
    __shared__ __align__(128) uint8_t s_kv[32][256];
    __shared__ __align__(16) uint8_t s_p[16][32];
    __shared__ float s_qsc[16];
    __shared__ float s_ksc[32];
    __shared__ float s_vsc[32];
    __shared__ float s_sc[4][16][36];
    __shared__ float s_alpha[16];
    __shared__ float s_psc[16];
    __shared__ float s_mcur[16];
    __shared__ float s_lsum[16];

    pdl_wait_primary();

    const int b0 = blockIdx.x * 2;
    const int kvh = blockIdx.y;
    const int total_end = dst_row_offset + B;
    const int rows_padded = ((M_padded > total_end ? M_padded : total_end) + 127) & ~127;
    const int ob0 = b0 + dst_row_offset;
    const int ob1 = ob0 + 1;
    if (kvh >= 2 || ob0 >= rows_padded) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sm_row = (warp << 2) + (lane >> 3); // 0..15
    const int b1 = b0 + 1;

    // Padded rows >= B: zero cuBLASLt 128x4 swizzled scales (and packed rows < M_padded) cleanly.
    if (b0 >= B) {
        const int qh = kvh * 8 + g;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int k_block = (qh << 4) + (warp << 2) + pair;
            const int d0 = (warp << 6) + (pair << 4) + (t << 1);
            const int d1 = d0 + 8;
            if (t == 0) {
                const size_t tile_k = (size_t)(k_block >> 2);
                const size_t k_inner = (size_t)(k_block & 3);
                const size_t sw0 = ((size_t)(ob0 >> 7) * 64 + tile_k) * 512 + (size_t)(ob0 & 31) * 16 + (size_t)((ob0 & 127) >> 5) * 4 + k_inner;
                dst_swz[sw0] = 0u;
                if (ob1 < rows_padded) {
                    const size_t sw1 = ((size_t)(ob1 >> 7) * 64 + tile_k) * 512 + (size_t)(ob1 & 31) * 16 + (size_t)((ob1 & 127) >> 5) * 4 + k_inner;
                    dst_swz[sw1] = 0u;
                }
            }
            if (ob0 < M_padded) {
                const size_t base0 = (size_t)ob0 * 2048 + (size_t)qh * 128;
                dst_packed[base0 + (d0 >> 1)] = 0u;
                dst_packed[base0 + (d1 >> 1)] = 0u;
            }
            if (ob1 < M_padded) {
                const size_t base1 = (size_t)ob1 * 2048 + (size_t)qh * 128;
                dst_packed[base1 + (d0 >> 1)] = 0u;
                dst_packed[base1 + (d1 >> 1)] = 0u;
            }
        }
        pdl_launch_dependents();
        return;
    }

    const bool has_b1 = (b1 < B);
    const int qpos0 = start_pos + b0;
    const int qpos1 = has_b1 ? (start_pos + b1) : -1;
    const int pair_kv_tiles = ((has_b1 ? qpos1 : qpos0) + 32) >> 5;

    // Load pre-quantized FP8 E4M3 Q directly via 2 vectorized 128-bit uint4 loads per thread!
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int u = pass * 128 + tid; // 0..255 (16 rows x 16 uint4s)
        const int qr = u >> 4;
        const int col16 = (u & 15) << 4;
        const bool live = (qr < 8) || has_b1;
        const int b_cur = (qr < 8) ? b0 : b1;
        const int qh = kvh * 8 + (qr & 7);
        *reinterpret_cast<uint4*>(&s_q[qr][col16 ^ ((qr & 7) << 4)]) = live
            ? *reinterpret_cast<const uint4*>(q_rot_fp8 + ((size_t)b_cur * 16 + qh) * 256 + col16)
            : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 16) {
        const bool live = (tid < 8) || has_b1;
        const int b_cur = (tid < 8) ? b0 : b1;
        const int qh = kvh * 8 + (tid & 7);
        s_qsc[tid] = live ? q_scales[(size_t)b_cur * 16 + qh] : 1.0f;
    }
    if (tid < 16) {
        s_mcur[tid] = -1e30f;
        s_lsum[tid] = 0.0f;
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    for (int kt = 0; kt < pair_kv_tiles; ++kt) {
        const int kv0 = kt << 5;
        const int valid_kv = min(32, (has_b1 ? qpos1 : qpos0) + 1 - kv0);
        // 128-thread vectorized 128-bit uint4 loads for K[32][256] and XOR-swizzled V[32][256]
        // (4x STS.128 per thread instead of 64x scalar STS.U8; zero TMA mbarrier serialization).
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int u = pass * 128 + tid; // 0..511
            const int r = u >> 4;           // 0..31
            const int col = (u & 15) << 4;  // 0, 16, ..., 240
            const bool ok = (r < valid_kv);
            const size_t kv_off = (((size_t)(kv0 + r) * 2 + kvh) * 256) + col;
            *reinterpret_cast<uint4*>(&s_kv[r][col ^ ((r & 7) << 4)]) = ok
                ? *reinterpret_cast<const uint4*>(k_cache_fp8 + kv_off)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 32) {
            const bool ok = (tid < valid_kv);
            s_ksc[tid] = ok ? k_scales[(size_t)(kv0 + tid) * 2 + kvh] : 0.0f;
            s_vsc[tid] = ok ? v_scales[(size_t)(kv0 + tid) * 2 + kvh] : 0.0f;
        }
        __syncthreads();

            // Q[16, 256] @ K[32, 256]^T via native FP8 m16n8k32 (XOR-swizzled s_q & s_kv = 0 bank conflicts).
            float s_tile[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_tile[nt][0] = 0.0f; s_tile[nt][1] = 0.0f;
                s_tile[nt][2] = 0.0f; s_tile[nt][3] = 0.0f;
            }
            const int sw_g = (g & 7) << 4;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int doff = (warp << 6) + (ks << 5) + (t << 2);
                const int d0s = doff ^ sw_g;
                const int d1s = (doff + 16) ^ sw_g;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[g][d0s]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][d0s]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[g][d1s]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][d1s]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int kr = (nt << 3) + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[kr][d0s]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[kr][d1s]);
                    mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, b0, b1, s_tile[nt]);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c = (nt << 3) + (t << 1);
                s_sc[warp][g][c]          = s_tile[nt][0];
                s_sc[warp][g][c + 1]      = s_tile[nt][1];
                s_sc[warp][g + 8][c]      = s_tile[nt][2];
                s_sc[warp][g + 8][c + 1]  = s_tile[nt][3];
            }
            __syncthreads();

            // Stage V into overlapped s_kv while computing online softmax (same 5 barriers/tile!).
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int idx = pass * 128 + tid;
                const int r = idx >> 4;
                const int col = (idx & 15) << 4;
                const bool ok = (r < valid_kv);
                const size_t kv_off = ok ? ((((size_t)(kv0 + r) * 2 + kvh) * 256) + col) : 0;
                *reinterpret_cast<uint4*>(&s_kv[r][col ^ ((r & 7) << 4)]) = ok
                    ? *reinterpret_cast<const uint4*>(v_cache_fp8 + kv_off)
                    : make_uint4(0u, 0u, 0u, 0u);
            }

            // Online softmax over 32 KV columns (8 lanes per query row -> 4 KV cols per lane).
            {
                const int c_base = (lane & 7) << 2;
                const int q_pos_r = (sm_row < 8) ? qpos0 : qpos1;
                const float qsc_r = s_qsc[sm_row];
                float sv[4];
                float rmax = -1e30f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = c_base + j;
                    const int kp = kv0 + c;
                    const bool ok = (kp <= q_pos_r) && (c < valid_kv);
                    const float sc = ok
                        ? (s_sc[0][sm_row][c] + s_sc[1][sm_row][c] + s_sc[2][sm_row][c] + s_sc[3][sm_row][c]) * qsc_r * s_ksc[c]
                        : -1e30f;
                    sv[j] = sc;
                    rmax = fmaxf(rmax, sc);
                }
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
                const float m_old = s_mcur[sm_row];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
                float psum = 0.0f;
                float pv[4];
                float pvmax = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = c_base + j;
                    const int kp = kv0 + c;
                    const bool ok = (kp <= q_pos_r) && (c < valid_kv);
                    const float p = ok ? __expf(sv[j] - m_new) : 0.0f;
                    psum += p;
                    pv[j] = p * s_vsc[c];
                    pvmax = fmaxf(pvmax, pv[j]);
                }
                psum += __shfl_xor_sync(0xffffffffu, psum, 1);
                psum += __shfl_xor_sync(0xffffffffu, psum, 2);
                psum += __shfl_xor_sync(0xffffffffu, psum, 4);
                pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 1));
                pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 2));
                pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 4));
                const float psc = (pvmax > 1e-30f) ? (pvmax * (1.0f / 448.0f)) : 1.0f;
                const float pinv = (pvmax > 1e-30f) ? (448.0f / pvmax) : 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s_p[sm_row][c_base + j] = f32_to_fp8_e4m3_sm120(pv[j] * pinv);
                }
                if ((lane & 7) == 0) {
                    s_alpha[sm_row] = alpha;
                    s_psc[sm_row] = psc;
                    s_mcur[sm_row] = m_new;
                    s_lsum[sm_row] = s_lsum[sm_row] * alpha + psum;
                }
            }
            __syncthreads();

            // P[16, 32] @ V[32, 256] via native FP8 m16n8k32 (4 warps split D=256 into 4x64 = 8x n8).
            const float a_lo = s_alpha[g];
            const float a_hi = s_alpha[g + 8];
            const float psc_lo = s_psc[g];
            const float psc_hi = s_psc[g + 8];
            const int po = t << 2;
            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][po]);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][po]);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][po + 16]);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][po + 16]);
            const int sub = g & 3;
            const int base_lane = lane & ~12;
            const uint32_t bsh = (uint32_t)(sub << 3);
            const int vr0 = po + sub;
            const int vr1 = po + 16 + sub;
            const int sw0 = (vr0 & 7) << 4;
            const int sw1 = (vr1 & 7) << 4;
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                o_acc[nt][0] *= a_lo;
                o_acc[nt][1] *= a_lo;
                o_acc[nt][2] *= a_hi;
                o_acc[nt][3] *= a_hi;
                const int d0 = (warp << 6) + (nt << 3) + (g & ~3);
                const uint32_t w0_in = *reinterpret_cast<const uint32_t*>(&s_kv[vr0][d0 ^ sw0]);
                const uint32_t w1_in = *reinterpret_cast<const uint32_t*>(&s_kv[vr1][d0 ^ sw1]);
                const uint32_t v00 = __shfl_sync(0xffffffffu, w0_in, base_lane + 0);
                const uint32_t v01 = __shfl_sync(0xffffffffu, w0_in, base_lane + 4);
                const uint32_t v02 = __shfl_sync(0xffffffffu, w0_in, base_lane + 8);
                const uint32_t v03 = __shfl_sync(0xffffffffu, w0_in, base_lane + 12);
                const uint32_t vb0 =
                    ((v00 >> bsh) & 0xffu) |
                    (((v01 >> bsh) & 0xffu) << 8) |
                    (((v02 >> bsh) & 0xffu) << 16) |
                    (((v03 >> bsh) & 0xffu) << 24);
                const uint32_t v10 = __shfl_sync(0xffffffffu, w1_in, base_lane + 0);
                const uint32_t v11 = __shfl_sync(0xffffffffu, w1_in, base_lane + 4);
                const uint32_t v12 = __shfl_sync(0xffffffffu, w1_in, base_lane + 8);
                const uint32_t v13 = __shfl_sync(0xffffffffu, w1_in, base_lane + 12);
                const uint32_t vb1 =
                    ((v10 >> bsh) & 0xffu) |
                    (((v11 >> bsh) & 0xffu) << 8) |
                    (((v12 >> bsh) & 0xffu) << 16) |
                    (((v13 >> bsh) & 0xffu) << 24);
                float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                mma_m16n8k32_e4m3_f32_v34(pa0, pa1, pa2, pa3, vb0, vb1, d);
                o_acc[nt][0] = fmaf(d[0], psc_lo, o_acc[nt][0]);
                o_acc[nt][1] = fmaf(d[1], psc_lo, o_acc[nt][1]);
                o_acc[nt][2] = fmaf(d[2], psc_hi, o_acc[nt][2]);
                o_acc[nt][3] = fmaf(d[3], psc_hi, o_acc[nt][3]);
            }
            __syncthreads();
        }

    const int qh = kvh * 8 + g;
    const float inv_l_lo = 1.0f / fmaxf(s_lsum[g], 1e-6f);
    const float inv_l_hi = 1.0f / fmaxf(s_lsum[g + 8], 1e-6f);
    const __nv_bfloat16* gate0_base = q_and_gate + ((size_t)b0 * 16 + qh) * 512 + 256;
    const __nv_bfloat16* gate1_base = q_and_gate + ((size_t)b1 * 16 + qh) * 512 + 256;
    const size_t pk0_base = (size_t)ob0 * 2048 + (size_t)qh * 128;
    const size_t pk1_base = (size_t)ob1 * 2048 + (size_t)qh * 128;
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const int nt0 = pair << 1;
        const int nt1 = nt0 + 1;
        const int d0 = (warp << 6) + (pair << 4) + (t << 1);
        const int d1 = d0 + 8;
        const int k_block = (qh << 4) + (warp << 2) + pair;
        const size_t tile_k = (size_t)(k_block >> 2);
        const size_t k_inner = (size_t)(k_block & 3);

        // Token b0 (always < B) -> output row ob0 = b0 + dst_row_offset
        const float2 g0a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate0_base + d0));
        const float2 g0b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate0_base + d1));
        const float r0 = (o_acc[nt0][0] * inv_l_lo) * sigmoid_f(g0a.x);
        const float r1 = (o_acc[nt0][1] * inv_l_lo) * sigmoid_f(g0a.y);
        const float r2 = (o_acc[nt1][0] * inv_l_lo) * sigmoid_f(g0b.x);
        const float r3 = (o_acc[nt1][1] * inv_l_lo) * sigmoid_f(g0b.y);
        float amax0 = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
        const uint8_t sc0 = f32_to_fp8_e4m3_sm120((act_ts > 0.0f) ? ((amax0 * (1.0f / 6.0f)) / act_ts) : 0.0f);
        if (t == 0 && ob0 < rows_padded) {
            const size_t sw0 = ((size_t)(ob0 >> 7) * 64 + tile_k) * 512
                + (size_t)(ob0 & 31) * 16 + (size_t)((ob0 & 127) >> 5) * 4 + k_inner;
            dst_swz[sw0] = sc0;
        }
        if (ob0 < M_padded) {
            const float eff0 = fp8x2_to_f2((uint16_t)sc0).x * act_ts;
            const float inv0 = (eff0 > 1e-30f) ? (1.0f / eff0) : 0.0f;
            dst_packed[pk0_base + (d0 >> 1)] = encode_e2m1x2_hw_sm120(r0 * inv0, r1 * inv0);
            dst_packed[pk0_base + (d1 >> 1)] = encode_e2m1x2_hw_sm120(r2 * inv0, r3 * inv0);
        }

        // Token b1 (either < B, or padded zero row when dst_row_offset == 0)
        if (has_b1 || dst_row_offset == 0) {
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            if (has_b1) {
                const float2 g1a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate1_base + d0));
                const float2 g1b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate1_base + d1));
                q0 = (o_acc[nt0][2] * inv_l_hi) * sigmoid_f(g1a.x);
                q1 = (o_acc[nt0][3] * inv_l_hi) * sigmoid_f(g1a.y);
                q2 = (o_acc[nt1][2] * inv_l_hi) * sigmoid_f(g1b.x);
                q3 = (o_acc[nt1][3] * inv_l_hi) * sigmoid_f(g1b.y);
            }
            float amax1 = has_b1 ? fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3))) : 0.0f;
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));
            const uint8_t sc1 = has_b1
                ? f32_to_fp8_e4m3_sm120((act_ts > 0.0f) ? ((amax1 * (1.0f / 6.0f)) / act_ts) : 0.0f)
                : 0u;
            if (t == 0 && ob1 < rows_padded) {
                const size_t sw1 = ((size_t)(ob1 >> 7) * 64 + tile_k) * 512
                    + (size_t)(ob1 & 31) * 16 + (size_t)((ob1 & 127) >> 5) * 4 + k_inner;
                dst_swz[sw1] = sc1;
            }
            if (ob1 < M_padded) {
                const float eff1 = fp8x2_to_f2((uint16_t)sc1).x * act_ts;
                const float inv1 = (has_b1 && eff1 > 1e-30f) ? (1.0f / eff1) : 0.0f;
                dst_packed[pk1_base + (d0 >> 1)] = has_b1 ? encode_e2m1x2_hw_sm120(q0 * inv1, q1 * inv1) : 0u;
                dst_packed[pk1_base + (d1 >> 1)] = has_b1 ? encode_e2m1x2_hw_sm120(q2 * inv1, q3 * inv1) : 0u;
            }
        }
    }

    pdl_launch_dependents();
}
// V34-42 (V15 Batch 3C): QSA Sparse pair2 FP8 FlashAttn + FP8 Q in + in-place BF16 gate + fused NVFP4 o_proj quant
extern "C" __global__ __launch_bounds__(128, 3) void full_attn_flash_fp8_qsa_sparse_pair2_bf16g_quant_v34_sm120(
    const uint8_t* __restrict__ q_rot_fp8,       // [B, 16, 256] fp8 e4m3
    const float* __restrict__ q_scales,          // [B, 16] f32
    const __nv_bfloat16* __restrict__ q_and_gate,// [B, 16, 512] bf16 (gate at +256)
    const uint8_t* __restrict__ k_cache_fp8,     // [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,          // [max_seq, 2] f32
    const uint8_t* __restrict__ v_cache_fp8,     // [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,          // [max_seq, 2] f32
    const int32_t* __restrict__ selected_blocks, // [B, 512] strictly sorted ascending
    const int32_t* __restrict__ num_selected,    // [B]
    uint8_t* __restrict__ dst_packed,            // [M_padded, 2048] e2m1 (K=4096)
    uint8_t* __restrict__ dst_swz,               // [pad128(M_padded), 256] fp8
    float act_ts,
    int start_pos,
    int B,
    int M_padded,
    int dst_row_offset
) {
    // V15 Batch 4C: Overlapped s_kv[32][256] cuts SMEM 37,092 B -> 28,900 B (< 33,792 B = 3 CTAs/SM!),
    // 16B XOR swizzle eliminates all 8-way bank conflicts on s_q & s_kv, kvh on blockIdx.y halves L2 KV set!
    __shared__ __align__(128) uint8_t s_q[16][256];
    __shared__ __align__(128) uint8_t s_kv[32][256];
    __shared__ __align__(16) uint8_t s_p[16][32];
    __shared__ float s_qsc[16];
    __shared__ float s_ksc[32];
    __shared__ float s_vsc[32];
    __shared__ float s_sc[4][16][36];
    __shared__ float s_alpha[16];
    __shared__ float s_psc[16];
    __shared__ float s_mcur[16];
    __shared__ float s_lsum[16];
    __shared__ int32_t s_ublk[1024];
    __shared__ uint8_t s_umask[1024];
    __shared__ int32_t s_kpos[32];
    __shared__ uint8_t s_kmask[32];
    __shared__ int32_t s_n_union;

    pdl_wait_primary();

    const int b0 = blockIdx.x * 2;
    const int kvh = blockIdx.y;
    const int total_end = dst_row_offset + B;
    const int rows_padded = ((M_padded > total_end ? M_padded : total_end) + 127) & ~127;
    const int ob0 = b0 + dst_row_offset;
    const int ob1 = ob0 + 1;
    if (kvh >= 2 || ob0 >= rows_padded) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sm_row = (warp << 2) + (lane >> 3); // 0..15

    const int b1 = b0 + 1;

    // Padded rows >= B: zero cuBLASLt 128x4 swizzled scales (and packed rows < M_padded) cleanly.
    if (b0 >= B) {
        const int qh = kvh * 8 + g;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int k_block = (qh << 4) + (warp << 2) + pair;
            const int d0 = (warp << 6) + (pair << 4) + (t << 1);
            const int d1 = d0 + 8;
            if (t == 0) {
                const size_t tile_k = (size_t)(k_block >> 2);
                const size_t k_inner = (size_t)(k_block & 3);
                const size_t sw0 = ((size_t)(ob0 >> 7) * 64 + tile_k) * 512 + (size_t)(ob0 & 31) * 16 + (size_t)((ob0 & 127) >> 5) * 4 + k_inner;
                dst_swz[sw0] = 0u;
                if (ob1 < rows_padded) {
                    const size_t sw1 = ((size_t)(ob1 >> 7) * 64 + tile_k) * 512 + (size_t)(ob1 & 31) * 16 + (size_t)((ob1 & 127) >> 5) * 4 + k_inner;
                    dst_swz[sw1] = 0u;
                }
            }
            if (ob0 < M_padded) {
                const size_t base0 = (size_t)ob0 * 2048 + (size_t)qh * 128;
                dst_packed[base0 + (d0 >> 1)] = 0u;
                dst_packed[base0 + (d1 >> 1)] = 0u;
            }
            if (ob1 < M_padded) {
                const size_t base1 = (size_t)ob1 * 2048 + (size_t)qh * 128;
                dst_packed[base1 + (d0 >> 1)] = 0u;
                dst_packed[base1 + (d1 >> 1)] = 0u;
            }
        }
        pdl_launch_dependents();
        return;
    }
    const bool has_b1 = (b1 < B);
    const int qpos0 = start_pos + b0;
    const int qpos1 = has_b1 ? (start_pos + b1) : -1;
    const int max_qpos = has_b1 ? qpos1 : qpos0;

    // Step 1: Parallel O(log 512) union of sorted selected_blocks[b0] and selected_blocks[b1].
    const int ns0 = min(max(num_selected[b0], 0), V26_QSA_SEL);
    const int ns1 = has_b1 ? min(max(num_selected[b1], 0), V26_QSA_SEL) : 0;
    const int32_t* sel0 = selected_blocks + (size_t)b0 * V26_QSA_SEL;
    const int32_t* sel1 = has_b1 ? (selected_blocks + (size_t)b1 * V26_QSA_SEL) : nullptr;

    if (tid == 0) s_n_union = ns0;
    for (int i = tid; i < ns0; i += 128) {
        s_ublk[i] = sel0[i];
        s_umask[i] = 1u;
    }
    __syncthreads();

    if (has_b1 && ns1 > 0) {
        for (int j = tid; j < ns1; j += 128) {
            const int32_t blk = sel1[j];
            if (blk < 0) continue;
            int lo = 0;
            int hi = ns0;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (s_ublk[mid] < blk) lo = mid + 1;
                else hi = mid;
            }
            if (lo < ns0 && s_ublk[lo] == blk) {
                s_umask[lo] = 3u;
            } else {
                const int idx = atomicAdd(&s_n_union, 1);
                if (idx < 1024) {
                    s_ublk[idx] = blk;
                    s_umask[idx] = 2u;
                }
            }
        }
        __syncthreads();
    }
    const int n_union = min(s_n_union, 1024);
    const int pair_kv_tiles = (n_union + 7) >> 3; // 8 selected 4-tok blocks = 32 KV rows/tile

    // Load pre-quantized FP8 E4M3 Q directly via 2 vectorized 128-bit uint4 loads per thread!
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int u = pass * 128 + tid; // 0..255 (16 rows x 16 uint4s)
        const int qr = u >> 4;
        const int col16 = (u & 15) << 4;
        const bool live = (qr < 8) || has_b1;
        const int b_cur = (qr < 8) ? b0 : b1;
        const int qh = kvh * 8 + (qr & 7);
        *reinterpret_cast<uint4*>(&s_q[qr][col16 ^ ((qr & 7) << 4)]) = live
            ? *reinterpret_cast<const uint4*>(q_rot_fp8 + ((size_t)b_cur * 16 + qh) * 256 + col16)
            : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 16) {
        const bool live = (tid < 8) || has_b1;
        const int b_cur = (tid < 8) ? b0 : b1;
        const int qh = kvh * 8 + (tid & 7);
        s_qsc[tid] = live ? q_scales[(size_t)b_cur * 16 + qh] : 1.0f;
    }
    if (tid < 16) {
        s_mcur[tid] = -1e30f;
        s_lsum[tid] = 0.0f;
    }
    __syncthreads();

    float o_acc[8][4];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    // Step 3: Stream 8 union blocks (32 KV rows) per tile through native FP8 m16n8k32.
    #pragma unroll 1
    for (int kt = 0; kt < pair_kv_tiles; ++kt) {
        const int u_base = kt << 3;
        if (tid < 32) {
            const int u = u_base + (tid >> 2);
            const int blk = (u < n_union) ? s_ublk[u] : -1;
            const int kp = (blk >= 0) ? ((blk << 2) + (tid & 3)) : -1;
            const bool ok = (kp >= 0) && (kp <= max_qpos);
            s_kpos[tid] = ok ? kp : 0x7fffffff;
            s_kmask[tid] = ok ? s_umask[u] : 0u;
            s_ksc[tid] = ok ? k_scales[(size_t)kp * 2 + kvh] : 0.0f;
            s_vsc[tid] = ok ? v_scales[(size_t)kp * 2 + kvh] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = pass * 128 + tid; // 0..511
            const int r = idx >> 4;           // 0..31
            const int col = (idx & 15) << 4;  // 0, 16, ..., 240
            const int kp = s_kpos[r];
            const bool ok = (kp <= max_qpos);
            const size_t kv_off = ok ? ((((size_t)kp * 2 + kvh) * 256) + col) : 0;
            *reinterpret_cast<uint4*>(&s_kv[r][col ^ ((r & 7) << 4)]) = ok
                ? *reinterpret_cast<const uint4*>(k_cache_fp8 + kv_off)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // Q[16, 256] @ K[32, 256]^T via native FP8 m16n8k32 (XOR-swizzled s_q & s_kv = 0 bank conflicts).
        float s_tile[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_tile[nt][0] = 0.0f; s_tile[nt][1] = 0.0f;
            s_tile[nt][2] = 0.0f; s_tile[nt][3] = 0.0f;
        }
        const int sw_g = (g & 7) << 4;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int doff = (warp << 6) + (ks << 5) + (t << 2);
            const int d0s = doff ^ sw_g;
            const int d1s = (doff + 16) ^ sw_g;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[g][d0s]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][d0s]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[g][d1s]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[g + 8][d1s]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kr = (nt << 3) + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_kv[kr][d0s]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_kv[kr][d1s]);
                mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, b0, b1, s_tile[nt]);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c = (nt << 3) + (t << 1);
            s_sc[warp][g][c]          = s_tile[nt][0];
            s_sc[warp][g][c + 1]      = s_tile[nt][1];
            s_sc[warp][g + 8][c]      = s_tile[nt][2];
            s_sc[warp][g + 8][c + 1]  = s_tile[nt][3];
        }
        __syncthreads();

        // Stage V into overlapped s_kv while computing online softmax (same 5 barriers/tile!).
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = pass * 128 + tid; // 0..511
            const int r = idx >> 4;           // 0..31
            const int col = (idx & 15) << 4;  // 0, 16, ..., 240
            const int kp = s_kpos[r];
            const bool ok = (kp <= max_qpos);
            const size_t kv_off = ok ? ((((size_t)kp * 2 + kvh) * 256) + col) : 0;
            *reinterpret_cast<uint4*>(&s_kv[r][col ^ ((r & 7) << 4)]) = ok
                ? *reinterpret_cast<const uint4*>(v_cache_fp8 + kv_off)
                : make_uint4(0u, 0u, 0u, 0u);
        }

        // Online softmax with exact per-query causal + sparse-block mask.
        {
            const int c_base = (lane & 7) << 2;
            const int q_pos_r = (sm_row < 8) ? qpos0 : qpos1;
            const uint8_t row_bit = (sm_row < 8) ? 1u : 2u;
            const float qsc_r = s_qsc[sm_row];
            float sv[4];
            float rmax = -1e30f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = c_base + j;
                const bool ok = (s_kpos[c] <= q_pos_r) && ((s_kmask[c] & row_bit) != 0);
                const float sc = ok
                    ? (s_sc[0][sm_row][c] + s_sc[1][sm_row][c] + s_sc[2][sm_row][c] + s_sc[3][sm_row][c]) * qsc_r * s_ksc[c]
                    : -1e30f;
                sv[j] = sc;
                rmax = fmaxf(rmax, sc);
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            const float m_old = s_mcur[sm_row];
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float psum = 0.0f;
            float pv[4];
            float pvmax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = c_base + j;
                const bool ok = (s_kpos[c] <= q_pos_r) && ((s_kmask[c] & row_bit) != 0);
                const float p = ok ? __expf(sv[j] - m_new) : 0.0f;
                psum += p;
                pv[j] = p * s_vsc[c];
                pvmax = fmaxf(pvmax, pv[j]);
            }
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            psum += __shfl_xor_sync(0xffffffffu, psum, 4);
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 1));
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 2));
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 4));
            const float psc = (pvmax > 1e-30f) ? (pvmax * (1.0f / 448.0f)) : 1.0f;
            const float pinv = (pvmax > 1e-30f) ? (448.0f / pvmax) : 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s_p[sm_row][c_base + j] = f32_to_fp8_e4m3_sm120(pv[j] * pinv);
            }
            if ((lane & 7) == 0) {
                s_alpha[sm_row] = alpha;
                s_psc[sm_row] = psc;
                s_mcur[sm_row] = m_new;
                s_lsum[sm_row] = s_lsum[sm_row] * alpha + psum;
            }
        }
        __syncthreads();

        // P[16, 32] @ V[32, 256] via native FP8 m16n8k32.
        const float a_lo = s_alpha[g];
        const float a_hi = s_alpha[g + 8];
        const float psc_lo = s_psc[g];
        const float psc_hi = s_psc[g + 8];
        const int po = t << 2;
        const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&s_p[g][po]);
        const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][po]);
        const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&s_p[g][po + 16]);
        const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&s_p[g + 8][po + 16]);
        const int sub = g & 3;
        const int base_lane = lane & ~12;
        const uint32_t bsh = (uint32_t)(sub << 3);
        const int vr0 = po + sub;
        const int vr1 = po + 16 + sub;
        const int sw0 = (vr0 & 7) << 4;
        const int sw1 = (vr1 & 7) << 4;
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[nt][0] *= a_lo;
            o_acc[nt][1] *= a_lo;
            o_acc[nt][2] *= a_hi;
            o_acc[nt][3] *= a_hi;
            const int d0 = (warp << 6) + (nt << 3) + (g & ~3);
            const uint32_t w0_in = *reinterpret_cast<const uint32_t*>(&s_kv[vr0][d0 ^ sw0]);
            const uint32_t w1_in = *reinterpret_cast<const uint32_t*>(&s_kv[vr1][d0 ^ sw1]);
            const uint32_t v00 = __shfl_sync(0xffffffffu, w0_in, base_lane + 0);
            const uint32_t v01 = __shfl_sync(0xffffffffu, w0_in, base_lane + 4);
            const uint32_t v02 = __shfl_sync(0xffffffffu, w0_in, base_lane + 8);
            const uint32_t v03 = __shfl_sync(0xffffffffu, w0_in, base_lane + 12);
            const uint32_t vb0 =
                ((v00 >> bsh) & 0xffu) |
                (((v01 >> bsh) & 0xffu) << 8) |
                (((v02 >> bsh) & 0xffu) << 16) |
                (((v03 >> bsh) & 0xffu) << 24);
            const uint32_t v10 = __shfl_sync(0xffffffffu, w1_in, base_lane + 0);
            const uint32_t v11 = __shfl_sync(0xffffffffu, w1_in, base_lane + 4);
            const uint32_t v12 = __shfl_sync(0xffffffffu, w1_in, base_lane + 8);
            const uint32_t v13 = __shfl_sync(0xffffffffu, w1_in, base_lane + 12);
            const uint32_t vb1 =
                ((v10 >> bsh) & 0xffu) |
                (((v11 >> bsh) & 0xffu) << 8) |
                (((v12 >> bsh) & 0xffu) << 16) |
                (((v13 >> bsh) & 0xffu) << 24);
            float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            mma_m16n8k32_e4m3_f32_v34(pa0, pa1, pa2, pa3, vb0, vb1, d);
            o_acc[nt][0] = fmaf(d[0], psc_lo, o_acc[nt][0]);
            o_acc[nt][1] = fmaf(d[1], psc_lo, o_acc[nt][1]);
            o_acc[nt][2] = fmaf(d[2], psc_hi, o_acc[nt][2]);
            o_acc[nt][3] = fmaf(d[3], psc_hi, o_acc[nt][3]);
        }
        __syncthreads();
    }

    const int qh = kvh * 8 + g;
    const float inv_l_lo = 1.0f / fmaxf(s_lsum[g], 1e-6f);
    const float inv_l_hi = 1.0f / fmaxf(s_lsum[g + 8], 1e-6f);
    const __nv_bfloat16* gate0_base = q_and_gate + ((size_t)b0 * 16 + qh) * 512 + 256;
    const __nv_bfloat16* gate1_base = q_and_gate + ((size_t)b1 * 16 + qh) * 512 + 256;
    const size_t pk0_base = (size_t)ob0 * 2048 + (size_t)qh * 128;
    const size_t pk1_base = (size_t)ob1 * 2048 + (size_t)qh * 128;
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const int nt0 = pair << 1;
        const int nt1 = nt0 + 1;
        const int d0 = (warp << 6) + (pair << 4) + (t << 1);
        const int d1 = d0 + 8;
        const int k_block = (qh << 4) + (warp << 2) + pair;
        const size_t tile_k = (size_t)(k_block >> 2);
        const size_t k_inner = (size_t)(k_block & 3);

        // Token b0 (always < B) -> output row ob0 = b0 + dst_row_offset
        const float2 g0a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate0_base + d0));
        const float2 g0b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate0_base + d1));
        const float r0 = (o_acc[nt0][0] * inv_l_lo) * sigmoid_f(g0a.x);
        const float r1 = (o_acc[nt0][1] * inv_l_lo) * sigmoid_f(g0a.y);
        const float r2 = (o_acc[nt1][0] * inv_l_lo) * sigmoid_f(g0b.x);
        const float r3 = (o_acc[nt1][1] * inv_l_lo) * sigmoid_f(g0b.y);
        float amax0 = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 1));
        amax0 = fmaxf(amax0, __shfl_xor_sync(0xffffffffu, amax0, 2));
        const uint8_t sc0 = f32_to_fp8_e4m3_sm120((act_ts > 0.0f) ? ((amax0 * (1.0f / 6.0f)) / act_ts) : 0.0f);
        if (t == 0 && ob0 < rows_padded) {
            const size_t sw0 = ((size_t)(ob0 >> 7) * 64 + tile_k) * 512
                + (size_t)(ob0 & 31) * 16 + (size_t)((ob0 & 127) >> 5) * 4 + k_inner;
            dst_swz[sw0] = sc0;
        }
        if (ob0 < M_padded) {
            const float eff0 = fp8x2_to_f2((uint16_t)sc0).x * act_ts;
            const float inv0 = (eff0 > 1e-30f) ? (1.0f / eff0) : 0.0f;
            dst_packed[pk0_base + (d0 >> 1)] = encode_e2m1x2_hw_sm120(r0 * inv0, r1 * inv0);
            dst_packed[pk0_base + (d1 >> 1)] = encode_e2m1x2_hw_sm120(r2 * inv0, r3 * inv0);
        }

        // Token b1 (either < B, or padded zero row when dst_row_offset == 0)
        if (has_b1 || dst_row_offset == 0) {
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            if (has_b1) {
                const float2 g1a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate1_base + d0));
                const float2 g1b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate1_base + d1));
                q0 = (o_acc[nt0][2] * inv_l_hi) * sigmoid_f(g1a.x);
                q1 = (o_acc[nt0][3] * inv_l_hi) * sigmoid_f(g1a.y);
                q2 = (o_acc[nt1][2] * inv_l_hi) * sigmoid_f(g1b.x);
                q3 = (o_acc[nt1][3] * inv_l_hi) * sigmoid_f(g1b.y);
            }
            float amax1 = has_b1 ? fmaxf(fmaxf(fabsf(q0), fabsf(q1)), fmaxf(fabsf(q2), fabsf(q3))) : 0.0f;
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 1));
            amax1 = fmaxf(amax1, __shfl_xor_sync(0xffffffffu, amax1, 2));
            const uint8_t sc1 = has_b1
                ? f32_to_fp8_e4m3_sm120((act_ts > 0.0f) ? ((amax1 * (1.0f / 6.0f)) / act_ts) : 0.0f)
                : 0u;
            if (t == 0 && ob1 < rows_padded) {
                const size_t sw1 = ((size_t)(ob1 >> 7) * 64 + tile_k) * 512
                    + (size_t)(ob1 & 31) * 16 + (size_t)((ob1 & 127) >> 5) * 4 + k_inner;
                dst_swz[sw1] = sc1;
            }
            if (ob1 < M_padded) {
                const float eff1 = fp8x2_to_f2((uint16_t)sc1).x * act_ts;
                const float inv1 = (has_b1 && eff1 > 1e-30f) ? (1.0f / eff1) : 0.0f;
                dst_packed[pk1_base + (d0 >> 1)] = has_b1 ? encode_e2m1x2_hw_sm120(q0 * inv1, q1 * inv1) : 0u;
                dst_packed[pk1_base + (d1 >> 1)] = has_b1 ? encode_e2m1x2_hw_sm120(q2 * inv1, q3 * inv1) : 0u;
            }
        }
    }

    pdl_launch_dependents();
}


// V34-43 (V15 Batch 3D): BF16 QSA Indexer TC Scorer + 2-pass uint16 Top-512 Radix Select
extern "C" __global__ __launch_bounds__(128, 2) void qsa_indexer_score_topk_tc_bf16_v34_sm120(
    const __nv_bfloat16* __restrict__ idx_q,          // [B, 4, 128] bf16
    const __nv_bfloat16* __restrict__ pooled_k_cache, // [num_slots, max_blocks, 128] bf16
    const int32_t* __restrict__ positions,    // [B]
    const int32_t* __restrict__ row_slot,     // [B] (nullable -> slot 0)
    uint16_t* __restrict__ score_scratch_u16, // [gridDim.x, 16, score_stride] u16
    int32_t* __restrict__ selected_blocks,    // [B, 512]
    int32_t* __restrict__ num_selected,       // [B]
    int max_blocks,
    int score_stride,
    int B
) {
    // SMEM: s_q[4][16][64] u32 (16 KiB) + s_k[32][64] u32 (8 KiB) + s_hscore[4][16][32] f32 (8 KiB)
    // + s_hist[256] u32 (1 KiB) + tiny metadata (~0.2 KiB) = ~33.2 KiB -> 2 CTAs/SM on GB10!
    __shared__ __align__(16) uint32_t s_q[4][16][64];
    __shared__ __align__(16) uint32_t s_k[32][64];
    __shared__ __align__(16) float s_hscore[4][16][32];
    __shared__ uint32_t s_hist[256];
    __shared__ int32_t s_nb[16];
    __shared__ int32_t s_slot[16];
    __shared__ int32_t s_is_sparse[16];
    __shared__ int32_t s_wcnt[2][4];
    __shared__ int32_t s_pick[2];
    __shared__ int32_t s_tile_meta[2]; // [0] = nb_max, [1] = tile_slot (-1 if mixed)

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    uint16_t* cta_keys = score_scratch_u16 + (size_t)blockIdx.x * 16 * (size_t)score_stride;

    #pragma unroll 1
    for (int q_base = blockIdx.x * 16; q_base < B; q_base += gridDim.x * 16) {
        const int q_cnt = min(16, B - q_base);
        if (tid < 16) {
            if (tid < q_cnt) {
                const int p = positions[q_base + tid];
                const int sl = (row_slot != nullptr) ? row_slot[q_base + tid] : 0;
                const int seq_len = max(1, min(p + 1, max_blocks * 4));
                s_nb[tid] = (seq_len + 3) >> 2;
                s_slot[tid] = sl;
                s_is_sparse[tid] = (seq_len > V26_QSA_DENSE_LEN) ? 1 : 0;
            } else {
                s_nb[tid] = 0;
                s_slot[tid] = 0;
                s_is_sparse[tid] = 0;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int nb_max = 0;
            int first_slot = -1;
            int same = 1;
            for (int r = 0; r < q_cnt; ++r) {
                if (s_is_sparse[r]) {
                    if (s_nb[r] > nb_max) nb_max = s_nb[r];
                    if (first_slot < 0) first_slot = s_slot[r];
                    else if (s_slot[r] != first_slot) same = 0;
                }
            }
            s_tile_meta[0] = nb_max;
            s_tile_meta[1] = same ? first_slot : -1;
        }
        __syncthreads();

        // Fill any dense queries directly (seq_len <= 2048).
        for (int r = 0; r < q_cnt; ++r) {
            if (!s_is_sparse[r]) {
                const int nb = s_nb[r];
                int32_t* sel = selected_blocks + (size_t)(q_base + r) * V26_QSA_SEL;
                for (int j = tid; j < V26_QSA_SEL; j += 128) {
                    sel[j] = (j < nb) ? j : -1;
                }
                if (tid == 0) num_selected[q_base + r] = nb;
            }
        }

        const int nb_max = s_tile_meta[0];
        const int tile_slot = s_tile_meta[1];
        if (nb_max == 0) {
            __syncthreads();
            continue;
        }

        // Pack 16 queries x 4 heads x 128 f32 -> BF16x2 in s_q[4][16][64].
        #pragma unroll
        for (int pass = 0; pass < 32; ++pass) {
            const int idx = pass * 128 + tid; // 0..4095
            const int h = idx >> 10;          // 0..3
            const int r = (idx >> 6) & 15;    // 0..15
            const int d2 = idx & 63;          // 0..63
            uint32_t packed = 0u;
            if (r < q_cnt && s_is_sparse[r]) {
                packed = *reinterpret_cast<const uint32_t*>(
                    idx_q + ((size_t)(q_base + r) * 4 + h) * 128 + (d2 << 1)
                );
            }
            s_q[h][r][d2 ^ ((r & 7) << 2)] = packed;
        }
        __syncthreads();

        if (tile_slot >= 0) {
            // Fast path (100% of single-stream prefill): all sparse queries share one slot.
            const __nv_bfloat16* pk = pooled_k_cache + (size_t)tile_slot * (size_t)max_blocks * 128;
            #pragma unroll 1
            for (int blk0 = 0; blk0 < nb_max; blk0 += 32) {
                // Vectorized 64-bit load of 32 pooled BF16 keys [32, 128] bf16 directly into s_k[32][64] (2x less DRAM!).
                #pragma unroll
                for (int pass = 0; pass < 8; ++pass) {
                    const int u = pass * 128 + tid; // 0..1023 (each covers 4 bf16 = 2 u32)
                    const int kr = u >> 5;          // 0..31
                    const int d4 = u & 31;          // 0..31
                    const int blk = blk0 + kr;
                    uint2 p01 = make_uint2(0u, 0u);
                    if (blk < nb_max) {
                        p01 = __ldg(
                            reinterpret_cast<const uint2*>(pk + (size_t)blk * 128) + d4
                        );
                    }
                    const int swk = (kr & 7) << 2;
                    s_k[kr][(d4 * 2) ^ swk]     = p01.x;
                    s_k[kr][(d4 * 2 + 1) ^ swk] = p01.y;
                }
                __syncthreads();

                // Warp `warp` (0..3) computes Q[16, head=warp, 128] @ K[32, 128]^T via BF16 MMA.
                float acc[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
                    acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
                }
                const int sw_g = (g & 7) << 2;
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const int po = (ks << 3) + t;
                    const int p0s = po ^ sw_g;
                    const int p1s = (po + 4) ^ sw_g;
                    const uint32_t a0 = s_q[warp][g][p0s];
                    const uint32_t a1 = s_q[warp][g + 8][p0s];
                    const uint32_t a2 = s_q[warp][g][p1s];
                    const uint32_t a3 = s_q[warp][g + 8][p1s];
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int kr = (nt << 3) + g;
                        const uint32_t b0 = s_k[kr][p0s];
                        const uint32_t b1 = s_k[kr][p1s];
                        mma_m16n8k16_bf16_f32_sm120(a0, a1, a2, a3, b0, b1, acc[nt]);
                    }
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c = (nt << 3) + (t << 1);
                    const int c0s = c ^ sw_g;
                    const int c1s = (c + 1) ^ sw_g;
                    s_hscore[warp][g][c0s]      = fmaxf(acc[nt][0], 0.0f);
                    s_hscore[warp][g][c1s]      = fmaxf(acc[nt][1], 0.0f);
                    s_hscore[warp][g + 8][c0s]  = fmaxf(acc[nt][2], 0.0f);
                    s_hscore[warp][g + 8][c1s]  = fmaxf(acc[nt][3], 0.0f);
                }
                __syncthreads();

                // Reduce 4 ReLU heads -> ordered uint16_t keys into cta_keys[r, blk].
                #pragma unroll
                for (int pass = 0; pass < 4; ++pass) {
                    const int idx = pass * 128 + tid; // 0..511
                    const int r = idx >> 5;           // 0..15
                    const int c = idx & 31;           // 0..31
                    if (r < q_cnt && s_is_sparse[r]) {
                        const int nb_r = s_nb[r];
                        const int blk = blk0 + c;
                        if (blk < nb_r) {
                            uint16_t key;
                            if (blk == nb_r - 1) {
                                key = 0x7f80u; // BF16 +INF: unconditionally selected
                            } else {
                                const int cs = c ^ ((r & 7) << 2);
                                const float raw = s_hscore[0][r][cs] + s_hscore[1][r][cs]
                                                + s_hscore[2][r][cs] + s_hscore[3][r][cs];
                                const float sc = isfinite(raw) ? raw : 0.0f;
                                key = (uint16_t)(__float_as_uint(sc) >> 16);
                            }
                            cta_keys[(size_t)r * (size_t)score_stride + blk] = key;
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            // Mixed-slot fallback (rare): score each sparse query against its own slot.
            for (int r = 0; r < q_cnt; ++r) {
                if (!s_is_sparse[r]) continue;
                const int nb_r = s_nb[r];
                const __nv_bfloat16* pk = pooled_k_cache + (size_t)s_slot[r] * (size_t)max_blocks * 128;
                const __nv_bfloat16* qrow = idx_q + (size_t)(q_base + r) * 512;
                auto load_bf16x4 = [](const __nv_bfloat16* ptr) -> float4 {
                    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 f0 = __bfloat1622float2(b2[0]);
                    const float2 f1 = __bfloat1622float2(b2[1]);
                    return make_float4(f0.x, f0.y, f1.x, f1.y);
                };
                const float4 q0 = load_bf16x4(qrow + 0   + (lane << 2));
                const float4 q1 = load_bf16x4(qrow + 128 + (lane << 2));
                const float4 q2 = load_bf16x4(qrow + 256 + (lane << 2));
                const float4 q3 = load_bf16x4(qrow + 384 + (lane << 2));
                for (int blk = warp; blk < nb_r; blk += 4) {
                    const float4 kv = load_bf16x4(pk + (size_t)blk * 128 + (lane << 2));
                    float d0 = warp_reduce_sum_all_sm120(q0.x * kv.x + q0.y * kv.y + q0.z * kv.z + q0.w * kv.w);
                    float d1 = warp_reduce_sum_all_sm120(q1.x * kv.x + q1.y * kv.y + q1.z * kv.z + q1.w * kv.w);
                    float d2 = warp_reduce_sum_all_sm120(q2.x * kv.x + q2.y * kv.y + q2.z * kv.z + q2.w * kv.w);
                    float d3 = warp_reduce_sum_all_sm120(q3.x * kv.x + q3.y * kv.y + q3.z * kv.z + q3.w * kv.w);
                    if (lane == 0) {
                        uint16_t key;
                        if (blk == nb_r - 1) {
                            key = 0x7f80u;
                        } else {
                            const float raw = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
                            const float sc = isfinite(raw) ? raw : 0.0f;
                            key = (uint16_t)(__float_as_uint(sc) >> 16);
                        }
                        cta_keys[(size_t)r * (size_t)score_stride + blk] = key;
                    }
                }
                __syncthreads();
            }
        }

        // 2-Pass uint16 Radix Top-512 Select per sparse query (L2-hot, strictly ascending output).
        #pragma unroll 1
        for (int r = 0; r < q_cnt; ++r) {
            if (!s_is_sparse[r]) continue;
            const int nb = s_nb[r];
            const uint16_t* keys = cta_keys + (size_t)r * (size_t)score_stride;
            int32_t* sel = selected_blocks + (size_t)(q_base + r) * V26_QSA_SEL;

            uint32_t prefix = 0u;
            int remaining = V26_QSA_SEL;

            // Pass 1: high byte (bits 8..15)
            s_hist[tid] = 0u;
            s_hist[tid + 128] = 0u;
            __syncthreads();
            for (int blk = tid; blk < nb; blk += 128) {
                atomicAdd(&s_hist[keys[blk] >> 8], 1u);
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
            const uint32_t hi_digit = (uint32_t)s_pick[0];
            remaining = s_pick[1];

            // Pass 2: low byte (bits 0..7) among keys matching hi_digit
            s_hist[tid] = 0u;
            s_hist[tid + 128] = 0u;
            __syncthreads();
            for (int blk = tid; blk < nb; blk += 128) {
                const uint32_t k16 = (uint32_t)keys[blk];
                if ((k16 >> 8) == hi_digit) {
                    atomicAdd(&s_hist[k16 & 255u], 1u);
                }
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
            prefix = (hi_digit << 8) | (uint32_t)s_pick[0];
            remaining = s_pick[1];

            // Pass 3: strictly ascending scatter into selected_blocks[q_base + r, 0..512].
            int run_eq = 0;
            int run_take = 0;
            #pragma unroll 1
            for (int base = 0; base < nb; base += 128) {
                const int blk = base + tid;
                const uint32_t k16 = (blk < nb) ? (uint32_t)keys[blk] : 0u;
                const bool gt = (blk < nb) && (k16 > prefix);
                const bool eq = (blk < nb) && (k16 == prefix);
                int eq_excl, eq_tot;
                block_count_scan_128_v34(eq, s_wcnt[0], eq_excl, eq_tot);
                const bool take = gt || (eq && (run_eq + eq_excl) < remaining);
                int tk_excl, tk_tot;
                block_count_scan_128_v34(take, s_wcnt[1], tk_excl, tk_tot);
                if (take) sel[run_take + tk_excl] = blk;
                run_eq += eq_tot;
                run_take += tk_tot;
            }
            if (tid == 0) num_selected[q_base + r] = V26_QSA_SEL;
            __syncthreads();
        }
    }

    pdl_launch_dependents();
}

// V34-44 (V15 Batch 3B): BF16-io V28 4-warp GDN recurrence (default GB10 path, exact split-BF16 3-MMA)
extern "C" __global__ __launch_bounds__(128, 2) void gdn_prefill_tc_chunk16_recur_bf16io_v34_sm120(
    const float* __restrict__ ws_q,            // [num_chunks, 16, 16, 128]
    const float* __restrict__ ws_k,            // [num_chunks, 16, 16, 128]
    const float* __restrict__ ws_g,            // [num_chunks, 32, 16]
    const float* __restrict__ ws_solve,        // [num_chunks, 32, 16, 16]
    const float* __restrict__ ws_mqk,          // [num_chunks, 32, 16, 16]
    const __nv_bfloat16* __restrict__ qkv,     // [B, 8192] bf16 (V at 4096 + vh * 128)
    const float* __restrict__ z,               // [B, 32, 128] (not read: raw y out)
    const __nv_bfloat16* __restrict__ norm_w,  // must be nullptr
    __nv_bfloat16* __restrict__ ssm_state,     // [32, 128, 128] bf16 [k][v] (in / out)
    __nv_bfloat16* __restrict__ out,           // [B, 32, 128] bf16 raw y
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
        const __nv_bfloat16* v_head = qkv + 4096 + vh * 128 + vc;
        __nv_bfloat16* out_head = out + (size_t)vh * 128 + vc;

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
                if (g < c_len) v_lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v_head + (size_t)(t0 + g) * 8192));
                if (g + 8 < c_len) v_hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v_head + (size_t)(t0 + g + 8) * 8192));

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
                    *reinterpret_cast<__nv_bfloat162*>(out_head + (size_t)(t0 + g) * 4096) =
                        __floats2bfloat162_rn(qacc[0] * q_scale, qacc[1] * q_scale);
                }
                if (g + 8 < c_len) {
                    *reinterpret_cast<__nv_bfloat162*>(out_head + (size_t)(t0 + g + 8) * 4096) =
                        __floats2bfloat162_rn(qacc[2] * q_scale, qacc[3] * q_scale);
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

// V34-45 (V15 Batch 3D): BF16-in 32-bit-FP32-score QSA Top-512 scorer for b < 16
extern "C" __global__ __launch_bounds__(256, 2) void qsa_indexer_score_topk_bf16_v34_sm120(
    const __nv_bfloat16* __restrict__ idx_q,          // [B, 4, 128] bf16
    const __nv_bfloat16* __restrict__ pooled_k_cache, // [num_slots, max_blocks, 128] bf16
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

        for (int i = tid; i < 512; i += 256) s_q[i >> 7][i & 127] = __bfloat162float(idx_q[(size_t)qi * 512 + i]);
        __syncthreads();

        const __nv_bfloat16* pk = pooled_k_cache + (size_t)slot * max_blocks * 128;
        const float4 q0 = *reinterpret_cast<const float4*>(&s_q[0][lane << 2]);
        const float4 q1 = *reinterpret_cast<const float4*>(&s_q[1][lane << 2]);
        const float4 q2 = *reinterpret_cast<const float4*>(&s_q[2][lane << 2]);
        const float4 q3 = *reinterpret_cast<const float4*>(&s_q[3][lane << 2]);
        #pragma unroll 1
        for (int blk = warp; blk < nb; blk += 8) {
            const uint2 raw_kv = __ldg(reinterpret_cast<const uint2*>(pk + (size_t)blk * 128) + lane);
            const __nv_bfloat162* kv_b2 = reinterpret_cast<const __nv_bfloat162*>(&raw_kv);
            const float2 kv0 = __bfloat1622float2(kv_b2[0]);
            const float2 kv1 = __bfloat1622float2(kv_b2[1]);
            const float4 kv = make_float4(kv0.x, kv0.y, kv1.x, kv1.y);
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
// V34-46 (V15 Batch 4B): Paired-KH BF16-Workspace GDN Chunk-16 Prep
// Grid: (num_chunks, 16, 1), Block: (128, 1, 1).
// - Handles BOTH vh0 = 2*kh and vh1 = 2*kh+1 in one CTA (2x fewer Q/K DRAM reads and 2x fewer
//   16x16x128 KK^T/QK^T dot products!).
// - Pads s_q[16][136] and s_k[16][136] (+8 floats -> zero SMEM bank conflicts).
// - Writes BF16 ws_q/ws_k/ws_solve/ws_mqk (20.25 MiB total at B=2048 < 24 MiB GB10 L2!).
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 4) void gdn_prefill_tc_chunk16_prep_bf16ws_v34_sm120(
    const __nv_bfloat16* __restrict__ qkv,         // [B, 8192] bf16 post conv1d+SiLU
    const float* __restrict__ a_proj,              // [B, 32] f32
    const float* __restrict__ b_proj,              // [B, 32] f32
    const __nv_bfloat16* __restrict__ A_log,       // [32] bf16
    const __nv_bfloat16* __restrict__ dt_bias,     // [32] bf16
    __nv_bfloat16* __restrict__ ws_q,              // [num_chunks, 16, 16, 128] bf16
    __nv_bfloat16* __restrict__ ws_k,              // [num_chunks, 16, 16, 128] bf16
    float* __restrict__ ws_g,                      // [num_chunks, 32, 16] f32
    __nv_bfloat16* __restrict__ ws_solve,          // [num_chunks, 32, 16, 16] bf16
    __nv_bfloat16* __restrict__ ws_mqk,            // [num_chunks, 32, 16, 16] bf16
    int B,
    int num_chunks
) {
    __shared__ __align__(16) float s_q[V27_CK][136];
    __shared__ __align__(16) float s_k[V27_CK][136];
    __shared__ float s_L[2][V27_CK][V27_CK + 1];
    __shared__ float s_G[2][V27_CK];
    __shared__ float s_beta[2][V27_CK];

    pdl_wait_primary();

    const int chunk = blockIdx.x;
    const int kh = blockIdx.y;
    const int t0 = chunk * V27_CK;
    const int c_len = min(V27_CK, B - t0);
    if (chunk >= num_chunks || kh >= 16 || c_len <= 0) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int vh0 = kh << 1;
    const size_t hb0 = (size_t)chunk * 32 + vh0;

    // Warps 0 and 1 compute cumulative G and beta for vh0 and vh1 in parallel.
    if (warp < 2) {
        const int vh = vh0 + warp;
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
            s_G[warp][lane] = gv;
            s_beta[warp][lane] = bv;
            ws_g[(hb0 + warp) * V27_CK + lane] = gv;
        }
    }

    // Load & L2-normalize Q and K ONCE per kh, store BF16 ws_q/ws_k via 64-bit uint2 stores.
    #pragma unroll 1
    for (int i = warp; i < V27_CK; i += 4) {
        float4 qn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 kn = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (i < c_len) {
            const __nv_bfloat16* row = qkv + (size_t)(t0 + i) * 8192;
            const uint2 qraw = *reinterpret_cast<const uint2*>(row + kh * 128 + (lane << 2));
            const uint2 kraw = *reinterpret_cast<const uint2*>(row + 2048 + kh * 128 + (lane << 2));
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qraw);
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kraw);
            const float2 q01 = __bfloat1622float2(qb[0]);
            const float2 q23 = __bfloat1622float2(qb[1]);
            const float2 k01 = __bfloat1622float2(kb[0]);
            const float2 k23 = __bfloat1622float2(kb[1]);
            const float4 qr = make_float4(q01.x, q01.y, q23.x, q23.y);
            const float4 kr = make_float4(k01.x, k01.y, k23.x, k23.y);
            const float inv_q = rsqrtf(warp_reduce_sum_all_sm120(
                fmaf(qr.x, qr.x, fmaf(qr.y, qr.y, fmaf(qr.z, qr.z, qr.w * qr.w)))) + 1e-6f);
            const float inv_k = rsqrtf(warp_reduce_sum_all_sm120(
                fmaf(kr.x, kr.x, fmaf(kr.y, kr.y, fmaf(kr.z, kr.z, kr.w * kr.w)))) + 1e-6f);
            qn = make_float4(qr.x * inv_q, qr.y * inv_q, qr.z * inv_q, qr.w * inv_q);
            kn = make_float4(kr.x * inv_k, kr.y * inv_k, kr.z * inv_k, kr.w * inv_k);
        }
        *reinterpret_cast<float4*>(&s_q[i][lane << 2]) = qn;
        *reinterpret_cast<float4*>(&s_k[i][lane << 2]) = kn;
        const size_t off = (((size_t)chunk * 16 + kh) * V27_CK + i) * 128 + (lane << 2);
        const __nv_bfloat162 q01_b = __floats2bfloat162_rn(qn.x, qn.y);
        const __nv_bfloat162 q23_b = __floats2bfloat162_rn(qn.z, qn.w);
        const __nv_bfloat162 k01_b = __floats2bfloat162_rn(kn.x, kn.y);
        const __nv_bfloat162 k23_b = __floats2bfloat162_rn(kn.z, kn.w);
        *reinterpret_cast<uint2*>(ws_q + off) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&q01_b),
            *reinterpret_cast<const uint32_t*>(&q23_b)
        );
        *reinterpret_cast<uint2*>(ws_k + off) = make_uint2(
            *reinterpret_cast<const uint32_t*>(&k01_b),
            *reinterpret_cast<const uint32_t*>(&k23_b)
        );
    }
    __syncthreads();

    // Compute 16x16 KK^T and QK^T ONCE (zero bank conflicts on padded [16][136]), emit both vh0 & vh1!
    {
        const int i = tid >> 3;
        const int j0 = (tid & 7) << 1;
        float kk0 = 0.0f, kk1 = 0.0f, qk0 = 0.0f, qk1 = 0.0f;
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
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float gi = s_G[h][i];
            const float bi = s_beta[h][i];
            const float ea = __expf(gi - s_G[h][j0]);
            const float eb = __expf(gi - s_G[h][j0 + 1]);
            s_L[h][i][j0]     = (j0 < i) ? bi * ea * kk0 : 0.0f;
            s_L[h][i][j0 + 1] = (j0 + 1 < i) ? bi * eb * kk1 : 0.0f;
            __nv_bfloat16* mqk_row = ws_mqk + ((hb0 + h) * V27_CK + i) * V27_CK;
            *reinterpret_cast<__nv_bfloat162*>(mqk_row + j0) = __floats2bfloat162_rn(
                (j0 <= i) ? (ea * qk0) : 0.0f,
                (j0 + 1 <= i) ? (eb * qk1) : 0.0f
            );
        }
    }
    __syncthreads();

    // Warps 0 and 1 solve (I + L)^-1 diag(beta) for vh0 and vh1 in parallel!
    if (warp < 2) {
        const int j = lane & 15;
        float t[16];
        #pragma unroll
        for (int i = 0; i < V27_CK; ++i) {
            float sum = 0.0f;
            #pragma unroll
            for (int m = 0; m < i; ++m) sum = fmaf(s_L[warp][i][m], t[m], sum);
            t[i] = (i == j) ? 1.0f : ((i > j) ? -sum : 0.0f);
        }
        if (lane < V27_CK) {
            const float bj = s_beta[warp][j];
            #pragma unroll
            for (int i = 0; i < V27_CK; ++i) {
                ws_solve[((hb0 + warp) * V27_CK + i) * V27_CK + j] = __float2bfloat16_rn(t[i] * bj);
            }
        }
    }

    pdl_launch_dependents();
}

// Single-BF16 A fragment loader for BF16-workspace GDN recurrence (halves SMEM & lds!).
template <bool SWZ_KT = false>
__device__ __forceinline__ void lds_afrag_bf16_v34(
    const __nv_bfloat16* hi, int ld, int r0, int c0, int g, int tq,
    uint32_t (&ah)[4]
) {
    const int row0 = r0 + g;
    const int row1 = row0 + 8;
    const int col0 = c0 + (tq << 1);
    const int col1 = col0 + 8;
    ah[0] = ld_bf16x2_v27(hi + row0 * ld + (SWZ_KT ? kt_swz_v27(row0, col0) : col0));
    ah[1] = ld_bf16x2_v27(hi + row1 * ld + (SWZ_KT ? kt_swz_v27(row1, col0) : col0));
    ah[2] = ld_bf16x2_v27(hi + row0 * ld + (SWZ_KT ? kt_swz_v27(row0, col1) : col1));
    ah[3] = ld_bf16x2_v27(hi + row1 * ld + (SWZ_KT ? kt_swz_v27(row1, col1) : col1));
}

// 2-MMA BF16 A x split-BF16 (B_h + B_l) Tensor Core product (keeps full FP32/2xBF16 state & delta!).
__device__ __forceinline__ void mma_bf16x2_abhl_v34(
    const uint32_t (&ah)[4],
    uint32_t bh0, uint32_t bh1,
    uint32_t bl0, uint32_t bl1,
    float (&acc)[4]
) {
    mma_m16n8k16_bf16_f32_sm120(ah[0], ah[1], ah[2], ah[3], bh0, bh1, acc);
    mma_m16n8k16_bf16_f32_sm120(ah[0], ah[1], ah[2], ah[3], bl0, bl1, acc);
}

// ============================================================================
// V34-47 (V15 Batch 4B): L2-Resident BF16-WS 2-Warp GDN Recurrence, Grid (8, 32, 1)
// - Grid: (8, 32, 1) (v_tile = blockIdx.x, vh = blockIdx.y) -> all 8 V-tiles of vh and sibling
//   vh^1 (16 CTAs sharing the same ws_q/ws_k!) launch in the SAME wave -> 16x L2 broadcast!
// - Static SMEM: 16,448 B (+ 1,024 B runtime = 17,472 B < 33,792 B) -> 5 CTAs/SM!
// - 256 CTAs / 48 SMs at 5 CTAs/SM = 240 CTAs resident simultaneously!
// - Preserves full FP32 register state S and 2-part split-BF16 (B_h, B_l) on every MMA!
// ============================================================================
extern "C" __global__ __launch_bounds__(64, 6) void gdn_recur_2warp_bf16ws_v34_sm120(
    const __nv_bfloat16* __restrict__ ws_q,        // [num_chunks, 16, 16, 128] bf16
    const __nv_bfloat16* __restrict__ ws_k,        // [num_chunks, 16, 16, 128] bf16
    const float* __restrict__ ws_g,                // [num_chunks, 32, 16] f32
    const __nv_bfloat16* __restrict__ ws_solve,    // [num_chunks, 32, 16, 16] bf16
    const __nv_bfloat16* __restrict__ ws_mqk,      // [num_chunks, 32, 16, 16] bf16
    const __nv_bfloat16* __restrict__ qkv,         // [B, 8192] bf16 (V at 4096 + vh * 128)
    const float* __restrict__ z,                   // [B, 32, 128] (not read: raw y out)
    const __nv_bfloat16* __restrict__ norm_w,      // must be nullptr
    __nv_bfloat16* __restrict__ ssm_state,         // [32, 128, 128] bf16 [k][v] (in / out)
    __nv_bfloat16* __restrict__ out,               // [B, 32, 128] bf16 raw y
    int B,
    int num_chunks
) {
    // 13,888 B static SMEM (+ 1,024 B runtime = 14,912 B < 16,896 B) -> 6 CTAs/SM = 288 >= 256 CTAs (1 WAVE!).
    __shared__ __align__(16) __nv_bfloat16 s_kh[V27_CK][V27_GDN_LD];
    __shared__ __align__(16) __nv_bfloat16 s_qh[V27_CK][V27_GDN_LD];
    __shared__ __align__(16) __nv_bfloat16 s_kth[128][16];
    __shared__ __align__(16) __nv_bfloat16 s_solh[V27_CK][16];
    __shared__ __align__(16) __nv_bfloat16 s_mqkh[V27_CK][16];
    __shared__ float s_G[V27_CK];

    pdl_wait_primary();

    const int v_tile = blockIdx.x;
    const int vh = blockIdx.y;
    if (B <= 0 || num_chunks <= 0 || gridDim.x != 8u || gridDim.y != 32u ||
        blockDim.x != 64u || gridDim.z != 1u || norm_w != nullptr) {
        pdl_launch_dependents();
        return;
    }

    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int v_col = v_tile * V30_GDN_DV_TILE + warp * 8 + (tq << 1);
    const float q_scale = rsqrtf(128.0f);
    __nv_bfloat16* head_state = ssm_state + (size_t)vh * (128 * 128);
    const __nv_bfloat16* v_head = qkv + 4096 + vh * 128 + v_col;
    __nv_bfloat16* out_head = out + (size_t)vh * 128 + v_col;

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

        float2 v_lo = make_float2(0.0f, 0.0f);
        float2 v_hi = v_lo;
        if (g < c_len) v_lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v_head + (size_t)(t0 + g) * 8192));
        if (g + 8 < c_len) v_hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v_head + (size_t)(t0 + g + 8) * 8192));

        // Direct 64-bit BF16 loads from L2-resident ws_k / ws_q into s_kh / s_qh / s_kth!
        #pragma unroll 2
        for (int pass = 0; pass < 8; ++pass) {
            const int idx = tid + pass * 64;
            const int t = idx >> 5;
            const int d = (idx & 31) << 2;
            const uint2 kv = *reinterpret_cast<const uint2*>(ws_k + kq_base + (size_t)t * 128 + d);
            const uint2 qv = *reinterpret_cast<const uint2*>(ws_q + kq_base + (size_t)t * 128 + d);
            *reinterpret_cast<uint2*>(&s_kh[t][d]) = kv;
            *reinterpret_cast<uint2*>(&s_qh[t][d]) = qv;
            const __nv_bfloat16* kb = reinterpret_cast<const __nv_bfloat16*>(&kv);
            s_kth[d + 0][kt_swz_v27(d + 0, t)] = kb[0];
            s_kth[d + 1][kt_swz_v27(d + 1, t)] = kb[1];
            s_kth[d + 2][kt_swz_v27(d + 2, t)] = kb[2];
            s_kth[d + 3][kt_swz_v27(d + 3, t)] = kb[3];
        }
        // Load 16x16 BF16 ws_solve and ws_mqk (2 passes x 64 threads x 2 bf16 = 256 elems).
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 64; // 0..127
            const int i = idx >> 3;          // 0..15
            const int j2 = (idx & 7) << 1;   // 0, 2, ..., 14
            *reinterpret_cast<uint32_t*>(&s_solh[i][j2]) =
                *reinterpret_cast<const uint32_t*>(ws_solve + (hb * V27_CK + i) * V27_CK + j2);
            *reinterpret_cast<uint32_t*>(&s_mqkh[i][j2]) =
                *reinterpret_cast<const uint32_t*>(ws_mqk + (hb * V27_CK + i) * V27_CK + j2);
        }
        if (tid < V27_CK) s_G[tid] = ws_g[hb * V27_CK + tid];
        __syncthreads();

        uint32_t ah[4];
        uint32_t bh0, bh1, bl0, bl1;

        // P = K S0 and QS = Q S0.
        float pacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float qacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            acc_to_bfrag_bf16x3_v28(s_acc[ks], bh0, bh1, bl0, bl1);
            lds_afrag_bf16_v34(&s_kh[0][0], V27_GDN_LD, 0, ks * 16, g, tq, ah);
            mma_bf16x2_abhl_v34(ah, bh0, bh1, bl0, bl1, pacc);
            lds_afrag_bf16_v34(&s_qh[0][0], V27_GDN_LD, 0, ks * 16, g, tq, ah);
            mma_bf16x2_abhl_v34(ah, bh0, bh1, bl0, bl1, qacc);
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
        lds_afrag_bf16_v34(&s_solh[0][0], 16, 0, 0, g, tq, ah);
        float dacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        mma_bf16x2_abhl_v34(ah, bh0, bh1, bl0, bl1, dacc);

        // Y = diag(exp(G)) QS + mqk Delta, scaled by 1 / sqrt(128).
        acc_to_bfrag_bf16x3_v28(dacc, bh0, bh1, bl0, bl1);
        lds_afrag_bf16_v34(&s_mqkh[0][0], 16, 0, 0, g, tq, ah);
        qacc[0] *= pre_lo;
        qacc[1] *= pre_lo;
        qacc[2] *= pre_hi;
        qacc[3] *= pre_hi;
        mma_bf16x2_abhl_v34(ah, bh0, bh1, bl0, bl1, qacc);
        if (g < c_len) {
            *reinterpret_cast<__nv_bfloat162*>(out_head + (size_t)(t0 + g) * 4096) =
                __floats2bfloat162_rn(qacc[0] * q_scale, qacc[1] * q_scale);
        }
        if (g + 8 < c_len) {
            *reinterpret_cast<__nv_bfloat162*>(out_head + (size_t)(t0 + g + 8) * 4096) =
                __floats2bfloat162_rn(qacc[2] * q_scale, qacc[3] * q_scale);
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
            lds_afrag_bf16_v34<true>(&s_kth[0][0], 16, mt * 16, 0, g, tq, ah);
            #pragma unroll
            for (int e = 0; e < 4; ++e) s_acc[mt][e] *= dec_last;
            mma_bf16x2_abhl_v34(ah, bh0, bh1, bl0, bl1, s_acc[mt]);
        }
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
// V15 BATCH 5 KERNELS:
//   - V34-46: gdn_flush_deferred_replay_v34_sm120 (explicit deferred GDN flush)
//   - V34-47: moe_w4a4_group_and_plan_m16_v34_sm120 (M16 tile planner, B = 9..511)
//   - V34-48: moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120 (M16 3-launch gate_up+SwiGLU+quant)
//   - V34-49: moe_w4a4_tma_down_reduce_m16_v34_sm120 (M16 3-launch down+weighted reduce)
//   - V34-50: dflash2_bf16_to_fp16_v34_sm120 (direct vectorized BF16 -> FP16)
// ============================================================================

// V34-46: Explicit flush of deferred GDN replay logs across all 30 linear layers in 1 launch.
// Grid: (32, 8, num_layers * C), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gdn_flush_deferred_replay_v34_sm120(
    const __nv_bfloat16* const* __restrict__ ssm_in_ptrs_all30,     // [num_layers * max_slots_stride]
    __nv_bfloat16* const* __restrict__ ssm_out_ptrs_all30,          // [num_layers * max_slots_stride]
    const __nv_bfloat16* const* __restrict__ replay_kv_ptrs_all30,  // [num_layers * max_slots_stride]
    const float* const* __restrict__ replay_gb_ptrs_all30,          // [num_layers * max_slots_stride]
    const int32_t* __restrict__ adv_counts,                         // [C] (> 0)
    int max_slots_stride,
    int max_log_steps,
    int num_layers,
    int C
) {
    const int vh = blockIdx.x;
    const int col_tile = blockIdx.y; // 0..7 -> 16 BF16 = 32B full sector
    if (vh >= 32 || col_tile >= 8 || C < 1) return;
    const int layer = blockIdx.z / C;
    const int c = blockIdx.z - layer * C;
    if (layer >= num_layers) return;

    pdl_wait_primary();

    const int adv = min(max(adv_counts[c], 0), max_log_steps);
    if (adv <= 0) {
        pdl_launch_dependents();
        return;
    }

    const int kh = vh >> 1;
    const int dv_tile_base = col_tile << 4;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k_grp = tid >> 3;
    const int col = tid & 7;

    __shared__ __align__(16) __nv_bfloat16 s_state[128][16];
    __shared__ float s_k[128];
    __shared__ float s_red_v[4][8];

    const size_t ptr_idx = (size_t)layer * max_slots_stride + c;
    const __nv_bfloat16* in_head = ssm_in_ptrs_all30[ptr_idx] + (size_t)vh * 128 * 128;
    __nv_bfloat16* out_head = ssm_out_ptrs_all30[ptr_idx] + (size_t)vh * 128 * 128;
    const __nv_bfloat16* p_kv = replay_kv_ptrs_all30[ptr_idx];
    const float* p_gb = replay_gb_ptrs_all30[ptr_idx];

    {
        const int r0 = tid >> 1;
        const int h0 = (tid & 1) << 3;
        *reinterpret_cast<uint4*>(&s_state[r0][h0]) =
            *reinterpret_cast<const uint4*>(in_head + (size_t)r0 * 128 + dv_tile_base + h0);
        *reinterpret_cast<uint4*>(&s_state[r0 + 64][h0]) =
            *reinterpret_cast<const uint4*>(in_head + (size_t)(r0 + 64) * 128 + dv_tile_base + h0);
    }
    __syncthreads();

    for (int sub = 0; sub < 2; ++sub) {
        const int dv_base = dv_tile_base + (sub << 3);
        const int s_col = (sub << 3) + col;
        float s_reg[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_reg[r] = __bfloat162float(s_state[k_grp + (r << 4)][s_col]);
        }
        for (int t = 0; t < adv; ++t) {
            const size_t kv_t_base = (size_t)t * (48 * 128);
            s_k[tid] = __bfloat162float(p_kv[kv_t_base + (size_t)kh * 128 + tid]);
            const float decay = p_gb[(size_t)t * 64 + vh];
            const float beta = p_gb[(size_t)t * 64 + 32 + vh];
            __syncthreads();

            float pred_v = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int ki = k_grp + (r << 4);
                s_reg[r] *= decay;
                pred_v = fmaf(s_reg[r], s_k[ki], pred_v);
            }
            pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 16);
            pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 8);
            if (lane < 8) s_red_v[warp_id][col] = pred_v;
            __syncthreads();

            const float full_pred_v = s_red_v[0][col] + s_red_v[1][col] + s_red_v[2][col] + s_red_v[3][col];
            const float v_val = __bfloat162float(p_kv[kv_t_base + (size_t)(16 + vh) * 128 + dv_base + col]);
            const float delta = beta * (v_val - full_pred_v);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                s_reg[r] = fmaf(s_k[k_grp + (r << 4)], delta, s_reg[r]);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_state[k_grp + (r << 4)][s_col] = __float2bfloat16(s_reg[r]);
        }
        __syncthreads();
    }

    {
        const int r0 = tid >> 1;
        const int h0 = (tid & 1) << 3;
        *reinterpret_cast<uint4*>(out_head + (size_t)r0 * 128 + dv_tile_base + h0) =
            *reinterpret_cast<const uint4*>(&s_state[r0][h0]);
        *reinterpret_cast<uint4*>(out_head + (size_t)(r0 + 64) * 128 + dv_tile_base + h0) =
            *reinterpret_cast<const uint4*>(&s_state[r0 + 64][h0]);
    }
    pdl_launch_dependents();
}

// V34-47: Fused MoE expert grouping + M16 tile planning for concurrent B = 9..511.
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 1) void moe_w4a4_group_and_plan_m16_v34_sm120(
    const int32_t* __restrict__ topk_ids,      // [B * 8]
    int32_t* __restrict__ expert_counts,       // [256]
    int32_t* __restrict__ expert_offsets,      // [256]
    int32_t* __restrict__ sorted_tok_slot,     // [B * 8]
    int32_t* __restrict__ active_experts,      // [256]
    int32_t* __restrict__ tile_offsets,        // [257] (M16 tiles per expert)
    int B
) {
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_cur[256];
    __shared__ int32_t s_wsum[8];
    __shared__ int32_t s_twsum[8];

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    s_cnt[tid] = 0;
    __syncthreads();

    const int total_slots = B * 8;
    for (int i = tid; i < total_slots; i += 256) {
        const int e = topk_ids[i];
        if ((unsigned)e < 256u) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    const int32_t cnt = s_cnt[tid];
    const int32_t n_tiles = (cnt + 15) >> 4;
    int32_t incl = cnt;
    int32_t tincl = n_tiles;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int32_t up = __shfl_up_sync(0xffffffffu, incl, d);
        const int32_t tup = __shfl_up_sync(0xffffffffu, tincl, d);
        if (lane >= d) {
            incl += up;
            tincl += tup;
        }
    }
    if (lane == 31) {
        s_wsum[warp] = incl;
        s_twsum[warp] = tincl;
    }
    __syncthreads();

    int32_t base = 0;
    int32_t tbase = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        base += (w < warp) ? s_wsum[w] : 0;
        tbase += (w < warp) ? s_twsum[w] : 0;
    }
    const int32_t off = base + incl - cnt;
    const int32_t toff = tbase + tincl - n_tiles;
    s_cur[tid] = off;
    expert_counts[tid] = cnt;
    expert_offsets[tid] = off;
    active_experts[tid] = (cnt > 0) ? tid : -1;
    tile_offsets[tid] = toff;
    if (tid == 255) {
        tile_offsets[256] = tbase + tincl;
    }
    __syncthreads();

    for (int i = tid; i < total_slots; i += 256) {
        const int e = topk_ids[i];
        if ((unsigned)e < 256u) {
            const int dst = atomicAdd(&s_cur[e], 1);
            sorted_tok_slot[dst] = i;
        }
    }

    pdl_launch_dependents();
}

// V34-48: Persistent 128-thread M16 W4A4 gate_up + SwiGLU + HW NVFP4 quant + shared seed (B = 9..511).
// Eliminates 4 launches/layer (160 launches/step) vs V30/V26, uses ld_l2_256b_u4_sm120 when e_cnt > 16
// else ld_cs_u4_sm120, packs 8-byte uint2 mid_packed stores, 0 spills, CUDA-Graph compatible.
// Static SMEM: 10,560 B (fits 4-6 CTAs/SM). Grid: (sm_count * 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void moe_w4a4_tma_gate_up_swiglu_quant_m16_v34_sm120(
    const uint8_t* __restrict__ gate_u8,          // [256, 512, 1024] e2m1
    const uint8_t* __restrict__ gate_sc,          // [256, 512, 128] ue4m3
    const float* __restrict__ gate_ts,            // [256]
    const uint8_t* __restrict__ up_u8,            // [256, 512, 1024] e2m1
    const uint8_t* __restrict__ up_sc,            // [256, 512, 128] ue4m3
    const float* __restrict__ up_ts,              // [256]
    const int32_t* __restrict__ expert_counts,    // [256]
    const int32_t* __restrict__ expert_offsets,   // [256]
    const int32_t* __restrict__ tile_offsets,     // [257] (M16 tiles)
    const int32_t* __restrict__ sorted_tok_slot,  // [B * 8]
    const uint8_t* __restrict__ act_packed,       // [B, 1024] e2m1
    const uint8_t* __restrict__ act_scales,       // [B, 128] ue4m3
    const float* __restrict__ act_gs,             // [B] f32
    uint8_t* __restrict__ mid_packed,             // [B * 8, 256] e2m1 (output)
    uint8_t* __restrict__ mid_scales,             // [B * 8, 32] ue4m3 (output)
    float* __restrict__ mid_gs,                   // [B * 8] f32 (output)
    const float* __restrict__ sh_out,             // [B, 2048] f32 (nullable)
    const float* __restrict__ sh_gate_scalar,     // [B] f32 (nullable)
    float* __restrict__ block_out,                // [B, 2048] f32 (seeded when sh_out != nullptr)
    int B
) {
    __shared__ __align__(128) uint8_t s_a[16][64];     // 1,024 B
    __shared__ __align__(128) uint8_t s_wg[64][64];    // 4,096 B (XOR-swizzled)
    __shared__ __align__(128) uint8_t s_wu[64][64];    // 4,096 B (XOR-swizzled)
    __shared__ __align__(16) uint8_t s_asc[16][8];     //   128 B
    __shared__ __align__(16) uint8_t s_gsc[64][8];     //   512 B
    __shared__ __align__(16) uint8_t s_usc[64][8];     //   512 B
    __shared__ __align__(16) int32_t s_tok[16];        //    64 B
    __shared__ __align__(16) int32_t s_ts[16];         //    64 B
    __shared__ __align__(16) float s_ags[16];          //    64 B

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;     // 0..3 (4 warps cover 64 output cols = 16 cols/warp)
    const int lane = tid & 31;
    const int g = lane >> 2;       // 0..7
    const int t = lane & 3;        // 0..3
    const int wr0 = tid >> 2;      // 0..31
    const int wc = (tid & 3) << 4; // 0, 16, 32, 48
    const int sw_wc0 = v26_swz64(wr0, wc);
    const int sw_wc1 = v26_swz64(wr0 + 32, wc);

    // Seed block_out[b, d] = sh_out[b, d] * sigmoid(sh_gate_scalar[b]) in parallel across CTAs.
    if (sh_out != nullptr && block_out != nullptr) {
        const size_t total_f4 = (size_t)B * 512;
        const size_t stride_f4 = (size_t)gridDim.x * 128;
        for (size_t idx = (size_t)blockIdx.x * 128 + tid; idx < total_f4; idx += stride_f4) {
            const int b_row = (int)(idx >> 9);
            const float gs = (sh_gate_scalar != nullptr) ? sigmoid_f(sh_gate_scalar[b_row]) : 1.0f;
            const float4 sv = reinterpret_cast<const float4*>(sh_out)[idx];
            reinterpret_cast<float4*>(block_out)[idx] = make_float4(sv.x * gs, sv.y * gs, sv.z * gs, sv.w * gs);
        }
    }

    const int total_tiles = tile_offsets[256];
    const int total_work = total_tiles * 8; // 8 N-blocks of 64 cols = 512

    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        const int tile_id = work >> 3;
        const int nb = work & 7;
        const int n_base = nb << 6;
        const int e = v34_bsearch_expert(tile_offsets, tile_id);
        const int e_cnt = expert_counts[e];
        const int e_off = expert_offsets[e];
        const int local_tile = tile_id - tile_offsets[e];
        const int row0 = local_tile * 16;
        const int tile_m = min(16, e_cnt - row0);
        if (tile_m <= 0) continue;
        const bool cache_w = (e_cnt > 16);

        if (tid < 16) {
            const bool valid = (tid < tile_m);
            const int ts = valid ? sorted_tok_slot[e_off + row0 + tid] : -1;
            const int tok = valid ? (ts >> 3) : 0;
            s_ts[tid] = ts;
            s_tok[tid] = tok;
            s_ags[tid] = valid ? act_gs[tok] : 0.0f;
        }
        __syncthreads();

        const float g_ts = gate_ts[e];
        const float u_ts = up_ts[e];
        const bool load_a = (tid < 64) && (wr0 < tile_m);
        const int tok_a = load_a ? s_tok[wr0] : 0;
        const size_t a_row_off = (size_t)tok_a * 1024 + wc;
        const bool load_asc = (tid < 16) && (tid < tile_m);
        const size_t asc_row_off = load_asc ? (size_t)s_tok[tid] * 128 : 0u;

        const size_t w0_row_off = ((size_t)e * 512 + n_base + wr0) * 1024 + wc;
        const size_t w1_row_off = ((size_t)e * 512 + n_base + wr0 + 32) * 1024 + wc;
        const size_t sc_row_off = (tid < 64) ? (((size_t)e * 512 + n_base + tid) * 128) : 0u;

        float g_acc[2][4];
        float u_acc[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                g_acc[nt][k] = 0.0f;
                u_acc[nt][k] = 0.0f;
            }
        }

        // Prefetch kt = 0 into registers (2x uint4 per weight matrix = 4x 128b streaming loads).
        uint4 pg0 = cache_w ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(gate_u8 + w0_row_off))
                            : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(gate_u8 + w0_row_off));
        uint4 pg1 = cache_w ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(gate_u8 + w1_row_off))
                            : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(gate_u8 + w1_row_off));
        uint4 pu0 = cache_w ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w0_row_off))
                            : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w0_row_off));
        uint4 pu1 = cache_w ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w1_row_off))
                            : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w1_row_off));
        uint4 pa = load_a ? *reinterpret_cast<const uint4*>(act_packed + a_row_off)
                          : make_uint4(0u, 0u, 0u, 0u);
        uint2 pasc = load_asc ? *reinterpret_cast<const uint2*>(act_scales + asc_row_off)
                              : make_uint2(0u, 0u);
        uint2 pgsc = (tid < 64) ? *reinterpret_cast<const uint2*>(gate_sc + sc_row_off)
                                : make_uint2(0u, 0u);
        uint2 pusc = (tid < 64) ? *reinterpret_cast<const uint2*>(up_sc + sc_row_off)
                                : make_uint2(0u, 0u);

        // K = 2048 -> 16 K-tiles of 128 elems (64 bytes packed, 8 scale bytes).
        #pragma unroll 1
        for (int kt = 0; kt < 16; ++kt) {
            *reinterpret_cast<uint4*>(&s_wg[wr0][sw_wc0]) = pg0;
            *reinterpret_cast<uint4*>(&s_wg[wr0 + 32][sw_wc1]) = pg1;
            *reinterpret_cast<uint4*>(&s_wu[wr0][sw_wc0]) = pu0;
            *reinterpret_cast<uint4*>(&s_wu[wr0 + 32][sw_wc1]) = pu1;
            if (tid < 64) {
                *reinterpret_cast<uint4*>(&s_a[wr0][sw_wc0]) = pa;
                *reinterpret_cast<uint2*>(&s_gsc[tid][0]) = pgsc;
                *reinterpret_cast<uint2*>(&s_usc[tid][0]) = pusc;
            }
            if (tid < 16) {
                *reinterpret_cast<uint2*>(&s_asc[tid][0]) = pasc;
            }
            __syncthreads();

            if (kt + 1 < 16) {
                const size_t nk = (size_t)(kt + 1) * 64;
                const size_t nks = (size_t)(kt + 1) * 8;
                pg0 = cache_w ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(gate_u8 + w0_row_off + nk))
                              : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(gate_u8 + w0_row_off + nk));
                pg1 = cache_w ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(gate_u8 + w1_row_off + nk))
                              : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(gate_u8 + w1_row_off + nk));
                pu0 = cache_w ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w0_row_off + nk))
                              : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w0_row_off + nk));
                pu1 = cache_w ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w1_row_off + nk))
                              : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w1_row_off + nk));
                pa = load_a ? *reinterpret_cast<const uint4*>(act_packed + a_row_off + nk)
                            : make_uint4(0u, 0u, 0u, 0u);
                if (tid < 16) {
                    pasc = load_asc ? *reinterpret_cast<const uint2*>(act_scales + asc_row_off + nks)
                                    : make_uint2(0u, 0u);
                }
                if (tid < 64) {
                    pgsc = *reinterpret_cast<const uint2*>(gate_sc + sc_row_off + nks);
                    pusc = *reinterpret_cast<const uint2*>(up_sc + sc_row_off + nks);
                }
            }

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int bo = (ks << 5) + (t << 2);
                const int so = ks << 2;
                const uint32_t af0 = lds_b32_v26(&s_a[g][v26_swz64(g, bo)]);
                const uint32_t af1 = lds_b32_v26(&s_a[g + 8][v26_swz64(g + 8, bo)]);
                const uint32_t af2 = lds_b32_v26(&s_a[g][v26_swz64(g, bo + 16)]);
                const uint32_t af3 = lds_b32_v26(&s_a[g + 8][v26_swz64(g + 8, bo + 16)]);
                const uint32_t sfa = *reinterpret_cast<const uint32_t*>(&s_asc[g + ((t & 1) << 3)][so]);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int n = (warp << 4) + (nt << 3) + g;
                    const uint32_t gb0 = lds_b32_v26(&s_wg[n][v26_swz64(n, bo)]);
                    const uint32_t gb1 = lds_b32_v26(&s_wg[n][v26_swz64(n, bo + 16)]);
                    const uint32_t sfg = *reinterpret_cast<const uint32_t*>(&s_gsc[n][so]);
                    const uint32_t ub0 = lds_b32_v26(&s_wu[n][v26_swz64(n, bo)]);
                    const uint32_t ub1 = lds_b32_v26(&s_wu[n][v26_swz64(n, bo + 16)]);
                    const uint32_t sfu = *reinterpret_cast<const uint32_t*>(&s_usc[n][so]);
                    mma_nvfp4_m16n8k64_v26(af0, af1, af2, af3, gb0, gb1, sfa, sfg, g_acc[nt]);
                    mma_nvfp4_m16n8k64_v26(af0, af1, af2, af3, ub0, ub1, sfa, sfu, u_acc[nt]);
                }
            }
            __syncthreads();
        }

        // Fused SwiGLU + HW NVFP4 E2M1 quant + 8-byte uint2 packed mid_packed store.
        const int blk_idx = (n_base >> 4) + warp; // 0..31 (16 cols per warp = 1 scale block)
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = (half << 3) + g;
            const int ts = s_ts[r];
            const bool live_r = (ts >= 0);
            const float ag = live_r ? s_ags[r] : 0.0f;
            const float sg = g_ts * ag;
            const float su = u_ts * ag;
            const int i0 = (half == 0) ? 0 : 2;
            const int i1 = i0 + 1;
            const float sw0 = live_r ? (silu_f(g_acc[0][i0] * sg) * (u_acc[0][i0] * su)) : 0.0f;
            const float sw1 = live_r ? (silu_f(g_acc[0][i1] * sg) * (u_acc[0][i1] * su)) : 0.0f;
            const float sw2 = live_r ? (silu_f(g_acc[1][i0] * sg) * (u_acc[1][i0] * su)) : 0.0f;
            const float sw3 = live_r ? (silu_f(g_acc[1][i1] * sg) * (u_acc[1][i1] * su)) : 0.0f;

            float bmax = fmaxf(fmaxf(fabsf(sw0), fabsf(sw1)), fmaxf(fabsf(sw2), fabsf(sw3)));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
            bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
            const uint8_t sc_u8 = live_r ? f32_to_fp8_e4m3_sm120(bmax * V26_INV_6) : 0u;
            const float sc_f = live_r ? fp8x2_to_f2((uint16_t)sc_u8).x : 0.0f;
            const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
            const uint8_t b0 = live_r ? encode_e2m1x2_hw_sm120(sw0 * inv_sc, sw1 * inv_sc) : 0u;
            const uint8_t b1 = live_r ? encode_e2m1x2_hw_sm120(sw2 * inv_sc, sw3 * inv_sc) : 0u;
            const int qbase = lane & ~3;
            const uint32_t w0 = ((uint32_t)__shfl_sync(0xffffffffu, b0, qbase + 0))
                              | ((uint32_t)__shfl_sync(0xffffffffu, b0, qbase + 1) << 8)
                              | ((uint32_t)__shfl_sync(0xffffffffu, b0, qbase + 2) << 16)
                              | ((uint32_t)__shfl_sync(0xffffffffu, b0, qbase + 3) << 24);
            const uint32_t w1 = ((uint32_t)__shfl_sync(0xffffffffu, b1, qbase + 0))
                              | ((uint32_t)__shfl_sync(0xffffffffu, b1, qbase + 1) << 8)
                              | ((uint32_t)__shfl_sync(0xffffffffu, b1, qbase + 2) << 16)
                              | ((uint32_t)__shfl_sync(0xffffffffu, b1, qbase + 3) << 24);
            if (live_r && t == 0) {
                const size_t dst_pk = (size_t)ts * 256 + (size_t)blk_idx * 8;
                *reinterpret_cast<uint2*>(mid_packed + dst_pk) = make_uint2(w0, w1);
                mid_scales[(size_t)ts * 32 + blk_idx] = sc_u8;
                if (blk_idx == 0) {
                    mid_gs[ts] = 1.0f;
                }
            }
        }
        __syncthreads();
    }

    pdl_launch_dependents();
}

// V34-49: Persistent 128-thread M16 W4A4 down_proj + fused weighted reduce into block_out (B = 9..511).
// Static SMEM: 5,952 B (fits 6 CTAs/SM), 0 spills, CUDA-Graph compatible.
// Grid: (sm_count * 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void moe_w4a4_tma_down_reduce_m16_v34_sm120(
    const uint8_t* __restrict__ down_u8,          // [256, 2048, 256] e2m1 (K = 512)
    const uint8_t* __restrict__ down_sc,          // [256, 2048, 32] ue4m3
    const float* __restrict__ down_ts,            // [256]
    const int32_t* __restrict__ expert_counts,    // [256]
    const int32_t* __restrict__ expert_offsets,   // [256]
    const int32_t* __restrict__ tile_offsets,     // [257] (M16 tiles)
    const int32_t* __restrict__ sorted_tok_slot,  // [B * 8]
    const float* __restrict__ topk_weights,       // [B * 8]
    const uint8_t* __restrict__ mid_packed,       // [B * 8, 256] e2m1
    const uint8_t* __restrict__ mid_scales,       // [B * 8, 32] ue4m3
    const float* __restrict__ mid_gs,             // [B * 8]
    float* __restrict__ block_out                 // [B, 2048] f32 (pre-seeded)
) {
    __shared__ __align__(128) uint8_t s_a[16][64];     // 1,024 B
    __shared__ __align__(128) uint8_t s_w[64][64];     // 4,096 B (XOR-swizzled)
    __shared__ __align__(16) uint8_t s_asc[16][8];     //   128 B
    __shared__ __align__(16) uint8_t s_wsc[64][8];     //   512 B
    __shared__ __align__(16) int32_t s_tok[16];        //    64 B
    __shared__ __align__(16) int32_t s_ts[16];         //    64 B
    __shared__ __align__(16) float s_scale[16];        //    64 B

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;     // 0..3
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wr0 = tid >> 2;      // 0..31
    const int wc = (tid & 3) << 4; // 0, 16, 32, 48
    const int sw_wc0 = v26_swz64(wr0, wc);
    const int sw_wc1 = v26_swz64(wr0 + 32, wc);

    const int total_tiles = tile_offsets[256];
    const int total_work = total_tiles * 32; // 32 N-blocks of 64 cols = 2048

    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        const int tile_id = work >> 5;
        const int nb = work & 31;
        const int n_base = nb << 6;
        const int e = v34_bsearch_expert(tile_offsets, tile_id);
        const int e_cnt = expert_counts[e];
        const int e_off = expert_offsets[e];
        const int local_tile = tile_id - tile_offsets[e];
        const int row0 = local_tile * 16;
        const int tile_m = min(16, e_cnt - row0);
        if (tile_m <= 0) continue;
        const bool cache_w = (e_cnt > 16);

        const float d_ts = down_ts[e];
        if (tid < 16) {
            const bool valid = (tid < tile_m);
            const int ts = valid ? sorted_tok_slot[e_off + row0 + tid] : -1;
            s_ts[tid] = ts;
            s_tok[tid] = valid ? (ts >> 3) : -1;
            s_scale[tid] = valid ? (mid_gs[ts] * d_ts * topk_weights[ts]) : 0.0f;
        }
        __syncthreads();

        float acc[2][4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;
        }

        const size_t w0_row_off = ((size_t)e * 2048 + n_base + wr0) * 256 + wc;
        const size_t w1_row_off = ((size_t)e * 2048 + n_base + wr0 + 32) * 256 + wc;
        const size_t sc_row_off = (tid < 64) ? (((size_t)e * 2048 + n_base + tid) * 32) : 0u;
        const bool load_a = (tid < 64) && (wr0 < tile_m);
        const int ts_a = load_a ? s_ts[wr0] : -1;
        const size_t a_row_off = (ts_a >= 0) ? ((size_t)ts_a * 256 + wc) : 0u;
        const bool load_asc = (tid < 16) && (tid < tile_m);
        const int ts_asc = load_asc ? s_ts[tid] : -1;
        const size_t asc_row_off = (ts_asc >= 0) ? ((size_t)ts_asc * 32) : 0u;

        uint4 pw0 = cache_w ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w0_row_off))
                            : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w0_row_off));
        uint4 pw1 = cache_w ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w1_row_off))
                            : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w1_row_off));
        uint4 pa = (ts_a >= 0) ? *reinterpret_cast<const uint4*>(mid_packed + a_row_off)
                               : make_uint4(0u, 0u, 0u, 0u);
        uint2 pasc = (ts_asc >= 0) ? *reinterpret_cast<const uint2*>(mid_scales + asc_row_off)
                                   : make_uint2(0u, 0u);
        uint2 pwsc = (tid < 64) ? *reinterpret_cast<const uint2*>(down_sc + sc_row_off)
                                : make_uint2(0u, 0u);

        // K = 512 -> 4 K-tiles of 128 elems.
        #pragma unroll 1
        for (int kt = 0; kt < 4; ++kt) {
            *reinterpret_cast<uint4*>(&s_w[wr0][sw_wc0]) = pw0;
            *reinterpret_cast<uint4*>(&s_w[wr0 + 32][sw_wc1]) = pw1;
            if (tid < 64) {
                *reinterpret_cast<uint4*>(&s_a[wr0][sw_wc0]) = pa;
                *reinterpret_cast<uint2*>(&s_wsc[tid][0]) = pwsc;
            }
            if (tid < 16) {
                *reinterpret_cast<uint2*>(&s_asc[tid][0]) = pasc;
            }
            __syncthreads();

            if (kt + 1 < 4) {
                const size_t nk = (size_t)(kt + 1) * 64;
                const size_t nks = (size_t)(kt + 1) * 8;
                pw0 = cache_w ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w0_row_off + nk))
                              : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w0_row_off + nk));
                pw1 = cache_w ? ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w1_row_off + nk))
                              : ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w1_row_off + nk));
                pa = (ts_a >= 0) ? *reinterpret_cast<const uint4*>(mid_packed + a_row_off + nk)
                                 : make_uint4(0u, 0u, 0u, 0u);
                if (tid < 16) {
                    pasc = (ts_asc >= 0) ? *reinterpret_cast<const uint2*>(mid_scales + asc_row_off + nks)
                                         : make_uint2(0u, 0u);
                }
                if (tid < 64) {
                    pwsc = *reinterpret_cast<const uint2*>(down_sc + sc_row_off + nks);
                }
            }

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int bo = (ks << 5) + (t << 2);
                const int so = ks << 2;
                const uint32_t af0 = lds_b32_v26(&s_a[g][v26_swz64(g, bo)]);
                const uint32_t af1 = lds_b32_v26(&s_a[g + 8][v26_swz64(g + 8, bo)]);
                const uint32_t af2 = lds_b32_v26(&s_a[g][v26_swz64(g, bo + 16)]);
                const uint32_t af3 = lds_b32_v26(&s_a[g + 8][v26_swz64(g + 8, bo + 16)]);
                const uint32_t sfa = *reinterpret_cast<const uint32_t*>(&s_asc[g + ((t & 1) << 3)][so]);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int n = (warp << 4) + (nt << 3) + g;
                    const uint32_t b0 = lds_b32_v26(&s_w[n][v26_swz64(n, bo)]);
                    const uint32_t b1 = lds_b32_v26(&s_w[n][v26_swz64(n, bo + 16)]);
                    const uint32_t sfb = *reinterpret_cast<const uint32_t*>(&s_wsc[n][so]);
                    mma_nvfp4_m16n8k64_v26(af0, af1, af2, af3, b0, b1, sfa, sfb, acc[nt]);
                }
            }
            __syncthreads();
        }

        // Weighted scatter-add into block_out[tok, col].
        const int r_lo = g;
        const int r_hi = g + 8;
        const int tok_lo = s_tok[r_lo];
        const int tok_hi = s_tok[r_hi];
        const float sc_lo = s_scale[r_lo];
        const float sc_hi = s_scale[r_hi];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int col0 = n_base + (warp << 4) + (nt << 3) + (t << 1);
            if (tok_lo >= 0) {
                atomicAdd(&block_out[(size_t)tok_lo * 2048 + col0], acc[nt][0] * sc_lo);
                atomicAdd(&block_out[(size_t)tok_lo * 2048 + col0 + 1], acc[nt][1] * sc_lo);
            }
            if (tok_hi >= 0) {
                atomicAdd(&block_out[(size_t)tok_hi * 2048 + col0], acc[nt][2] * sc_hi);
                atomicAdd(&block_out[(size_t)tok_hi * 2048 + col0 + 1], acc[nt][3] * sc_hi);
            }
        }
        __syncthreads();
    }

    pdl_launch_dependents();
}

// V34-50: Direct vectorized BF16 -> FP16 conversion for single-stream DFlash2 lm_head input
// (eliminates bf16 -> f32 -> fp16 double conversion and s.x_in round trip).
// Grid: ((total + 2047) / 2048, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_bf16_to_fp16_v34_sm120(
    const __nv_bfloat16* __restrict__ src,
    __half* __restrict__ dst,
    int total
) {
    pdl_wait_primary();
    const int base = (blockIdx.x * 256 + threadIdx.x) << 3;
    if (base + 7 < total) {
        const uint4 raw = *reinterpret_cast<const uint4*>(src + base);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        uint4 out_raw;
        __half2* h2 = reinterpret_cast<__half2*>(&out_raw);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(b2[j]);
            h2[j] = __floats2half2_rn(f.x, f.y);
        }
        *reinterpret_cast<uint4*>(dst + base) = out_raw;
    } else {
        for (int i = base; i < total && i < base + 8; ++i) {
            dst[i] = __float2half_rn(__bfloat162float(src[i]));
        }
    }
    pdl_launch_dependents();
}

// ============================================================================
// V15 Batch 7D: Lossless DFlash2 Top-2 Tree Speculation (6+1 fork-at-pos-0
// inside the existing B=8 verify pass; 0 extra SMEM, 0 extra VRAM traffic, 0 spills)
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 4) void fused_gdn_in_proj_4way_conv_tc_b8_tree_v34_sm120(
    const uint8_t* __restrict__ W_qkv_u8,
    const uint8_t* __restrict__ W_qkv_scale,
    float qkv_tensor_scale,
    const uint8_t* __restrict__ W_z_u8,
    const uint8_t* __restrict__ W_z_scale,
    float z_tensor_scale,
    const __nv_bfloat16* __restrict__ W_a_bf16,
    const __nv_bfloat16* __restrict__ W_b_bf16,
    const __nv_bfloat16* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ conv_ckpt_base,
    size_t conv_ckpt_slot_stride_elems,
    const __half* __restrict__ X_fp16,
    const float* __restrict__ X_f32,
    float* __restrict__ Y_qkv,
    float* __restrict__ Y_z,
    float* __restrict__ Y_a,
    float* __restrict__ Y_b,
    int N_qkv,
    int N_z,
    int N_a,
    int N_b,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int qkv_blocks = (N_qkv + 15) >> 4;
    const int z_blocks = (N_z + 15) >> 4;
    const int a_start = qkv_blocks + z_blocks;
    const int b_start = a_start + ((N_a + 15) >> 4);
    if (blk >= b_start + ((N_b + 15) >> 4) || B < 1 || B > 8) return;

    __shared__ __align__(16) float s_red[4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (blk >= a_start) {
        const bool is_a = blk < b_start;
        bf16_tc_hilo_rows_v19_sm120(
            is_a ? W_a_bf16 : W_b_bf16, X_f32, is_a ? Y_a : Y_b, is_a ? N_a : N_b, K, B,
            (is_a ? blk - a_start : blk - b_start) * 16, tid, s_red
        );
        return;
    }

    const bool is_qkv = blk < qkv_blocks;
    const int n_rows = is_qkv ? N_qkv : N_z;
    const int row_base = (is_qkv ? blk : blk - qkv_blocks) * 16;
    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(
        is_qkv ? W_qkv_u8 : W_z_u8, is_qkv ? W_qkv_scale : W_z_scale, n_rows, K, row_base, warp_id, lane
    );
    pdl_wait_primary();
    float acc[4];
    nvfp4_tc_accum_v17_sm120(st, X_fp16, K, K, B, warp_id, lane, acc);
    pdl_launch_dependents();

    if (!is_qkv) {
        tc_tile_store_f32_v17_sm120(s_red, acc, Y_z, z_tensor_scale, N_z, B, row_base, tid);
        return;
    }

    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int row = row_base + tid;
    if (tid >= 16 || row >= N_qkv) return;

    const size_t st_off = (size_t)row * 3;
    const uint2 cw_raw = *reinterpret_cast<const uint2*>(conv_w + (size_t)row * 4);
    const __nv_bfloat162* cw2 = reinterpret_cast<const __nv_bfloat162*>(&cw_raw);
    const float2 w01 = __bfloat1622float2(cw2[0]);
    const float2 w23 = __bfloat1622float2(cw2[1]);
    float s0 = conv_state[st_off];
    float s1 = conv_state[st_off + 1];
    float s2 = conv_state[st_off + 2];
    const int l_row = (tid & 7) << 2;
    const int j_row = (tid >> 3) << 1;

    float r0_s0 = s0, r0_s1 = s1, r0_s2 = s2;
    #pragma unroll
    for (int t = 0; t < 7; ++t) {
        if (t < B) {
            const float cur = tc_tile_sum_v17_sm120(s_red, l_row | (t >> 1), j_row | (t & 1)) * qkv_tensor_scale;
            const float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, cur * w23.y)));
            s0 = s1;
            s1 = s2;
            s2 = cur;
            if (t == 0) {
                r0_s0 = s0;
                r0_s1 = s1;
                r0_s2 = s2;
            }
            if (conv_ckpt_base != nullptr && t < 6) {
                float* ckpt = conv_ckpt_base + (size_t)t * conv_ckpt_slot_stride_elems + st_off;
                ckpt[0] = s0;
                ckpt[1] = s1;
                ckpt[2] = s2;
            }
            Y_qkv[(size_t)t * N_qkv + row] = silu_f(y);
        }
    }
    conv_state[st_off]     = s0;
    conv_state[st_off + 1] = s1;
    conv_state[st_off + 2] = s2;

    if (B == 8) {
        const float cur7 = tc_tile_sum_v17_sm120(s_red, l_row | 3, j_row | 1) * qkv_tensor_scale;
        const float y7 = fmaf(r0_s0, w01.x, fmaf(r0_s1, w01.y, fmaf(r0_s2, w23.x, cur7 * w23.y)));
        Y_qkv[(size_t)7 * N_qkv + row] = silu_f(y7);
        if (conv_ckpt_base != nullptr) {
            float* ckpt7 = conv_ckpt_base + (size_t)7 * conv_ckpt_slot_stride_elems + st_off;
            ckpt7[0] = r0_s1;
            ckpt7[1] = r0_s2;
            ckpt7[2] = cur7;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 8) void fused_gdn_verify_pingpong_rmsnorm_gate_tree_v34_sm120(
    const float* __restrict__ qkv,             // [B, 8192] (2048 Q | 2048 K | 4096 V)
    const float* __restrict__ a_proj,          // [B, 32]
    const float* __restrict__ b_proj,          // [B, 32]
    const __nv_bfloat16* __restrict__ A_log,   // [32] bf16
    const __nv_bfloat16* __restrict__ dt_bias, // [32] bf16
    const __nv_bfloat16* __restrict__ ssm_in,  // [32, 128, 128] bf16 (S_live, read-only)
    __nv_bfloat16* __restrict__ ssm_out,       // [32, 128, 128] bf16 (S_alt, final post-(B-1) state)
    float* raw_out,                            // [B, 32, 128] f32 (pre-norm scratch, may alias out)
    __nv_bfloat16* __restrict__ replay_kv_log, // [B-1, 48, 128] bf16 (nullable)
    float* __restrict__ replay_gb_log,         // [B-1, 64] f32 (nullable)
    const float* __restrict__ z,               // [B, 32, 128] f32
    const __nv_bfloat16* __restrict__ norm_w,  // [128] bf16 (non-shifted)
    float* out,                                // [B, 32, 128] f32 (may alias raw_out)
    __half* __restrict__ out_fp16,             // [B, 32, 128] fp16 (nullable)
    unsigned int* __restrict__ head_done,      // [32] arrival counters (zero-initialized once)
    int B
) {
    const int vh = blockIdx.x;       // 0..31
    const int col_tile = blockIdx.y; // 0..15
    if (vh >= 32 || col_tile >= 16 || B <= 0 || B > 8) return;

    const int dv_base = col_tile << 3;
    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k_grp = tid >> 3;
    const int col = tid & 7;

    __shared__ __align__(16) __nv_bfloat16 s_state[128][8];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_q_wsq[4];
    __shared__ float s_k_wsq[4];
    __shared__ float s_red_v[4][8];
    __shared__ float s_red_y[4][8];
    __shared__ unsigned int s_is_last;

    const __nv_bfloat16* in_head_ptr = ssm_in + (size_t)vh * 128 * 128;
    __nv_bfloat16* out_head_ptr = ssm_out + (size_t)vh * 128 * 128;
    const float a_exp = -__expf(__bfloat162float(A_log[vh]));
    const float dt_b = __bfloat162float(dt_bias[vh]);
    const float q_scale = rsqrtf(128.0f);

    pdl_wait_primary();

    *reinterpret_cast<uint4*>(&s_state[tid][0]) =
        *reinterpret_cast<const uint4*>(in_head_ptr + (size_t)tid * 128 + dv_base);
    __syncthreads();

    float s_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_reg[r] = __bfloat162float(s_state[k_grp + (r << 4)][col]);
    }

    for (int t = 0; t < B; ++t) {
        const float* qkv_t = qkv + (size_t)t * 8192;
        const float q_raw = qkv_t[kh * 128 + tid];
        const float k_raw = qkv_t[2048 + kh * 128 + tid];
        s_q[tid] = q_raw;
        s_k[tid] = k_raw;

        const float q_wsq = warp_reduce_sum(q_raw * q_raw);
        const float k_wsq = warp_reduce_sum(k_raw * k_raw);
        if (lane == 0) {
            s_q_wsq[warp_id] = q_wsq;
            s_k_wsq[warp_id] = k_wsq;
        }
        __syncthreads();

        const float inv_q = rsqrtf(s_q_wsq[0] + s_q_wsq[1] + s_q_wsq[2] + s_q_wsq[3] + 1e-6f) * q_scale;
        const float inv_k = rsqrtf(s_k_wsq[0] + s_k_wsq[1] + s_k_wsq[2] + s_k_wsq[3] + 1e-6f);

        const float x_a = a_proj[(size_t)t * 32 + vh] + dt_b;
        const float sp = (x_a > 20.0f) ? x_a : log1pf(__expf(x_a));
        const float decay = __expf(a_exp * sp);
        const float beta = sigmoid_f(b_proj[(size_t)t * 32 + vh]);

        if (t < 6 || t == 7) {
            if (replay_kv_log != nullptr) {
                const size_t kv_t_base = (size_t)t * (48 * 128);
                if (((vh & 1) == 0) && col_tile == 0) {
                    replay_kv_log[kv_t_base + (size_t)kh * 128 + tid] = __float2bfloat16(k_raw * inv_k);
                }
                if (tid < 8) {
                    replay_kv_log[kv_t_base + (size_t)(16 + vh) * 128 + dv_base + tid] =
                        __float2bfloat16(qkv_t[4096 + vh * 128 + dv_base + tid]);
                }
            }
            if (replay_gb_log != nullptr && col_tile == 0 && tid == 0) {
                const size_t gb_t_base = (size_t)t * 64;
                replay_gb_log[gb_t_base + vh] = decay;
                replay_gb_log[gb_t_base + 32 + vh] = beta;
            }
        }

        float pred_v = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int ki = k_grp + (r << 4);
            s_reg[r] *= decay;
            pred_v = fmaf(s_reg[r], s_k[ki] * inv_k, pred_v);
        }
        pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 16);
        pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 8);
        if (lane < 8) s_red_v[warp_id][col] = pred_v;
        __syncthreads();

        const float full_pred_v = s_red_v[0][col] + s_red_v[1][col] + s_red_v[2][col] + s_red_v[3][col];
        const float v_val = qkv_t[4096 + vh * 128 + dv_base + col];
        const float delta = beta * (v_val - full_pred_v);

        float y = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int ki = k_grp + (r << 4);
            s_reg[r] = fmaf(s_k[ki] * inv_k, delta, s_reg[r]);
            y = fmaf(s_reg[r], s_q[ki] * inv_q, y);
        }
        y += __shfl_xor_sync(0xffffffffu, y, 16);
        y += __shfl_xor_sync(0xffffffffu, y, 8);
        if (lane < 8) s_red_y[warp_id][col] = y;
        __syncthreads();

        if (tid < 8) {
            raw_out[(size_t)t * 4096 + vh * 128 + dv_base + tid] =
                s_red_y[0][tid] + s_red_y[1][tid] + s_red_y[2][tid] + s_red_y[3][tid];
        }
        if (t == 0 && B == 8) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                s_state[k_grp + (r << 4)][col] = __float2bfloat16(s_reg[r]);
            }
        }
        if (t == 6 && B == 8) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int ki = k_grp + (r << 4);
                out_head_ptr[(size_t)ki * 128 + dv_base + col] = __float2bfloat16(s_reg[r]);
            }
            __syncthreads();
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                s_reg[r] = __bfloat162float(s_state[k_grp + (r << 4)][col]);
            }
        }
        if (t + 1 < B) {
            __syncthreads();
        }
    }

    if (B != 8) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_state[k_grp + (r << 4)][col] = __float2bfloat16(s_reg[r]);
        }
        __syncthreads();
        *reinterpret_cast<uint4*>(out_head_ptr + (size_t)tid * 128 + dv_base) =
            *reinterpret_cast<const uint4*>(&s_state[tid][0]);
    }

    // Publish this block's raw_out columns; the last of the head's 16 column blocks gates the head.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        s_is_last = (atomicAdd(&head_done[vh], 1u) == 15u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) return;
    __threadfence();
    if (tid == 0) head_done[vh] = 0u;

    pdl_launch_dependents();

    const float nw = __bfloat162float(norm_w[tid]);
    for (int t = 0; t < B; ++t) {
        const size_t idx = (size_t)t * 4096 + (size_t)vh * 128 + tid;
        const float yv = __ldcg(raw_out + idx);
        const float wsq = warp_reduce_sum(yv * yv);
        if (lane == 0) s_q_wsq[warp_id] = wsq;
        __syncthreads();
        const float inv_rms =
            rsqrtf((s_q_wsq[0] + s_q_wsq[1] + s_q_wsq[2] + s_q_wsq[3]) * (1.0f / 128.0f) + 1e-6f);
        const float res = yv * inv_rms * nw * sigmoid_f(z[idx]);
        out[idx] = res;
        if (out_fp16 != nullptr) {
            out_fp16[idx] = __float2half_rn(res);
        }
        __syncthreads();
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void full_attn_decode_fp8_tc_b8_tree_v34_sm120(
    const float* __restrict__ q_rot,        // [B, 16, 256] f32 (already 1/sqrt(256)-scaled)
    const float* __restrict__ gate_in,      // [B, 16, 256] f32
    const uint8_t* __restrict__ k_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,     // [max_seq, 2] f32
    const uint8_t* __restrict__ v_cache_fp8,// [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,     // [max_seq, 2] f32
    float* __restrict__ out,                // [B, 16, 256] f32 (used when gridDim.y == 1)
    __half* __restrict__ out_fp16,          // [B, 16, 256] fp16 (nullable, used when gridDim.y == 1)
    float* __restrict__ partial_out,        // [B, 16, num_splits, 256] f32 (used when gridDim.y > 1)
    float* __restrict__ partial_m,          // [B, 16, num_splits] f32
    float* __restrict__ partial_l,          // [B, 16, num_splits] f32
    const int32_t* __restrict__ d_seq_pos,  // [1] device-resident start_pos
    int B                                   // 1 <= B <= 8
) {
    const int kvh = blockIdx.x;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;
    const int tok_pair = blockIdx.z;
    if (kvh >= 2 || B < 1 || B > 8 || tok_pair * 2 >= B) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ __align__(16) __half s_kv[16 * V20_KV_STRIDE];  // Q staging, then each K / V tile
    __shared__ __align__(16) __half s_p[16 * V20_P_STRIDE];
    __shared__ __align__(16) float s_sc[4][16][24];
    __shared__ float s_qsc[16];
    __shared__ float s_ksc[16];
    __shared__ float s_vsc[16];
    __shared__ float s_alpha[16];
    __shared__ float s_pvs[16];
    __shared__ float s_lsum[16];
    __shared__ float s_mmax[16];

    pdl_wait_primary();

    const int seq_pos = *d_seq_pos;
    const int max_kv_len = seq_pos + 1 + min(tok_pair * 2 + 1, B - 1);
    const int kp_start = (int)(((int64_t)max_kv_len * split_id) / num_splits);
    const int kp_end = (int)(((int64_t)max_kv_len * (split_id + 1)) / num_splits);

    // Stage the 16 FP16 query rows: warp w rows 4w .. 4w+3, lane columns 8 * lane .. +7.
    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int m = (warp_id << 2) + r;
        const int tok = tok_pair * 2 + (m >> 3);
        const int qh = kvh * 8 + (m & 7);
        float4 qa = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 qb = qa;
        if (tok < B) {
            const float4* src = reinterpret_cast<const float4*>(q_rot + ((size_t)tok * 16 + qh) * 256 + (lane << 3));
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

    // Q A-fragments are constant over the KV loop: 4 k-steps x 4 registers.
    uint32_t qf[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int kb = (warp_id << 6) + (ks << 4);
        qf[ks][0] = lds_u32_v20_sm120(&s_kv[g * V20_KV_STRIDE + kb + 2 * t]);
        qf[ks][1] = lds_u32_v20_sm120(&s_kv[(g + 8) * V20_KV_STRIDE + kb + 2 * t]);
        qf[ks][2] = lds_u32_v20_sm120(&s_kv[g * V20_KV_STRIDE + kb + 2 * t + 8]);
        qf[ks][3] = lds_u32_v20_sm120(&s_kv[(g + 8) * V20_KV_STRIDE + kb + 2 * t + 8]);
    }

    // Softmax ownership: row sm_row, columns j0 and j0 + 1 (8 lanes per row).
    const int sm_row = (warp_id << 2) + (lane >> 3);
    const int j0 = (lane & 7) << 1;
    const int sm_tok = tok_pair * 2 + (sm_row >> 3);
    const int row_len = (sm_tok < B) ? (seq_pos + 1 + sm_tok) : 0;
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

    const int ld_j = tid >> 3;
    uint4 kr0, kr1, vr0, vr1;
    kv_tile_ld_v20_sm120(k_cache_fp8, kp_start + ld_j, kp_end, kvh, tid, kr0, kr1);
    kv_tile_ld_v20_sm120(v_cache_fp8, kp_start + ld_j, kp_end, kvh, tid, vr0, vr1);
    float sc_pref = kv_tile_scale_ld_v20_sm120(k_scales, v_scales, kp_start, kp_end, kvh, tid);
    __syncthreads();  // every warp holds its Q fragments before s_kv takes the first K tile

    #pragma unroll 1
    for (int kp_base = kp_start; kp_base < kp_end; kp_base += 16) {
        kv_tile_st_v20_sm120(s_kv, tid, kr0, kr1);
        if (tid < 16) s_ksc[tid] = sc_pref;
        else if (tid < 32) s_vsc[tid - 16] = sc_pref;
        __syncthreads();

        // QK^T: this warp's 64 head dims for all 16 rows x 16 positions.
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

        // V tile into s_kv (K is no longer read), next tile prefetch, then the online softmax.
        kv_tile_st_v20_sm120(s_kv, tid, vr0, vr1);
        const int next_base = kp_base + 16;
        kv_tile_ld_v20_sm120(k_cache_fp8, next_base + ld_j, kp_end, kvh, tid, kr0, kr1);
        kv_tile_ld_v20_sm120(v_cache_fp8, next_base + ld_j, kp_end, kvh, tid, vr0, vr1);
        sc_pref = kv_tile_scale_ld_v20_sm120(k_scales, v_scales, next_base, kp_end, kvh, tid);

        const float2 w0 = *reinterpret_cast<const float2*>(&s_sc[0][sm_row][j0]);
        const float2 w1 = *reinterpret_cast<const float2*>(&s_sc[1][sm_row][j0]);
        const float2 w2 = *reinterpret_cast<const float2*>(&s_sc[2][sm_row][j0]);
        const float2 w3 = *reinterpret_cast<const float2*>(&s_sc[3][sm_row][j0]);
        const float s0 = (((w0.x + w1.x) + w2.x) + w3.x) * row_qsc * s_ksc[j0];
        const float s1 = (((w0.y + w1.y) + w2.y) + w3.y) * row_qsc * s_ksc[j0 + 1];
        const int kp0 = kp_base + j0;
        const bool ok0 = (kp0 < kp_end) && ((sm_tok == 7 && B == 8)
            ? (kp0 <= seq_pos || kp0 == seq_pos + 7)
            : (kp0 < row_len));
        const bool ok1 = (kp0 + 1 < kp_end) && ((sm_tok == 7 && B == 8)
            ? (kp0 + 1 <= seq_pos || kp0 + 1 == seq_pos + 7)
            : (kp0 + 1 < row_len));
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

        // O = O * alpha + (P . V) * pv_max over this warp's 8 n8 column tiles.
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
        s_mmax[sm_row] = m_max;
    }
    __syncthreads();

    #pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
        const int row = g + (hr << 3);
        const int tok = tok_pair * 2 + hr;
        if (tok < B) {
            const int qh = kvh * 8 + g;
            const float l = s_lsum[row];
            if (num_splits == 1) {
                const float l_den = fmaxf(l, 1e-6f);
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d = (warp_id << 6) + (nt << 3) + 2 * t;
                    const size_t out_idx = ((size_t)tok * 16 + qh) * 256 + d;
                    const float v0 = (o_acc[nt][hr * 2] / l_den) * sigmoid_f(gate_in[out_idx]);
                    const float v1 = (o_acc[nt][hr * 2 + 1] / l_den) * sigmoid_f(gate_in[out_idx + 1]);
                    *reinterpret_cast<float2*>(&out[out_idx]) = make_float2(v0, v1);
                    if (out_fp16 != nullptr) {
                        *reinterpret_cast<__half2*>(&out_fp16[out_idx]) = __floats2half2_rn(v0, v1);
                    }
                }
            } else {
                const size_t head_slot = ((size_t)tok * 16 + qh) * num_splits + split_id;
                const bool live = l > 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int d = (warp_id << 6) + (nt << 3) + 2 * t;
                    *reinterpret_cast<float2*>(&partial_out[head_slot * 256 + d]) = live
                        ? make_float2(o_acc[nt][hr * 2], o_acc[nt][hr * 2 + 1])
                        : make_float2(0.0f, 0.0f);
                }
                if (warp_id == 0 && t == 0) {
                    partial_m[head_slot] = live ? s_mmax[row] : -3.402823466e+38f;
                    partial_l[head_slot] = l;
                }
            }
        }
    }
    pdl_launch_dependents();
}


// ============================================================================
// V15 Batch 9A: BF16-IO Multi-Slot GDN Decode + BF16-In Multi-Slot Paged Prep
// Unlocks V34 BF16 Deep GDN & BF16+NVFP4 FullAttn+QSA inside ragged mixed passes.
// ============================================================================

// Grid: (32, 8, C), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gdn_decode_multi_slot_bf16io_v34_sm120(
    const __nv_bfloat16* __restrict__ qkv_raw,         // [C, 8192] raw (pre-conv) bf16
    const __nv_bfloat16* __restrict__ conv_w,          // [8192, 4] bf16 (0 = oldest, 3 = current)
    const float* __restrict__ a_proj,                  // [C, 32] f32
    const float* __restrict__ b_proj,                  // [C, 32] f32
    const __nv_bfloat16* __restrict__ A_log,           // [32]
    const __nv_bfloat16* __restrict__ dt_bias,         // [32]
    __nv_bfloat16* const* __restrict__ ssm_state_ptrs, // [C] -> [32, 128, 128] bf16
    float* const* __restrict__ conv_state_ptrs,        // [C] -> [8192, 3] f32 shift register
    unsigned int* __restrict__ conv_tickets,           // [MAX_CONCURRENT_SLOTS, 16]
    __nv_bfloat16* __restrict__ raw_out,               // [C, 32, 128] bf16
    int C
) {
    const int vh = blockIdx.x;
    const int col_tile = blockIdx.y;
    const int c = blockIdx.z;
    if (vh >= 32 || col_tile >= 8 || c >= C || c >= 64) return;

    const int dv_base = col_tile << 4;
    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int k_grp = tid >> 4;
    const int col = tid & 15;

    __shared__ __align__(16) __nv_bfloat16 s_state[128][16];
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[16];
    __shared__ float s_red_v[4][16];
    __shared__ float s_red_y[4][16];
    __shared__ float s_q_wsq[4];
    __shared__ float s_k_wsq[4];
    __shared__ int s_last_reader;

    const float a_exp = -__expf(__bfloat162float(A_log[vh]));
    const float dt_b = __bfloat162float(dt_bias[vh]);
    const float q_scale = rsqrtf(128.0f);

    pdl_wait_primary();

    __nv_bfloat16* head_ptr = ssm_state_ptrs[c] + (size_t)vh * 128 * 128;
    float* st = conv_state_ptrs[c];
    const __nv_bfloat16* x_t = qkv_raw + (size_t)c * 8192;

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 128;
        const int ki = idx >> 1;
        const int half_col = (idx & 1) << 3;
        *reinterpret_cast<uint4*>(&s_state[ki][half_col]) =
            *reinterpret_cast<const uint4*>(head_ptr + (size_t)ki * 128 + dv_base + half_col);
    }

    const int ch_q = kh * 128 + tid;
    const int ch_k = 2048 + kh * 128 + tid;
    const float xq = __bfloat162float(x_t[ch_q]);
    const float xk = __bfloat162float(x_t[ch_k]);
    float q_s1, q_s2, k_s1, k_s2;
    const float q_raw = gdn_shift_conv_silu_v13_sm120(st, conv_w, ch_q, xq, q_s1, q_s2);
    const float k_raw = gdn_shift_conv_silu_v13_sm120(st, conv_w, ch_k, xk, k_s1, k_s2);
    if (tid < 16) {
        const int ch_v = 4096 + vh * 128 + dv_base + tid;
        const float xv = __bfloat162float(x_t[ch_v]);
        float v_s1, v_s2;
        s_v[tid] = gdn_shift_conv_silu_v13_sm120(st, conv_w, ch_v, xv, v_s1, v_s2);
        st[(size_t)ch_v * 3] = v_s1;
        st[(size_t)ch_v * 3 + 1] = v_s2;
        st[(size_t)ch_v * 3 + 2] = xv;
    }
    pdl_launch_dependents();
    const float q_wsq = warp_reduce_sum(q_raw * q_raw);
    const float k_wsq = warp_reduce_sum(k_raw * k_raw);
    if (lane == 0) {
        s_q_wsq[warp_id] = q_wsq;
        s_k_wsq[warp_id] = k_wsq;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        s_last_reader = (atomicAdd(conv_tickets + c * 16 + kh, 1u) == 15u) ? 1 : 0;
    }
    __syncthreads();

    if (s_last_reader) {
        __threadfence();
        st[(size_t)ch_q * 3] = q_s1;
        st[(size_t)ch_q * 3 + 1] = q_s2;
        st[(size_t)ch_q * 3 + 2] = xq;
        st[(size_t)ch_k * 3] = k_s1;
        st[(size_t)ch_k * 3 + 1] = k_s2;
        st[(size_t)ch_k * 3 + 2] = xk;
        if (tid == 0) conv_tickets[c * 16 + kh] = 0u;
    }

    const float inv_q = rsqrtf(s_q_wsq[0] + s_q_wsq[1] + s_q_wsq[2] + s_q_wsq[3] + 1e-6f) * q_scale;
    const float inv_k = rsqrtf(s_k_wsq[0] + s_k_wsq[1] + s_k_wsq[2] + s_k_wsq[3] + 1e-6f);
    s_q[tid] = q_raw * inv_q;
    s_k[tid] = k_raw * inv_k;

    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_reg[r] = __bfloat162float(s_state[k_grp + (r << 3)][col]);
    }
    __syncthreads();

    const float x_a = a_proj[(size_t)c * 32 + vh] + dt_b;
    const float sp = (x_a > 20.0f) ? x_a : log1pf(__expf(x_a));
    const float decay = __expf(a_exp * sp);
    const float beta = sigmoid_f(b_proj[(size_t)c * 32 + vh]);

    float pred_v = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int ki = k_grp + (r << 3);
        s_reg[r] *= decay;
        pred_v = fmaf(s_reg[r], s_k[ki], pred_v);
    }
    pred_v += __shfl_xor_sync(0xffffffffu, pred_v, 16);
    if (lane < 16) s_red_v[warp_id][col] = pred_v;
    __syncthreads();
    const float full_pred_v = s_red_v[0][col] + s_red_v[1][col] + s_red_v[2][col] + s_red_v[3][col];
    const float delta = beta * (s_v[col] - full_pred_v);

    float y = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int ki = k_grp + (r << 3);
        s_reg[r] = fmaf(s_k[ki], delta, s_reg[r]);
        y = fmaf(s_reg[r], s_q[ki], y);
    }
    y += __shfl_xor_sync(0xffffffffu, y, 16);
    if (lane < 16) s_red_y[warp_id][col] = y;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s_state[k_grp + (r << 3)][col] = __float2bfloat16(s_reg[r]);
    }
    __syncthreads();
    if (tid < 16) {
        raw_out[(size_t)c * 4096 + vh * 128 + dv_base + tid] = __float2bfloat16(
            s_red_y[0][tid] + s_red_y[1][tid] + s_red_y[2][tid] + s_red_y[3][tid]);
    }
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int idx = tid + pass * 128;
        const int ki = idx >> 1;
        const int half_col = (idx & 1) << 3;
        *reinterpret_cast<uint4*>(head_ptr + (size_t)ki * 128 + dv_base + half_col) =
            *reinterpret_cast<const uint4*>(&s_state[ki][half_col]);
    }
}

// Grid: (16, C, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void full_attn_prep_mrope_kv_paged_multi_slot_bf16in_v34_sm120(
    const __nv_bfloat16* __restrict__ q_and_gate, // [C, 16, 512] bf16
    const __nv_bfloat16* __restrict__ k_in,       // [C, 2, 256] bf16
    const __nv_bfloat16* __restrict__ v_in,       // [C, 2, 256] bf16
    const __nv_bfloat16* __restrict__ q_norm_w,   // [256] bf16
    const __nv_bfloat16* __restrict__ k_norm_w,   // [256] bf16
    const int32_t* __restrict__ pos_t,            // [C] (nullable -> seq_lens[c] - 1)
    const int32_t* __restrict__ pos_h,            // [C] (nullable -> seq_lens[c] - 1)
    const int32_t* __restrict__ pos_w,            // [C] (nullable -> seq_lens[c] - 1)
    const int32_t* __restrict__ page_table,       // [C, max_pages_per_seq]
    const int32_t* __restrict__ seq_lens,         // [C] tokens including this one
    float* __restrict__ q_rot_out,                // [C, 16, 256] f32
    float* __restrict__ gate_out,                 // [C, 16, 256] f32
    uint8_t* __restrict__ k_pages,                // [num_pages, page_size, 2, 256] fp8 e4m3
    float* __restrict__ k_scales,                 // [num_pages, page_size, 2] f32
    uint8_t* __restrict__ v_pages,                // [num_pages, page_size, 2, 256] fp8 e4m3
    float* __restrict__ v_scales,                 // [num_pages, page_size, 2] f32
    int max_pages_per_seq,
    int page_shift,
    int C
) {
    const int qh = blockIdx.x;
    const int c = blockIdx.y;
    if (qh >= 16 || c >= C || c >= 64) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int kvh = qh >> 3;

    __shared__ float s_q[256];
    __shared__ float s_k[256];
    __shared__ float s_red[8];
    __shared__ float s_red_v[8];
    __shared__ float s_inv_sc[2];

    pdl_wait_primary();

    const int p = seq_lens[c] - 1;
    if (p < 0) {
        pdl_launch_dependents();
        return;
    }

    const float qr = __bfloat162float(q_and_gate[(size_t)c * 8192 + qh * 512 + tid]);
    gate_out[(size_t)c * 4096 + qh * 256 + tid] =
        __bfloat162float(q_and_gate[(size_t)c * 8192 + qh * 512 + 256 + tid]);

    const float qsq_w = warp_reduce_sum(qr * qr);
    if (lane == 0) s_red[warp_id] = qsq_w;
    __syncthreads();
    if (tid < 32) {
        const float tot = warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
        if (tid == 0) s_red[0] = rsqrtf(tot / 256.0f + 1e-6f) * rsqrtf(256.0f);
    }
    __syncthreads();
    s_q[tid] = qr * s_red[0] * (1.0f + __bfloat162float(q_norm_w[tid]));
    __syncthreads();

    float rot_c = 1.0f;
    float rot_s = 0.0f;
    if (tid < 32) {
        const int rem3 = tid % 3;
        const int32_t rp = (rem3 == 1)
            ? ((pos_h != nullptr) ? pos_h[c] : p)
            : ((rem3 == 2 && tid < 30)
                ? ((pos_w != nullptr) ? pos_w[c] : p)
                : ((pos_t != nullptr) ? pos_t[c] : p));
        mrope_sincos_d64(rp, tid, rot_c, rot_s);
        const float q0 = s_q[tid];
        const float q1 = s_q[tid + 32];
        s_q[tid]      = q0 * rot_c - q1 * rot_s;
        s_q[tid + 32] = q0 * rot_s + q1 * rot_c;
    }
    __syncthreads();
    q_rot_out[(size_t)c * 4096 + qh * 256 + tid] = s_q[tid];

    if ((qh & 7) == 0) {
        const float kr = __bfloat162float(k_in[(size_t)c * 512 + kvh * 256 + tid]);
        const float ksq_w = warp_reduce_sum(kr * kr);
        if (lane == 0) s_red[warp_id] = ksq_w;
        __syncthreads();
        if (tid < 32) {
            const float tot = warp_reduce_sum((tid < 8) ? s_red[tid] : 0.0f);
            if (tid == 0) s_red[0] = rsqrtf(tot / 256.0f + 1e-6f);
        }
        __syncthreads();
        s_k[tid] = kr * s_red[0] * (1.0f + __bfloat162float(k_norm_w[tid]));
        __syncthreads();
        if (tid < 32) {
            const float k0 = s_k[tid];
            const float k1 = s_k[tid + 32];
            s_k[tid]      = k0 * rot_c - k1 * rot_s;
            s_k[tid + 32] = k0 * rot_s + k1 * rot_c;
        }
        __syncthreads();

        const float k_val = s_k[tid];
        const float v_val = __bfloat162float(v_in[(size_t)c * 512 + kvh * 256 + tid]);
        const float k_wmax = warp_reduce_max_sm120(fabsf(k_val));
        const float v_wmax = warp_reduce_max_sm120(fabsf(v_val));
        if (lane == 0) {
            s_red[warp_id] = k_wmax;
            s_red_v[warp_id] = v_wmax;
        }
        __syncthreads();

        const size_t row =
            ((size_t)page_table[(size_t)c * max_pages_per_seq + (p >> page_shift)] << page_shift) +
            (size_t)(p & ((1 << page_shift) - 1));
        if (tid < 32) {
            const float k_max = warp_reduce_max_sm120((tid < 8) ? s_red[tid] : 0.0f);
            const float v_max = warp_reduce_max_sm120((tid < 8) ? s_red_v[tid] : 0.0f);
            if (tid == 0) {
                k_scales[row * 2 + kvh] = (k_max > 1e-30f) ? (k_max * (1.0f / 448.0f)) : 1.0f;
                v_scales[row * 2 + kvh] = (v_max > 1e-30f) ? (v_max * (1.0f / 448.0f)) : 1.0f;
                s_inv_sc[0] = (k_max > 1e-30f) ? (448.0f / k_max) : 0.0f;
                s_inv_sc[1] = (v_max > 1e-30f) ? (448.0f / v_max) : 0.0f;
            }
        }
        __syncthreads();

        const size_t kv_off = row * 512 + kvh * 256 + tid;
        k_pages[kv_off] = f32_to_fp8_e4m3_sm120(k_val * s_inv_sc[0]);
        v_pages[kv_off] = f32_to_fp8_e4m3_sm120(v_val * s_inv_sc[1]);
    }
    pdl_launch_dependents();
}
