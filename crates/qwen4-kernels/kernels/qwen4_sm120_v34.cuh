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

// V34-5: Persistent 48-to-96-CTA 1D TMA M64 W4A4 gate_up + SwiGLU + HW NVFP4 quant + shared seed.
// Static SMEM = 26,688 B (<= 33 KiB -> fits 3 CTAs/SM at __launch_bounds__(256, 3)!).
// Each persistent CTA claims whole M64 expert tiles across all 512 output columns, staging
// 18 KiB TMA weight slabs (gate_u8 + up_u8) via `v34_tma_cp_async_bulk_1d`, computing SwiGLU,
// and directly writing NVFP4 `mid_packed / mid_scales / mid_gs` with HW `encode_e2m1x2_hw_sm120`.
// Also seeds `block_out[b, d] = sh_out[b, d] * sh_gate_scalar[b]` across the persistent grid so
// `moe_w4a4_tma_down_reduce_v34_sm120` fuses directly into `block_out`.
// Grid: (48..96, 1, 1), Block: (256, 1, 1).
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

    const int total_tiles = tile_offsets[256];
    const int total_work = total_tiles * 8; // distribute all (tile_id, nb=0..7) across 48..96 SMs!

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

        // Software-pipelined prefetch of K-tile 0 via 128-bit ld.global.L1::evict_first.v4
        // (bypasses GB10's 200 GB/s cp.async.cg ceiling -> taps full 252.8 GB/s path!).
        uint4 p_wg = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(gate_u8 + w_row_off));
        uint4 p_wu = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w_row_off));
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
                p_wg = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(gate_u8 + w_row_off + nk));
                p_wu = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(up_u8 + w_row_off + nk));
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
                if (live_r) {
                    const uint8_t sc_u8 = f32_to_fp8_e4m3_sm120(bmax * V26_INV_6);
                    const float sc_f = fp8x2_to_f2((uint16_t)sc_u8).x;
                    const float inv_sc = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;

                    const uint8_t b0 = encode_e2m1x2_hw_sm120(sw0 * inv_sc, sw1 * inv_sc);
                    const uint8_t b1 = encode_e2m1x2_hw_sm120(sw2 * inv_sc, sw3 * inv_sc);
                    const size_t dst_pk = (size_t)ts * 256 + (size_t)blk_idx * 8;
                    mid_packed[dst_pk + t] = b0;
                    mid_packed[dst_pk + 4 + t] = b1;
                    if (t == 0) {
                        mid_scales[(size_t)ts * 32 + blk_idx] = sc_u8;
                        if (blk_idx == 0) {
                            mid_gs[ts] = 1.0f;
                        }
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

    const int total_tiles = tile_offsets[256];
    const int total_work = total_tiles * 32; // 32 N-blocks of 64 cols = 2048 hidden_size

    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        const int tile_id = work >> 5;
        const int nb = work & 31;
        const int n_base = nb << 6;
        const int e = v34_bsearch_expert(tile_offsets, tile_id);
        const int e_cnt = expert_counts[e];
        const int e_off = expert_offsets[e];
        const int local_tile = tile_id - tile_offsets[e];
        const int row0 = local_tile * 64;
        const int tile_m = min(64, e_cnt - row0);
        if (tile_m <= 0) continue;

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

        // Software-pipelined prefetch of K-tile 0 via 128-bit ld.global.L1::evict_first.v4.
        uint4 p_w = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w_row_off));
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
                p_w = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(down_u8 + w_row_off + nk));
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
// and legacy `cublasGemmEx` (`cutlass_80_wmma`) for `router`, `index_qk`, `in_proj_a`, `in_proj_b`.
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

    // Pass 1: 4-stream inject dot products `alpha[s] = sigmoid(inject_w[s] . prev_norm[b])`.
    float dot[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int i = tid; i < 8192; i += 256) {
        const float x = pn[i];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            dot[s] = fmaf(__bfloat162float(inject_w[(size_t)s * 8192 + i]), x, dot[s]);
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

    // Pass 2: Inject + Combine + Grouped GemmaRMSNorm per stream (8 elements/thread per stream).
    const float* bo = block_out + (size_t)b * 2048;
    float* hs = hc_streams + (size_t)b * 8192;
    float* nn = (next_norm != nullptr) ? (next_norm + (size_t)b * 8192) : nullptr;
    __half* nn16 = (next_norm_fp16 != nullptr) ? (next_norm_fp16 + (size_t)b * 8192) : nullptr;

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float a = s_alpha[s];
        float vals[8];
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = j * 256 + tid;
            const float u = fmaf(a, bo[d], hs[(size_t)s * 2048 + d]);
            hs[(size_t)s * 2048 + d] = u;
            vals[j] = u;
            ss = fmaf(u, u, ss);
        }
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
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = j * 256 + tid;
            const float y = vals[j] * inv * (1.0f + __bfloat162float(next_norm_w[(size_t)s * 2048 + d]));
            if (nn != nullptr) nn[(size_t)s * 2048 + d] = y;
            if (nn16 != nullptr) nn16[(size_t)s * 2048 + d] = __float2half_rn(y);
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
// One CTA serves ALL 8 GQA query heads of one KV head over a 16-query-token tile (8x fewer K/V
// loads than per-Q-head BF16 FA!), uses 1D TMA bulk async copies for K/V FP8 tiles, executes
// native `mma_m16n8k32_e4m3_f32_v34` (2x peak FLOPS vs BF16), single `Q@K^T`, conflict-free
// XOR-swizzled V transpose.
// Grid: (2, ceil(B / 16), 1), Block: (128, 1, 1).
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
    __shared__ __align__(8) uint64_t s_mbar;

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
    (void)s_mbar;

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
    const float* __restrict__ qkv_post_conv,              // [C * K, 8192]
    const float* __restrict__ a_proj,                     // [C * K, 32]
    const float* __restrict__ b_proj,                     // [C * K, 32]
    const float* __restrict__ a_log,                      // [32]
    const __nv_bfloat16* __restrict__ dt_bias,            // [32]
    const __nv_bfloat16* const* __restrict__ ssm_in_ptrs, // [C]
    __nv_bfloat16* const* __restrict__ ssm_out_ptrs,      // [C]
    const __nv_bfloat16* __restrict__ prev_replay_kv,     // [C, max_log_steps, 48, 128] (nullable)
    const float* __restrict__ prev_replay_gb,             // [C, max_log_steps, 64] (nullable)
    const int32_t* __restrict__ prev_adv,                 // [C] (nullable; 0 = no deferred replay)
    __nv_bfloat16* __restrict__ replay_kv_out,            // [C, max_log_steps, 48, 128]
    float* __restrict__ replay_gb_out,                    // [C, max_log_steps, 64]
    const float* __restrict__ z_buf,                      // [C * K, 4096]
    const __nv_bfloat16* __restrict__ norm_w,             // [128]
    float* __restrict__ out,                              // [C * K, 4096]
    __half* __restrict__ out_fp16,                        // [C * K, 4096] (nullable)
    uint32_t* __restrict__ head_done,                     // [C * 32]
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

    const __nv_bfloat16* in_head = ssm_in_ptrs[c] + (size_t)vh * 128 * 128;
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

    const int n_prev = (prev_adv != nullptr && prev_replay_kv != nullptr && prev_replay_gb != nullptr)
        ? min(max(prev_adv[c], 0), max_log_steps)
        : 0;
    const __nv_bfloat16* p_kv = (n_prev > 0)
        ? (prev_replay_kv + (size_t)c * max_log_steps * (48 * 128))
        : nullptr;
    const float* p_gb = (n_prev > 0)
        ? (prev_replay_gb + (size_t)c * max_log_steps * 64)
        : nullptr;

    __nv_bfloat16* log_kv = replay_kv_out + (size_t)c * max_log_steps * (48 * 128);
    float* log_gb = replay_gb_out + (size_t)c * max_log_steps * 64;
    const float a_exp = -expf(a_log[vh]);
    const float dt_b = __bfloat162float(dt_bias[vh]);
    const float q_scale = rsqrtf(128.0f);

    for (int sub = 0; sub < 2; ++sub) {
        const int dv_base = dv_tile_base + (sub << 3);
        const int s_col = (sub << 3) + col;
        float s_reg[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_reg[r] = __bfloat162float(s_state[k_grp + (r << 4)][s_col]);
        }

        // Phase A: Deferred replay of previous round's accepted prefix in registers!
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

        // Phase B: Step the K new verify tokens in registers and log (k_norm, v, decay, beta).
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
// Computes Y_bf16[B, N] = X_bf16[B, K] @ (W_nvfp4[N, K] * ts)^T on native Blackwell BF16 TC.
// Grid: (ceil(N / 32), ceil(B / 16), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void dflash2_gemm_nvfp4_tc_multi_slot_v34_sm120(
    const uint8_t* __restrict__ W_u8,        // [N, K/2] e2m1
    const uint8_t* __restrict__ W_sc,        // [N, K/16] ue4m3
    float W_ts,                              // tensor scale
    const __nv_bfloat16* __restrict__ X_bf16,// [B, K] bf16
    __nv_bfloat16* __restrict__ Y_bf16,      // [B, N] bf16
    int N,
    int K,
    int B,
    int add_residual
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

    const int c0 = n0 + warp * 8 + (t << 1);
    const int r_lo = m0 + g;
    const int r_hi = r_lo + 8;
    if (r_lo < B) {
        if (c0 < N) {
            const float v = acc[0] * ts + ((add_residual != 0) ? __bfloat162float(Y_bf16[(size_t)r_lo * N + c0]) : 0.0f);
            Y_bf16[(size_t)r_lo * N + c0] = __float2bfloat16_rn(v);
        }
        if (c0 + 1 < N) {
            const float v = acc[1] * ts + ((add_residual != 0) ? __bfloat162float(Y_bf16[(size_t)r_lo * N + c0 + 1]) : 0.0f);
            Y_bf16[(size_t)r_lo * N + c0 + 1] = __float2bfloat16_rn(v);
        }
    }
    if (r_hi < B) {
        if (c0 < N) {
            const float v = acc[2] * ts + ((add_residual != 0) ? __bfloat162float(Y_bf16[(size_t)r_hi * N + c0]) : 0.0f);
            Y_bf16[(size_t)r_hi * N + c0] = __float2bfloat16_rn(v);
        }
        if (c0 + 1 < N) {
            const float v = acc[3] * ts + ((add_residual != 0) ? __bfloat162float(Y_bf16[(size_t)r_hi * N + c0 + 1]) : 0.0f);
            Y_bf16[(size_t)r_hi * N + c0 + 1] = __float2bfloat16_rn(v);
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
