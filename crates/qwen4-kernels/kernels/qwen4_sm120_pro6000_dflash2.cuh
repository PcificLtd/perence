// Wave 1A-1 (RTX PRO 6000 Blackwell, sm_120a, 188 SMs, 128 MiB L2): batched multi-slot DFlash2
// drafter kernels. C = 1..=64 slots x block_size = 8 tokens = up to 512 rows in one pass.
//
// Included at the bottom of qwen4_sm120.cu, so every device helper used here (PDL hooks,
// ld_cs_u4_sm120, fp8x2_to_bf16x2_bits_v17_sm120, mma_m16n8k16_bf16_v17_sm120, tc_tile_*_v17,
// attn_kv_ld_v21_sm120, shortlist_chunk_v21_sm120, lmhead_*_v19, philox_u01_sm120, ...) is the
// exact single-slot implementation. All per-slot dynamic state (anchors, prefix lengths, slot ids,
// row positions, sampling params) is read from device pointers, so every kernel is CUDA-Graph safe.
//
// DFlash2 shapes: hidden 2048, 16 Q heads, 2 KV heads, head_dim 128, qkv row 2560, sliding window
// 2048. One slot's K (or V) ring per layer is 2048 * 2 * 128 = 524288 BF16; `ring_slot_stride_elems`
// is the distance between consecutive slots' rings for the same layer (5 layers x K/V = 10 MiB/slot).

#pragma once

// 1. Multi-slot block embedding: row r = c * block_size + k takes the anchor token of slot c at
//    k == 0 and mask_token_id elsewhere.
// Grid: (8, C * block_size, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_embed_multi_slot_v25_sm120(
    const __nv_bfloat16* __restrict__ embed_tokens, // [vocab, 2048]
    const int32_t* __restrict__ d_anchor_tokens,    // [C]
    int32_t mask_token_id,
    __nv_bfloat16* __restrict__ out,                // [C * block_size, 2048]
    int C,
    int block_size
) {
    const int r = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    pdl_wait_primary();
    if (r < C * block_size && d < 2048) {
        const int c = r / block_size;
        const int k = r - c * block_size;
        const int tok = (k == 0) ? d_anchor_tokens[c] : mask_token_id;
        out[(size_t)r * 2048 + d] = embed_tokens[(size_t)tok * 2048 + d];
    }
    pdl_launch_dependents();
}

// 2. Batched per-row FP8 E4M3 x BF16 Tensor Core GEMM (ABI of dflash2_gemv_fp8_tc_b8_v17_sm120,
//    1 <= B <= 1024). Block (bx, by) owns rows bx * 16 .. +15 and tokens by * 32 .. +31 as four
//    m16n8k16 sub-tiles mt (8 tokens each): every chunk's 16 x 64 weight tile is loaded and
//    dequantized ONCE and feeds 4 MMAs per k-step (4x weight reuse, 16 FP32 accumulators). With
//    more than one M tile the weights use __ldg so every by-slice hits L2 instead of HBM; with a
//    single M tile they keep V17's evict-first stream. Per-lane fragment layout is V17's.
// Grid: (N / 16, (B + 31) / 32, 1), Block: (128, 1, 1). N % 16 == 0, K % 64 == 0.
extern "C" __global__ __launch_bounds__(128, 4) void dflash2_gemm_fp8_tc_batched_v25_sm120(
    const uint8_t* __restrict__ W_fp8,   // [N, K] FP8 E4M3
    const float* __restrict__ row_scale, // [N]
    const __nv_bfloat16* __restrict__ X, // [B, K] BF16
    __nv_bfloat16* __restrict__ Y,       // [B, N] BF16
    int N,
    int K,
    int B,
    int add_residual
) {
    __shared__ __align__(16) float s_red[4][4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_base = blockIdx.x * 16;
    const int m_base = blockIdx.y * 32;
    if (row_base >= N || B < 1 || B > 1024 || m_base >= B) return;
    const bool l2_keep = gridDim.y > 1;

    const uint8_t* w_lo = W_fp8 + (size_t)min(row_base + g, N - 1) * K;
    const uint8_t* w_hi = W_fp8 + (size_t)min(row_base + g + 8, N - 1) * K;
    const int n_chunks = K >> 6;

    uint4 wl = make_uint4(0u, 0u, 0u, 0u);
    uint4 wh = make_uint4(0u, 0u, 0u, 0u);
    if (warp_id < n_chunks) {
        const uint4* pl = reinterpret_cast<const uint4*>(w_lo + (warp_id << 6) + (t << 4));
        const uint4* ph = reinterpret_cast<const uint4*>(w_hi + (warp_id << 6) + (t << 4));
        wl = l2_keep ? __ldg(pl) : ld_cs_u4_sm120(pl);
        wh = l2_keep ? __ldg(ph) : ld_cs_u4_sm120(ph);
    }

    pdl_wait_primary();

    float acc[4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint32_t lq[4] = {wl.x, wl.y, wl.z, wl.w};
        const uint32_t hq[4] = {wh.x, wh.y, wh.z, wh.w};
        uint32_t wa[4][4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            wa[j][0] = fp8x2_to_bf16x2_bits_v17_sm120(lq[j]);
            wa[j][1] = fp8x2_to_bf16x2_bits_v17_sm120(hq[j]);
            wa[j][2] = fp8x2_to_bf16x2_bits_v17_sm120(lq[j] >> 16);
            wa[j][3] = fp8x2_to_bf16x2_bits_v17_sm120(hq[j] >> 16);
        }
        if (c + 4 < n_chunks) {
            const uint4* pl = reinterpret_cast<const uint4*>(w_lo + ((c + 4) << 6) + (t << 4));
            const uint4* ph = reinterpret_cast<const uint4*>(w_hi + ((c + 4) << 6) + (t << 4));
            wl = l2_keep ? __ldg(pl) : ld_cs_u4_sm120(pl);
            wh = l2_keep ? __ldg(ph) : ld_cs_u4_sm120(ph);
        }
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (m_base + mt * 8 < B) {
                const int tok = m_base + mt * 8 + g;
                uint4 xa = make_uint4(0u, 0u, 0u, 0u);
                uint4 xb = make_uint4(0u, 0u, 0u, 0u);
                if (tok < B) {
                    const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)tok * K + (c << 6) + (t << 4));
                    xa = xp[0];
                    xb = xp[1];
                }
                const uint32_t xq[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_m16n8k16_bf16_v17_sm120(wa[j][0], wa[j][1], wa[j][2], wa[j][3], xq[2 * j], xq[2 * j + 1], acc[mt]);
                }
            }
        }
    }
    pdl_launch_dependents();

    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) tc_tile_stash_v17_sm120(s_red[mt], acc[mt], tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    const int row = row_base + (l >> 2) + ((j >> 1) << 3);
    if (row < N) {
        const float rs = row_scale[row];
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int tok = m_base + mt * 8 + col;
            if (tok < B) {
                const float val = tc_tile_sum_v17_sm120(s_red[mt], l, j) * rs;
                const size_t o = (size_t)tok * N + row;
                Y[o] = add_residual ? __float2bfloat16(__bfloat162float(Y[o]) + val) : __float2bfloat16(val);
            }
        }
    }
}

// 3. Batched BF16 x BF16 Tensor Core GEMM (ABI of dflash2_gemv_bf16_tc_b8_v18_sm120,
//    1 <= B <= 1024): the 16 x 32 (4 x m16n8k16) tiling of kernel 2 with V18's BF16 fragments
//    (conv_proj [512, 2048], hidden_proj [256, 2048]).
// Grid: (N / 16, (B + 31) / 32, 1), Block: (128, 1, 1). N % 16 == 0, K % 64 == 0.
extern "C" __global__ __launch_bounds__(128, 4) void dflash2_gemm_bf16_tc_batched_v25_sm120(
    const __nv_bfloat16* __restrict__ W_bf16, // [N, K] BF16
    const __nv_bfloat16* __restrict__ X,      // [B, K] BF16
    __nv_bfloat16* __restrict__ Y,            // [B, N] BF16
    int N,
    int K,
    int B,
    int add_residual
) {
    __shared__ __align__(16) float s_red[4][4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_base = blockIdx.x * 16;
    const int m_base = blockIdx.y * 32;
    if (row_base >= N || B < 1 || B > 1024 || m_base >= B) return;
    const bool l2_keep = gridDim.y > 1;

    const __nv_bfloat16* w_lo = W_bf16 + (size_t)min(row_base + g, N - 1) * K;
    const __nv_bfloat16* w_hi = W_bf16 + (size_t)min(row_base + g + 8, N - 1) * K;
    const int n_chunks = K >> 6;

    uint4 wl0 = make_uint4(0u, 0u, 0u, 0u), wl1 = wl0, wh0 = wl0, wh1 = wl0;
    if (warp_id < n_chunks) {
        const uint4* pl = reinterpret_cast<const uint4*>(w_lo + (warp_id << 6) + (t << 4));
        const uint4* ph = reinterpret_cast<const uint4*>(w_hi + (warp_id << 6) + (t << 4));
        wl0 = l2_keep ? __ldg(pl) : ld_cs_u4_sm120(pl);
        wl1 = l2_keep ? __ldg(pl + 1) : ld_cs_u4_sm120(pl + 1);
        wh0 = l2_keep ? __ldg(ph) : ld_cs_u4_sm120(ph);
        wh1 = l2_keep ? __ldg(ph + 1) : ld_cs_u4_sm120(ph + 1);
    }

    pdl_wait_primary();

    float acc[4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;

    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint32_t lq[8] = {wl0.x, wl0.y, wl0.z, wl0.w, wl1.x, wl1.y, wl1.z, wl1.w};
        const uint32_t hq[8] = {wh0.x, wh0.y, wh0.z, wh0.w, wh1.x, wh1.y, wh1.z, wh1.w};
        if (c + 4 < n_chunks) {
            const uint4* pl = reinterpret_cast<const uint4*>(w_lo + ((c + 4) << 6) + (t << 4));
            const uint4* ph = reinterpret_cast<const uint4*>(w_hi + ((c + 4) << 6) + (t << 4));
            wl0 = l2_keep ? __ldg(pl) : ld_cs_u4_sm120(pl);
            wl1 = l2_keep ? __ldg(pl + 1) : ld_cs_u4_sm120(pl + 1);
            wh0 = l2_keep ? __ldg(ph) : ld_cs_u4_sm120(ph);
            wh1 = l2_keep ? __ldg(ph + 1) : ld_cs_u4_sm120(ph + 1);
        }
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (m_base + mt * 8 < B) {
                const int tok = m_base + mt * 8 + g;
                uint4 xa = make_uint4(0u, 0u, 0u, 0u);
                uint4 xb = make_uint4(0u, 0u, 0u, 0u);
                if (tok < B) {
                    const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)tok * K + (c << 6) + (t << 4));
                    xa = xp[0];
                    xb = xp[1];
                }
                const uint32_t xq[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mma_m16n8k16_bf16_v17_sm120(lq[2 * j], hq[2 * j], lq[2 * j + 1], hq[2 * j + 1], xq[2 * j], xq[2 * j + 1], acc[mt]);
                }
            }
        }
    }
    pdl_launch_dependents();

    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) tc_tile_stash_v17_sm120(s_red[mt], acc[mt], tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    const int row = row_base + (l >> 2) + ((j >> 1) << 3);
    if (row < N) {
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int tok = m_base + mt * 8 + col;
            if (tok < B) {
                const float val = tc_tile_sum_v17_sm120(s_red[mt], l, j);
                const size_t o = (size_t)tok * N + row;
                Y[o] = add_residual ? __float2bfloat16(__bfloat162float(Y[o]) + val) : __float2bfloat16(val);
            }
        }
    }
}

// 4. Multi-slot QK RMSNorm + FP64 range-reduced NeoX RoPE (math of
//    dflash2_qk_norm_rope_kv_write_v15_sm120). Row b sits at position d_row_positions[b]:
//    write_ctx == 0 rotates Q / K of C * block_size draft rows in place; write_ctx != 0 writes the
//    rotated K and raw V of sum_c num_accepted[c] context rows into ring slot d_row_slots[b].
// Grid: (write_ctx ? num_kv_heads : num_q_heads + num_kv_heads, total_rows, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void dflash2_qk_norm_rope_multi_slot_v25_sm120(
    __nv_bfloat16* __restrict__ qkv_or_kv,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ k_rings,
    __nv_bfloat16* __restrict__ v_rings,
    const int32_t* __restrict__ d_row_slots,     // [total_rows] physical ring slot (write_ctx)
    const int32_t* __restrict__ d_row_positions, // [total_rows] absolute token position
    int total_rows,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int ring_slot_stride_elems,
    float eps,
    float rope_theta,
    int write_ctx
) {
    __shared__ float s_y[128];
    __shared__ float s_red[4];
    const int h_idx = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;

    pdl_wait_primary();
    if (b >= total_rows || head_dim != 128) return;
    if (write_ctx ? (h_idx >= num_kv_heads) : (h_idx >= num_q_heads + num_kv_heads)) return;

    const int pos = d_row_positions[b];
    const size_t row = (size_t)b * (write_ctx ? 2 * num_kv_heads * 128 : (num_q_heads + 2 * num_kv_heads) * 128);
    __nv_bfloat16* head = qkv_or_kv + row + (size_t)h_idx * 128;
    const __nv_bfloat16* w = (!write_ctx && h_idx < num_q_heads) ? q_norm_w : k_norm_w;

    const float xv = __bfloat162float(head[d]);
    const float ss = warp_reduce_sum_all_sm120(xv * xv);
    if ((d & 31) == 0) s_red[d >> 5] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_red[0] + s_red[1] + s_red[2] + s_red[3]) * (1.0f / 128.0f) + eps);
    const float y = xv * inv * __bfloat162float(w[d]);
    s_y[d] = y;
    __syncthreads();
    const float partner = s_y[d ^ 64];

    const int pair = d & 63;
    const double inv_freq = (rope_theta == 10000000.0f)
        ? kDflash2InvFreq64[pair]
        : (double)__expf(-(2.0f * (float)pair / 128.0f) * __logf(rope_theta));
    const double ang = (double)pos * inv_freq;
    constexpr double TWO_PI = 6.283185307179586476925286766559;
    constexpr double INV_TWO_PI = 0.15915494309189533576888376337251;
    const float red = (float)(ang - rint(ang * INV_TWO_PI) * TWO_PI);
    float s;
    float c;
    __sincosf(red, &s, &c);
    const float rot = (d < 64) ? (y * c - partner * s) : fmaf(y, c, partner * s);

    if (write_ctx) {
        const size_t slot_base = (size_t)d_row_slots[b] * (size_t)ring_slot_stride_elems;
        const size_t dst = slot_base + ((size_t)(pos & 2047) * num_kv_heads + h_idx) * 128 + d;
        k_rings[dst] = __float2bfloat16(rot);
        v_rings[dst] = head[(size_t)num_kv_heads * 128 + d];
    } else {
        head[d] = __float2bfloat16(rot);
    }
    pdl_launch_dependents();
}


// 6. Multi-slot `CandidateSelector` walk: block c runs the exact
//    dflash2_candidate_selector_walk_v15_sm120 walk on slot c's slices (candidates, unary probs,
//    projected hidden, anchor, sampling params, Philox key, outputs). Codebooks are shared.
// Grid: (C, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_candidate_selector_walk_multi_slot_v25_sm120(
    const int32_t* __restrict__ cand_ids,           // [C, num_steps, cand_stride]
    const float* __restrict__ unary_logits,         // [C, num_steps, cand_stride]
    const __nv_bfloat16* __restrict__ proj_hidden,  // [C, num_steps, state_rank]
    const __nv_bfloat16* __restrict__ pred_codebook,
    const __nv_bfloat16* __restrict__ succ_codebook,
    const int32_t* __restrict__ d_anchor_token,     // [C]
    const float* __restrict__ d_sample_f32,         // [C, 3]
    const uint32_t* __restrict__ d_rng_u32,         // [C, 4]
    int32_t* __restrict__ out_draft_ids,            // [C, num_steps]
    int32_t* __restrict__ out_topk_ids,             // [C, num_steps, 32]
    float* __restrict__ out_topk_probs,             // [C, num_steps, 32]
    int32_t* __restrict__ out_topk_lens,            // [C, num_steps]
    int num_steps,
    int top_k,
    int cand_stride,
    int state_rank,
    int C
) {
    __shared__ __align__(16) float s_a[1024];
    __shared__ float s_scores[32];
    __shared__ float s_probs[32];
    __shared__ int s_chosen;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int slot = blockIdx.x;

    pdl_wait_primary();
    if (slot >= C || top_k < 1 || top_k > 32 || state_rank < 8 || state_rank > 1024 || (state_rank & 7) != 0) return;

    const int32_t* slot_cand = cand_ids + (size_t)slot * num_steps * cand_stride;
    const float* slot_unary = unary_logits + (size_t)slot * num_steps * cand_stride;
    const __nv_bfloat16* slot_proj = proj_hidden + (size_t)slot * num_steps * state_rank;
    const float* sample = d_sample_f32 + slot * 3;
    const uint32_t* rng = d_rng_u32 + slot * 4;
    int32_t* draft_ids = out_draft_ids + slot * num_steps;
    int32_t* topk_ids = out_topk_ids + (size_t)slot * num_steps * 32;
    float* topk_probs = out_topk_probs + (size_t)slot * num_steps * 32;
    int32_t* topk_lens = out_topk_lens + slot * num_steps;

    const float inv_temp = sample[0];
    const bool greedy = (inv_temp <= 0.0f) || (rng[3] == 1u);
    int prev_tok = d_anchor_token[slot];

    for (int step = 0; step < num_steps; ++step) {
        const int safe_prev = (prev_tok >= 0) ? prev_tok : 0;
        const __nv_bfloat16* pred = pred_codebook + (size_t)safe_prev * state_rank;
        const __nv_bfloat16* proj = slot_proj + (size_t)step * state_rank;
        for (int r = tid; r < state_rank; r += 256) {
            s_a[r] = __bfloat162float(pred[r]) * __bfloat162float(proj[r]);
        }
        __syncthreads();

        const int32_t* cand = slot_cand + (size_t)step * cand_stride;
        for (int c = warp; c < top_k; c += 8) {
            const int32_t cid = cand[c];
            if (cid < 0) {
                if (lane == 0) s_scores[c] = -3.402823466e38f;
                continue;
            }
            const __nv_bfloat16* succ = succ_codebook + (size_t)cid * state_rank;
            float dot = 0.0f;
            for (int r = lane * 8; r < state_rank; r += 256) {
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(succ + r));
                const float4 x0 = *reinterpret_cast<const float4*>(&s_a[r]);
                const float4 x1 = *reinterpret_cast<const float4*>(&s_a[r + 4]);
                const float2 w01 = bf16x2_bits_to_f2_v15_sm120(wv.x);
                const float2 w23 = bf16x2_bits_to_f2_v15_sm120(wv.y);
                const float2 w45 = bf16x2_bits_to_f2_v15_sm120(wv.z);
                const float2 w67 = bf16x2_bits_to_f2_v15_sm120(wv.w);
                dot = fmaf(x0.x, w01.x, dot);
                dot = fmaf(x0.y, w01.y, dot);
                dot = fmaf(x0.z, w23.x, dot);
                dot = fmaf(x0.w, w23.y, dot);
                dot = fmaf(x1.x, w45.x, dot);
                dot = fmaf(x1.y, w45.y, dot);
                dot = fmaf(x1.z, w67.x, dot);
                dot = fmaf(x1.w, w67.y, dot);
            }
            dot = warp_reduce_sum_all_sm120(dot);
            if (lane == 0) s_scores[c] = __logf(fmaxf(slot_unary[(size_t)step * cand_stride + c], 1e-30f)) + dot;
        }
        __syncthreads();

        if (tid == 0) {
            int chosen = 0;
            if (greedy) {
                for (int c = 1; c < top_k; ++c) {
                    if (s_scores[c] > s_scores[chosen]) chosen = c;
                }
                for (int c = 0; c < top_k; ++c) s_probs[c] = (c == chosen) ? 1.0f : 0.0f;
            } else {
                float mx = -3.402823466e38f;
                for (int c = 0; c < top_k; ++c) mx = fmaxf(mx, s_scores[c] * inv_temp);
                float sum = 0.0f;
                for (int c = 0; c < top_k; ++c) {
                    const float p = __expf(s_scores[c] * inv_temp - mx);
                    s_probs[c] = p;
                    sum += p;
                }
                for (int c = 0; c < top_k; ++c) s_probs[c] = s_probs[c] / sum;
                const float u = philox_u01_sm120(rng[0], rng[1], rng[2], (uint32_t)step);
                float cum = 0.0f;
                chosen = top_k - 1;
                for (int c = 0; c < top_k; ++c) {
                    cum += s_probs[c];
                    if (u < cum) {
                        chosen = c;
                        break;
                    }
                }
            }
            s_chosen = cand[chosen];
        }
        __syncthreads();

        const int tok = s_chosen;
        if (tid < top_k) {
            topk_ids[step * 32 + tid] = cand[tid];
            topk_probs[step * 32 + tid] = s_probs[tid];
        }
        if (tid == 0) {
            draft_ids[step] = tok;
            topk_lens[step] = top_k;
        }
        prev_tok = tok;
        __syncthreads();
    }
    pdl_launch_dependents();
}

// 7. Tail-row gather: rows 1 .. block_size - 1 of each slot of [C, block_size, 2048] BF16 ->
//    contiguous [C * (block_size - 1), 2048] as BF16 (out_bf16) and / or FP16 (out_fp16), both
//    nullable, in one launch (feeds hidden_proj and the batched shortlist lm_head).
// Grid: (8, C * (block_size - 1), 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_gather_tail_rows_v25_sm120(
    const __nv_bfloat16* __restrict__ src, // [C * block_size, 2048]
    __nv_bfloat16* __restrict__ out_bf16,  // [C * (block_size - 1), 2048], nullable
    __half* __restrict__ out_fp16,         // [C * (block_size - 1), 2048], nullable
    int C,
    int block_size
) {
    const int tail = block_size - 1;
    const int r = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    pdl_wait_primary();
    if (tail > 0 && r < C * tail && d < 2048) {
        const int c = r / tail;
        const int src_row = c * block_size + 1 + (r - c * tail);
        const __nv_bfloat16 v = src[(size_t)src_row * 2048 + d];
        const size_t o = (size_t)r * 2048 + d;
        if (out_bf16 != nullptr) out_bf16[o] = v;
        if (out_fp16 != nullptr) out_fp16[o] = __float2half_rn(__bfloat162float(v));
    }
    pdl_launch_dependents();
}

