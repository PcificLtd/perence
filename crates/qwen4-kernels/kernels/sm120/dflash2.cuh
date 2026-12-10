// DFlash2 5-layer speculative drafter embeddings, FP8/BF16 projections, sliding-window attention, candidate selector, and control pack kernels.
#pragma once

// 1. Captures one target-layer FP32 hidden state as BF16 tap `tap_idx` of `[B, 5, H]`.
// Grid: ((H + 255) / 256, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_capture_tap_v15_sm120(
    const float* __restrict__ x_in,
    __nv_bfloat16* __restrict__ taps_out,
    int B,
    int tap_idx,
    int H
) {
    const int b = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    pdl_wait_primary();
    if (b < B && d < H) {
        taps_out[((size_t)b * 5 + tap_idx) * H + d] = __float2bfloat16(x_in[(size_t)b * H + d]);
    }
    pdl_launch_dependents();
}

// 2. Draft block embedding: row 0 = anchor token, rows 1.. = mask token.
// Grid: ((hidden_size + 255) / 256, block_size, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_embed_block_bf16_v15_sm120(
    const __nv_bfloat16* __restrict__ embed_table,
    const int32_t* __restrict__ d_anchor_token,
    int mask_token_id,
    __nv_bfloat16* __restrict__ out,
    int block_size,
    int hidden_size
) {
    const int b = blockIdx.y;
    const int d = blockIdx.x * 256 + threadIdx.x;
    pdl_wait_primary();
    if (b < block_size && d < hidden_size) {
        const int tok = (b == 0) ? d_anchor_token[0] : mask_token_id;
        out[(size_t)b * hidden_size + d] = embed_table[(size_t)tok * hidden_size + d];
    }
    pdl_launch_dependents();
}

// 4. Qwen3 RMSNorm (`weight[h]` directly) with optional residual add, H <= 2048. Every thread
//    holds its 8 values in registers, so `x`, `residual`, `out` and `residual_out` may alias.
// Grid: (B, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_rmsnorm_bf16_v15_sm120(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ residual_out,
    int B,
    int H,
    float eps
) {
    __shared__ float s_red[8];
    const int b = blockIdx.x;

    pdl_wait_primary();
    if (b >= B || H < 1 || H > 2048) return;

    const size_t base = (size_t)b * H;
    float v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = threadIdx.x + i * 256;
        float t = 0.0f;
        if (h < H) {
            t = __bfloat162float(x[base + h]);
            if (residual != nullptr) t += __bfloat162float(residual[base + h]);
        }
        v[i] = t;
        ss = fmaf(t, t, ss);
    }
    if (residual_out != nullptr) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = threadIdx.x + i * 256;
            if (h < H) residual_out[base + h] = __float2bfloat16(v[i]);
        }
    }

    ss = warp_reduce_sum_all_sm120(ss);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total += s_red[w];
    const float inv = rsqrtf(total / (float)H + eps);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = threadIdx.x + i * 256;
        if (h < H) out[base + h] = __float2bfloat16(v[i] * inv * __bfloat162float(weight[h]));
    }
    pdl_launch_dependents();
}

// 5. `DFlashGroupedConv` (hidden 2048, 2 taps, 128 groups of 16): per-token effective kernel
//    `base_kernel[side][t][h] + coeffs_all[b][side][t][h >> 4]`, causal tap 1 masked at block starts.
// Grid: (8, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_grouped_conv_v15_sm120(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ coeffs_all,
    const __nv_bfloat16* __restrict__ base_kernel,
    __nv_bfloat16* __restrict__ out,
    int B,
    int side,
    int block_size
) {
    const int b = blockIdx.y;
    const int h = blockIdx.x * 256 + threadIdx.x;

    pdl_wait_primary();
    if (b < B && h < 2048 && block_size > 0) {
        const int g = h >> 4;
        const float delta0 = __bfloat162float(coeffs_all[((b * 2 + side) * 2 + 0) * 128 + g]);
        const float b0 = __bfloat162float(base_kernel[(side * 2 + 0) * 2048 + h]);
        float val = (b0 + delta0) * __bfloat162float(x[(size_t)b * 2048 + h]);
        if (b % block_size >= 1) {
            const float delta1 = __bfloat162float(coeffs_all[((b * 2 + side) * 2 + 1) * 128 + g]);
            const float b1 = __bfloat162float(base_kernel[(side * 2 + 1) * 2048 + h]);
            val = fmaf(b1 + delta1, __bfloat162float(x[(size_t)(b - 1) * 2048 + h]), val);
        }
        out[(size_t)b * 2048 + h] = __float2bfloat16(val);
    }
    pdl_launch_dependents();
}

// 6. SwiGLU over `[B, 2 * inter]` (`gate | up`) -> `[B, inter]`.
// Grid: ((inter + 255) / 256, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_swiglu_bf16_v15_sm120(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int B,
    int inter
) {
    const int b = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    pdl_wait_primary();
    if (b < B && i < inter) {
        const __nv_bfloat16* row = gate_up + (size_t)b * 2 * inter;
        const float g = __bfloat162float(row[i]);
        const float u = __bfloat162float(row[inter + i]);
        out[(size_t)b * inter + i] = __float2bfloat16(silu_f(g) * u);
    }
    pdl_launch_dependents();
}

// 7. Q/K head RMSNorm + exact NeoX full RoPE (pairs (d, d + 64), inv_freq = theta^(-2 p / 128)).
//    write_ctx == 0: in place on the `[B, 2560]` block QKV (Q heads, then K heads; V untouched).
//    write_ctx == 1: `[B, 512]` (`K | V`) -> BF16 rings at slot `(start + b) & 2047`.
//    The rotation angle is formed and range-reduced in FP64 so long positions keep full accuracy.
// Grid: (write_ctx ? num_kv_heads : num_q_heads + num_kv_heads, B, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void dflash2_qk_norm_rope_kv_write_v15_sm120(
    __nv_bfloat16* __restrict__ qkv_or_kv,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring,
    const int32_t* __restrict__ d_start_pos,
    int B,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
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
    if (b >= B || head_dim != 128) return;
    if (write_ctx ? (h_idx >= num_kv_heads) : (h_idx >= num_q_heads + num_kv_heads)) return;

    const int pos = d_start_pos[0] + b;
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
        const int slot = pos & 2047;
        const size_t dst = ((size_t)slot * num_kv_heads + h_idx) * 128 + d;
        k_ring[dst] = __float2bfloat16(rot);
        v_ring[dst] = head[(size_t)num_kv_heads * 128 + d];
    } else {
        head[d] = __float2bfloat16(rot);
    }
    pdl_launch_dependents();
}

// 9. Log-sum-exp merge of `num_splits` FP32 attention partials -> BF16 `[B, 16, 128]`.
// Grid: (16, B, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void dflash2_attn_splitkv_reduce_v15_sm120(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    __nv_bfloat16* __restrict__ out,
    int num_splits,
    int B
) {
    const int qh = blockIdx.x;
    const int qb = blockIdx.y;
    const int d = threadIdx.x;
    pdl_wait_primary();
    if (qb < B) {
        const int base = (qb * 16 + qh) * num_splits;
        float mm = -1e30f;
        for (int s = 0; s < num_splits; ++s) mm = fmaxf(mm, partial_m[base + s]);
        float L = 0.0f;
        float A = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float e = __expf(partial_m[base + s] - mm);
            L = fmaf(partial_l[base + s], e, L);
            A = fmaf(partial_out[(size_t)(base + s) * 128 + d], e, A);
        }
        out[(size_t)(qb * 16 + qh) * 128 + d] = __float2bfloat16(L > 0.0f ? A / L : 0.0f);
    }
    pdl_launch_dependents();
}

// 11. Exact `CandidateSelector` sequential walk (== full lattice + sample_path, scoring only the
//     chosen predecessor row). Per step: `a = pred[prev] * proj[step]` staged in SMEM, one warp per
//     candidate computes `<a, succ[cand]>` with 128-bit codebook loads, thread 0 picks argmax
//     (greedy) or samples softmax(score * inv_temp) with Philox(rng[0], rng[1]; rng[2], step).
//     Requires top_k in 1..32 and state_rank a multiple of 8 in 8..1024.
// Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_candidate_selector_walk_v15_sm120(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ unary_logits,
    const __nv_bfloat16* __restrict__ proj_hidden,
    const __nv_bfloat16* __restrict__ pred_codebook,
    const __nv_bfloat16* __restrict__ succ_codebook,
    const int32_t* __restrict__ d_anchor_token,
    const float* __restrict__ d_sample_f32,
    const uint32_t* __restrict__ d_rng_u32,
    int32_t* __restrict__ out_draft_ids,
    int32_t* __restrict__ out_topk_ids,
    float* __restrict__ out_topk_probs,
    int32_t* __restrict__ out_topk_lens,
    int num_steps,
    int top_k,
    int cand_stride,
    int state_rank
) {
    __shared__ __align__(16) float s_a[1024];
    __shared__ float s_scores[32];
    __shared__ float s_probs[32];
    __shared__ int s_chosen;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    pdl_wait_primary();
    if (top_k < 1 || top_k > 32 || state_rank < 8 || state_rank > 1024 || (state_rank & 7) != 0) return;

    const float inv_temp = d_sample_f32[0];
    const bool greedy = (inv_temp <= 0.0f) || (d_rng_u32[3] == 1u);
    int prev_tok = d_anchor_token[0];

    for (int step = 0; step < num_steps; ++step) {
        const int safe_prev = (prev_tok >= 0) ? prev_tok : 0;
        const __nv_bfloat16* pred = pred_codebook + (size_t)safe_prev * state_rank;
        const __nv_bfloat16* proj = proj_hidden + (size_t)step * state_rank;
        for (int r = tid; r < state_rank; r += 256) {
            s_a[r] = __bfloat162float(pred[r]) * __bfloat162float(proj[r]);
        }
        __syncthreads();

        const int32_t* cand = cand_ids + (size_t)step * cand_stride;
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
            // `unary_logits` carries T=1 top-32 softmax probabilities from `gpu_topk_softmax_filter_reduce`;
            // taking log(p) recovers `logit - logZ` (constant shift per row, invariant under argmax/softmax).
            if (lane == 0) s_scores[c] = __logf(fmaxf(unary_logits[(size_t)step * cand_stride + c], 1e-30f)) + dot;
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
                const float u = philox_u01_sm120(d_rng_u32[0], d_rng_u32[1], d_rng_u32[2], (uint32_t)step);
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
            out_topk_ids[step * 32 + tid] = cand[tid];
            out_topk_probs[step * 32 + tid] = s_probs[tid];
        }
        if (tid == 0) {
            out_draft_ids[step] = tok;
            out_topk_lens[step] = top_k;
        }
        prev_tok = tok;
        __syncthreads();
    }
    pdl_launch_dependents();
}

// 5. DFlash2 per-row FP8 E4M3 x BF16 Tensor Core GEMV (same ABI as dflash2_gemv_fp8_b8_v16_sm120).
//    Per-row scaling lets the MMA accumulate in FP32 across ALL of K, so the k permutation is
//    free: in chunk c, lane t loads W[row][64c + 16t .. +16) (one 16-byte load per row) and
//    X[g][64c + 16t .. +16) (two 16-byte loads); MMA j uses weight bytes 4j..4j+3
//    (a0 / a1 = k 16t+4j..+1, a2 / a3 = k 16t+4j+2..+3) and the matching BF16 pairs as b0 / b1.
//    E4M3 -> BF16 is exact; the 4 warp tiles are summed in SMEM, scaled by row_scale[row] and
//    stored as BF16 (`Y += val` in FP32 first when add_residual).
// Grid: ((N + 15) / 16, 1, 1), Block: (128, 1, 1). N % 16 == 0, K % 64 == 0, 1 <= B <= 8.
extern "C" __global__ __launch_bounds__(128, 4) void dflash2_gemv_fp8_tc_b8_v17_sm120(
    const uint8_t* __restrict__ W_fp8,   // [N, K] FP8 E4M3
    const float* __restrict__ row_scale, // [N]
    const __nv_bfloat16* __restrict__ X, // [B, K] BF16
    __nv_bfloat16* __restrict__ Y,       // [B, N] BF16
    int N,
    int K,
    int B,
    int add_residual
) {
    __shared__ __align__(16) float s_red[4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_base = blockIdx.x * 16;
    if (row_base >= N || B < 1 || B > 8) return;

    const uint8_t* w_lo = W_fp8 + (size_t)min(row_base + g, N - 1) * K;
    const uint8_t* w_hi = W_fp8 + (size_t)min(row_base + g + 8, N - 1) * K;
    const bool tok = g < B;
    const __nv_bfloat16* xg = X + (size_t)(tok ? g : 0) * K;
    const int n_chunks = K >> 6;

    uint4 wl = make_uint4(0u, 0u, 0u, 0u);
    uint4 wh = make_uint4(0u, 0u, 0u, 0u);
    if (warp_id < n_chunks) {
#ifdef QWEN4_WIDE_L2_SM120A
        wl = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (warp_id << 6) + (t << 4)));
        wh = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (warp_id << 6) + (t << 4)));
#else
        wl = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (warp_id << 6) + (t << 4)));
        wh = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (warp_id << 6) + (t << 4)));
#endif
    }

    pdl_wait_primary();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint32_t lq[4] = {wl.x, wl.y, wl.z, wl.w};
        const uint32_t hq[4] = {wh.x, wh.y, wh.z, wh.w};
        if (c + 4 < n_chunks) {
#ifdef QWEN4_WIDE_L2_SM120A
            wl = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(w_lo + ((c + 4) << 6) + (t << 4)));
            wh = ld_l2_256b_u4_sm120(reinterpret_cast<const uint4*>(w_hi + ((c + 4) << 6) + (t << 4)));
#else
            wl = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + ((c + 4) << 6) + (t << 4)));
            wh = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + ((c + 4) << 6) + (t << 4)));
#endif
        }
        uint4 xa = make_uint4(0u, 0u, 0u, 0u);
        uint4 xb = make_uint4(0u, 0u, 0u, 0u);
        if (tok) {
            const uint4* xp = reinterpret_cast<const uint4*>(xg + (c << 6) + (t << 4));
            xa = xp[0];
            xb = xp[1];
        }
        const uint32_t xq[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            mma_m16n8k16_bf16_v17_sm120(
                fp8x2_to_bf16x2_bits_v17_sm120(lq[j]), fp8x2_to_bf16x2_bits_v17_sm120(hq[j]),
                fp8x2_to_bf16x2_bits_v17_sm120(lq[j] >> 16), fp8x2_to_bf16x2_bits_v17_sm120(hq[j] >> 16),
                xq[2 * j], xq[2 * j + 1], acc
            );
        }
    }
    pdl_launch_dependents();

    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    const int row = row_base + (l >> 2) + ((j >> 1) << 3);
    if (col < B && row < N) {
        const float val = tc_tile_sum_v17_sm120(s_red, l, j) * row_scale[row];
        const size_t o = (size_t)col * N + row;
        Y[o] = add_residual ? __float2bfloat16(__bfloat162float(Y[o]) + val) : __float2bfloat16(val);
    }
}

// 5. DFlash2 BF16 x BF16 Tensor Core GEMV (same ABI and semantics as dflash2_gemv_bf16_b8_v15_sm120):
//    in chunk c, lane t loads W[row][64c + 16t .. +16) (two 16-byte loads per row) and
//    X[g][64c + 16t .. +16); MMA j uses BF16 pairs 2j (a0 / a1, b0) and 2j + 1 (a2 / a3, b1), i.e.
//    k 16t + 4j .. +3. FP32 accumulation across all K, 4 warp tiles summed in SMEM, stored as
//    BF16 (`Y += val` in FP32 first when add_residual).
// Grid: ((N + 15) / 16, 1, 1), Block: (128, 1, 1). N % 16 == 0, K % 64 == 0, 1 <= B <= 8.
extern "C" __global__ __launch_bounds__(128, 4) void dflash2_gemv_bf16_tc_b8_v18_sm120(
    const __nv_bfloat16* __restrict__ W, // [N, K] BF16
    const __nv_bfloat16* __restrict__ X, // [B, K] BF16
    __nv_bfloat16* __restrict__ Y,       // [B, N] BF16
    int N,
    int K,
    int B,
    int add_residual
) {
    __shared__ __align__(16) float s_red[4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_base = blockIdx.x * 16;
    if (row_base >= N || B < 1 || B > 8) return;

    const __nv_bfloat16* w_lo = W + (size_t)min(row_base + g, N - 1) * K;
    const __nv_bfloat16* w_hi = W + (size_t)min(row_base + g + 8, N - 1) * K;
    const bool tok = g < B;
    const __nv_bfloat16* xg = X + (size_t)(tok ? g : 0) * K;
    const int n_chunks = K >> 6;

    uint4 wl0 = make_uint4(0u, 0u, 0u, 0u), wl1 = wl0, wh0 = wl0, wh1 = wl0;
    if (warp_id < n_chunks) {
        const uint4* pl = reinterpret_cast<const uint4*>(w_lo + (warp_id << 6) + (t << 4));
        const uint4* ph = reinterpret_cast<const uint4*>(w_hi + (warp_id << 6) + (t << 4));
        wl0 = ld_cs_u4_sm120(pl);
        wl1 = ld_cs_u4_sm120(pl + 1);
        wh0 = ld_cs_u4_sm120(ph);
        wh1 = ld_cs_u4_sm120(ph + 1);
    }

    pdl_wait_primary();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint32_t lq[8] = {wl0.x, wl0.y, wl0.z, wl0.w, wl1.x, wl1.y, wl1.z, wl1.w};
        const uint32_t hq[8] = {wh0.x, wh0.y, wh0.z, wh0.w, wh1.x, wh1.y, wh1.z, wh1.w};
        if (c + 4 < n_chunks) {
            const uint4* pl = reinterpret_cast<const uint4*>(w_lo + ((c + 4) << 6) + (t << 4));
            const uint4* ph = reinterpret_cast<const uint4*>(w_hi + ((c + 4) << 6) + (t << 4));
            wl0 = ld_cs_u4_sm120(pl);
            wl1 = ld_cs_u4_sm120(pl + 1);
            wh0 = ld_cs_u4_sm120(ph);
            wh1 = ld_cs_u4_sm120(ph + 1);
        }
        uint4 xa = make_uint4(0u, 0u, 0u, 0u);
        uint4 xb = make_uint4(0u, 0u, 0u, 0u);
        if (tok) {
            const uint4* xp = reinterpret_cast<const uint4*>(xg + (c << 6) + (t << 4));
            xa = xp[0];
            xb = xp[1];
        }
        const uint32_t xq[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            mma_m16n8k16_bf16_v17_sm120(lq[2 * j], hq[2 * j], lq[2 * j + 1], hq[2 * j + 1], xq[2 * j], xq[2 * j + 1], acc);
        }
    }
    pdl_launch_dependents();

    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    const int row = row_base + (l >> 2) + ((j >> 1) << 3);
    if (col < B && row < N) {
        const float val = tc_tile_sum_v17_sm120(s_red, l, j);
        const size_t o = (size_t)col * N + row;
        Y[o] = add_residual ? __float2bfloat16(__bfloat162float(Y[o]) + val) : __float2bfloat16(val);
    }
}

// 7. dflash2_grouped_conv_v15_sm120 (side = 1) -> BF16 -> dflash2_rmsnorm_bf16_v15_sm120 in ONE
//    launch, bit-identical to the two-launch sequence: block b computes the side-1 conv of token b
//    (`coeffs` / `base_kernel` use the v15 `[B, 2, 2, 128]` / `[2, 2, 2048]` layouts; tap 1 reads
//    x[b - 1] when b % block_size >= 1), rounds it to BF16, adds residual[b] (nullable) in FP32,
//    stores residual_out[b] (nullable), then the v15 RMSNorm (`norm_w[h]` directly).
//    residual_out may alias residual (block b only touches row b); x must not alias out.
// Grid: (B, 1, 1), Block: (256, 1, 1). H == 2048.
extern "C" __global__ __launch_bounds__(256, 4) void dflash2_grouped_conv_rmsnorm_v19_sm120(
    const __nv_bfloat16* __restrict__ x,          // [B, 2048] BF16 (post-O or post-Down output)
    const __nv_bfloat16* __restrict__ coeffs,     // [B, 2, 2, 128] BF16 (v15 coeffs_all; side 1 used)
    const __nv_bfloat16* __restrict__ base_kernel,// [2, 2, 2048] BF16 (v15 base kernel; side 1 used)
    const __nv_bfloat16* __restrict__ residual,   // [B, 2048] BF16 (nullable)
    const __nv_bfloat16* __restrict__ norm_w,     // [2048] BF16 (direct Qwen3 weight)
    __nv_bfloat16* __restrict__ out,              // [B, 2048] BF16
    __nv_bfloat16* __restrict__ residual_out,     // [B, 2048] BF16 (nullable: bf16(conv(x)) + residual)
    int B,
    int block_size,
    int H,
    float eps
) {
    __shared__ float s_red[8];
    const int b = blockIdx.x;

    pdl_wait_primary();
    if (b >= B || H != 2048 || block_size <= 0) return;

    const size_t base = (size_t)b * 2048;
    const bool tap1 = (b % block_size) >= 1;
    const __nv_bfloat16* c0 = coeffs + (size_t)((b * 2 + 1) * 2 + 0) * 128;
    const __nv_bfloat16* c1 = coeffs + (size_t)((b * 2 + 1) * 2 + 1) * 128;
    float v[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = threadIdx.x + i * 256;
        const int g = h >> 4;
        float val = (__bfloat162float(base_kernel[2 * 2048 + h]) + __bfloat162float(c0[g])) * __bfloat162float(x[base + h]);
        if (tap1) {
            const float k1 = __bfloat162float(base_kernel[3 * 2048 + h]) + __bfloat162float(c1[g]);
            val = fmaf(k1, __bfloat162float(x[base - 2048 + h]), val);
        }
        float t = __bfloat162float(__float2bfloat16(val));
        if (residual != nullptr) t += __bfloat162float(residual[base + h]);
        v[i] = t;
        ss = fmaf(t, t, ss);
    }
    if (residual_out != nullptr) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) residual_out[base + threadIdx.x + i * 256] = __float2bfloat16(v[i]);
    }

    ss = warp_reduce_sum_all_sm120(ss);
    if ((threadIdx.x & 31) == 0) s_red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float total = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) total += s_red[w];
    const float inv = rsqrtf(total / (float)H + eps);

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = threadIdx.x + i * 256;
        out[base + h] = __float2bfloat16(v[i] * inv * __bfloat162float(norm_w[h]));
    }
    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(128, 4) void dflash2_attn_sliding_bf16_tc_b8_v21_sm120(
    const __nv_bfloat16* __restrict__ qkv_blk, // [B, 2560] (Q: 0..2048, K: 2048..2304, V: 2304..2560)
    const __nv_bfloat16* __restrict__ k_ring,  // [2048, 2, 128] bf16 ring buffer
    const __nv_bfloat16* __restrict__ v_ring,  // [2048, 2, 128] bf16 ring buffer
    const int32_t* __restrict__ d_prefix_len,  // [1] i32
    __nv_bfloat16* __restrict__ out,           // [B, 16, 128] bf16 (num_splits == 1)
    float* __restrict__ partial_out,           // [B, 16, num_splits, 128] f32
    float* __restrict__ partial_m,             // [B, 16, num_splits] f32
    float* __restrict__ partial_l,             // [B, 16, num_splits] f32
    int num_splits,
    int is_causal
) {
    __shared__ __align__(16) __nv_bfloat16 s_k[2][16 * V21_ATTN_STRIDE];
    __shared__ __align__(16) __nv_bfloat16 s_v[2][16 * V21_ATTN_STRIDE];
    const int kvh = blockIdx.x;
    const int split = blockIdx.y;
    const int tok_pair = blockIdx.z;
    const int B = gridDim.z * 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const float scale = rsqrtf(128.0f);
    if (kvh > 1 || B > 8) return;

    pdl_wait_primary();
    const int prefix = d_prefix_len[0];
    const int qb0 = tok_pair * 2;
    const int qb1 = qb0 + 1;
    const bool has_qb1 = (qb1 < B);
    const int min_ctx_start = max(0, prefix + qb0 - 2047);
    const int ctx_count = max(0, prefix - min_ctx_start);
    const int per = (ctx_count + num_splits - 1) / num_splits;
    const int k_beg = min(prefix, min_ctx_start + split * per);
    const int k_end = min(prefix, k_beg + per);
    const int n_ctx = max(0, k_end - k_beg);
    const int total = n_ctx + ((split == 0) ? B : 0);
    const int start0 = max(0, prefix + qb0 - 2047);
    const int start1 = max(0, prefix + (has_qb1 ? qb1 : qb0) - 2047);

    // Q fragments of the 16 rows (row g: token qb0, row g + 8: token qb1; head 8 kvh + g).
    const __nv_bfloat16* q0 = qkv_blk + (size_t)qb0 * 2560 + (kvh * 8 + g) * 128 + 2 * t;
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
    if (n_tiles > 0) attn_kv_ld_v21_sm120(qkv_blk, k_ring, v_ring, ld_j, n_ctx, total, k_beg, kvh, ld_c, kr, vr);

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
            attn_kv_ld_v21_sm120(qkv_blk, k_ring, v_ring, (tile + 1) * 16 + ld_j, n_ctx, total, k_beg, kvh, ld_c, kr, vr);
        }

        // S = Q . K^T (16 rows x 16 keys), FP32.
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

        // Mask: key idx < n_ctx is ring position k_beg + idx (row window start), else block key.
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

        // P (BF16) as the A fragment of P . V: a0 / a2 = row g keys (2t | 2t + 8), a1 / a3 = row g + 8.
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
    const int r0 = qb0 * 16 + qh;
    const int r1 = qb1 * 16 + qh;
    const int idx0 = r0 * num_splits + split;
    const int idx1 = r1 * num_splits + split;
    if (partial_out != nullptr) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int d = warp * 32 + nt * 8 + 2 * t;
            *reinterpret_cast<float2*>(&partial_out[(size_t)idx0 * 128 + d]) = make_float2(o[nt][0], o[nt][1]);
            *reinterpret_cast<float2*>(&partial_out[(size_t)idx1 * 128 + d]) = make_float2(o[nt][2], o[nt][3]);
        }
        if (warp == 0 && t == 0) {
            partial_m[idx0] = m0;
            partial_l[idx0] = l0;
            partial_m[idx1] = m1;
            partial_l[idx1] = l1;
        }
    }
    if (num_splits == 1 && out != nullptr) {
        const float inv0 = (l0 > 0.0f) ? 1.0f / l0 : 0.0f;
        const float inv1 = (l1 > 0.0f) ? 1.0f / l1 : 0.0f;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int d = warp * 32 + nt * 8 + 2 * t;
            *reinterpret_cast<__nv_bfloat162*>(&out[(size_t)r0 * 128 + d]) = __floats2bfloat162_rn(o[nt][0] * inv0, o[nt][1] * inv0);
            *reinterpret_cast<__nv_bfloat162*>(&out[(size_t)r1 * 128 + d]) = __floats2bfloat162_rn(o[nt][2] * inv1, o[nt][3] * inv1);
        }
    }
    pdl_launch_dependents();
}

// 4. dflash2_gemv_bf16_tc_b8_v18_sm120 (conv_proj [512, 2048] -> BF16 coeffs_all [B, 512], both
//    sides) + dflash2_grouped_conv_v15_sm120 (side) in one launch: every block runs its V18 16-row
//    tile and counts itself in on conv_done; only the block that reads 31 (the last of the 32)
//    re-arms the counter and applies the grouped conv to all B x 2048 elements, reading the fresh
//    coefficients from L2. No block ever waits on another, so it cannot deadlock on any GPU.
// Grid: (N / 16 = 32, 1, 1), Block: (128, 1, 1). N = 512, K = 2048, 1 <= B <= 8.
extern "C" __global__ __launch_bounds__(128, 4) void dflash2_conv_proj_and_grouped_conv_v21_sm120(
    const __nv_bfloat16* __restrict__ W_proj,      // [512, 2048] BF16
    const __nv_bfloat16* __restrict__ X,           // [B, 2048] BF16 (b_norm)
    __nv_bfloat16* __restrict__ coeffs_all,        // [B, 512] BF16 = [B, 2 sides, 2 taps, 128]
    const __nv_bfloat16* __restrict__ base_kernel, // [4, 2048] BF16
    __nv_bfloat16* __restrict__ conv_out,          // [B, 2048] BF16 grouped conv output of `side`
    uint32_t* __restrict__ conv_done,              // unused (group-local parallel, zero atomics)
    int N,                                         // 512
    int K,                                         // 2048
    int B,                                         // 1..=8
    int side,                                      // 0 or 1
    int block_size                                 // 8
) {
    (void)conv_done;
    __shared__ __align__(16) float s_red[4][32][4];
    __shared__ __align__(16) float s_coeff[8][2][8];
    if (N != 512 || (int)gridDim.x != (N >> 4) || K != 2048 || B < 1 || B > 8 || side < 0 || side > 1 || block_size <= 0) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    // Group-local pairing: each CTA computes BOTH tap 0 and tap 1 for 8 consecutive groups of
    // one side (`blk_side`), so all 16 CTAs of `side` apply grouped_conv in parallel straight
    // from shared memory `s_coeff[8][2][8]` with zero atomics and zero `__threadfence()`.
    const int blk_side = static_cast<int>(blockIdx.x) >> 4;
    const int g0 = (static_cast<int>(blockIdx.x) & 15) << 3;
    const int row_t0 = blk_side * 256 + g0;
    const int row_t1 = blk_side * 256 + 128 + g0;

    const __nv_bfloat16* w_lo = W_proj + (size_t)(row_t0 + g) * K;
    const __nv_bfloat16* w_hi = W_proj + (size_t)(row_t1 + g) * K;
    const bool tok = g < B;
    const __nv_bfloat16* xg = X + (size_t)(tok ? g : 0) * K;
    const int n_chunks = K >> 6;

    uint4 wl0, wl1, wh0, wh1;
    {
        const uint4* pl = reinterpret_cast<const uint4*>(w_lo + (warp_id << 6) + (t << 4));
        const uint4* ph = reinterpret_cast<const uint4*>(w_hi + (warp_id << 6) + (t << 4));
        wl0 = ld_cs_u4_sm120(pl);
        wl1 = ld_cs_u4_sm120(pl + 1);
        wh0 = ld_cs_u4_sm120(ph);
        wh1 = ld_cs_u4_sm120(ph + 1);
    }

    pdl_wait_primary();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint32_t lq[8] = {wl0.x, wl0.y, wl0.z, wl0.w, wl1.x, wl1.y, wl1.z, wl1.w};
        const uint32_t hq[8] = {wh0.x, wh0.y, wh0.z, wh0.w, wh1.x, wh1.y, wh1.z, wh1.w};
        if (c + 4 < n_chunks) {
            const uint4* pl = reinterpret_cast<const uint4*>(w_lo + ((c + 4) << 6) + (t << 4));
            const uint4* ph = reinterpret_cast<const uint4*>(w_hi + ((c + 4) << 6) + (t << 4));
            wl0 = ld_cs_u4_sm120(pl);
            wl1 = ld_cs_u4_sm120(pl + 1);
            wh0 = ld_cs_u4_sm120(ph);
            wh1 = ld_cs_u4_sm120(ph + 1);
        }
        uint4 xa = make_uint4(0u, 0u, 0u, 0u);
        uint4 xb = make_uint4(0u, 0u, 0u, 0u);
        if (tok) {
            const uint4* xp = reinterpret_cast<const uint4*>(xg + (c << 6) + (t << 4));
            xa = xp[0];
            xb = xp[1];
        }
        const uint32_t xq[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            mma_m16n8k16_bf16_v17_sm120(lq[2 * j], hq[2 * j], lq[2 * j + 1], hq[2 * j + 1], xq[2 * j], xq[2 * j + 1], acc);
        }
    }

    tc_tile_stash_v17_sm120(s_red, acc, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    const int local_r = (l >> 2) + ((j >> 1) << 3);
    if (col < B) {
        const float sum = tc_tile_sum_v17_sm120(s_red, l, j);
        const __nv_bfloat16 bf = __float2bfloat16(sum);
        const int tap = local_r >> 3;
        const int gr_local = local_r & 7;
        const int dst_row = (tap == 0) ? (row_t0 + gr_local) : (row_t1 + gr_local);
        coeffs_all[(size_t)col * 512 + dst_row] = bf;
        s_coeff[col][tap][gr_local] = __bfloat162float(bf);
    }
    __syncthreads();

    if (blk_side == side) {
        const int h = (g0 << 4) + tid;
        const int gr_local = tid >> 4;
        const float b0 = __bfloat162float(base_kernel[(side * 2 + 0) * 2048 + h]);
        const float b1 = __bfloat162float(base_kernel[(side * 2 + 1) * 2048 + h]);
        float x_prev = 0.0f;
        for (int b = 0; b < B; ++b) {
            const float x_cur = __bfloat162float(X[(size_t)b * 2048 + h]);
            float val = (b0 + s_coeff[b][0][gr_local]) * x_cur;
            if ((b % block_size) >= 1) {
                val = fmaf(b1 + s_coeff[b][1][gr_local], x_prev, val);
            }
            conv_out[(size_t)b * 2048 + h] = __float2bfloat16(val);
            x_prev = x_cur;
        }
    }
    pdl_launch_dependents();
}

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

// ============================================================================
// V29-6: batched DFlash2 shortlist lm_head Stage-1 Top-K with a device-resident shortlist length.
// ============================================================================
// gemv_nvfp4_shortlist_lmhead_topk_batched_v25_sm120 (same grid, weights, partial layout) with
// shortlist_len = *d_short_len read after the PDL wait. Every kernel argument is then constant
// across draft rounds, so the draft CUDA graph (Graph A) is captured once and replayed while the
// host only rewrites the 4-byte length (and the id list) before each replay.
// Static SMEM: 33,024 B.
// Grid: (num_partials, (B + 7) / 8, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void dflash2_shortlist_lmhead_dynlen_v29_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,          // [B, K]
    const int32_t* __restrict__ shortlist_ids,  // [*d_short_len] global vocab ids
    const int32_t* __restrict__ d_short_len,    // [1] device-resident shortlist length
    int K,
    int B,                                      // 1..=512
    int top_k,                                  // 1..=32
    float* __restrict__ partial_vals,           // [B, gridDim.x, top_k]
    int32_t* __restrict__ partial_ids           // [B, gridDim.x, top_k]
) {
    if (B < 1 || B > 1024 || top_k <= 0 || top_k > 32 || K <= 0 || K > 2048 || (K & 31) != 0 || blockDim.x != 256) return;
    const int b_base = blockIdx.y * 8;
    if (b_base >= B) return;
    const int b_cnt = min(8, B - b_base);

    const int tid = threadIdx.x;
    constexpr int num_warps = 8;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int eff_k = top_k;
    const float neg_inf = -__int_as_float(0x7f800000);

    __shared__ union {
        __align__(16) uint4 s_x[8][256];   // 8 tokens x 2048 FP16 (swizzled)
        struct {
            float v[8][8][32];             // [token][warp] Top-K values
            int32_t i[8][8][32];           // [token][warp] Top-K ids
        } m;
    } smem;
    __shared__ float s_cur_min[8][8];

    pdl_wait_primary();
    const int shortlist_len = d_short_len[0];
    if (shortlist_len <= 0) return;
    pdl_launch_dependents();

    if (lane < 8) s_cur_min[warp_id][lane] = neg_inf;
    const int tile_u4 = K >> 3;
    const __half* x_slice = X_fp16 + (size_t)b_base * K;
    for (int bi = 0; bi < b_cnt; ++bi) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x_slice + (size_t)bi * K);
        for (int u = tid; u < tile_u4; u += 256) {
            smem.s_x[bi][smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
        }
    }
    __syncthreads();

    float tk_v[8];
    int32_t tk_i[8];
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        tk_v[b] = neg_inf;
        tk_i[b] = 0x7fffffff;
    }
    int fill_cnt = 0;
    const int k_vec = K >> 5;
    const size_t row_bytes = (size_t)(K >> 1);
    const size_t row_scales = (size_t)(K >> 4);

    for (int idx = blockIdx.x * 8 + warp_id; idx < shortlist_len; idx += gridDim.x * 8) {
        const int32_t row = shortlist_ids[idx];
        const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * row_bytes);
        const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * row_scales);
        float acc[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) acc[b] = 0.0f;
        for (int c = lane; c < k_vec; c += 64) {
            const bool has2 = c + 32 < k_vec;
            const uint4 raw0 = ld_evict_last_u4_sm120(w_row + c);
            const uint16_t sc0 = ld_evict_last_u16_v21_sm120(s_row + c);
            uint4 raw1 = make_uint4(0u, 0u, 0u, 0u);
            uint16_t sc1 = 0;
            if (has2) {
                raw1 = ld_evict_last_u4_sm120(w_row + c + 32);
                sc1 = ld_evict_last_u16_v21_sm120(s_row + c + 32);
            }
            shortlist_chunk_v21_sm120(raw0, sc0, c, smem.s_x, b_cnt, acc);
            if (has2) shortlist_chunk_v21_sm120(raw1, sc1, c + 32, smem.s_x, b_cnt, acc);
        }

        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < b_cnt) {
                if (eff_k == 1) {
                    const float val = warp_reduce_sum(acc[b]) * tensor_scale;
                    if (lane == 0) argmax_update_sm120(tk_v[b], tk_i[b], val, row);
                } else {
                    const float val = warp_reduce_sum_all_sm120(acc[b]) * tensor_scale;
                    float cm = s_cur_min[warp_id][b];
                    if (fill_cnt < eff_k || val > cm) {
                        int fc = fill_cnt;
                        warp_topk_insert_sm120(val, row, eff_k, lane, tk_v[b], tk_i[b], cm, fc);
                        if (lane == 0) s_cur_min[warp_id][b] = cm;
                    }
                }
            }
        }
        if (eff_k > 1) {
            __syncwarp();
            if (fill_cnt < eff_k) ++fill_cnt;
        }
    }

    // All warps are done with smem.s_x before the unioned smem.m stash overwrites it.
    __syncthreads();
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        if (b < b_cnt) lmhead_stash_v19_sm120(tk_v[b], tk_i[b], eff_k, lane, smem.m.v[b][warp_id], smem.m.i[b][warp_id]);
    }
    __syncthreads();

    for (int b = warp_id; b < b_cnt; b += num_warps) {
        const size_t out_off = ((size_t)(b_base + b) * gridDim.x + blockIdx.x) * (size_t)eff_k;
        lmhead_warp_merge_v19_sm120(
            smem.m.v[b], smem.m.i[b], eff_k, eff_k, lane, num_warps,
            partial_vals + out_off, partial_ids + out_off
        );
    }
}

// ============================================================================
// V33-5: 64-row-slab Blackwell W4A4 Tensor-Core dynamic-length DFlash2 shortlist lm_head.
// Grid: (nvb, ceil(B / 64), 1), Block: (128, 1, 1).
// Emits [B, nvb, 32] sorted partials consumed directly by `gpu_topk_softmax_filter_reduce`.
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 2) void dflash2_shortlist_lmhead_w4a4_v33_sm120(
    const uint8_t* __restrict__ act_packed,    // [B, 1024]
    const uint8_t* __restrict__ act_scales,    // [B, 128]
    const float* __restrict__ act_gs,          // [B]
    const uint8_t* __restrict__ w_packed,      // [V, 1024]
    const uint8_t* __restrict__ w_scales,      // [V, 128]
    const float* __restrict__ w_ts,            // [1]
    const int32_t* __restrict__ shortlist_ids, // [*d_short_len]
    const int32_t* __restrict__ d_short_len,   // [1] device-resident shortlist length
    float* __restrict__ out_vals,              // [B, nvb, 32]
    int32_t* __restrict__ out_ids,             // [B, nvb, 32]
    int B,
    int num_v_blocks
) {
    constexpr int M_TILES = V30_LM_BM / 16;
    constexpr int WARP_ROWS = 16 / 4;
    constexpr int K_STAGES = 2048 / 128;
    // Wave 4.8A: Single-buffered register-pipelined loads + SMEM top-32 state (~44.5 KiB SMEM,
    // REG <= 180 -> 2 CTAs/SM on Blackwell instead of 1 CTA/SM!).
    __shared__ __align__(16) uint8_t s_a[V30_LM_BM][V26_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_w[V27_LM_BN][V26_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_sa[V30_LM_BM][8];
    __shared__ __align__(16) uint8_t s_sw[V27_LM_BN][8];
    __shared__ __align__(16) float s_tile[16][V27_LM_TILE_LD];
    __shared__ int32_t s_vid_tile[2][V27_LM_BN];
    __shared__ float s_rs[V30_LM_BM];
    __shared__ __align__(16) float s_tk_v[V30_LM_BM][V27_TOPK];
    __shared__ __align__(16) int32_t s_tk_i[V30_LM_BM][V27_TOPK];
    __shared__ float s_cur_min[V30_LM_BM];

    pdl_wait_primary();

    const int nvb = (num_v_blocks > 0) ? num_v_blocks : 16;
    const int vb = blockIdx.x;
    const int row0 = blockIdx.y * V30_LM_BM;
    if (nvb > V30_LM_MAX_SPLITS_RUNTIME || vb >= nvb || row0 >= B) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const float neg_inf = -__int_as_float(0x7f800000);

    const int slen = d_short_len[0];
    if (slen <= 0) {
        for (int lr = warp; lr < V30_LM_BM; lr += 4) {
            const int row = row0 + lr;
            if (row < B) {
                const size_t base = ((size_t)row * nvb + vb) * V27_TOPK + lane;
                out_vals[base] = neg_inf;
                out_ids[base] = -1;
            }
        }
        pdl_launch_dependents();
        return;
    }

    if (tid < V30_LM_BM) {
        const int row = row0 + tid;
        s_rs[tid] = (row < B) ? act_gs[row] * w_ts[0] : 0.0f;
        s_cur_min[tid] = neg_inf;
    }
    for (int rr = warp; rr < V30_LM_BM; rr += 4) {
        s_tk_v[rr][lane] = neg_inf;
        s_tk_i[rr][lane] = 0x7fffffff;
    }

    const int chunk = (slen > 0) ? ((slen + nvb - 1) / nvb) : 0;
    const int v_beg = min(vb * chunk, slen);
    const int v_end = min(v_beg + chunk, slen);
    const int n_tiles = (v_end > v_beg) ? ((v_end - v_beg + V27_LM_BN - 1) / V27_LM_BN) : 0;
    const int ld_r0 = tid >> 2;
    const int ld_col = (tid & 3) << 4;

    if (n_tiles > 0) {
        s_vid_tile[0][tid] = (v_beg + tid < v_end) ? shortlist_ids[v_beg + tid] : -1;
    }
    __syncthreads();

#ifndef QWEN4_WIDE_L2_SM120A
    const uint64_t evict_last = createpolicy_l2_evict_last_sm120();
#endif
    auto load_tile = [&](int it_idx, uint4& out_a0, uint4& out_a1, uint2& out_sa, uint4 (&out_wv)[4], uint2& out_sw) __attribute__((always_inline)) {
        const int kt = it_idx & 15;
        const int vs = (it_idx >> 4) & 1;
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
            const int32_t raw_vid = s_vid_tile[vs][r];
            if (raw_vid >= 0) {
                const uint4* wp = reinterpret_cast<const uint4*>(
                    w_packed + (size_t)raw_vid * 1024 + kt * 64 + ld_col
                );
#ifdef QWEN4_WIDE_L2_SM120A
                out_wv[pass] = ld_l2_256b_u4_sm120(wp);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
                uint4 v;
                asm volatile(
                    "ld.global.nc.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                    : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                    : "l"(wp), "l"(evict_last)
                );
                out_wv[pass] = v;
#else
                out_wv[pass] = *wp;
#endif
            } else {
                out_wv[pass] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const int32_t raw_vid_t = s_vid_tile[vs][tid];
        out_sw = (raw_vid_t >= 0)
            ? *reinterpret_cast<const uint2*>(w_scales + (size_t)raw_vid_t * 128 + kt * 8)
            : make_uint2(0u, 0u);
    };

    float acc[M_TILES][4][4] = {};
    const int total = n_tiles * K_STAGES;
    uint4 a0 = make_uint4(0u, 0u, 0u, 0u), a1 = make_uint4(0u, 0u, 0u, 0u);
    uint2 sa = make_uint2(0u, 0u), sw = make_uint2(0u, 0u);
    uint4 wv[4];
    if (total > 0) {
        load_tile(0, a0, a1, sa, wv, sw);
    }

    #pragma unroll 1
    for (int it = 0; it < total; ++it) {
        const int vti = it >> 4;
        const int vs = vti & 1;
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
        // Stage next V-tile's shortlist IDs 15 K-stages ahead (shares existing barrier!).
        if ((it & 15) == 0 && vti + 1 < n_tiles) {
            const int nxt_vt = v_beg + (vti + 1) * V27_LM_BN;
            s_vid_tile[vs ^ 1][tid] = (nxt_vt + tid < v_end) ? shortlist_ids[nxt_vt + tid] : -1;
        }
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
                        mma_nvfp4_m16n8k64_v26(
                            af0, af1, af2, af3, b0, b1, sfa, sb, acc[mt][nt]
                        );
                    }
                }
            }
        }
        __syncthreads();

        if ((it & 15) == 15) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int slab_row = row0 + mt * 16;
                if (slab_row >= B) break;
                const float rs_lo = s_rs[mt * 16 + g];
                const float rs_hi = s_rs[mt * 16 + g + 8];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int col = warp * 32 + nt * 8 + (tq << 1);
                    *reinterpret_cast<float2*>(&s_tile[g][col]) =
                        make_float2(acc[mt][nt][0] * rs_lo, acc[mt][nt][1] * rs_lo);
                    *reinterpret_cast<float2*>(&s_tile[g + 8][col]) =
                        make_float2(acc[mt][nt][2] * rs_hi, acc[mt][nt][3] * rs_hi);
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;
                }
                __syncthreads();

                #pragma unroll 1
                for (int r = 0; r < WARP_ROWS; ++r) {
                    const int lr = warp * WARP_ROWS + r;
                    if (slab_row + lr < B) {
                        const int row_l = mt * 16 + lr;
                        float rv = s_tk_v[row_l][lane];
                        int32_t ri = s_tk_i[row_l][lane];
                        float rmin = s_cur_min[row_l];
                        #pragma unroll 1
                        for (int j = 0; j < 4; ++j) {
                            const int col = j * 32 + lane;
                            const int32_t vid = s_vid_tile[vs][col];
                            const float val = s_tile[lr][col];
                            warp_topk32_merge_chunk_v36(val, vid, vid >= 0, lane, rv, ri, rmin);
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
                const float val = s_tk_v[row_l][lane];
                const int32_t id = s_tk_i[row_l][lane];
                const size_t o = ((size_t)row * nvb + vb) * V27_TOPK + lane;
                out_vals[o] = val;
                out_ids[o] = (id == 0x7fffffff) ? -1 : id;
            }
        }
    }

    pdl_launch_dependents();
}

// V34-16: Native Blackwell FP8 `m16n8k32` multi-slot DFlash2 GEMM (exact 8-arg ABI of V25).
// Wave 4.6A: Vectorized K=64 tiles with 16B-aligned, 0-bank-conflict `s_x[32][80]` / `s_w[32][80]`,
// `uint4` 16B global loads for both `X_bf16` and `W_fp8`, hardware `__nv_cvt_float2_to_fp8x2`,
// `uint4` SMEM stores, and 2x fewer `__syncthreads()` barriers + 2x fewer rescale FMAs!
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
    __shared__ __align__(16) uint8_t s_x[32][80];
    __shared__ __align__(16) uint8_t s_w[32][80];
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
    const int q_seg = (tid & 3) << 4; // 0, 16, 32, 48
    const bool k_aligned16 = ((K & 15) == 0);

    for (int k0 = 0; k0 < K; k0 += 64) {
        // Quantize X[m0..m0+32, k0..k0+64] BF16 -> FP8 E4M3 + per-row dynamic scale (16 elems/thread).
        {
            const int gr = m0 + q_row;
            float xv[16];
            float amax = 0.0f;
            if (gr < B && k_aligned16 && k0 + q_seg + 16 <= K) {
                const uint4* xp = reinterpret_cast<const uint4*>(X_bf16 + (size_t)gr * K + k0 + q_seg);
                const uint4 v0 = xp[0];
                const uint4 v1 = xp[1];
                const uint32_t words[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[j]));
                    xv[j * 2] = f2.x;
                    xv[j * 2 + 1] = f2.y;
                    amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int gk = k0 + q_seg + i;
                    const float v = (gr < B && gk < K) ? __bfloat162float(X_bf16[(size_t)gr * K + gk]) : 0.0f;
                    xv[i] = v;
                    amax = fmaxf(amax, fabsf(v));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
            if ((tid & 3) == 0) s_xsc[q_row] = sc;
            uint32_t pk[4];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint16_t lo = __nv_cvt_float2_to_fp8x2(
                    make_float2(xv[w * 4] * inv, xv[w * 4 + 1] * inv), __NV_SATFINITE, __NV_E4M3);
                const uint16_t hi = __nv_cvt_float2_to_fp8x2(
                    make_float2(xv[w * 4 + 2] * inv, xv[w * 4 + 3] * inv), __NV_SATFINITE, __NV_E4M3);
                pk[w] = (uint32_t)lo | ((uint32_t)hi << 16);
            }
            *reinterpret_cast<uint4*>(&s_x[q_row][q_seg]) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
        }
        // Load W_fp8[n0..n0+32, k0..k0+64] directly (16 bytes per thread via uint4).
        {
            const int gn = n0 + q_row;
            if (gn < N && k_aligned16 && k0 + q_seg + 16 <= K) {
                *reinterpret_cast<uint4*>(&s_w[q_row][q_seg]) =
                    *reinterpret_cast<const uint4*>(W_fp8 + (size_t)gn * K + k0 + q_seg);
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int gk = k0 + q_seg + i;
                    s_w[q_row][q_seg + i] = (gn < N && gk < K) ? W_fp8[(size_t)gn * K + gk] : 0u;
                }
            }
        }
        __syncthreads();

        const int mr = wm * 16 + g;
        const int bo = t << 2;
        const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&s_x[mr][bo]);
        const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&s_x[mr + 8][bo]);
        const uint32_t a2_0 = *reinterpret_cast<const uint32_t*>(&s_x[mr][bo + 16]);
        const uint32_t a3_0 = *reinterpret_cast<const uint32_t*>(&s_x[mr + 8][bo + 16]);
        const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&s_x[mr][bo + 32]);
        const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&s_x[mr + 8][bo + 32]);
        const uint32_t a2_1 = *reinterpret_cast<const uint32_t*>(&s_x[mr][bo + 48]);
        const uint32_t a3_1 = *reinterpret_cast<const uint32_t*>(&s_x[mr + 8][bo + 48]);
        const float xsc_lo = s_xsc[mr];
        const float xsc_hi = s_xsc[mr + 8];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int nr = wn * 16 + nt * 8 + g;
            float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            mma_m16n8k32_e4m3_f32_v34(
                a0_0, a1_0, a2_0, a3_0,
                *reinterpret_cast<const uint32_t*>(&s_w[nr][bo]),
                *reinterpret_cast<const uint32_t*>(&s_w[nr][bo + 16]),
                d
            );
            mma_m16n8k32_e4m3_f32_v34(
                a0_1, a1_1, a2_1, a3_1,
                *reinterpret_cast<const uint32_t*>(&s_w[nr][bo + 32]),
                *reinterpret_cast<const uint32_t*>(&s_w[nr][bo + 48]),
                d
            );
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

// V34-18: Fused DFlash2 MLP gate_up FP8 `m16n8k32` + SwiGLU in ONE launch.
// Wave 4.6A: Vectorized K=64 tiles with 16B-aligned, 0-bank-conflict `s_x[32][80]` / `s_wg[32][80]`
// / `s_wu[32][80]`, `uint4` 16B global loads, hardware `__nv_cvt_float2_to_fp8x2`, and 2x fewer
// `__syncthreads()` barriers + 2x fewer rescale FMAs!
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
    __shared__ __align__(16) uint8_t s_x[32][80];
    __shared__ __align__(16) uint8_t s_wg[32][80];
    __shared__ __align__(16) uint8_t s_wu[32][80];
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
    const int q_seg = (tid & 3) << 4; // 0, 16, 32, 48
    const bool k_aligned16 = ((K & 15) == 0);

    for (int k0 = 0; k0 < K; k0 += 64) {
        {
            const int gr = m0 + q_row;
            float xv[16];
            float amax = 0.0f;
            if (gr < B && k_aligned16 && k0 + q_seg + 16 <= K) {
                const uint4* xp = reinterpret_cast<const uint4*>(X_bf16 + (size_t)gr * K + k0 + q_seg);
                const uint4 v0 = xp[0];
                const uint4 v1 = xp[1];
                const uint32_t words[8] = { v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w };
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[j]));
                    xv[j * 2] = f2.x;
                    xv[j * 2 + 1] = f2.y;
                    amax = fmaxf(amax, fmaxf(fabsf(f2.x), fabsf(f2.y)));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int gk = k0 + q_seg + i;
                    const float v = (gr < B && gk < K) ? __bfloat162float(X_bf16[(size_t)gr * K + gk]) : 0.0f;
                    xv[i] = v;
                    amax = fmaxf(amax, fabsf(v));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float sc = (amax > 1e-30f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv = (amax > 1e-30f) ? (448.0f / amax) : 0.0f;
            if ((tid & 3) == 0) s_xsc[q_row] = sc;
            uint32_t pk[4];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint16_t lo = __nv_cvt_float2_to_fp8x2(
                    make_float2(xv[w * 4] * inv, xv[w * 4 + 1] * inv), __NV_SATFINITE, __NV_E4M3);
                const uint16_t hi = __nv_cvt_float2_to_fp8x2(
                    make_float2(xv[w * 4 + 2] * inv, xv[w * 4 + 3] * inv), __NV_SATFINITE, __NV_E4M3);
                pk[w] = (uint32_t)lo | ((uint32_t)hi << 16);
            }
            *reinterpret_cast<uint4*>(&s_x[q_row][q_seg]) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
        }
        {
            const int gn = n0 + q_row;
            if (gn < N_mid && k_aligned16 && k0 + q_seg + 16 <= K) {
                *reinterpret_cast<uint4*>(&s_wg[q_row][q_seg]) =
                    *reinterpret_cast<const uint4*>(W_gu_fp8 + (size_t)gn * K + k0 + q_seg);
                *reinterpret_cast<uint4*>(&s_wu[q_row][q_seg]) =
                    *reinterpret_cast<const uint4*>(W_gu_fp8 + (size_t)(N_mid + gn) * K + k0 + q_seg);
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int gk = k0 + q_seg + i;
                    s_wg[q_row][q_seg + i] = (gn < N_mid && gk < K) ? W_gu_fp8[(size_t)gn * K + gk] : 0u;
                    s_wu[q_row][q_seg + i] = (gn < N_mid && gk < K) ? W_gu_fp8[(size_t)(N_mid + gn) * K + gk] : 0u;
                }
            }
        }
        __syncthreads();

        const int mr = wm * 16 + g;
        const int bo = t << 2;
        const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&s_x[mr][bo]);
        const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&s_x[mr + 8][bo]);
        const uint32_t a2_0 = *reinterpret_cast<const uint32_t*>(&s_x[mr][bo + 16]);
        const uint32_t a3_0 = *reinterpret_cast<const uint32_t*>(&s_x[mr + 8][bo + 16]);
        const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&s_x[mr][bo + 32]);
        const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&s_x[mr + 8][bo + 32]);
        const uint32_t a2_1 = *reinterpret_cast<const uint32_t*>(&s_x[mr][bo + 48]);
        const uint32_t a3_1 = *reinterpret_cast<const uint32_t*>(&s_x[mr + 8][bo + 48]);
        const float xsc_lo = s_xsc[mr];
        const float xsc_hi = s_xsc[mr + 8];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int nr = wn * 16 + nt * 8 + g;
            float dg[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            float du[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            mma_m16n8k32_e4m3_f32_v34(
                a0_0, a1_0, a2_0, a3_0,
                *reinterpret_cast<const uint32_t*>(&s_wg[nr][bo]),
                *reinterpret_cast<const uint32_t*>(&s_wg[nr][bo + 16]),
                dg
            );
            mma_m16n8k32_e4m3_f32_v34(
                a0_1, a1_1, a2_1, a3_1,
                *reinterpret_cast<const uint32_t*>(&s_wg[nr][bo + 32]),
                *reinterpret_cast<const uint32_t*>(&s_wg[nr][bo + 48]),
                dg
            );
            mma_m16n8k32_e4m3_f32_v34(
                a0_0, a1_0, a2_0, a3_0,
                *reinterpret_cast<const uint32_t*>(&s_wu[nr][bo]),
                *reinterpret_cast<const uint32_t*>(&s_wu[nr][bo + 16]),
                du
            );
            mma_m16n8k32_e4m3_f32_v34(
                a0_1, a1_1, a2_1, a3_1,
                *reinterpret_cast<const uint32_t*>(&s_wu[nr][bo + 32]),
                *reinterpret_cast<const uint32_t*>(&s_wu[nr][bo + 48]),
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

// 14. Zero-Sync Single-Stream DFlash2 -> Verify Control & Engram Triple Packer
//     (`pack_dflash2_verify_ctrl_v36_sm120`):
//     Eliminates the mid-round `sync_and_read_i32_ids` (`cuStreamSynchronize` + 78.5 us CPU-GPU
//     gap!) on plain single-stream decode by reading `mtp_draft_ids_dev[0..k]` directly on GPU,
//     populating `d_decode_ctrl[0..17]` (`[cur_tok, draft_0..k, rope_pos..rope_pos+k, seq_pos]`),
//     populating `d_ngrams[0..(k+1)*3]` (`[tok_t, prev1, prev2]` matching
//     `SsdEngramRuntime::normalized_ngram_triple` byte-for-byte with EOS boundary reset), and
//     optionally advancing `d_rng_u32[2]` (`step_counter`) for stochastic `T > 0` verify!
//     Grid: (1, 1, 1), Block: (32, 1, 1).
extern "C" __global__ void pack_dflash2_verify_ctrl_v36_sm120(
    const int32_t* __restrict__ draft_ids, // [k] from dflash2_candidate_selector_walk
    int32_t* __restrict__ d_decode_ctrl,   // [17] [tok0..7, pos0..7, seq_pos]
    int32_t* __restrict__ d_ngrams,        // [(k+1)*3] nullable when PLE disabled
    uint32_t* __restrict__ d_rng_u32,      // [4] nullable when greedy / no RNG update
    int32_t prev2,
    int32_t prev1,
    int32_t cur_tok,
    int32_t rope_pos,
    int32_t seq_pos,
    int32_t k,                             // 1 <= k <= 7 (verify_b = k + 1)
    int32_t eos_id,                        // PLE_DEFAULT_EOS_TOKEN_ID (248044)
    uint32_t verify_rng_step,
    int32_t update_rng
) {
    pdl_wait_primary();
    if (threadIdx.x == 0) {
        const int b = k + 1;
        int32_t win[10]; // [prev2, prev1, cur_tok, draft_0..k-1]
        win[0] = prev2;
        win[1] = prev1;
        win[2] = cur_tok;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int32_t tok = 0;
            if (i == 0) {
                tok = cur_tok;
            } else if (i < b) {
                tok = draft_ids[i - 1];
                win[2 + i] = tok;
            }
            d_decode_ctrl[i] = tok;
            d_decode_ctrl[8 + i] = (i < b) ? (rope_pos + i) : 0;
        }
        d_decode_ctrl[16] = seq_pos;
        if (d_ngrams != nullptr) {
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                if (t < b) {
                    const int32_t tok_t = win[2 + t];
                    const int32_t raw_p1 = win[1 + t];
                    const int32_t raw_p2 = win[t];
                    const int32_t p1 = (raw_p1 == eos_id) ? eos_id : raw_p1;
                    const int32_t p2 = (raw_p1 == eos_id || raw_p2 == eos_id) ? eos_id : raw_p2;
                    d_ngrams[t * 3 + 0] = tok_t;
                    d_ngrams[t * 3 + 1] = p1;
                    d_ngrams[t * 3 + 2] = p2;
                }
            }
        }
        if (update_rng != 0 && d_rng_u32 != nullptr) {
            d_rng_u32[2] = verify_rng_step;
        }
    }
    pdl_launch_dependents();
}
