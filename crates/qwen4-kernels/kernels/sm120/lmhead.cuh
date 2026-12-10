// LM-head NVFP4 top-k, shortlist, grammar-masked top-k, GPU argmax, stochastic/greedy verify, and MTP kernels.
#pragma once

// Broadcast-add fc_embed_out [B, 2048] + fc_hidden_out [B, 4, 2048] -> mtp_hc_streams [B, 4, 2048].
// Grid: (B, 8, 1), Block: (256, 1, 1).
extern "C" __global__ void mtp_broadcast_add_4x2048(
    const float* __restrict__ fc_embed_out,
    const float* __restrict__ fc_hidden_out,
    float* __restrict__ mtp_hc_streams,
    int B
) {
    const int b = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (b >= B || col >= 2048) return;

    const float emb = fc_embed_out[(size_t)b * 2048 + col];
    const size_t base = (size_t)b * 8192;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t idx = base + (size_t)s * 2048 + col;
        mtp_hc_streams[idx] = fc_hidden_out[idx] + emb;
    }
}

// Stage 1: 170-SM parallel vocab argmax with vectorized float4 loads.
//   - Grid: (num_blocks_per_row, B, 1) (e.g. (128, B, 1) saturates all 170 SMs in ~8 us!)
//   - Block: (256, 1, 1)
//   - Writes per-block partial (val, idx) into partial_vals[b, blockIdx.x] / partial_ids[b, blockIdx.x].
//   - Also works standalone when gridDim.x == 1 (writes final out_max_vals / out_ids directly).
extern "C" __global__ __launch_bounds__(256, 4) void gpu_argmax_batch_vocab(
    const float* __restrict__ logits,       // [B, vocab_size]
    float* __restrict__ partial_vals,       // [B, gridDim.x]
    int32_t* __restrict__ partial_ids,      // [B, gridDim.x]
    int vocab_size,
    int B
) {
    const int b = blockIdx.y;
    if (b >= B || vocab_size <= 0) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31
    const int global_tid = blockIdx.x * blockDim.x + tid;
    const int grid_stride = gridDim.x * blockDim.x;
    const float neg_inf = -__int_as_float(0x7f800000);

    pdl_wait_primary();

    const float* row = logits + (size_t)b * vocab_size;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    const int vec_count = vocab_size >> 2;

    float best_v = neg_inf;
    int32_t best_i = 0x7fffffff;

    for (int i4 = global_tid; i4 < vec_count; i4 += grid_stride) {
        const float4 v = row4[i4];
        const int32_t base = i4 << 2;
        argmax_update_sm120(best_v, best_i, v.x, base);
        argmax_update_sm120(best_v, best_i, v.y, base + 1);
        argmax_update_sm120(best_v, best_i, v.z, base + 2);
        argmax_update_sm120(best_v, best_i, v.w, base + 3);
    }

    const int tail_start = vec_count << 2;
    for (int idx = tail_start + global_tid; idx < vocab_size; idx += grid_stride) {
        argmax_update_sm120(best_v, best_i, row[idx], idx);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, offset);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, offset);
        argmax_update_sm120(best_v, best_i, ov, oi);
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0) {
        s_v[warp_id] = best_v;
        s_i[warp_id] = best_i;
    }
    __syncthreads();

    if (tid < 32) {
        float wv = (tid < 8) ? s_v[tid] : neg_inf;
        int32_t wi = (tid < 8) ? s_i[tid] : 0x7fffffff;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, wv, offset);
            const int32_t oi = __shfl_down_sync(0xffffffffu, wi, offset);
            argmax_update_sm120(wv, wi, ov, oi);
        }
        if (tid == 0) {
            const size_t out_slot = (size_t)b * gridDim.x + blockIdx.x;
            partial_vals[out_slot] = wv;
            partial_ids[out_slot] = wi;
        }
    }
    pdl_launch_dependents();
}

// Stage 2: Reduces per-block partial (val, idx) pairs -> exact out_ids[b] and out_max_vals[b].
//   - Grid: (B, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 8) void gpu_argmax_batch_vocab_reduce(
    const float* __restrict__ partial_vals, // [B, num_partials]
    const int32_t* __restrict__ partial_ids,// [B, num_partials]
    int32_t* __restrict__ out_ids,          // [B]
    float* __restrict__ out_max_vals,       // [B] (nullable)
    int num_partials,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B || num_partials <= 0) return;

    const int tid = threadIdx.x;  // 0..127
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31
    const float neg_inf = -__int_as_float(0x7f800000);

    pdl_wait_primary();

    const float* p_vals = partial_vals + (size_t)b * num_partials;
    const int32_t* p_ids = partial_ids + (size_t)b * num_partials;

    float best_v = neg_inf;
    int32_t best_i = 0x7fffffff;
    for (int i = tid; i < num_partials; i += 128) {
        argmax_update_sm120(best_v, best_i, p_vals[i], p_ids[i]);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_v, offset);
        const int32_t oi = __shfl_down_sync(0xffffffffu, best_i, offset);
        argmax_update_sm120(best_v, best_i, ov, oi);
    }

    __shared__ float s_v[4];
    __shared__ int32_t s_i[4];
    if (lane == 0) {
        s_v[warp_id] = best_v;
        s_i[warp_id] = best_i;
    }
    __syncthreads();

    if (tid < 32) {
        float wv = (tid < 4) ? s_v[tid] : neg_inf;
        int32_t wi = (tid < 4) ? s_i[tid] : 0x7fffffff;
        #pragma unroll
        for (int offset = 2; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, wv, offset);
            const int32_t oi = __shfl_down_sync(0xffffffffu, wi, offset);
            argmax_update_sm120(wv, wi, ov, oi);
        }
        if (tid == 0) {
            out_ids[b] = wi;
            if (out_max_vals != nullptr) {
                out_max_vals[b] = wv;
            }
        }
    }
    pdl_launch_dependents();
}

// Lossless MTP greedy verification on GPU right after gpu_argmax_batch_vocab_reduce:
//   - Grid: (1, 1, 1), Block: (32, 1, 1)
//   - Checks draft_ids[0..k_drafts] == target_argmax_ids[0..k_drafts], writes accepted prefix +
//     correction/bonus token into out_accepted_ids[0..num_accepted], and writes out_num_accepted[0]
//     in 1..=k_drafts+1 -> host D2H copies back ONLY 20 bytes total for k_drafts=3!
extern "C" __global__ void gpu_mtp_greedy_verify(
    const int32_t* __restrict__ target_argmax_ids, // [k_drafts + 1]
    const int32_t* __restrict__ draft_ids,         // [k_drafts]
    int32_t* __restrict__ out_accepted_ids,        // [k_drafts + 1]
    int32_t* __restrict__ out_num_accepted,        // [1]
    int k_drafts
) {
    pdl_wait_primary();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        int accepted = 0;
        bool diverged = false;
        for (int i = 0; i < k_drafts; ++i) {
            const int32_t tgt = target_argmax_ids[i];
            out_accepted_ids[accepted++] = tgt;
            if (draft_ids[i] != tgt) {
                diverged = true;
                break;
            }
        }
        if (!diverged) {
            out_accepted_ids[accepted++] = target_argmax_ids[k_drafts];
        }
        out_num_accepted[0] = accepted;
    }
    trace_stamp_slot_v13_sm120(PERENCE_TRACE_VERIFY_END);
    pdl_launch_dependents();
}

// Dedicated pre-converted X_fp16 NVFP4 lm_head B=1 GEMV tuned for N = 248,320, K = 2048:
//   - 4 warps = 4 rows/block (62,080 blocks), streaming ld_cs_u4 + ld_cs_u16_sm120
//   - K == 2048 fast path issues both uint4 weight loads upfront to double GDDR7 MLP per warp!
//   - 0 bytes SMEM, 0 __syncthreads(), ZERO F32->FP16 conversion in inner loop.
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void gemv_nvfp4_lmhead_fp16x_b1_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,
    float* __restrict__ Y,
    int N,
    int K
) {
    const int warp_id = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp_id;
    if (row >= N) return;

    const int scales_per_row = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
    const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

    pdl_wait_primary();

    float acc = 0.0f;
    if (K == 2048) {
        const uint4 raw0 = ld_cs_u4(w_row + lane);
        const uint4 raw1 = ld_cs_u4(w_row + lane + 32);
        const uint16_t sc_raw0 = ld_cs_u16_sm120(s_row + lane);
        const uint16_t sc_raw1 = ld_cs_u16_sm120(s_row + lane + 32);

        const uint8_t* b0 = reinterpret_cast<const uint8_t*>(&raw0);
        const float2 sc0 = fp8x2_to_f2(sc_raw0);
        const __half* xh0 = X_fp16 + (lane << 5);
        const float g00 = dot16_fp4_fp16x_h2_sm120(b0, xh0);
        const float g01 = dot16_fp4_fp16x_h2_sm120(b0 + 8, xh0 + 16);
        acc = fmaf(g00, sc0.x, g01 * sc0.y);

        const uint8_t* b1 = reinterpret_cast<const uint8_t*>(&raw1);
        const float2 sc1 = fp8x2_to_f2(sc_raw1);
        const __half* xh1 = X_fp16 + ((lane + 32) << 5);
        const float g10 = dot16_fp4_fp16x_h2_sm120(b1, xh1);
        const float g11 = dot16_fp4_fp16x_h2_sm120(b1 + 8, xh1 + 16);
        acc = fmaf(g10, sc1.x, fmaf(g11, sc1.y, acc));
    } else {
        const int k_vec = K >> 5;
        for (int i = lane; i < k_vec; i += 32) {
            const uint4 raw = ld_cs_u4(w_row + i);
            const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
            const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + i));
            const __half* xh = X_fp16 + (i << 5);

            const float g0 = dot16_fp4_fp16x_h2_sm120(bytes, xh);
            const float g1 = dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16);
            acc = fmaf(g0, sc.x, fmaf(g1, sc.y, acc));
        }
    }

    const float sum = warp_reduce_sum(acc) * tensor_scale;
    if (lane == 0) Y[row] = sum;
    pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(256, 3) void gemv_nvfp4_lmhead_topk_batched_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,     // [B, K]
    int N,                                 // vocab_size (e.g. 248320)
    int K,                                 // hidden_size (e.g. 2048)
    int B,                                 // 1..=8
    int top_k,                             // 1..=32
    float* __restrict__ partial_vals,      // [B, gridDim.x, top_k]
    int32_t* __restrict__ partial_ids      // [B, gridDim.x, top_k]
) {
    if (B <= 0 || B > 8 || N <= 0 || top_k <= 0) return;

    const int tid = threadIdx.x;           // 0..255 (or 0..127)
    const int num_warps = blockDim.x >> 5; // 8 for Block=256, 4 for Block=128
    const int warp_id = tid >> 5;          // 0..num_warps-1
    const int lane = tid & 31;             // 0..31
    const int eff_k = (top_k > 32) ? 32 : top_k;
    const float neg_inf = -__int_as_float(0x7f800000);

    __shared__ union {
        __align__(16) uint4 s_x[8][256];   // 32 KiB SMEM: 8 tokens x 2048 FP16
        struct {
            float s_sorted_v[8][32];       // 1 KiB SMEM: per-warp sorted Top-K values
            int32_t s_sorted_i[8][32];     // 1 KiB SMEM: per-warp sorted Top-K ids
        } m;
    } smem;
    // Wave 4.9C: Store per-token warp Top-K threshold across lanes 0..7 in 1 register instead of
    // SMEM -> drops SMEM 34,048 B -> 32,768 B (2-3 CTAs/SM instead of 1!).
    float cur_min_lane = neg_inf;

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    // Stage X_fp16 ONCE per persistent block when K <= 2048 (covers Qwen4 HIDDEN_SIZE=2048!).
    if (K <= 2048) {
        const int tile_u4 = K >> 3;
        for (int bi = 0; bi < B; ++bi) {
            const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K);
            for (int u = tid; u < tile_u4; u += blockDim.x) {
                smem.s_x[bi][smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
            }
        }
        __syncthreads();
    }

    float tk_v0 = neg_inf, tk_v1 = neg_inf, tk_v2 = neg_inf, tk_v3 = neg_inf;
    float tk_v4 = neg_inf, tk_v5 = neg_inf, tk_v6 = neg_inf, tk_v7 = neg_inf;
    int32_t tk_i0 = 0x7fffffff, tk_i1 = 0x7fffffff, tk_i2 = 0x7fffffff, tk_i3 = 0x7fffffff;
    int32_t tk_i4 = 0x7fffffff, tk_i5 = 0x7fffffff, tk_i6 = 0x7fffffff, tk_i7 = 0x7fffffff;
    int fill_cnt = 0;

    const int k_vec = K >> 5;
    const bool aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u) && (((K >> 1) & 31) == 0);
    const bool has_b1 = (B > 1), has_b2 = (B > 2), has_b3 = (B > 3);
    const bool has_b4 = (B > 4), has_b5 = (B > 5), has_b6 = (B > 6), has_b7 = (B > 7);

    for (int row = blockIdx.x * num_warps + warp_id; row < N; row += gridDim.x * num_warps) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
        const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * (K >> 4));

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

        if (K <= 2048) {
            if (aligned_32) {
                const int k_vec2 = K >> 6;
                const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(s_row);
                for (int c2 = lane; c2 < k_vec2; c2 += 32) {
#ifdef QWEN4_WIDE_L2_SM120A
                    const uint4x2_sm120 raw2 = {
                        ld_l2_256b_u4_sm120(w_row + (c2 << 1)),
                        ld_l2_256b_u4_sm120(w_row + (c2 << 1) + 1)
                    };
                    const uint32_t sc_u32 = __ldg(s_row_u32 + c2);
#else
                    const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + (c2 << 1));
                    const uint32_t sc_u32 = ld_cs_u32_sm120(s_row_u32 + c2);
#endif
                    #pragma unroll 1
                    for (int h = 0; h < 2; ++h) {
                        const uint4 raw = (h == 0) ? raw2.lo : raw2.hi;
                        const float2 sc = fp8x2_to_f2(
                            static_cast<uint16_t>((h == 0) ? (sc_u32 & 0xFFFFu) : (sc_u32 >> 16))
                        );
                        const int c = (c2 << 1) + h;
                        {
                            const int s0 = smem_x_swiz_u4_sm120(c, 0);
                            const int s1 = smem_x_swiz_u4_sm120(c, 1);
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.x));
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.x >> 8));
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.x >> 16));
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.x >> 24));
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.y));
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.y >> 8));
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.y >> 16));
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.y >> 24));
                            acc0 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[0], s0, s1, sc.x, acc0);
                            if (B > 1) acc1 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[1], s0, s1, sc.x, acc1);
                            if (B > 2) acc2 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[2], s0, s1, sc.x, acc2);
                            if (B > 3) acc3 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[3], s0, s1, sc.x, acc3);
                            if (B > 4) acc4 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[4], s0, s1, sc.x, acc4);
                            if (B > 5) acc5 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[5], s0, s1, sc.x, acc5);
                            if (B > 6) acc6 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[6], s0, s1, sc.x, acc6);
                            if (B > 7) acc7 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[7], s0, s1, sc.x, acc7);
                        }
                        {
                            const int s2 = smem_x_swiz_u4_sm120(c, 2);
                            const int s3 = smem_x_swiz_u4_sm120(c, 3);
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.z));
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.z >> 8));
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.z >> 16));
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.z >> 24));
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.w));
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.w >> 8));
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.w >> 16));
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.w >> 24));
                            acc0 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[0], s2, s3, sc.y, acc0);
                            if (B > 1) acc1 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[1], s2, s3, sc.y, acc1);
                            if (B > 2) acc2 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[2], s2, s3, sc.y, acc2);
                            if (B > 3) acc3 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[3], s2, s3, sc.y, acc3);
                            if (B > 4) acc4 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[4], s2, s3, sc.y, acc4);
                            if (B > 5) acc5 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[5], s2, s3, sc.y, acc5);
                            if (B > 6) acc6 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[6], s2, s3, sc.y, acc6);
                            if (B > 7) acc7 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[7], s2, s3, sc.y, acc7);
                        }
                    }
                }
            } else {
                for (int c = lane; c < k_vec; c += 32) {
                    const uint4 raw = ld_cs_u4_sm120(w_row + c);
                    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + c));
                    const int s0 = smem_x_swiz_u4_sm120(c, 0);
                    const int s1 = smem_x_swiz_u4_sm120(c, 1);
                    const int s2 = smem_x_swiz_u4_sm120(c, 2);
                    const int s3 = smem_x_swiz_u4_sm120(c, 3);
                    {
                        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                        acc0 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[0], s0, s1, sc.x, acc0);
                        if (has_b1) acc1 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[1], s0, s1, sc.x, acc1);
                        if (has_b2) acc2 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[2], s0, s1, sc.x, acc2);
                        if (has_b3) acc3 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[3], s0, s1, sc.x, acc3);
                        if (has_b4) acc4 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[4], s0, s1, sc.x, acc4);
                        if (has_b5) acc5 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[5], s0, s1, sc.x, acc5);
                        if (has_b6) acc6 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[6], s0, s1, sc.x, acc6);
                        if (has_b7) acc7 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[7], s0, s1, sc.x, acc7);
                    }
                    {
                        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                        acc0 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[0], s2, s3, sc.y, acc0);
                        if (has_b1) acc1 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[1], s2, s3, sc.y, acc1);
                        if (has_b2) acc2 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[2], s2, s3, sc.y, acc2);
                        if (has_b3) acc3 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[3], s2, s3, sc.y, acc3);
                        if (has_b4) acc4 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[4], s2, s3, sc.y, acc4);
                        if (has_b5) acc5 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[5], s2, s3, sc.y, acc5);
                        if (has_b6) acc6 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[6], s2, s3, sc.y, acc6);
                        if (has_b7) acc7 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[7], s2, s3, sc.y, acc7);
                    }
                }
            }
        } else {
            for (int i = lane; i < k_vec; i += 32) {
                const uint4 raw = ld_cs_u4_sm120(w_row + i);
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + i));
                const int k_base = i << 5;
                {
                    const __half* xh = X_fp16 + k_base;
                    acc0 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc0));
                }
                if (has_b1) {
                    const __half* xh = X_fp16 + (size_t)K + k_base;
                    acc1 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc1));
                }
                if (has_b2) {
                    const __half* xh = X_fp16 + (size_t)2 * K + k_base;
                    acc2 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc2));
                }
                if (has_b3) {
                    const __half* xh = X_fp16 + (size_t)3 * K + k_base;
                    acc3 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc3));
                }
                if (has_b4) {
                    const __half* xh = X_fp16 + (size_t)4 * K + k_base;
                    acc4 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc4));
                }
                if (has_b5) {
                    const __half* xh = X_fp16 + (size_t)5 * K + k_base;
                    acc5 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc5));
                }
                if (has_b6) {
                    const __half* xh = X_fp16 + (size_t)6 * K + k_base;
                    acc6 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc6));
                }
                if (has_b7) {
                    const __half* xh = X_fp16 + (size_t)7 * K + k_base;
                    acc7 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc7));
                }
            }
        }

        if (eff_k == 1) {
            const float val0 = warp_reduce_sum(acc0) * tensor_scale;
            if (lane == 0) argmax_update_sm120(tk_v0, tk_i0, val0, row);
            if (has_b1) {
                const float val1 = warp_reduce_sum(acc1) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v1, tk_i1, val1, row);
            }
            if (has_b2) {
                const float val2 = warp_reduce_sum(acc2) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v2, tk_i2, val2, row);
            }
            if (has_b3) {
                const float val3 = warp_reduce_sum(acc3) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v3, tk_i3, val3, row);
            }
            if (has_b4) {
                const float val4 = warp_reduce_sum(acc4) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v4, tk_i4, val4, row);
            }
            if (has_b5) {
                const float val5 = warp_reduce_sum(acc5) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v5, tk_i5, val5, row);
            }
            if (has_b6) {
                const float val6 = warp_reduce_sum(acc6) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v6, tk_i6, val6, row);
            }
            if (has_b7) {
                const float val7 = warp_reduce_sum(acc7) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v7, tk_i7, val7, row);
            }
        } else {
            auto insert_tok = [&](float acc_v, int bi, float& tk_v, int32_t& tk_i) {
                const float val = warp_reduce_sum_all_sm120(acc_v) * tensor_scale;
                float cm = __shfl_sync(0xffffffffu, cur_min_lane, bi);
                int fc = fill_cnt;
                warp_topk_insert_sm120(val, row, eff_k, lane, tk_v, tk_i, cm, fc);
                if (lane == bi) cur_min_lane = cm;
            };
            insert_tok(acc0, 0, tk_v0, tk_i0);
            if (has_b1) insert_tok(acc1, 1, tk_v1, tk_i1);
            if (has_b2) insert_tok(acc2, 2, tk_v2, tk_i2);
            if (has_b3) insert_tok(acc3, 3, tk_v3, tk_i3);
            if (has_b4) insert_tok(acc4, 4, tk_v4, tk_i4);
            if (has_b5) insert_tok(acc5, 5, tk_v5, tk_i5);
            if (has_b6) insert_tok(acc6, 6, tk_v6, tk_i6);
            if (has_b7) insert_tok(acc7, 7, tk_v7, tk_i7);
            __syncwarp();
            if (fill_cnt < eff_k) ++fill_cnt;
        }
    }

    // Ensure all warps finish reading smem.s_x before block_merge_warps_topk_sm120 reuses unioned smem.m!
    __syncthreads();

    {
        const size_t out_off0 = (size_t)blockIdx.x * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v0, tk_i0, eff_k, top_k, tid, warp_id, lane, num_warps,
            0, has_b1, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off0, partial_ids + out_off0
        );
    }
    if (has_b1) {
        const size_t out_off1 = ((size_t)gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v1, tk_i1, eff_k, top_k, tid, warp_id, lane, num_warps,
            1, has_b2, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off1, partial_ids + out_off1
        );
    }
    if (has_b2) {
        const size_t out_off2 = ((size_t)2 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v2, tk_i2, eff_k, top_k, tid, warp_id, lane, num_warps,
            2, has_b3, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off2, partial_ids + out_off2
        );
    }
    if (has_b3) {
        const size_t out_off3 = ((size_t)3 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v3, tk_i3, eff_k, top_k, tid, warp_id, lane, num_warps,
            3, has_b4, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off3, partial_ids + out_off3
        );
    }
    if (has_b4) {
        const size_t out_off4 = ((size_t)4 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v4, tk_i4, eff_k, top_k, tid, warp_id, lane, num_warps,
            4, has_b5, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off4, partial_ids + out_off4
        );
    }
    if (has_b5) {
        const size_t out_off5 = ((size_t)5 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v5, tk_i5, eff_k, top_k, tid, warp_id, lane, num_warps,
            5, has_b6, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off5, partial_ids + out_off5
        );
    }
    if (has_b6) {
        const size_t out_off6 = ((size_t)6 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v6, tk_i6, eff_k, top_k, tid, warp_id, lane, num_warps,
            6, has_b7, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off6, partial_ids + out_off6
        );
    }
    if (has_b7) {
        const size_t out_off7 = ((size_t)7 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v7, tk_i7, eff_k, top_k, tid, warp_id, lane, num_warps,
            7, false, smem.m.s_sorted_v, smem.m.s_sorted_i,
            partial_vals + out_off7, partial_ids + out_off7
        );
    }
;
}

// V10-P3: Low-SMEM, high-occupancy 170-SM persistent NVFP4 `lm_head` + Stage-1 Top-K (`1 <= top_k <= 32`)
// specialized for `B = 1..=2`:
//   - Uses ONLY 8 KiB SMEM (`s_x[2][256]`) + 2 KiB merge buffer -> 4 blocks/SM (2x occupancy vs batched!),
//     <= 72 regs, 0 spills, 32-byte `ld_cs_u8_v8_sm120`, zero-shuffle direct-fill Top-K, and greedy fast path!
// Grid: (170, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void gemv_nvfp4_lmhead_topk_b2_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,     // [B, K]
    int N,                                 // vocab_size (e.g. 248320)
    int K,                                 // hidden_size (e.g. 2048)
    int B,                                 // 1..=2
    int top_k,                             // 1..=32
    float* __restrict__ partial_vals,      // [B, gridDim.x, top_k]
    int32_t* __restrict__ partial_ids      // [B, gridDim.x, top_k]
) {
    if (B <= 0 || B > 2 || N <= 0 || top_k <= 0) return;

    const int tid = threadIdx.x;           // 0..255
    const int num_warps = blockDim.x >> 5; // 8 for Block=256
    const int warp_id = tid >> 5;          // 0..num_warps-1
    const int lane = tid & 31;             // 0..31
    const int eff_k = (top_k > 32) ? 32 : top_k;
    const float neg_inf = -__int_as_float(0x7f800000);

    __shared__ __align__(16) uint4 s_x[2][256]; // 8 KiB SMEM: 2 tokens x 2048 FP16
    __shared__ float s_sorted_v[8][32];         // 1 KiB SMEM
    __shared__ int32_t s_sorted_i[8][32];       // 1 KiB SMEM

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    if (K <= 2048) {
        const int tile_u4 = K >> 3;
        for (int bi = 0; bi < B; ++bi) {
            const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K);
            for (int u = tid; u < tile_u4; u += blockDim.x) {
                s_x[bi][smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
            }
        }
        __syncthreads();
    }

    float tk_v0 = neg_inf;
    float tk_v1 = neg_inf;
    int32_t tk_i0 = 0x7fffffff;
    int32_t tk_i1 = 0x7fffffff;
    float cur_min0 = neg_inf;
    float cur_min1 = neg_inf;
    int fill_cnt = 0;

    const int scales_per_row = K >> 4;
    const int k_vec = K >> 5;
    const int row_bytes = K >> 1;
    const int stride = gridDim.x * num_warps;
    const bool aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u) && ((row_bytes & 31) == 0);
    const bool has_b1 = (B > 1);

    for (int row = blockIdx.x * num_warps + warp_id; row < N; row += stride) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * row_bytes);
        const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        if (K <= 2048) {
            if (aligned_32) {
                const int k_vec2 = k_vec >> 1;
                const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(s_row);
                for (int c2 = lane; c2 < k_vec2; c2 += 32) {
#ifdef QWEN4_WIDE_L2_SM120A
                    const uint4x2_sm120 raw2 = {
                        ld_l2_256b_u4_sm120(w_row + (c2 << 1)),
                        ld_l2_256b_u4_sm120(w_row + (c2 << 1) + 1)
                    };
                    const uint32_t sc_u32 = __ldg(s_row_u32 + c2);
#else
                    const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + (c2 << 1));
                    const uint32_t sc_u32 = ld_cs_u32_sm120(s_row_u32 + c2);
#endif
                    const uint16_t sc_pair[2] = {
                        static_cast<uint16_t>(sc_u32 & 0xFFFFu),
                        static_cast<uint16_t>(sc_u32 >> 16),
                    };
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint4& raw = (h == 0) ? raw2.lo : raw2.hi;
                        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                        const float2 sc = fp8x2_to_f2(sc_pair[h]);
                        const int c = (c2 << 1) + h;
                        const int s0 = smem_x_swiz_u4_sm120(c, 0);
                        const int s1 = smem_x_swiz_u4_sm120(c, 1);
                        const int s2 = smem_x_swiz_u4_sm120(c, 2);
                        const int s3 = smem_x_swiz_u4_sm120(c, 3);
                        {
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                            {
                                const uint4 xr0 = s_x[0][s0];
                                const uint4 xr1 = s_x[0][s1];
                                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                __half2 a0 = __hmul2(w0, x0[0]);
                                a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                                a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                                a0 = __hfma2(w7, x1[3], a0);
                                const float2 f0 = __half22float2(a0);
                                acc0 = fmaf(f0.x + f0.y, sc.x, acc0);
                            }
                            if (has_b1) {
                                const uint4 xr0 = s_x[1][s0];
                                const uint4 xr1 = s_x[1][s1];
                                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                __half2 a0 = __hmul2(w0, x0[0]);
                                a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                                a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                                a0 = __hfma2(w7, x1[3], a0);
                                const float2 f0 = __half22float2(a0);
                                acc1 = fmaf(f0.x + f0.y, sc.x, acc1);
                            }
                        }
                        {
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                            {
                                const uint4 xr2 = s_x[0][s2];
                                const uint4 xr3 = s_x[0][s3];
                                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                __half2 a1 = __hmul2(w0, x2[0]);
                                a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                                a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                                a1 = __hfma2(w7, x3[3], a1);
                                const float2 f1 = __half22float2(a1);
                                acc0 = fmaf(f1.x + f1.y, sc.y, acc0);
                            }
                            if (has_b1) {
                                const uint4 xr2 = s_x[1][s2];
                                const uint4 xr3 = s_x[1][s3];
                                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                __half2 a1 = __hmul2(w0, x2[0]);
                                a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                                a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                                a1 = __hfma2(w7, x3[3], a1);
                                const float2 f1 = __half22float2(a1);
                                acc1 = fmaf(f1.x + f1.y, sc.y, acc1);
                            }
                        }
                    }
                }
            } else {
                for (int c = lane; c < k_vec; c += 32) {
                    const uint4 raw = ld_cs_u4_sm120(w_row + c);
                    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + c));
                    const int s0 = smem_x_swiz_u4_sm120(c, 0);
                    const int s1 = smem_x_swiz_u4_sm120(c, 1);
                    const int s2 = smem_x_swiz_u4_sm120(c, 2);
                    const int s3 = smem_x_swiz_u4_sm120(c, 3);
                    {
                        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                        {
                            const uint4 xr0 = s_x[0][s0];
                            const uint4 xr1 = s_x[0][s1];
                            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                            __half2 a0 = __hmul2(w0, x0[0]);
                            a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                            a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                            a0 = __hfma2(w7, x1[3], a0);
                            const float2 f0 = __half22float2(a0);
                            acc0 = fmaf(f0.x + f0.y, sc.x, acc0);
                        }
                        if (has_b1) {
                            const uint4 xr0 = s_x[1][s0];
                            const uint4 xr1 = s_x[1][s1];
                            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                            __half2 a0 = __hmul2(w0, x0[0]);
                            a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                            a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                            a0 = __hfma2(w7, x1[3], a0);
                            const float2 f0 = __half22float2(a0);
                            acc1 = fmaf(f0.x + f0.y, sc.x, acc1);
                        }
                    }
                    {
                        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                        {
                            const uint4 xr2 = s_x[0][s2];
                            const uint4 xr3 = s_x[0][s3];
                            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                            __half2 a1 = __hmul2(w0, x2[0]);
                            a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                            a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                            a1 = __hfma2(w7, x3[3], a1);
                            const float2 f1 = __half22float2(a1);
                            acc0 = fmaf(f1.x + f1.y, sc.y, acc0);
                        }
                        if (has_b1) {
                            const uint4 xr2 = s_x[1][s2];
                            const uint4 xr3 = s_x[1][s3];
                            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                            __half2 a1 = __hmul2(w0, x2[0]);
                            a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                            a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                            a1 = __hfma2(w7, x3[3], a1);
                            const float2 f1 = __half22float2(a1);
                            acc1 = fmaf(f1.x + f1.y, sc.y, acc1);
                        }
                    }
                }
            }
        } else {
            for (int i = lane; i < k_vec; i += 32) {
                const uint4 raw = ld_cs_u4_sm120(w_row + i);
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + i));
                const int k_base = i << 5;
                {
                    const __half* xh = X_fp16 + k_base;
                    acc0 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc0));
                }
                if (has_b1) {
                    const __half* xh = X_fp16 + (size_t)K + k_base;
                    acc1 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc1));
                }
            }
        }

        if (eff_k == 1) {
            const float val0 = warp_reduce_sum(acc0) * tensor_scale;
            if (lane == 0) argmax_update_sm120(tk_v0, tk_i0, val0, row);
            if (has_b1) {
                const float val1 = warp_reduce_sum(acc1) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v1, tk_i1, val1, row);
            }
        } else {
            const float val0 = warp_reduce_sum_all_sm120(acc0) * tensor_scale;
            int fc0 = fill_cnt;
            warp_topk_insert_sm120(val0, row, eff_k, lane, tk_v0, tk_i0, cur_min0, fc0);
            if (has_b1) {
                const float val1 = warp_reduce_sum_all_sm120(acc1) * tensor_scale;
                int fc1 = fill_cnt;
                warp_topk_insert_sm120(val1, row, eff_k, lane, tk_v1, tk_i1, cur_min1, fc1);
            }
            if (fill_cnt < eff_k) ++fill_cnt;
        }
    }

    {
        const size_t out_off0 = (size_t)blockIdx.x * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v0, tk_i0, eff_k, top_k, tid, warp_id, lane, num_warps,
            0, has_b1,
            s_sorted_v, s_sorted_i,
            partial_vals + out_off0, partial_ids + out_off0
        );
    }
    if (has_b1) {
        const size_t out_off1 = ((size_t)gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v1, tk_i1, eff_k, top_k, tid, warp_id, lane, num_warps,
            1, false,
            s_sorted_v, s_sorted_i,
            partial_vals + out_off1, partial_ids + out_off1
        );
    }
;
}

// V11-P3: Dedicated 170-SM persistent NVFP4 `lm_head` + Stage-1 Top-K (`1 <= top_k <= 32`)
// specialized for `B = 1..=4`:
//   - Uses 16 KiB SMEM (`s_x[4][256]`) + 2 KiB merge buffer = 18 KiB total -> high occupancy!
//   - Explicit scalar registers (`tk_v0..3`, `tk_i0..3`, `cur_min0..3`) guarantee 0 stack frame, 0 spills!
//   - 32-byte `ld_cs_u8_v8_sm120`, zero-shuffle direct-fill Top-K, and greedy `eff_k == 1` fast path!
// Grid: (170, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 3) void gemv_nvfp4_lmhead_topk_b4_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,     // [B, K]
    int N,                                 // vocab_size (e.g. 248320)
    int K,                                 // hidden_size (e.g. 2048)
    int B,                                 // 1..=4
    int top_k,                             // 1..=32
    float* __restrict__ partial_vals,      // [B, gridDim.x, top_k]
    int32_t* __restrict__ partial_ids      // [B, gridDim.x, top_k]
) {
    if (B <= 0 || B > 4 || N <= 0 || top_k <= 0) return;

    const int tid = threadIdx.x;           // 0..255
    const int num_warps = blockDim.x >> 5; // 8 for Block=256
    const int warp_id = tid >> 5;          // 0..num_warps-1
    const int lane = tid & 31;             // 0..31
    const int eff_k = (top_k > 32) ? 32 : top_k;
    const float neg_inf = -__int_as_float(0x7f800000);

    __shared__ __align__(16) uint4 s_x[4][256]; // 16 KiB SMEM: 4 tokens x 2048 FP16
    __shared__ float s_sorted_v[8][32];         // 1 KiB SMEM
    __shared__ int32_t s_sorted_i[8][32];       // 1 KiB SMEM

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    if (K <= 2048) {
        const int tile_u4 = K >> 3;
        for (int bi = 0; bi < B; ++bi) {
            const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K);
            for (int u = tid; u < tile_u4; u += blockDim.x) {
                s_x[bi][smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
            }
        }
        __syncthreads();
    }

    float tk_v0 = neg_inf, tk_v1 = neg_inf, tk_v2 = neg_inf, tk_v3 = neg_inf;
    int32_t tk_i0 = 0x7fffffff, tk_i1 = 0x7fffffff, tk_i2 = 0x7fffffff, tk_i3 = 0x7fffffff;
    float cur_min0 = neg_inf, cur_min1 = neg_inf, cur_min2 = neg_inf, cur_min3 = neg_inf;
    int fill_cnt = 0;

    const int scales_per_row = K >> 4;
    const int k_vec = K >> 5;
    const int row_bytes = K >> 1;
    const int stride = gridDim.x * num_warps;
    const bool aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u) && ((row_bytes & 31) == 0);
    const bool has_b1 = (B > 1);
    const bool has_b2 = (B > 2);
    const bool has_b3 = (B > 3);

    for (int row = blockIdx.x * num_warps + warp_id; row < N; row += stride) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * row_bytes);
        const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * scales_per_row);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (K <= 2048) {
            if (aligned_32) {
                const int k_vec2 = k_vec >> 1;
                const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(s_row);
                for (int c2 = lane; c2 < k_vec2; c2 += 32) {
#ifdef QWEN4_WIDE_L2_SM120A
                    const uint4x2_sm120 raw2 = {
                        ld_l2_256b_u4_sm120(w_row + (c2 << 1)),
                        ld_l2_256b_u4_sm120(w_row + (c2 << 1) + 1)
                    };
                    const uint32_t sc_u32 = __ldg(s_row_u32 + c2);
#else
                    const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + (c2 << 1));
                    const uint32_t sc_u32 = ld_cs_u32_sm120(s_row_u32 + c2);
#endif
                    const uint16_t sc_pair[2] = {
                        static_cast<uint16_t>(sc_u32 & 0xFFFFu),
                        static_cast<uint16_t>(sc_u32 >> 16),
                    };
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint4& raw = (h == 0) ? raw2.lo : raw2.hi;
                        const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                        const float2 sc = fp8x2_to_f2(sc_pair[h]);
                        const int c = (c2 << 1) + h;
                        const int s0 = smem_x_swiz_u4_sm120(c, 0);
                        const int s1 = smem_x_swiz_u4_sm120(c, 1);
                        const int s2 = smem_x_swiz_u4_sm120(c, 2);
                        const int s3 = smem_x_swiz_u4_sm120(c, 3);
                        {
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                            {
                                const uint4 xr0 = s_x[0][s0]; const uint4 xr1 = s_x[0][s1];
                                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                __half2 a0 = __hmul2(w0, x0[0]);
                                a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                                a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                                a0 = __hfma2(w7, x1[3], a0);
                                const float2 f0 = __half22float2(a0);
                                acc0 = fmaf(f0.x + f0.y, sc.x, acc0);
                            }
                            if (has_b1) {
                                const uint4 xr0 = s_x[1][s0]; const uint4 xr1 = s_x[1][s1];
                                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                __half2 a0 = __hmul2(w0, x0[0]);
                                a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                                a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                                a0 = __hfma2(w7, x1[3], a0);
                                const float2 f0 = __half22float2(a0);
                                acc1 = fmaf(f0.x + f0.y, sc.x, acc1);
                            }
                            if (has_b2) {
                                const uint4 xr0 = s_x[2][s0]; const uint4 xr1 = s_x[2][s1];
                                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                __half2 a0 = __hmul2(w0, x0[0]);
                                a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                                a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                                a0 = __hfma2(w7, x1[3], a0);
                                const float2 f0 = __half22float2(a0);
                                acc2 = fmaf(f0.x + f0.y, sc.x, acc2);
                            }
                            if (has_b3) {
                                const uint4 xr0 = s_x[3][s0]; const uint4 xr1 = s_x[3][s1];
                                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                                __half2 a0 = __hmul2(w0, x0[0]);
                                a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                                a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                                a0 = __hfma2(w7, x1[3], a0);
                                const float2 f0 = __half22float2(a0);
                                acc3 = fmaf(f0.x + f0.y, sc.x, acc3);
                            }
                        }
                        {
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                            {
                                const uint4 xr2 = s_x[0][s2]; const uint4 xr3 = s_x[0][s3];
                                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                __half2 a1 = __hmul2(w0, x2[0]);
                                a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                                a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                                a1 = __hfma2(w7, x3[3], a1);
                                const float2 f1 = __half22float2(a1);
                                acc0 = fmaf(f1.x + f1.y, sc.y, acc0);
                            }
                            if (has_b1) {
                                const uint4 xr2 = s_x[1][s2]; const uint4 xr3 = s_x[1][s3];
                                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                __half2 a1 = __hmul2(w0, x2[0]);
                                a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                                a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                                a1 = __hfma2(w7, x3[3], a1);
                                const float2 f1 = __half22float2(a1);
                                acc1 = fmaf(f1.x + f1.y, sc.y, acc1);
                            }
                            if (has_b2) {
                                const uint4 xr2 = s_x[2][s2]; const uint4 xr3 = s_x[2][s3];
                                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                __half2 a1 = __hmul2(w0, x2[0]);
                                a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                                a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                                a1 = __hfma2(w7, x3[3], a1);
                                const float2 f1 = __half22float2(a1);
                                acc2 = fmaf(f1.x + f1.y, sc.y, acc2);
                            }
                            if (has_b3) {
                                const uint4 xr2 = s_x[3][s2]; const uint4 xr3 = s_x[3][s3];
                                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                                __half2 a1 = __hmul2(w0, x2[0]);
                                a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                                a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                                a1 = __hfma2(w7, x3[3], a1);
                                const float2 f1 = __half22float2(a1);
                                acc3 = fmaf(f1.x + f1.y, sc.y, acc3);
                            }
                        }
                    }
                }
            } else {
                for (int c = lane; c < k_vec; c += 32) {
                    const uint4 raw = ld_cs_u4_sm120(w_row + c);
                    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + c));
                    const int s0 = smem_x_swiz_u4_sm120(c, 0);
                    const int s1 = smem_x_swiz_u4_sm120(c, 1);
                    const int s2 = smem_x_swiz_u4_sm120(c, 2);
                    const int s3 = smem_x_swiz_u4_sm120(c, 3);
                    {
                        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                        {
                            const uint4 xr0 = s_x[0][s0]; const uint4 xr1 = s_x[0][s1];
                            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                            __half2 a0 = __hmul2(w0, x0[0]);
                            a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                            a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                            a0 = __hfma2(w7, x1[3], a0);
                            const float2 f0 = __half22float2(a0);
                            acc0 = fmaf(f0.x + f0.y, sc.x, acc0);
                        }
                        if (has_b1) {
                            const uint4 xr0 = s_x[1][s0]; const uint4 xr1 = s_x[1][s1];
                            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                            __half2 a0 = __hmul2(w0, x0[0]);
                            a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                            a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                            a0 = __hfma2(w7, x1[3], a0);
                            const float2 f0 = __half22float2(a0);
                            acc1 = fmaf(f0.x + f0.y, sc.x, acc1);
                        }
                        if (has_b2) {
                            const uint4 xr0 = s_x[2][s0]; const uint4 xr1 = s_x[2][s1];
                            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                            __half2 a0 = __hmul2(w0, x0[0]);
                            a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                            a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                            a0 = __hfma2(w7, x1[3], a0);
                            const float2 f0 = __half22float2(a0);
                            acc2 = fmaf(f0.x + f0.y, sc.x, acc2);
                        }
                        if (has_b3) {
                            const uint4 xr0 = s_x[3][s0]; const uint4 xr1 = s_x[3][s1];
                            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                            __half2 a0 = __hmul2(w0, x0[0]);
                            a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                            a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                            a0 = __hfma2(w7, x1[3], a0);
                            const float2 f0 = __half22float2(a0);
                            acc3 = fmaf(f0.x + f0.y, sc.x, acc3);
                        }
                    }
                    {
                        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                        {
                            const uint4 xr2 = s_x[0][s2]; const uint4 xr3 = s_x[0][s3];
                            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                            __half2 a1 = __hmul2(w0, x2[0]);
                            a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                            a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                            a1 = __hfma2(w7, x3[3], a1);
                            const float2 f1 = __half22float2(a1);
                            acc0 = fmaf(f1.x + f1.y, sc.y, acc0);
                        }
                        if (has_b1) {
                            const uint4 xr2 = s_x[1][s2]; const uint4 xr3 = s_x[1][s3];
                            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                            __half2 a1 = __hmul2(w0, x2[0]);
                            a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                            a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                            a1 = __hfma2(w7, x3[3], a1);
                            const float2 f1 = __half22float2(a1);
                            acc1 = fmaf(f1.x + f1.y, sc.y, acc1);
                        }
                        if (has_b2) {
                            const uint4 xr2 = s_x[2][s2]; const uint4 xr3 = s_x[2][s3];
                            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                            __half2 a1 = __hmul2(w0, x2[0]);
                            a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                            a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                            a1 = __hfma2(w7, x3[3], a1);
                            const float2 f1 = __half22float2(a1);
                            acc2 = fmaf(f1.x + f1.y, sc.y, acc2);
                        }
                        if (has_b3) {
                            const uint4 xr2 = s_x[3][s2]; const uint4 xr3 = s_x[3][s3];
                            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                            __half2 a1 = __hmul2(w0, x2[0]);
                            a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                            a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                            a1 = __hfma2(w7, x3[3], a1);
                            const float2 f1 = __half22float2(a1);
                            acc3 = fmaf(f1.x + f1.y, sc.y, acc3);
                        }
                    }
                }
            }
        } else {
            for (int i = lane; i < k_vec; i += 32) {
                const uint4 raw = ld_cs_u4_sm120(w_row + i);
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + i));
                const int k_base = i << 5;
                {
                    const __half* xh = X_fp16 + k_base;
                    acc0 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc0));
                }
                if (has_b1) {
                    const __half* xh = X_fp16 + (size_t)K + k_base;
                    acc1 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc1));
                }
                if (has_b2) {
                    const __half* xh = X_fp16 + (size_t)2 * K + k_base;
                    acc2 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc2));
                }
                if (has_b3) {
                    const __half* xh = X_fp16 + (size_t)3 * K + k_base;
                    acc3 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc3));
                }
            }
        }

        if (eff_k == 1) {
            const float val0 = warp_reduce_sum(acc0) * tensor_scale;
            if (lane == 0) argmax_update_sm120(tk_v0, tk_i0, val0, row);
            if (has_b1) {
                const float val1 = warp_reduce_sum(acc1) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v1, tk_i1, val1, row);
            }
            if (has_b2) {
                const float val2 = warp_reduce_sum(acc2) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v2, tk_i2, val2, row);
            }
            if (has_b3) {
                const float val3 = warp_reduce_sum(acc3) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v3, tk_i3, val3, row);
            }
        } else {
            const float val0 = warp_reduce_sum_all_sm120(acc0) * tensor_scale;
            int fc0 = fill_cnt;
            warp_topk_insert_sm120(val0, row, eff_k, lane, tk_v0, tk_i0, cur_min0, fc0);
            if (has_b1) {
                const float val1 = warp_reduce_sum_all_sm120(acc1) * tensor_scale;
                int fc1 = fill_cnt;
                warp_topk_insert_sm120(val1, row, eff_k, lane, tk_v1, tk_i1, cur_min1, fc1);
            }
            if (has_b2) {
                const float val2 = warp_reduce_sum_all_sm120(acc2) * tensor_scale;
                int fc2 = fill_cnt;
                warp_topk_insert_sm120(val2, row, eff_k, lane, tk_v2, tk_i2, cur_min2, fc2);
            }
            if (has_b3) {
                const float val3 = warp_reduce_sum_all_sm120(acc3) * tensor_scale;
                int fc3 = fill_cnt;
                warp_topk_insert_sm120(val3, row, eff_k, lane, tk_v3, tk_i3, cur_min3, fc3);
            }
            if (fill_cnt < eff_k) ++fill_cnt;
        }
    }

    {
        const size_t out_off0 = (size_t)blockIdx.x * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v0, tk_i0, eff_k, top_k, tid, warp_id, lane, num_warps,
            0, has_b1,
            s_sorted_v, s_sorted_i,
            partial_vals + out_off0, partial_ids + out_off0
        );
    }
    if (has_b1) {
        const size_t out_off1 = ((size_t)gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v1, tk_i1, eff_k, top_k, tid, warp_id, lane, num_warps,
            1, has_b2,
            s_sorted_v, s_sorted_i,
            partial_vals + out_off1, partial_ids + out_off1
        );
    }
    if (has_b2) {
        const size_t out_off2 = ((size_t)2 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v2, tk_i2, eff_k, top_k, tid, warp_id, lane, num_warps,
            2, has_b3,
            s_sorted_v, s_sorted_i,
            partial_vals + out_off2, partial_ids + out_off2
        );
    }
    if (has_b3) {
        const size_t out_off3 = ((size_t)3 * gridDim.x + blockIdx.x) * (size_t)top_k;
        block_merge_warps_topk_sm120(
            tk_v3, tk_i3, eff_k, top_k, tid, warp_id, lane, num_warps,
            3, false,
            s_sorted_v, s_sorted_i,
            partial_vals + out_off3, partial_ids + out_off3
        );
    }
;
}

// V8-P4: Stage-2 exact merge of `num_partials` partial Top-K lists + `inv_temp` softmax +
// `min_p` + `top_p` nucleus filter + renormalization + optional Philox-4x32-10 sample!
//   - Reads `inv_temp, top_p, min_p` from `d_sample_f32[0..2]` and `seed_lo, seed_hi, step,
//     top_k_eff` from `d_rng_u32[0..3]` so ONE CUDA Graph works for ANY sampling params & seed!
// Grid: (B, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void gpu_topk_softmax_filter_reduce(
    const float* __restrict__ partial_vals,    // [B, num_partials, partial_top_k]
    const int32_t* __restrict__ partial_ids,   // [B, num_partials, partial_top_k]
    int num_partials,
    int partial_top_k,
    const float* __restrict__ d_sample_f32,    // [3]: [inv_temp, top_p, min_p]
    const uint32_t* __restrict__ d_rng_u32,    // [4]: [seed_lo, seed_hi, step, top_k_eff]
    uint32_t rng_substream,
    int32_t* __restrict__ out_ids,             // [B, 32]
    float* __restrict__ out_probs,             // [B, 32]
    int32_t* __restrict__ out_lens,            // [B]
    int32_t* __restrict__ out_sampled_ids,     // [B] (nullable)
    int B
) {
    const int b = blockIdx.x;
    if (b >= B || num_partials <= 0 || partial_top_k <= 0) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31
    const float neg_inf = -__int_as_float(0x7f800000);

    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int s_wt[8];
    __shared__ float s_top_v[32];
    __shared__ int32_t s_top_i[32];
    __shared__ int s_win_t;
    __shared__ int s_valid_k;

    pdl_wait_primary();

    const float inv_temp = d_sample_f32[0];
    const float top_p = d_sample_f32[1];
    const float min_p = d_sample_f32[2];
    const uint32_t seed_lo = d_rng_u32[0];
    const uint32_t seed_hi = d_rng_u32[1];
    const uint32_t rng_step = d_rng_u32[2];
    const int k_req_raw = static_cast<int>(d_rng_u32[3]);
    const int max_k = (partial_top_k > 32) ? 32 : partial_top_k;
    int k_eff = (k_req_raw <= 0) ? max_k : ((k_req_raw > max_k) ? max_k : k_req_raw);
    if (inv_temp <= 0.0f) {
        k_eff = 1; // Greedy fast path: only 1 global argmax pass!
    }

    const size_t batch_stride = (size_t)num_partials * (size_t)partial_top_k;
    const float* p_vals = partial_vals + (size_t)b * batch_stride;
    const int32_t* p_ids = partial_ids + (size_t)b * batch_stride;

    if (tid == 0) s_valid_k = 0;
    __syncthreads();

    if (num_partials <= 256) {
        // O(1)-per-iter sorted-cursor merge across <= 256 descending partial lists.
        int cur = 0;
        const size_t my_base = (size_t)tid * (size_t)partial_top_k;
        float my_v = neg_inf;
        int32_t my_i = 0x7fffffff;
        if (tid < num_partials) {
            const int32_t cid = p_ids[my_base];
            if (cid >= 0 && cid != 0x7fffffff) {
                my_v = p_vals[my_base];
                my_i = cid;
            }
        }

        for (int r = 0; r < k_eff; ++r) {
            float bv = my_v;
            int32_t bi = my_i;
            int bt = tid;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                const int ot = __shfl_down_sync(0xffffffffu, bt, off);
                if ((ov > bv) || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                    bt = ot;
                }
            }
            if (lane == 0) {
                s_wv[warp_id] = bv;
                s_wi[warp_id] = bi;
                s_wt[warp_id] = bt;
            }
            __syncthreads();

            if (tid < 32) {
                float wv = (tid < 8) ? s_wv[tid] : neg_inf;
                int32_t wi = (tid < 8) ? s_wi[tid] : 0x7fffffff;
                int wt = (tid < 8) ? s_wt[tid] : -1;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, wv, off);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
                    const int ot = __shfl_down_sync(0xffffffffu, wt, off);
                    if ((ov > wv) || (ov == wv && oi < wi)) {
                        wv = ov;
                        wi = oi;
                        wt = ot;
                    }
                }
                if (tid == 0) {
                    s_top_v[r] = wv;
                    s_top_i[r] = wi;
                    s_win_t = (wi != 0x7fffffff) ? wt : -1;
                    if (wi != 0x7fffffff) {
                        s_valid_k = r + 1;
                    }
                }
            }
            __syncthreads();

            if (r + 1 < k_eff && tid == s_win_t) {
                ++cur;
                if (cur < partial_top_k) {
                    const int32_t cid = p_ids[my_base + cur];
                    if (cid >= 0 && cid != 0x7fffffff) {
                        my_v = p_vals[my_base + cur];
                        my_i = cid;
                    } else {
                        my_v = neg_inf;
                        my_i = 0x7fffffff;
                    }
                } else {
                    my_v = neg_inf;
                    my_i = 0x7fffffff;
                }
            }
        }
    } else if (num_partials <= 1024) {
        // V12-B: O(1)-per-iter 4-slot sorted-cursor merge across 257..=1024 descending partial lists
        // (covers 3x-occupancy num_partials = 510 across 170 SMs with ZERO extra SMEM and ZERO spills!).
        int cur0 = 0, cur1 = 0, cur2 = 0, cur3 = 0;
        float v0 = neg_inf, v1 = neg_inf, v2 = neg_inf, v3 = neg_inf;
        int32_t i0 = 0x7fffffff, i1 = 0x7fffffff, i2 = 0x7fffffff, i3 = 0x7fffffff;

        {
            const size_t b0 = (size_t)tid * (size_t)partial_top_k;
            const int32_t cid0 = p_ids[b0];
            if (cid0 >= 0 && cid0 != 0x7fffffff) { v0 = p_vals[b0]; i0 = cid0; }
        }
        if (tid + 256 < num_partials) {
            const size_t b1 = (size_t)(tid + 256) * (size_t)partial_top_k;
            const int32_t cid1 = p_ids[b1];
            if (cid1 >= 0 && cid1 != 0x7fffffff) { v1 = p_vals[b1]; i1 = cid1; }
        }
        if (tid + 512 < num_partials) {
            const size_t b2 = (size_t)(tid + 512) * (size_t)partial_top_k;
            const int32_t cid2 = p_ids[b2];
            if (cid2 >= 0 && cid2 != 0x7fffffff) { v2 = p_vals[b2]; i2 = cid2; }
        }
        if (tid + 768 < num_partials) {
            const size_t b3 = (size_t)(tid + 768) * (size_t)partial_top_k;
            const int32_t cid3 = p_ids[b3];
            if (cid3 >= 0 && cid3 != 0x7fffffff) { v3 = p_vals[b3]; i3 = cid3; }
        }

        for (int r = 0; r < k_eff; ++r) {
            float bv = v0;
            int32_t bi = i0;
            int bt = tid;
            if ((v1 > bv) || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; bt = tid + 256; }
            if ((v2 > bv) || (v2 == bv && i2 < bi)) { bv = v2; bi = i2; bt = tid + 512; }
            if ((v3 > bv) || (v3 == bv && i3 < bi)) { bv = v3; bi = i3; bt = tid + 768; }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                const int ot = __shfl_down_sync(0xffffffffu, bt, off);
                if ((ov > bv) || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                    bt = ot;
                }
            }
            if (lane == 0) {
                s_wv[warp_id] = bv;
                s_wi[warp_id] = bi;
                s_wt[warp_id] = bt;
            }
            __syncthreads();

            if (tid < 32) {
                float wv = (tid < 8) ? s_wv[tid] : neg_inf;
                int32_t wi = (tid < 8) ? s_wi[tid] : 0x7fffffff;
                int wt = (tid < 8) ? s_wt[tid] : -1;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, wv, off);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
                    const int ot = __shfl_down_sync(0xffffffffu, wt, off);
                    if ((ov > wv) || (ov == wv && oi < wi)) {
                        wv = ov;
                        wi = oi;
                        wt = ot;
                    }
                }
                if (tid == 0) {
                    s_top_v[r] = wv;
                    s_top_i[r] = wi;
                    s_win_t = (wi != 0x7fffffff) ? wt : -1;
                    if (wi != 0x7fffffff) {
                        s_valid_k = r + 1;
                    }
                }
            }
            __syncthreads();

            if (r + 1 < k_eff) {
                const int win_p = s_win_t;
                if (win_p >= 0 && (win_p & 255) == tid) {
                    const int ws = win_p >> 8;
                    const size_t base = (size_t)win_p * (size_t)partial_top_k;
                    int next_cur = 0;
                    if (ws == 0) { next_cur = ++cur0; }
                    else if (ws == 1) { next_cur = ++cur1; }
                    else if (ws == 2) { next_cur = ++cur2; }
                    else { next_cur = ++cur3; }
                    float nv = neg_inf;
                    int32_t ni = 0x7fffffff;
                    if (next_cur < partial_top_k) {
                        const int32_t cid = p_ids[base + next_cur];
                        if (cid >= 0 && cid != 0x7fffffff) {
                            nv = p_vals[base + next_cur];
                            ni = cid;
                        }
                    }
                    if (ws == 0) { v0 = nv; i0 = ni; }
                    else if (ws == 1) { v1 = nv; i1 = ni; }
                    else if (ws == 2) { v2 = nv; i2 = ni; }
                    else { v3 = nv; i3 = ni; }
                }
            }
        }
    } else {
        // General fallback for num_partials > 1024: scan all candidates excluding already-picked IDs.
        const int total_cands = num_partials * partial_top_k;
        for (int r = 0; r < k_eff; ++r) {
            float bv = neg_inf;
            int32_t bi = 0x7fffffff;
            for (int idx = tid; idx < total_cands; idx += 256) {
                const int32_t cid = p_ids[idx];
                if (cid < 0 || cid == 0x7fffffff) continue;
                bool used = false;
                for (int p = 0; p < r; ++p) {
                    if (s_top_i[p] == cid) {
                        used = true;
                        break;
                    }
                }
                if (!used) {
                    argmax_update_sm120(bv, bi, p_vals[idx], cid);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                argmax_update_sm120(bv, bi, ov, oi);
            }
            if (lane == 0) {
                s_wv[warp_id] = bv;
                s_wi[warp_id] = bi;
            }
            __syncthreads();

            if (tid < 32) {
                float wv = (tid < 8) ? s_wv[tid] : neg_inf;
                int32_t wi = (tid < 8) ? s_wi[tid] : 0x7fffffff;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, wv, off);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
                    argmax_update_sm120(wv, wi, ov, oi);
                }
                if (tid == 0) {
                    s_top_v[r] = wv;
                    s_top_i[r] = wi;
                    if (wi != 0x7fffffff) {
                        s_valid_k = r + 1;
                    }
                }
            }
            __syncthreads();
        }
    }

    // Warp 0 performs exact softmax + min_p + top_p nucleus filter + renorm + optional Philox sample!
    if (tid < 32) {
        const int valid_k = s_valid_k;
        const int32_t id_i = (tid < valid_k) ? s_top_i[tid] : -1;
        const float v_i = (tid < valid_k) ? s_top_v[tid] : neg_inf;

        if (inv_temp <= 0.0f || valid_k <= 1) {
            const int m = (valid_k > 0) ? 1 : 0;
            out_ids[(size_t)b * 32 + tid] = (tid < m) ? id_i : -1;
            out_probs[(size_t)b * 32 + tid] = (tid < m) ? 1.0f : 0.0f;
            if (tid == 0) {
                out_lens[b] = m;
                if (out_sampled_ids != nullptr) {
                    out_sampled_ids[b] = (m > 0) ? id_i : -1;
                }
            }
        } else {
            const float v_max = s_top_v[0];
            float p = (tid < valid_k) ? __expf((v_i - v_max) * inv_temp) : 0.0f;
            const float sum_p = warp_reduce_sum_all_sm120(p);
            p = (sum_p > 0.0f) ? (p / sum_p) : ((tid == 0) ? 1.0f : 0.0f);

            const float p_max = __shfl_sync(0xffffffffu, p, 0);
            if (min_p > 0.0f && tid > 0 && p < min_p * p_max) {
                p = 0.0f;
            }

            // Inclusive prefix sum for nucleus top_p cutoff (keeps first token crossing top_p).
            float cdf = p;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float prev = __shfl_up_sync(0xffffffffu, cdf, off);
                if (tid >= off) cdf += prev;
            }
            const float prev_cdf = cdf - p;
            const bool keep = (tid == 0) || (tid < valid_k && p > 0.0f && (top_p >= 1.0f || prev_cdf < top_p));
            if (!keep) p = 0.0f;

            const uint32_t keep_mask = __ballot_sync(0xffffffffu, keep);
            const int m = __popc(keep_mask);
            const float renorm_sum = warp_reduce_sum_all_sm120(p);
            p = (keep && renorm_sum > 0.0f) ? (p / renorm_sum) : 0.0f;

            out_ids[(size_t)b * 32 + tid] = (tid < m) ? id_i : -1;
            out_probs[(size_t)b * 32 + tid] = (tid < m) ? p : 0.0f;
            if (tid == 0) {
                out_lens[b] = m;
            }

            if (out_sampled_ids != nullptr) {
                float scdf = p;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const float prev = __shfl_up_sync(0xffffffffu, scdf, off);
                    if (tid >= off) scdf += prev;
                }
                const float u = philox_u01_sm120(seed_lo, seed_hi, rng_step + static_cast<uint32_t>(b), rng_substream);
                const uint32_t mask = __ballot_sync(0xffffffffu, tid < m && scdf > u);
                const int pick = (mask != 0u) ? (__ffs(mask) - 1) : (m - 1);
                const int32_t sampled = __shfl_sync(0xffffffffu, id_i, pick);
                if (tid == 0) {
                    out_sampled_ids[b] = sampled;
                }
            }
        }
    }

    pdl_launch_dependents();
}

// V8-P4: 1-warp exact lossless speculative rejection sampling for `k_drafts = 1..=7` (`B = k + 1 <= 8`):
//   - Works for T = 0.0 greedy, T > 0 stochastic MTP drafts, AND point-mass JSON/N-gram drafts
//     (either `draft_lens[j] == 1, draft_probs[j, 0] == 1.0` OR `draft_ids == nullptr`)!
//   - 100% CUDA Graph safe, writes ONLY `out_accepted_ids[0..k_drafts]` + `out_num_accepted[0]`!
// Grid: (1, 1, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32, 1) void gpu_mtp_stochastic_verify(
    const int32_t* __restrict__ target_ids,    // [k_drafts + 1, 32]
    const float* __restrict__ target_probs,    // [k_drafts + 1, 32]
    const int32_t* __restrict__ target_lens,   // [k_drafts + 1]
    const int32_t* __restrict__ draft_tokens,  // [k_drafts]
    const int32_t* __restrict__ draft_ids,     // [k_drafts, 32] (nullable -> point-mass q=1.0)
    const float* __restrict__ draft_probs,     // [k_drafts, 32] (nullable -> point-mass q=1.0)
    const int32_t* __restrict__ draft_lens,    // [k_drafts]     (nullable -> point-mass q=1.0)
    const float* __restrict__ d_sample_f32,    // [3]: [inv_temp, top_p, min_p]
    const uint32_t* __restrict__ d_rng_u32,    // [4]: [seed_lo, seed_hi, step, top_k_eff]
    int32_t* __restrict__ out_accepted_ids,    // [k_drafts + 1]
    int32_t* __restrict__ out_num_accepted,    // [1]
    int k_drafts                               // 0..=7
) {
    pdl_wait_primary();

    if (blockIdx.x == 0) {
        const int lane = threadIdx.x; // 0..31
        const float inv_temp = d_sample_f32[0];
        const uint32_t seed_lo = d_rng_u32[0];
        const uint32_t seed_hi = d_rng_u32[1];
        const uint32_t rng_step = d_rng_u32[2];
        const bool has_draft_dist =
            (draft_ids != nullptr) && (draft_probs != nullptr) && (draft_lens != nullptr);

        // Qwen4 EOS (`<|im_end|>`) fallback when a grammar bitmask masks out every token (never emit -1).
        constexpr int32_t kQwen4EosFallback = 248044;
        if (inv_temp <= 0.0f) {
            if (lane == 0) {
                int accepted = 0;
                bool diverged = false;
                for (int j = 0; j < k_drafts; ++j) {
                    const int32_t raw_tgt = (target_lens[j] > 0) ? target_ids[(size_t)j * 32] : kQwen4EosFallback;
                    const int32_t tgt = (raw_tgt >= 0) ? raw_tgt : kQwen4EosFallback;
                    out_accepted_ids[accepted++] = tgt;
                    if (draft_tokens[j] != tgt) {
                        diverged = true;
                        break;
                    }
                }
                if (!diverged) {
                    const int32_t raw_bonus = (target_lens[k_drafts] > 0) ? target_ids[(size_t)k_drafts * 32] : kQwen4EosFallback;
                    out_accepted_ids[accepted++] = (raw_bonus >= 0) ? raw_bonus : kQwen4EosFallback;
                }
                out_num_accepted[0] = accepted;
            }
        } else {
            bool rejected = false;
            for (int j = 0; j < k_drafts; ++j) {
                const int32_t d_tok = draft_tokens[j];
                const int t_len = min(max(target_lens[j], 0), 32);
                const int32_t t_id = (lane < t_len) ? target_ids[(size_t)j * 32 + lane] : -1;
                const float t_p = (lane < t_len) ? target_probs[(size_t)j * 32 + lane] : 0.0f;
                const float p_t = warp_reduce_sum_all_sm120((lane < t_len && t_id == d_tok) ? t_p : 0.0f);

                int d_len = 1;
                float q_d = 1.0f;
                if (has_draft_dist) {
                    d_len = min(max(draft_lens[j], 0), 32);
                    const int32_t d_id = (lane < d_len) ? draft_ids[(size_t)j * 32 + lane] : -1;
                    const float d_p = (lane < d_len) ? draft_probs[(size_t)j * 32 + lane] : 0.0f;
                    q_d = warp_reduce_sum_all_sm120((lane < d_len && d_id == d_tok) ? d_p : 0.0f);
                }

                const float u = philox_u01_sm120(seed_lo, seed_hi, rng_step, static_cast<uint32_t>(j));
                if (q_d > 0.0f && u * q_d < p_t) {
                    if (lane == 0) {
                        out_accepted_ids[j] = d_tok;
                    }
                } else {
                    float q_i = 0.0f;
                    if (lane < t_len) {
                        if (has_draft_dist) {
                            for (int d = 0; d < d_len; ++d) {
                                if (draft_ids[(size_t)j * 32 + d] == t_id) {
                                    q_i = draft_probs[(size_t)j * 32 + d];
                                    break;
                                }
                            }
                        } else if (t_id == d_tok) {
                            q_i = 1.0f;
                        }
                    }
                    const float r_i = (lane < t_len) ? fmaxf(0.0f, t_p - q_i) : 0.0f;
                    const float r_sum = warp_reduce_sum_all_sm120(r_i);
                    const float prob_i = (r_sum > 1e-12f) ? (r_i / r_sum) : t_p;

                    float cdf = prob_i;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const float prev = __shfl_up_sync(0xffffffffu, cdf, off);
                        if (lane >= off) cdf += prev;
                    }
                    const float u2 = philox_u01_sm120(seed_lo, seed_hi, rng_step, static_cast<uint32_t>(j + 16));
                    const uint32_t mask = __ballot_sync(0xffffffffu, lane < t_len && cdf > u2);
                    const int pick = (mask != 0u) ? (__ffs(mask) - 1) : max(t_len - 1, 0);
                    const int32_t raw_corr = (t_len > 0) ? __shfl_sync(0xffffffffu, t_id, pick) : kQwen4EosFallback;
                    const int32_t corr = (raw_corr >= 0) ? raw_corr : kQwen4EosFallback;
                    if (lane == 0) {
                        out_accepted_ids[j] = corr;
                        out_num_accepted[0] = j + 1;
                    }
                    rejected = true;
                    break;
                }
            }

            if (!rejected) {
                const int raw_tlen = target_lens[k_drafts];
                const int t_len = min(max(raw_tlen, 0), 32);
                const int32_t t_id = (lane < t_len) ? target_ids[(size_t)k_drafts * 32 + lane] : -1;
                const float t_p = (lane < t_len) ? target_probs[(size_t)k_drafts * 32 + lane] : 0.0f;

                float cdf = t_p;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const float prev = __shfl_up_sync(0xffffffffu, cdf, off);
                    if (lane >= off) cdf += prev;
                }
                const float u_bonus = philox_u01_sm120(seed_lo, seed_hi, rng_step, 31u);
                const uint32_t mask = __ballot_sync(0xffffffffu, lane < t_len && cdf > u_bonus);
                const int pick = (mask != 0u) ? (__ffs(mask) - 1) : max(t_len - 1, 0);
                const int32_t raw_bonus = (t_len > 0) ? __shfl_sync(0xffffffffu, t_id, pick) : kQwen4EosFallback;
                const int32_t bonus = (raw_bonus >= 0) ? raw_bonus : kQwen4EosFallback;
                if (lane == 0) {
                    out_accepted_ids[k_drafts] = bonus;
                    out_num_accepted[0] = k_drafts + 1;
                }
            }
        }
    }

    trace_stamp_slot_v13_sm120(PERENCE_TRACE_VERIFY_END);
    pdl_launch_dependents();
}

// V9-4A: 1-warp GPU-side MTP control & Top-K draft state advance so `sync + k=3 MTP draft steps`
// run in ONE single `cuGraphLaunch` with ZERO intermediate host H2D/D2D copies!
// Grid: (1, 1, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32, 1) void mtp_advance_ctrl_sm120(
    int32_t* __restrict__ d_mtp_ctrl,          // [3]: [tok_id, rope_pos, kv_pos]
    const int32_t* __restrict__ d_sampled_tok, // [1]: sampled token from this MTP step
    int32_t* __restrict__ d_draft_tokens,      // [k_drafts] (nullable)
    const int32_t* __restrict__ step_ids,      // [32] (nullable)
    const float* __restrict__ step_probs,      // [32] (nullable)
    const int32_t* __restrict__ step_lens,     // [1]  (nullable)
    int32_t* __restrict__ draft_ids,           // [k_drafts, 32] (nullable)
    float* __restrict__ draft_probs,           // [k_drafts, 32] (nullable)
    int32_t* __restrict__ draft_lens,          // [k_drafts]     (nullable)
    int step_idx,
    int adv_kv_delta
) {
    pdl_wait_primary();
    trace_stamp_slot_v13_sm120((step_idx < 0) ? PERENCE_TRACE_DRAFT_BEGIN : PERENCE_TRACE_DRAFT_END);

    if (blockIdx.x == 0) {
        const int lane = threadIdx.x; // 0..31
        if (lane == 0) {
            const int32_t tok = d_sampled_tok[0];
            d_mtp_ctrl[0] = tok;
            d_mtp_ctrl[1] += adv_kv_delta;
            d_mtp_ctrl[2] += adv_kv_delta;
            if (d_draft_tokens != nullptr && step_idx >= 0) {
                d_draft_tokens[step_idx] = tok;
            }
            if (step_lens != nullptr && draft_lens != nullptr && step_idx >= 0) {
                draft_lens[step_idx] = step_lens[0];
            }
        }
        if (step_idx >= 0) {
            const size_t dst_off = (size_t)step_idx * 32 + (size_t)lane;
            if (step_ids != nullptr && draft_ids != nullptr) {
                draft_ids[dst_off] = step_ids[lane];
            }
            if (step_probs != nullptr && draft_probs != nullptr) {
                draft_probs[dst_off] = step_probs[lane];
            }
        }
    }

    pdl_launch_dependents();
}

// V9-4B: Fused MTP direct embedding lookup + Gemma RMSNorm (`pre_fc_norm_embedding`) -> FP16 AND
// 4-stream grouped Gemma RMSNorm (`pre_fc_norm_hidden`) on `hc_streams` -> FP16 in ONE launch!
// Eliminates 4x embed replication, `sync_b` D2D memcpys, and standalone F32->FP16 conversions.
// Grid: (sync_b * 4, 1, 1) [or (max(4, sync_b * 4), 1, 1)], Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_mtp_embed_and_norm_fp16_sm120(
    const __nv_bfloat16* __restrict__ embed_w,    // [vocab, 2048] bf16
    const int32_t* __restrict__ d_tok_ids,        // [sync_b] i32 (or d_mtp_ctrl when use_dev_tok_from_ctrl != 0)
    const float* __restrict__ hc_streams,         // [sync_b, 4, 2048] f32
    const __nv_bfloat16* __restrict__ norm_emb_w, // [2048] bf16
    const __nv_bfloat16* __restrict__ norm_hid_w, // [4, 2048] bf16
    __half* __restrict__ emb_norm_fp16,           // [sync_b, 2048] f16
    __half* __restrict__ hid_norm_fp16,           // [sync_b, 4, 2048] f16
    float eps,
    int sync_b,
    int use_dev_tok_from_ctrl
) {
    const int b = static_cast<int>(blockIdx.x) >> 2; // 0..sync_b-1
    const int s = static_cast<int>(blockIdx.x) & 3;  // 0..3
    if (sync_b <= 0 || b >= sync_b) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ float s_sum[8];

    pdl_wait_primary();

    // 1. Stream `s` of `hc_streams[b, s, 0..2048]` -> Gemma RMSNorm (`norm_hid_w[s]`) -> `hid_norm_fp16`.
    {
        const size_t h_off = ((size_t)b * 4 + (size_t)s) * 2048 + (size_t)(tid << 3);
        const float4 x0 = *reinterpret_cast<const float4*>(hc_streams + h_off);
        const float4 x1 = *reinterpret_cast<const float4*>(hc_streams + h_off + 4);
        const float sq = fmaf(x0.x, x0.x, fmaf(x0.y, x0.y, fmaf(x0.z, x0.z, x0.w * x0.w)))
                       + fmaf(x1.x, x1.x, fmaf(x1.y, x1.y, fmaf(x1.z, x1.z, x1.w * x1.w)));
        const float ws = warp_reduce_sum(sq);
        if (lane == 0) s_sum[warp_id] = ws;
        __syncthreads();
        if (tid < 32) {
            float tot = (tid < 8) ? s_sum[tid] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (tid == 0) s_sum[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        const float inv = s_sum[0];

        const uint4 wraw = *reinterpret_cast<const uint4*>(norm_hid_w + (size_t)s * 2048 + (tid << 3));
        const __nv_bfloat162* wbf = reinterpret_cast<const __nv_bfloat162*>(&wraw);
        const float2 w0 = __bfloat1622float2(wbf[0]);
        const float2 w1 = __bfloat1622float2(wbf[1]);
        const float2 w2 = __bfloat1622float2(wbf[2]);
        const float2 w3 = __bfloat1622float2(wbf[3]);

        uint4 out_u4;
        __half2* oh = reinterpret_cast<__half2*>(&out_u4);
        oh[0] = __floats2half2_rn(x0.x * inv * (1.0f + w0.x), x0.y * inv * (1.0f + w0.y));
        oh[1] = __floats2half2_rn(x0.z * inv * (1.0f + w1.x), x0.w * inv * (1.0f + w1.y));
        oh[2] = __floats2half2_rn(x1.x * inv * (1.0f + w2.x), x1.y * inv * (1.0f + w2.y));
        oh[3] = __floats2half2_rn(x1.z * inv * (1.0f + w3.x), x1.w * inv * (1.0f + w3.y));
        *reinterpret_cast<uint4*>(hid_norm_fp16 + h_off) = out_u4;
    }

    // 2. Leader stream block (`s == 0`) directly embeds `d_tok_ids[b]` -> Gemma RMSNorm -> `emb_norm_fp16`.
    if (s == 0) {
        const int32_t tok = (use_dev_tok_from_ctrl != 0 && sync_b == 1) ? d_tok_ids[0] : d_tok_ids[b];
        const uint4 eraw = *reinterpret_cast<const uint4*>(
            embed_w + (size_t)tok * 2048 + (size_t)(tid << 3)
        );
        const __nv_bfloat162* ebf = reinterpret_cast<const __nv_bfloat162*>(&eraw);
        const float2 e0 = __bfloat1622float2(ebf[0]);
        const float2 e1 = __bfloat1622float2(ebf[1]);
        const float2 e2 = __bfloat1622float2(ebf[2]);
        const float2 e3 = __bfloat1622float2(ebf[3]);

        const float sq = fmaf(e0.x, e0.x, fmaf(e0.y, e0.y, fmaf(e1.x, e1.x, e1.y * e1.y)))
                       + fmaf(e2.x, e2.x, fmaf(e2.y, e2.y, fmaf(e3.x, e3.x, e3.y * e3.y)));
        const float ws = warp_reduce_sum(sq);
        if (lane == 0) s_sum[warp_id] = ws;
        __syncthreads();
        if (tid < 32) {
            float tot = (tid < 8) ? s_sum[tid] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (tid == 0) s_sum[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();
        const float inv = s_sum[0];

        const uint4 wraw = *reinterpret_cast<const uint4*>(norm_emb_w + (size_t)(tid << 3));
        const __nv_bfloat162* wbf = reinterpret_cast<const __nv_bfloat162*>(&wraw);
        const float2 w0 = __bfloat1622float2(wbf[0]);
        const float2 w1 = __bfloat1622float2(wbf[1]);
        const float2 w2 = __bfloat1622float2(wbf[2]);
        const float2 w3 = __bfloat1622float2(wbf[3]);

        uint4 out_u4;
        __half2* oh = reinterpret_cast<__half2*>(&out_u4);
        oh[0] = __floats2half2_rn(e0.x * inv * (1.0f + w0.x), e0.y * inv * (1.0f + w0.y));
        oh[1] = __floats2half2_rn(e1.x * inv * (1.0f + w1.x), e1.y * inv * (1.0f + w1.y));
        oh[2] = __floats2half2_rn(e2.x * inv * (1.0f + w2.x), e2.y * inv * (1.0f + w2.y));
        oh[3] = __floats2half2_rn(e3.x * inv * (1.0f + w3.x), e3.y * inv * (1.0f + w3.y));
        *reinterpret_cast<uint4*>(emb_norm_fp16 + (size_t)b * 2048 + (size_t)(tid << 3)) = out_u4;
    }

    pdl_launch_dependents();
}

// V9-4C: Fused MTP `fc_embedding [2048, 2048]` + `fc_hidden [2048, 2048]` + broadcast add into
// `hc_out [sync_b, 4, 2048]` in FP16x2, reading BOTH weight matrices strictly ONCE for ANY
// `sync_b = 1..=8` using L2-persistent `ld_evict_last_u4_sm120` (0 spills!).
// Grid: (512, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 3) void fused_mtp_fc_add_hc_sm120(
    const uint8_t* __restrict__ W_emb_u8,      // [2048, 1024] packed NVFP4
    const uint8_t* __restrict__ W_emb_sc,      // [2048, 128] FP8 E4M3 scales
    float emb_ts,
    const uint8_t* __restrict__ W_hid_u8,      // [2048, 1024] packed NVFP4
    const uint8_t* __restrict__ W_hid_sc,      // [2048, 128] FP8 E4M3 scales
    float hid_ts,
    const __half* __restrict__ emb_norm_fp16,  // [sync_b, 2048] f16
    const __half* __restrict__ hid_norm_fp16,  // [sync_b, 4, 2048] f16
    float* __restrict__ hc_out,                // [sync_b, 4, 2048] f32
    int sync_b
) {
    if (sync_b <= 0 || blockIdx.x >= 512) return;

    const int tid = threadIdx.x;  // 0..127
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31
    const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;

    __shared__ __align__(16) uint4 s_x[8][256]; // 32 KiB XOR-swizzled FP16 activations
    __shared__ float s_emb_val[4][8];           // 128 B: fc_embedding output per (warp_row, b)

    const int u0 = tid;
    const int u1 = tid + 128;
    const int sw0 = smem_x_swiz_u4_sm120(u0 >> 2, u0 & 3);
    const int sw1 = smem_x_swiz_u4_sm120(u1 >> 2, u1 & 3);

    pdl_wait_primary();

    // Load `W_emb[row]` and `W_hid[row]` ONCE into registers using L2::evict_last and tile `sync_b`
    // in chunks of 8 (no >8 clamp; unrolled acc[8] eliminates STACK 32 local-memory spill).
    const uint4* w_emb_row = reinterpret_cast<const uint4*>(W_emb_u8 + (size_t)row * 1024);
    const uint16_t* s_emb_row = reinterpret_cast<const uint16_t*>(W_emb_sc + (size_t)row * 128);
    const uint4 emb_r0 = ld_evict_last_u4_sm120(w_emb_row + lane);
    const uint4 emb_r1 = ld_evict_last_u4_sm120(w_emb_row + lane + 32);
    const uint16_t emb_s0 = s_emb_row[lane];
    const uint16_t emb_s1 = s_emb_row[lane + 32];

    const uint4* w_hid_row = reinterpret_cast<const uint4*>(W_hid_u8 + (size_t)row * 1024);
    const uint16_t* s_hid_row = reinterpret_cast<const uint16_t*>(W_hid_sc + (size_t)row * 128);
    const uint4 hid_r0 = ld_evict_last_u4_sm120(w_hid_row + lane);
    const uint4 hid_r1 = ld_evict_last_u4_sm120(w_hid_row + lane + 32);
    const uint16_t hid_s0 = s_hid_row[lane];
    const uint16_t hid_s1 = s_hid_row[lane + 32];

    for (int b_base = 0; b_base < sync_b; b_base += 8) {
        const int chunk_b = min(8, sync_b - b_base);
        for (int bi = 0; bi < chunk_b; ++bi) {
            const uint4* x_u4 = reinterpret_cast<const uint4*>(emb_norm_fp16 + (size_t)(b_base + bi) * 2048);
            s_x[bi][sw0] = x_u4[u0];
            s_x[bi][sw1] = x_u4[u1];
        }
        __syncthreads();

        {
            float acc[8];
            #pragma unroll
            for (int bi = 0; bi < 8; ++bi) acc[bi] = 0.0f;

            #pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                const uint4 raw = (h == 0) ? emb_r0 : emb_r1;
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                const float2 sc = fp8x2_to_f2((h == 0) ? emb_s0 : emb_s1);
                const int chunk = lane + (h << 5);
                const int idx0 = smem_x_swiz_u4_sm120(chunk, 0);
                const int idx1 = smem_x_swiz_u4_sm120(chunk, 1);
                const int idx2 = smem_x_swiz_u4_sm120(chunk, 2);
                const int idx3 = smem_x_swiz_u4_sm120(chunk, 3);
                {
                    const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                    const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                    const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                    const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                    const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                    const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                    const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                    const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                    #pragma unroll
                    for (int bi = 0; bi < 8; ++bi) {
                        if (bi < chunk_b) {
                            const uint4 xr0 = s_x[bi][idx0];
                            const uint4 xr1 = s_x[bi][idx1];
                            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                            __half2 a0 = __hmul2(w0, x0[0]);
                            a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                            a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                            a0 = __hfma2(w7, x1[3], a0);
                            const float2 f0 = __half22float2(a0);
                            acc[bi] = fmaf(f0.x + f0.y, sc.x, acc[bi]);
                        }
                    }
                }
                {
                    const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                    const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                    const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                    const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                    const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                    const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                    const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                    const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                    #pragma unroll
                    for (int bi = 0; bi < 8; ++bi) {
                        if (bi < chunk_b) {
                            const uint4 xr2 = s_x[bi][idx2];
                            const uint4 xr3 = s_x[bi][idx3];
                            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                            __half2 a1 = __hmul2(w0, x2[0]);
                            a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                            a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                            a1 = __hfma2(w7, x3[3], a1);
                            const float2 f1 = __half22float2(a1);
                            acc[bi] = fmaf(f1.x + f1.y, sc.y, acc[bi]);
                        }
                    }
                }
            }

            #pragma unroll
            for (int bi = 0; bi < 8; ++bi) {
                if (bi < chunk_b) {
                    const float v = warp_reduce_sum(acc[bi]) * emb_ts;
                    if (lane == 0) s_emb_val[warp_id][bi] = v;
                }
            }
        }
        __syncthreads();

        for (int b0 = 0; b0 < chunk_b; b0 += 2) {
            const int tile_b = min(2, chunk_b - b0);
            const int tile_streams = tile_b * 4; // 4 or 8 streams

            for (int si = 0; si < tile_streams; ++si) {
                const uint4* x_u4 = reinterpret_cast<const uint4*>(
                    hid_norm_fp16 + ((size_t)(b_base + b0) * 4 + (size_t)si) * 2048
                );
                s_x[si][sw0] = x_u4[u0];
                s_x[si][sw1] = x_u4[u1];
            }
            __syncthreads();

            float acc[8];
            #pragma unroll
            for (int si = 0; si < 8; ++si) acc[si] = 0.0f;

            #pragma unroll 1
            for (int h = 0; h < 2; ++h) {
                const uint4 raw = (h == 0) ? hid_r0 : hid_r1;
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                const float2 sc = fp8x2_to_f2((h == 0) ? hid_s0 : hid_s1);
                const int chunk = lane + (h << 5);
                const int idx0 = smem_x_swiz_u4_sm120(chunk, 0);
                const int idx1 = smem_x_swiz_u4_sm120(chunk, 1);
                const int idx2 = smem_x_swiz_u4_sm120(chunk, 2);
                const int idx3 = smem_x_swiz_u4_sm120(chunk, 3);
                {
                    const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                    const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                    const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                    const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                    const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                    const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                    const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                    const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                    #pragma unroll
                    for (int si = 0; si < 8; ++si) {
                        if (si < tile_streams) {
                            const uint4 xr0 = s_x[si][idx0];
                            const uint4 xr1 = s_x[si][idx1];
                            const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                            const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                            __half2 a0 = __hmul2(w0, x0[0]);
                            a0 = __hfma2(w1, x0[1], a0); a0 = __hfma2(w2, x0[2], a0); a0 = __hfma2(w3, x0[3], a0);
                            a0 = __hfma2(w4, x1[0], a0); a0 = __hfma2(w5, x1[1], a0); a0 = __hfma2(w6, x1[2], a0);
                            a0 = __hfma2(w7, x1[3], a0);
                            const float2 f0 = __half22float2(a0);
                            acc[si] = fmaf(f0.x + f0.y, sc.x, acc[si]);
                        }
                    }
                }
                {
                    const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                    const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                    const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                    const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                    const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                    const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                    const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                    const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                    #pragma unroll
                    for (int si = 0; si < 8; ++si) {
                        if (si < tile_streams) {
                            const uint4 xr2 = s_x[si][idx2];
                            const uint4 xr3 = s_x[si][idx3];
                            const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                            const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                            __half2 a1 = __hmul2(w0, x2[0]);
                            a1 = __hfma2(w1, x2[1], a1); a1 = __hfma2(w2, x2[2], a1); a1 = __hfma2(w3, x2[3], a1);
                            a1 = __hfma2(w4, x3[0], a1); a1 = __hfma2(w5, x3[1], a1); a1 = __hfma2(w6, x3[2], a1);
                            a1 = __hfma2(w7, x3[3], a1);
                            const float2 f1 = __half22float2(a1);
                            acc[si] = fmaf(f1.x + f1.y, sc.y, acc[si]);
                        }
                    }
                }
            }

            #pragma unroll
            for (int si = 0; si < 8; ++si) {
                if (si < tile_streams) {
                    const float h_val = warp_reduce_sum(acc[si]) * hid_ts;
                    if (lane == 0) {
                        const int local_b = b0 + (si >> 2);
                        const int b = b_base + local_b;
                        const int s = si & 3;
                        hc_out[(size_t)b * 8192 + (size_t)s * 2048 + (size_t)row] =
                            h_val + s_emb_val[warp_id][local_b];
                    }
                }
            }
            __syncthreads();
        }
    }

    pdl_launch_dependents();
}

// V10-P4: Low-SMEM, high-occupancy B=1 fused MTP `fc_embedding [2048, 2048]` + `fc_hidden [2048, 2048]`
// + broadcast add into `hc_out [1, 4, 2048]`:
//   - Hoists L2-persistent `W_emb` load ABOVE `pdl_wait_primary()`!
//   - Computes `fc_embedding` directly from L1-hot 4 KiB `emb_norm_fp16` (0 barriers!).
//   - Stages 4 hidden streams in ONLY 16 KiB SMEM (`s_x[4][256]`) instead of 32 KiB -> 6 blocks/SM,
//     <= 64 regs, 1 barrier total, 0 spills!
// Grid: (512, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void fused_mtp_fc_add_hc_b1_sm120(
    const uint8_t* __restrict__ W_emb_u8,      // [2048, 1024] packed NVFP4
    const uint8_t* __restrict__ W_emb_sc,      // [2048, 128] FP8 E4M3 scales
    float emb_ts,
    const uint8_t* __restrict__ W_hid_u8,      // [2048, 1024] packed NVFP4
    const uint8_t* __restrict__ W_hid_sc,      // [2048, 128] FP8 E4M3 scales
    float hid_ts,
    const __half* __restrict__ emb_norm_fp16,  // [1, 2048] f16
    const __half* __restrict__ hid_norm_fp16,  // [1, 4, 2048] f16
    float* __restrict__ hc_out,                // [1, 4, 2048] f32
    int sync_b
) {
    if (sync_b <= 0 || blockIdx.x >= 512) return;

    const int tid = threadIdx.x;  // 0..127
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31
    const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;

    __shared__ __align__(16) uint4 s_x[4][256]; // 16 KiB XOR-swizzled FP16 for 4 hidden streams

    // Hoist read-only L2-persistent W_emb[row] first half ABOVE pdl_wait_primary()!
    const uint4* w_emb_row = reinterpret_cast<const uint4*>(W_emb_u8 + (size_t)row * 1024);
    const uint16_t* s_emb_row = reinterpret_cast<const uint16_t*>(W_emb_sc + (size_t)row * 128);
    const uint4 emb_r0 = ld_evict_last_u4_sm120(w_emb_row + lane);
    const uint16_t emb_s0 = s_emb_row[lane];

    pdl_wait_primary();

    // Phase 1: Compute fc_embedding directly from L1-resident 4 KiB emb_norm_fp16 (0 barriers!).
    float emb_val;
    {
        const uint8_t* b0 = reinterpret_cast<const uint8_t*>(&emb_r0);
        const float2 sc0 = fp8x2_to_f2(emb_s0);
        const __half* xh0 = emb_norm_fp16 + (lane << 5);
        float emb_acc = fmaf(dot16_fp4_fp16x_h2_sm120(b0, xh0), sc0.x,
                             dot16_fp4_fp16x_h2_sm120(b0 + 8, xh0 + 16) * sc0.y);

        const uint4 emb_r1 = ld_evict_last_u4_sm120(w_emb_row + lane + 32);
        const uint16_t emb_s1 = s_emb_row[lane + 32];
        const uint8_t* b1 = reinterpret_cast<const uint8_t*>(&emb_r1);
        const float2 sc1 = fp8x2_to_f2(emb_s1);
        const __half* xh1 = emb_norm_fp16 + ((lane + 32) << 5);
        emb_acc = fmaf(dot16_fp4_fp16x_h2_sm120(b1, xh1), sc1.x,
                       fmaf(dot16_fp4_fp16x_h2_sm120(b1 + 8, xh1 + 16), sc1.y, emb_acc));
        emb_val = warp_reduce_sum(emb_acc) * emb_ts;
    }

    // Phase 2: Stage 4 hidden streams into 16 KiB SMEM & compute fc_hidden in ONE W_hid read!
    const int u0 = tid;
    const int u1 = tid + 128;
    const int sw0 = smem_x_swiz_u4_sm120(u0 >> 2, u0 & 3);
    const int sw1 = smem_x_swiz_u4_sm120(u1 >> 2, u1 & 3);
    #pragma unroll
    for (int si = 0; si < 4; ++si) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(hid_norm_fp16 + (size_t)si * 2048);
        s_x[si][sw0] = x_u4[u0];
        s_x[si][sw1] = x_u4[u1];
    }
    __syncthreads();

    const uint4* w_hid_row = reinterpret_cast<const uint4*>(W_hid_u8 + (size_t)row * 1024);
    const uint16_t* s_hid_row = reinterpret_cast<const uint16_t*>(W_hid_sc + (size_t)row * 128);
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    #pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        const int chunk = lane + (h << 5);
        const uint4 hid_r = ld_evict_last_u4_sm120(w_hid_row + chunk);
        const uint16_t hid_s = s_hid_row[chunk];
        gemv_nvfp4_fp16x_accum32_smem_constb<4, 4>(hid_r, hid_s, s_x, chunk, acc);
    }

    #pragma unroll
    for (int si = 0; si < 4; ++si) {
        const float h_val = warp_reduce_sum(acc[si]) * hid_ts;
        if (lane == 0) {
            hc_out[(size_t)si * 2048 + (size_t)row] = h_val + emb_val;
        }
    }

    pdl_launch_dependents();
}

// Grid: (510, 1, 1), Block: (256, 1, 1). LB(256, 3) keeps 3 CTAs/SM for full GDDR7 latency hiding.
extern "C" __global__ __launch_bounds__(256, 3) void gemv_nvfp4_lmhead_topk_fast_v19_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,     // [B, K]
    int N,                                 // vocab_size (e.g. 248320)
    int K,                                 // hidden_size (e.g. 2048)
    int B,                                 // 1..=8
    int top_k,                             // 1..=32
    float* __restrict__ partial_vals,      // [B, gridDim.x, top_k]
    int32_t* __restrict__ partial_ids      // [B, gridDim.x, top_k]
) {
    if (B <= 0 || B > 8 || N <= 0 || top_k <= 0 || blockDim.x != 256) return;

    const int tid = threadIdx.x;           // 0..255
    constexpr int num_warps = 8;           // Block = (256, 1, 1) only (a runtime count spills on sm_120a)
    const int warp_id = tid >> 5;          // 0..num_warps-1
    const int lane = tid & 31;             // 0..31
    const int eff_k = (top_k > 32) ? 32 : top_k;
    const float neg_inf = -__int_as_float(0x7f800000);

    __shared__ union {
        __align__(16) uint4 s_x[8][256];   // 32 KiB SMEM: 8 tokens x 2048 FP16
        struct {
            float v[8][8][32];             // 8 KiB SMEM: [token][warp] sorted Top-K values
            int32_t i[8][8][32];           // 8 KiB SMEM: [token][warp] sorted Top-K ids
        } m;
    } smem;
    __shared__ float s_cur_min[8][8];      // 256 B SMEM: warp-uniform Top-K threshold per token

    pdl_wait_primary();
    // Early PDL trigger (as in gemv_nvfp4_lmhead_topk_batched_sm120).
    pdl_launch_dependents();

    if (lane < 8) {
        s_cur_min[warp_id][lane] = neg_inf;
    }
    __syncwarp();

    // Stage X_fp16 ONCE per persistent block when K <= 2048 (covers Qwen4 HIDDEN_SIZE=2048!).
    if (K <= 2048) {
        const int tile_u4 = K >> 3;
        for (int bi = 0; bi < B; ++bi) {
            const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K);
            for (int u = tid; u < tile_u4; u += blockDim.x) {
                smem.s_x[bi][smem_x_swiz_u4_sm120(u >> 2, u & 3)] = x_u4[u];
            }
        }
        __syncthreads();
    }

    float tk_v0 = neg_inf, tk_v1 = neg_inf, tk_v2 = neg_inf, tk_v3 = neg_inf;
    float tk_v4 = neg_inf, tk_v5 = neg_inf, tk_v6 = neg_inf, tk_v7 = neg_inf;
    int32_t tk_i0 = 0x7fffffff, tk_i1 = 0x7fffffff, tk_i2 = 0x7fffffff, tk_i3 = 0x7fffffff;
    int32_t tk_i4 = 0x7fffffff, tk_i5 = 0x7fffffff, tk_i6 = 0x7fffffff, tk_i7 = 0x7fffffff;
    int fill_cnt = 0;

    const int k_vec = K >> 5;
    const bool aligned_32 = ((reinterpret_cast<uintptr_t>(W_u8) & 31u) == 0u) && (((K >> 1) & 31) == 0);

    for (int row = blockIdx.x * num_warps + warp_id; row < N; row += gridDim.x * num_warps) {
        const uint4* w_row = reinterpret_cast<const uint4*>(W_u8 + (size_t)row * (K >> 1));
        const uint16_t* s_row = reinterpret_cast<const uint16_t*>(W_scale + (size_t)row * (K >> 4));

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

        if (K <= 2048) {
            if (aligned_32) {
                const int k_vec2 = K >> 6;
                const uint32_t* s_row_u32 = reinterpret_cast<const uint32_t*>(s_row);
                for (int c2 = lane; c2 < k_vec2; c2 += 32) {
#ifdef QWEN4_WIDE_L2_SM120A
                    const uint4x2_sm120 raw2 = {
                        ld_l2_256b_u4_sm120(w_row + (c2 << 1)),
                        ld_l2_256b_u4_sm120(w_row + (c2 << 1) + 1)
                    };
                    const uint32_t sc_u32 = __ldg(s_row_u32 + c2);
#else
                    const uint4x2_sm120 raw2 = ld_cs_u8_v8_sm120(w_row + (c2 << 1));
                    const uint32_t sc_u32 = ld_cs_u32_sm120(s_row_u32 + c2);
#endif
                    #pragma unroll 1
                    for (int h = 0; h < 2; ++h) {
                        const uint4 raw = (h == 0) ? raw2.lo : raw2.hi;
                        const float2 sc = fp8x2_to_f2(
                            static_cast<uint16_t>((h == 0) ? (sc_u32 & 0xFFFFu) : (sc_u32 >> 16))
                        );
                        const int c = (c2 << 1) + h;
                        {
                            const int s0 = smem_x_swiz_u4_sm120(c, 0);
                            const int s1 = smem_x_swiz_u4_sm120(c, 1);
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.x));
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.x >> 8));
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.x >> 16));
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.x >> 24));
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.y));
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.y >> 8));
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.y >> 16));
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.y >> 24));
                            acc0 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[0], s0, s1, sc.x, acc0);
                            if (B > 1) acc1 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[1], s0, s1, sc.x, acc1);
                            if (B > 2) acc2 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[2], s0, s1, sc.x, acc2);
                            if (B > 3) acc3 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[3], s0, s1, sc.x, acc3);
                            if (B > 4) acc4 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[4], s0, s1, sc.x, acc4);
                            if (B > 5) acc5 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[5], s0, s1, sc.x, acc5);
                            if (B > 6) acc6 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[6], s0, s1, sc.x, acc6);
                            if (B > 7) acc7 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[7], s0, s1, sc.x, acc7);
                        }
                        {
                            const int s2 = smem_x_swiz_u4_sm120(c, 2);
                            const int s3 = smem_x_swiz_u4_sm120(c, 3);
                            const __half2 w0 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.z));
                            const __half2 w1 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.z >> 8));
                            const __half2 w2 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.z >> 16));
                            const __half2 w3 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.z >> 24));
                            const __half2 w4 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.w));
                            const __half2 w5 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.w >> 8));
                            const __half2 w6 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.w >> 16));
                            const __half2 w7 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(raw.w >> 24));
                            acc0 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[0], s2, s3, sc.y, acc0);
                            if (B > 1) acc1 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[1], s2, s3, sc.y, acc1);
                            if (B > 2) acc2 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[2], s2, s3, sc.y, acc2);
                            if (B > 3) acc3 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[3], s2, s3, sc.y, acc3);
                            if (B > 4) acc4 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[4], s2, s3, sc.y, acc4);
                            if (B > 5) acc5 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[5], s2, s3, sc.y, acc5);
                            if (B > 6) acc6 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[6], s2, s3, sc.y, acc6);
                            if (B > 7) acc7 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[7], s2, s3, sc.y, acc7);
                        }
                    }
                }
            } else {
                for (int c = lane; c < k_vec; c += 32) {
                    const uint4 raw = ld_cs_u4_sm120(w_row + c);
                    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + c));
                    const int s0 = smem_x_swiz_u4_sm120(c, 0);
                    const int s1 = smem_x_swiz_u4_sm120(c, 1);
                    const int s2 = smem_x_swiz_u4_sm120(c, 2);
                    const int s3 = smem_x_swiz_u4_sm120(c, 3);
                    {
                        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
                        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
                        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
                        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
                        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
                        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
                        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
                        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);
                        acc0 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[0], s0, s1, sc.x, acc0);
                        if (B > 1) acc1 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[1], s0, s1, sc.x, acc1);
                        if (B > 2) acc2 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[2], s0, s1, sc.x, acc2);
                        if (B > 3) acc3 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[3], s0, s1, sc.x, acc3);
                        if (B > 4) acc4 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[4], s0, s1, sc.x, acc4);
                        if (B > 5) acc5 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[5], s0, s1, sc.x, acc5);
                        if (B > 6) acc6 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[6], s0, s1, sc.x, acc6);
                        if (B > 7) acc7 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[7], s0, s1, sc.x, acc7);
                    }
                    {
                        const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
                        const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
                        const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
                        const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
                        const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
                        const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
                        const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
                        const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);
                        acc0 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[0], s2, s3, sc.y, acc0);
                        if (B > 1) acc1 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[1], s2, s3, sc.y, acc1);
                        if (B > 2) acc2 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[2], s2, s3, sc.y, acc2);
                        if (B > 3) acc3 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[3], s2, s3, sc.y, acc3);
                        if (B > 4) acc4 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[4], s2, s3, sc.y, acc4);
                        if (B > 5) acc5 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[5], s2, s3, sc.y, acc5);
                        if (B > 6) acc6 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[6], s2, s3, sc.y, acc6);
                        if (B > 7) acc7 = dot16_h2_smem_sm120(w0, w1, w2, w3, w4, w5, w6, w7, smem.s_x[7], s2, s3, sc.y, acc7);
                    }
                }
            }
        } else {
            for (int i = lane; i < k_vec; i += 32) {
                const uint4 raw = ld_cs_u4_sm120(w_row + i);
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
                const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(s_row + i));
                const int k_base = i << 5;
                {
                    const __half* xh = X_fp16 + k_base;
                    acc0 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc0));
                }
                if (B > 1) {
                    const __half* xh = X_fp16 + (size_t)K + k_base;
                    acc1 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc1));
                }
                if (B > 2) {
                    const __half* xh = X_fp16 + (size_t)2 * K + k_base;
                    acc2 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc2));
                }
                if (B > 3) {
                    const __half* xh = X_fp16 + (size_t)3 * K + k_base;
                    acc3 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc3));
                }
                if (B > 4) {
                    const __half* xh = X_fp16 + (size_t)4 * K + k_base;
                    acc4 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc4));
                }
                if (B > 5) {
                    const __half* xh = X_fp16 + (size_t)5 * K + k_base;
                    acc5 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc5));
                }
                if (B > 6) {
                    const __half* xh = X_fp16 + (size_t)6 * K + k_base;
                    acc6 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc6));
                }
                if (B > 7) {
                    const __half* xh = X_fp16 + (size_t)7 * K + k_base;
                    acc7 = fmaf(dot16_fp4_fp16x_h2_sm120(bytes, xh), sc.x,
                           fmaf(dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16), sc.y, acc7));
                }
            }
        }

        if (eff_k == 1) {
            const float val0 = warp_reduce_sum(acc0) * tensor_scale;
            if (lane == 0) argmax_update_sm120(tk_v0, tk_i0, val0, row);
            if (B > 1) {
                const float val1 = warp_reduce_sum(acc1) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v1, tk_i1, val1, row);
            }
            if (B > 2) {
                const float val2 = warp_reduce_sum(acc2) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v2, tk_i2, val2, row);
            }
            if (B > 3) {
                const float val3 = warp_reduce_sum(acc3) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v3, tk_i3, val3, row);
            }
            if (B > 4) {
                const float val4 = warp_reduce_sum(acc4) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v4, tk_i4, val4, row);
            }
            if (B > 5) {
                const float val5 = warp_reduce_sum(acc5) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v5, tk_i5, val5, row);
            }
            if (B > 6) {
                const float val6 = warp_reduce_sum(acc6) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v6, tk_i6, val6, row);
            }
            if (B > 7) {
                const float val7 = warp_reduce_sum(acc7) * tensor_scale;
                if (lane == 0) argmax_update_sm120(tk_v7, tk_i7, val7, row);
            }
        } else {
            auto insert_tok = [&](float acc_v, int bi, float& tk_v, int32_t& tk_i) {
                const float val = warp_reduce_sum_all_sm120(acc_v) * tensor_scale;
                float cm = s_cur_min[warp_id][bi];
                if (fill_cnt < eff_k || val > cm) {
                    int fc = fill_cnt;
                    warp_topk_insert_sm120(val, row, eff_k, lane, tk_v, tk_i, cm, fc);
                    if (lane == 0) s_cur_min[warp_id][bi] = cm;
                }
            };
            insert_tok(acc0, 0, tk_v0, tk_i0);
            if (B > 1) insert_tok(acc1, 1, tk_v1, tk_i1);
            if (B > 2) insert_tok(acc2, 2, tk_v2, tk_i2);
            if (B > 3) insert_tok(acc3, 3, tk_v3, tk_i3);
            if (B > 4) insert_tok(acc4, 4, tk_v4, tk_i4);
            if (B > 5) insert_tok(acc5, 5, tk_v5, tk_i5);
            if (B > 6) insert_tok(acc6, 6, tk_v6, tk_i6);
            if (B > 7) insert_tok(acc7, 7, tk_v7, tk_i7);
            __syncwarp();
            if (fill_cnt < eff_k) ++fill_cnt;
        }
    }

    // All warps are done with smem.s_x before the unioned smem.m stash overwrites it.
    __syncthreads();

    lmhead_stash_v19_sm120(tk_v0, tk_i0, eff_k, lane, smem.m.v[0][warp_id], smem.m.i[0][warp_id]);
    if (B > 1) lmhead_stash_v19_sm120(tk_v1, tk_i1, eff_k, lane, smem.m.v[1][warp_id], smem.m.i[1][warp_id]);
    if (B > 2) lmhead_stash_v19_sm120(tk_v2, tk_i2, eff_k, lane, smem.m.v[2][warp_id], smem.m.i[2][warp_id]);
    if (B > 3) lmhead_stash_v19_sm120(tk_v3, tk_i3, eff_k, lane, smem.m.v[3][warp_id], smem.m.i[3][warp_id]);
    if (B > 4) lmhead_stash_v19_sm120(tk_v4, tk_i4, eff_k, lane, smem.m.v[4][warp_id], smem.m.i[4][warp_id]);
    if (B > 5) lmhead_stash_v19_sm120(tk_v5, tk_i5, eff_k, lane, smem.m.v[5][warp_id], smem.m.i[5][warp_id]);
    if (B > 6) lmhead_stash_v19_sm120(tk_v6, tk_i6, eff_k, lane, smem.m.v[6][warp_id], smem.m.i[6][warp_id]);
    if (B > 7) lmhead_stash_v19_sm120(tk_v7, tk_i7, eff_k, lane, smem.m.v[7][warp_id], smem.m.i[7][warp_id]);
    __syncthreads();

    for (int b = warp_id; b < B; b += num_warps) {
        const size_t out_off = ((size_t)b * gridDim.x + blockIdx.x) * (size_t)top_k;
        lmhead_warp_merge_v19_sm120(
            smem.m.v[b], smem.m.i[b], eff_k, top_k, lane, num_warps,
            partial_vals + out_off, partial_ids + out_off
        );
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void gemv_nvfp4_shortlist_lmhead_topk_fast_v21_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,          // [B, K]
    const int32_t* __restrict__ shortlist_ids,  // [shortlist_len] global vocab ids
    int shortlist_len,
    int K,
    int B,                                      // 1..=8
    int top_k,                                  // 1..=32
    float* __restrict__ partial_vals,           // [B, gridDim.x, top_k]
    int32_t* __restrict__ partial_ids           // [B, gridDim.x, top_k]
) {
    if (B < 1 || B > 8 || shortlist_len <= 0 || top_k <= 0 || K <= 0 || K > 2048 || (K & 31) != 0 || blockDim.x != 256) return;

    const int tid = threadIdx.x;
    constexpr int num_warps = 8;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int eff_k = (top_k > 32) ? 32 : top_k;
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
    pdl_launch_dependents();

    if (lane < 8) s_cur_min[warp_id][lane] = neg_inf;
    const int tile_u4 = K >> 3;
    for (int bi = 0; bi < B; ++bi) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(X_fp16 + (size_t)bi * K);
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
            shortlist_chunk_v21_sm120(raw0, sc0, c, smem.s_x, B, acc);
            if (has2) shortlist_chunk_v21_sm120(raw1, sc1, c + 32, smem.s_x, B, acc);
        }

        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < B) {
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
        if (b < B) lmhead_stash_v19_sm120(tk_v[b], tk_i[b], eff_k, lane, smem.m.v[b][warp_id], smem.m.i[b][warp_id]);
    }
    __syncthreads();

    for (int b = warp_id; b < B; b += num_warps) {
        const size_t out_off = ((size_t)b * gridDim.x + blockIdx.x) * (size_t)top_k;
        lmhead_warp_merge_v19_sm120(
            smem.m.v[b], smem.m.i[b], eff_k, top_k, lane, num_warps,
            partial_vals + out_off, partial_ids + out_off
        );
    }
}

// ============================================================================
// V29-5: C-slot partial Top-32 reduce + T softmax / min_p / top_p filter + lossless stochastic
//        speculative verify, K <= 16, per-slot draft counts.
// ============================================================================
// lmhead_stoch_verify_multi_slot_v25_sm120 with K = k_drafts_per_slot + 1 in 1..=16 and
// n_c = clamp(slot_draft_lens[c], 0, K - 1) (K - 1 when slot_draft_lens is null): slot c filters
// only its rows 0..n_c, verifies drafts 0..n_c-1 and draws the bonus from row n_c, so padded
// rows n_c+1..K-1 are never read and can never emit a token. Philox substreams: accept u_j = j
// (0..14), residual sample j + 16 (16..30), bonus 31, pairwise disjoint for every K <= 16.
// Dirac drafts (draft_ids / draft_probs / draft_lens null, or len 1 with prob 1.0) take q(d) = 1.
// Writes out_accepted_ids[c * accept_stride_k + 0..adv-1] and out_num_accepted[c] = adv (1..=n_c + 1).
// Static SMEM: 4,520 B.
// Grid: (C, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void lmhead_topk_stoch_reduce_verify_multi_slot_v29_sm120(
    const float* __restrict__ partial_vals,      // [C * K, num_partials, partial_top_k]
    const int32_t* __restrict__ partial_ids,     // [C * K, num_partials, partial_top_k]
    int num_partials,                            // <= 1024 (32 for the V29 lm_head)
    int partial_top_k,
    const float* __restrict__ d_sample_f32,      // [C, 3]
    const uint32_t* __restrict__ d_rng_u32,      // [C, 4]
    const int32_t* __restrict__ draft_tokens,    // [C, draft_stride_k]
    const int32_t* __restrict__ draft_ids,       // [C, draft_stride_k, 32] (nullable -> point mass)
    const float* __restrict__ draft_probs,       // [C, draft_stride_k, 32] (nullable)
    const int32_t* __restrict__ draft_lens,      // [C, draft_stride_k]     (nullable)
    const int32_t* __restrict__ slot_draft_lens, // [C] (nullable -> K - 1)
    int32_t* __restrict__ out_accepted_ids,      // [C, accept_stride_k]
    int32_t* __restrict__ out_num_accepted,      // [C]
    int C,
    int K,
    int k_drafts_per_slot,
    int draft_stride_k,
    int accept_stride_k
) {
    const int c = blockIdx.x;
    const int k_drafts = k_drafts_per_slot;
    if (c >= C || c >= V25_MAX_SLOTS || K < 1 || K > V29_MAX_K || K != k_drafts + 1 ||
        num_partials <= 0 || num_partials > 1024 || partial_top_k <= 0 ||
        draft_stride_k < k_drafts || accept_stride_k < K) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const float neg_inf = -__int_as_float(0x7f800000);

    __shared__ int32_t s_t_ids[V29_MAX_K][32];
    __shared__ float s_t_probs[V29_MAX_K][32];
    __shared__ int s_t_lens[V29_MAX_K];
    __shared__ float s_top_v[32];
    __shared__ int32_t s_top_i[32];
    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int s_wt[8];
    __shared__ int s_win;
    __shared__ int s_valid_k;

    pdl_wait_primary();

    const int n_drafts = (slot_draft_lens != nullptr) ? min(max(slot_draft_lens[c], 0), k_drafts) : k_drafts;
    const float* smp = d_sample_f32 + (size_t)c * 3;
    const uint32_t* rng = d_rng_u32 + (size_t)c * 4;
    const float inv_temp = smp[0];
    const float top_p = smp[1];
    const float min_p = smp[2];
    const uint32_t seed_lo = rng[0];
    const uint32_t seed_hi = rng[1];
    const uint32_t rng_step = rng[2];
    const int k_req_raw = static_cast<int>(rng[3]);
    const int max_k = (partial_top_k > 32) ? 32 : partial_top_k;
    int k_eff = (k_req_raw <= 0) ? max_k : ((k_req_raw > max_k) ? max_k : k_req_raw);
    if (inv_temp <= 0.0f) {
        k_eff = 1;
    }
    const size_t batch_stride = (size_t)num_partials * (size_t)partial_top_k;
    const size_t slot_row0 = (size_t)c * K;
    const int32_t* d_tokens = draft_tokens + (size_t)c * draft_stride_k;
    const int32_t* d_ids = (draft_ids != nullptr) ? draft_ids + (size_t)c * draft_stride_k * 32 : nullptr;
    const float* d_probs = (draft_probs != nullptr) ? draft_probs + (size_t)c * draft_stride_k * 32 : nullptr;
    const int32_t* d_lens = (draft_lens != nullptr) ? draft_lens + (size_t)c * draft_stride_k : nullptr;
    int32_t* acc_out = out_accepted_ids + (size_t)c * accept_stride_k;

    for (int b = 0; b <= n_drafts; ++b) {
        const float* p_vals = partial_vals + (slot_row0 + b) * batch_stride;
        const int32_t* p_ids = partial_ids + (slot_row0 + b) * batch_stride;

        int cur0 = 0, cur1 = 0, cur2 = 0, cur3 = 0;
        float v0, v1, v2, v3;
        int32_t i0, i1, i2, i3;
        stoch_head_v13_sm120(p_vals, p_ids, tid, 0, num_partials, partial_top_k, v0, i0);
        stoch_head_v13_sm120(p_vals, p_ids, tid + 256, 0, num_partials, partial_top_k, v1, i1);
        stoch_head_v13_sm120(p_vals, p_ids, tid + 512, 0, num_partials, partial_top_k, v2, i2);
        stoch_head_v13_sm120(p_vals, p_ids, tid + 768, 0, num_partials, partial_top_k, v3, i3);
        if (tid == 0) s_valid_k = 0;
        __syncthreads();

        for (int r = 0; r < k_eff; ++r) {
            float bv = v0;
            int32_t bi = i0;
            int bq = 0;
            stoch_pick_v13_sm120(bv, bi, bq, v1, i1, 1);
            stoch_pick_v13_sm120(bv, bi, bq, v2, i2, 2);
            stoch_pick_v13_sm120(bv, bi, bq, v3, i3, 3);
            int bt = (tid << 2) | bq;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_down_sync(0xffffffffu, bi, off);
                const int ot = __shfl_down_sync(0xffffffffu, bt, off);
                if ((ov > bv) || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                    bt = ot;
                }
            }
            if (lane == 0) {
                s_wv[warp_id] = bv;
                s_wi[warp_id] = bi;
                s_wt[warp_id] = bt;
            }
            __syncthreads();
            if (tid < 32) {
                float wv = (tid < 8) ? s_wv[tid] : neg_inf;
                int32_t wi = (tid < 8) ? s_wi[tid] : 0x7fffffff;
                int wt = (tid < 8) ? s_wt[tid] : -1;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float ov = __shfl_down_sync(0xffffffffu, wv, off);
                    const int32_t oi = __shfl_down_sync(0xffffffffu, wi, off);
                    const int ot = __shfl_down_sync(0xffffffffu, wt, off);
                    if ((ov > wv) || (ov == wv && oi < wi)) {
                        wv = ov;
                        wi = oi;
                        wt = ot;
                    }
                }
                if (tid == 0) {
                    s_top_v[r] = wv;
                    s_top_i[r] = wi;
                    s_win = (wi != 0x7fffffff) ? wt : -1;
                    if (wi != 0x7fffffff) s_valid_k = r + 1;
                }
            }
            __syncthreads();
            const int win = s_win;
            if (win >= 0 && (win >> 2) == tid) {
                const int q = win & 3;
                if (q == 0) {
                    ++cur0;
                    stoch_head_v13_sm120(p_vals, p_ids, tid, cur0, num_partials, partial_top_k, v0, i0);
                } else if (q == 1) {
                    ++cur1;
                    stoch_head_v13_sm120(p_vals, p_ids, tid + 256, cur1, num_partials, partial_top_k, v1, i1);
                } else if (q == 2) {
                    ++cur2;
                    stoch_head_v13_sm120(p_vals, p_ids, tid + 512, cur2, num_partials, partial_top_k, v2, i2);
                } else {
                    ++cur3;
                    stoch_head_v13_sm120(p_vals, p_ids, tid + 768, cur3, num_partials, partial_top_k, v3, i3);
                }
            }
        }

        if (tid < 32) {
            const int valid_k = s_valid_k;
            const int32_t id_i = (tid < valid_k) ? s_top_i[tid] : -1;
            const float v_i = (tid < valid_k) ? s_top_v[tid] : neg_inf;
            int m;
            float p;
            if (inv_temp <= 0.0f || valid_k <= 1) {
                m = (valid_k > 0) ? 1 : 0;
                p = (tid < m) ? 1.0f : 0.0f;
            } else {
                const float v_max = s_top_v[0];
                p = (tid < valid_k) ? __expf((v_i - v_max) * inv_temp) : 0.0f;
                const float sum_p = warp_reduce_sum_all_sm120(p);
                p = (sum_p > 0.0f) ? (p / sum_p) : ((tid == 0) ? 1.0f : 0.0f);
                const float p1 = __shfl_sync(0xffffffffu, p, 0);
                if (min_p > 0.0f && tid > 0 && p < min_p * p1) {
                    p = 0.0f;
                }
                float cdf = p;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const float prev = __shfl_up_sync(0xffffffffu, cdf, off);
                    if (tid >= off) cdf += prev;
                }
                const float prev_cdf = cdf - p;
                const bool keep = (tid == 0) ||
                    (tid < valid_k && p > 0.0f && (top_p >= 1.0f || prev_cdf < top_p));
                if (!keep) p = 0.0f;
                m = __popc(__ballot_sync(0xffffffffu, keep));
                const float renorm_sum = warp_reduce_sum_all_sm120(p);
                p = (keep && renorm_sum > 0.0f) ? (p / renorm_sum) : 0.0f;
            }
            s_t_ids[b][tid] = (tid < m) ? id_i : -1;
            s_t_probs[b][tid] = (tid < m) ? p : 0.0f;
            if (tid == 0) s_t_lens[b] = m;
        }
        __syncthreads();
    }

    if (tid < 32) {
        const bool has_draft_dist = (d_ids != nullptr) && (d_probs != nullptr) && (d_lens != nullptr);
        if (inv_temp <= 0.0f) {
            if (lane == 0) {
                int accepted = 0;
                bool diverged = false;
                for (int j = 0; j < n_drafts; ++j) {
                    const int32_t tgt = s_t_ids[j][0];
                    acc_out[accepted++] = tgt;
                    if (d_tokens[j] != tgt) {
                        diverged = true;
                        break;
                    }
                }
                if (!diverged) {
                    acc_out[accepted++] = s_t_ids[n_drafts][0];
                }
                out_num_accepted[c] = accepted;
            }
        } else {
            bool rejected = false;
            for (int j = 0; j < n_drafts; ++j) {
                const int32_t d_tok = d_tokens[j];
                const int t_len = min(max(s_t_lens[j], 0), 32);
                const int32_t t_id = (lane < t_len) ? s_t_ids[j][lane] : -1;
                const float t_p = (lane < t_len) ? s_t_probs[j][lane] : 0.0f;
                const float p_t = warp_reduce_sum_all_sm120((lane < t_len && t_id == d_tok) ? t_p : 0.0f);

                int d_len = 1;
                float q_d = 1.0f;
                if (has_draft_dist) {
                    d_len = min(max(d_lens[j], 0), 32);
                    const int32_t d_id = (lane < d_len) ? d_ids[(size_t)j * 32 + lane] : -1;
                    const float d_p = (lane < d_len) ? d_probs[(size_t)j * 32 + lane] : 0.0f;
                    q_d = warp_reduce_sum_all_sm120((lane < d_len && d_id == d_tok) ? d_p : 0.0f);
                }

                const float u = philox_u01_sm120(seed_lo, seed_hi, rng_step, static_cast<uint32_t>(j));
                if (q_d > 0.0f && u * q_d < p_t) {
                    if (lane == 0) {
                        acc_out[j] = d_tok;
                    }
                } else {
                    float q_i = 0.0f;
                    if (lane < t_len) {
                        if (has_draft_dist) {
                            for (int d = 0; d < d_len; ++d) {
                                if (d_ids[(size_t)j * 32 + d] == t_id) {
                                    q_i = d_probs[(size_t)j * 32 + d];
                                    break;
                                }
                            }
                        } else if (t_id == d_tok) {
                            q_i = 1.0f;
                        }
                    }
                    const float r_i = (lane < t_len) ? fmaxf(0.0f, t_p - q_i) : 0.0f;
                    const float r_sum = warp_reduce_sum_all_sm120(r_i);
                    const float prob_i = (r_sum > 1e-12f) ? (r_i / r_sum) : t_p;
                    float cdf = prob_i;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const float prev = __shfl_up_sync(0xffffffffu, cdf, off);
                        if (lane >= off) cdf += prev;
                    }
                    const float u2 = philox_u01_sm120(seed_lo, seed_hi, rng_step, static_cast<uint32_t>(j + 16));
                    const uint32_t mask = __ballot_sync(0xffffffffu, lane < t_len && cdf > u2);
                    const int pick = (mask != 0u) ? (__ffs(mask) - 1) : max(t_len - 1, 0);
                    const int32_t corr = __shfl_sync(0xffffffffu, t_id, pick);
                    if (lane == 0) {
                        acc_out[j] = corr;
                        out_num_accepted[c] = j + 1;
                    }
                    rejected = true;
                    break;
                }
            }

            if (!rejected) {
                const int t_len = min(max(s_t_lens[n_drafts], 1), 32);
                const int32_t t_id = (lane < t_len) ? s_t_ids[n_drafts][lane] : -1;
                const float t_p = (lane < t_len) ? s_t_probs[n_drafts][lane] : 0.0f;
                float cdf = t_p;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const float prev = __shfl_up_sync(0xffffffffu, cdf, off);
                    if (lane >= off) cdf += prev;
                }
                const float u_bonus = philox_u01_sm120(seed_lo, seed_hi, rng_step, 31u);
                const uint32_t mask = __ballot_sync(0xffffffffu, lane < t_len && cdf > u_bonus);
                const int pick = (mask != 0u) ? (__ffs(mask) - 1) : (t_len - 1);
                const int32_t bonus = __shfl_sync(0xffffffffu, t_id, pick);
                if (lane == 0) {
                    acc_out[n_drafts] = bonus;
                    out_num_accepted[c] = n_drafts + 1;
                }
            }
        }
    }
    pdl_launch_dependents();
}

// ============================================================================
// V30-8: full-vocab NVFP4 lm_head Stage-1 Top-K, B = 1..=16.
// ============================================================================
// gemv_nvfp4_lmhead_topk_tc_b8_v18_sm120 (same ABI and partial layout [B, gridDim.x, top_k]) with
// two token slabs per decoded weight fragment: warp w keeps the register Top-K of rows w, w + 4
// (slab 0, exactly V18's) and w + 8, w + 12 (slab 1). Tiles are double-buffered in SMEM (one
// barrier per tile); each list is sorted (value desc, id asc) at the end.
// Static SMEM: 8,192 B.
// Grid: (510, 1, 1), Block: (128, 1, 1). N % 16 == 0, K % 64 == 0, top_k <= 32.
extern "C" __global__ __launch_bounds__(128, 4) void lmhead_nvfp4_topk_b16_v30_sm120(
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ W_scale,
    float tensor_scale,
    const __half* __restrict__ X_fp16,     // [B, K]
    int N,                                 // vocab_size (e.g. 248320)
    int K,                                 // hidden_size (e.g. 2048)
    int B,                                 // 1..=16
    int top_k,                             // 1..=32
    float* __restrict__ partial_vals,      // [B, gridDim.x, top_k]
    int32_t* __restrict__ partial_ids      // [B, gridDim.x, top_k]
) {
    if (B < 1 || B > V30_MAX_B || N <= 0 || top_k <= 0) return;
    __shared__ __align__(16) float s_red[2][2][4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int eff_k = (top_k > 32) ? 32 : top_k;
    const float neg_inf = -__int_as_float(0x7f800000);

    int tile = blockIdx.x;
    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(W_u8, W_scale, N, K, tile * 16, warp_id, lane);
    pdl_wait_primary();
    pdl_launch_dependents();

    float tk_v[4];
    float cm[4];
    int32_t tk_i[4];
    int fc[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        tk_v[q] = neg_inf;
        cm[q] = neg_inf;
        tk_i[q] = 0x7fffffff;
        fc[q] = 0;
    }
    int buf = 0;
    for (; tile * 16 < N; tile += gridDim.x) {
        float acc0[4];
        float acc1[4];
        nvfp4_tc_accum_b16_v30_sm120(st, X_fp16, K, K, B, warp_id, lane, acc0, acc1);
        const int next = tile + gridDim.x;
        if (next * 16 < N) st = nvfp4_tc_begin_v17_sm120(W_u8, W_scale, N, K, next * 16, warp_id, lane);
        tc_tile_stash2_v30_sm120(s_red[buf], acc0, acc1, tid);
        __syncthreads();
        const int r = lane & 15;
        const int row = tile * 16 + r;
        const bool valid = lane < 16 && row < N;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int b = warp_id + 4 * q;
            if (b < B) {
                const float val = tc_tile_at_v18_sm120(s_red[buf][q >> 1], r, b & 7) * tensor_scale;
                lmhead_tile_topk_v18_sm120(val, row, valid, eff_k, lane, tk_v[q], tk_i[q], cm[q], fc[q]);
            }
        }
        buf ^= 1;
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int b = warp_id + 4 * q;
        if (b < B) lmhead_write_topk_v18_sm120(tk_v[q], tk_i[q], eff_k, top_k, lane, b, partial_vals, partial_ids);
    }
}

// Grid: (nvb, ceil(B / 64), 1), Block: (128, 1, 1). nvb = num_v_blocks > 0 ? num_v_blocks : 32.
// Writes the V29 [B, nvb, 32] partials, sorted by value descending and ID ascending.
// Empty positions are (-inf, -1).
extern "C" __global__ __launch_bounds__(128, 2) void lmhead_nvfp4_w4a4_topk32_v30_sm120(
    const uint8_t* __restrict__ act_packed, // [B, 1024]
    const uint8_t* __restrict__ act_scales, // [B, 128]
    const float* __restrict__ act_gs,      // [B]
    const uint8_t* __restrict__ w_packed,  // [V, 1024]
    const uint8_t* __restrict__ w_scales,  // [V, 128]
    const float* __restrict__ w_ts,        // [1]
    float* __restrict__ out_vals,         // [B, nvb, 32]
    int32_t* __restrict__ out_ids,        // [B, nvb, 32]
    int B,
    int V,
    int num_v_blocks
) {
    constexpr int M_TILES = V30_LM_BM / 16;
    constexpr int WARP_ROWS = 16 / 4;
    constexpr int K_STAGES = 2048 / 128;
    __shared__ __align__(16) uint8_t s_a[V30_LM_BM][V26_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_w[V27_LM_BN][V26_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_sa[V30_LM_BM][8];
    __shared__ __align__(16) uint8_t s_sw[V27_LM_BN][8];
    __shared__ __align__(16) float s_tile[16][V27_LM_TILE_LD];
    __shared__ float s_rs[V30_LM_BM];
    // Wave 4.7F: Keep top-32 state in SMEM (16.5 KiB) instead of 64 live registers so nvcc drops
    // REG 230 -> <= 128 (2 CTAs/SM -> 1 single concurrent wave on 188 SMs!).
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
        const int row = row0 + tid;
        s_rs[tid] = (row < B) ? act_gs[row] * w_ts[0] : 0.0f;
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

    float acc[M_TILES][4][4] = {};
    const int total = n_tiles * K_STAGES;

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
        out_sw = (vt + tid < v_end)
            ? *reinterpret_cast<const uint2*>(w_scales + (size_t)(vt + tid) * 128 + kt * 8)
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
                        mma_nvfp4_m16n8k64_v26(
                            af0, af1, af2, af3, b0, b1, sfa, sb, acc[mt][nt]
                        );
                    }
                }
            }
        }
        // All warps must finish reading this stage before any prefetch can overwrite it.
        __syncthreads();

        if (it % K_STAGES == K_STAGES - 1) {
            const int vt0 = v_beg + (it / K_STAGES) * V27_LM_BN;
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
                            const int32_t vid = vt0 + col;
                            const float val = s_tile[lr][col];
                            warp_topk32_merge_chunk_v36(val, vid, vid < v_end, lane, rv, ri, rmin);
                        }
                        s_tk_v[row_l][lane] = rv;
                        s_tk_i[row_l][lane] = ri;
                        if (lane == 0) {
                            s_cur_min[row_l] = rmin;
                        }
                    }
                }
                // The next slab reuses the score buffer only after every warp consumes it.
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
