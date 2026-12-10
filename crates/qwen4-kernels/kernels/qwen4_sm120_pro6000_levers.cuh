// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Pcific Marketplaces Ltd

// ============================================================================
// Wave V11 (V35): NVIDIA RTX PRO 6000 Blackwell Server Edition Hardware Levers
//   1. qsa_indexer_score_topk_decode_local_v35_sm120:
//        Long-context (256K..1M) BF16 decode QSA indexer scorer guaranteeing the recent
//        `local_window_blocks` (e.g. 16 blocks = 64 recent tokens) via +INFINITY alongside
//        top-(512 - local_window_blocks) highest-scoring compressed 4:1 blocks.
//   2. engram_gather_dequant_dual_f32_fp16_v35_sm120 (Fusion 1):
//        Single-launch GPU-VRAM (or GB10 ATS) FP8 n-gram gather + dual F32/FP16 dequantization,
//        eliminating the standalone `f32_to_fp16_vec` launch + GDDR7 round-trip before Layer-1
//        PLE key_proj / value_proj.
//   3. vit_resize_norm_patchify_rgb_v35_sm120 (Fusion 2):
//        Fused Catmull-Rom bicubic GPU resize + `(px/255 - 0.5)/0.5` normalization + `tp=2`
//        temporal duplication + `(bh, bw, mh, mw)` merge-block transpose directly from VRAM
//        RGB (decoded by 4x hardware `libnvjpeg` engines) into `[num_patches, 1536]` ViT input.
// ============================================================================

// 1. Long-context QSA sparse decode scorer with guaranteed local window (`local_window_blocks`).
// Grid: (min(B, score_grid), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void qsa_indexer_score_topk_decode_local_v35_sm120(
    const __nv_bfloat16* __restrict__ idx_q,          // [B, 4, 128] bf16
    const __nv_bfloat16* __restrict__ pooled_k_cache, // [num_slots, max_blocks, 128] bf16
    const int32_t* __restrict__ positions,            // [B]
    const int32_t* __restrict__ row_slot,             // [B] (nullable -> slot 0)
    uint32_t* __restrict__ score_scratch,             // [gridDim.x, max_blocks] u32
    int32_t* __restrict__ selected_blocks,            // [B, 512]
    int32_t* __restrict__ num_selected,               // [B]
    int max_blocks,
    int local_window_blocks,                          // e.g. 16 (64 recent tokens guaranteed)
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
    // Pack ordered BF16 keys (uint16_t) into score_scratch: 2x smaller (L2-hot at 1M) and 2-pass top-k.
    uint16_t* keys = reinterpret_cast<uint16_t*>(score_scratch) + (size_t)blockIdx.x * (size_t)max_blocks;
    const int win_blks = max(1, min(local_window_blocks, V26_QSA_SEL));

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

        for (int i = tid; i < 512; i += 256) {
            s_q[i >> 7][i & 127] = __bfloat162float(idx_q[(size_t)qi * 512u + (size_t)i]);
        }
        __syncthreads();

        const __nv_bfloat16* pk = pooled_k_cache + (size_t)slot * (size_t)max_blocks * 128u;
        const float4 q0 = *reinterpret_cast<const float4*>(&s_q[0][lane << 2]);
        const float4 q1 = *reinterpret_cast<const float4*>(&s_q[1][lane << 2]);
        const float4 q2 = *reinterpret_cast<const float4*>(&s_q[2][lane << 2]);
        const float4 q3 = *reinterpret_cast<const float4*>(&s_q[3][lane << 2]);
        const int pinned_start = max(0, nb - win_blks);

        #pragma unroll 1
        for (int blk = warp; blk < nb; blk += 8) {
            if (blk >= pinned_start) {
                if (lane == 0) keys[blk] = 0x7f80u; // BF16 +INF: guaranteed recent local window
                continue;
            }
            const uint2 raw_kv = __ldg(reinterpret_cast<const uint2*>(pk + (size_t)blk * 128u) + lane);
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
                const float raw = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
                const float score = isfinite(raw) ? raw : 0.0f;
                keys[blk] = (uint16_t)(__float_as_uint(score) >> 16);
            }
        }
        __syncthreads();

        // 2-Pass uint16 Radix Top-512 Select with warp-aggregated histogram (__match_any_sync).
        uint32_t prefix = 0u;
        int remaining = V26_QSA_SEL;

        // Pass 1: high byte (bits 8..15)
        s_hist[tid] = 0u;
        __syncthreads();
        for (int base = 0; base < nb; base += 256) {
            const int blk = base + tid;
            const bool valid = (blk < nb);
            const uint32_t active = __ballot_sync(0xffffffffu, valid);
            if (valid) {
                const uint32_t digit = (uint32_t)(keys[blk] >> 8);
                const uint32_t peers = __match_any_sync(active, digit);
                if (lane == (__ffs(peers) - 1)) {
                    atomicAdd(&s_hist[digit], (uint32_t)__popc(peers));
                }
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
        const uint32_t hi_digit = (uint32_t)s_pick[0];
        remaining = s_pick[1];

        // Pass 2: low byte (bits 0..7) among keys matching hi_digit
        s_hist[tid] = 0u;
        __syncthreads();
        for (int base = 0; base < nb; base += 256) {
            const int blk = base + tid;
            const uint32_t k16 = (blk < nb) ? (uint32_t)keys[blk] : 0u;
            const bool match = (blk < nb) && ((k16 >> 8) == hi_digit);
            const uint32_t active = __ballot_sync(0xffffffffu, match);
            if (match) {
                const uint32_t digit = k16 & 255u;
                const uint32_t peers = __match_any_sync(active, digit);
                if (lane == (__ffs(peers) - 1)) {
                    atomicAdd(&s_hist[digit], (uint32_t)__popc(peers));
                }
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

        int run_eq = 0;
        int run_take = 0;
        #pragma unroll 1
        for (int base = 0; base < nb; base += 256) {
            const int blk = base + tid;
            const uint32_t key = (blk < nb) ? (uint32_t)keys[blk] : 0u;
            const bool gt = (blk < nb) && key > prefix;
            const bool eq = (blk < nb) && key == prefix;
            const uint32_t eq_m = __ballot_sync(0xffffffffu, eq);
            const uint32_t lane_lo = (1u << lane) - 1u;
            const int eq_in_w = __popc(eq_m & lane_lo);
            if (lane == 0) s_scan[0][warp] = __popc(eq_m);
            __syncthreads();
            int eq_before_w = 0;
            int eq_blk = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) eq_before_w += s_scan[0][w];
                eq_blk += s_scan[0][w];
            }
            const bool take = gt || (eq && (run_eq + eq_before_w + eq_in_w) < remaining);
            const uint32_t tk_m = __ballot_sync(0xffffffffu, take);
            const int tk_in_w = __popc(tk_m & lane_lo);
            if (lane == 0) s_scan[1][warp] = __popc(tk_m);
            __syncthreads();
            int tk_before_w = 0;
            int tk_blk = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) tk_before_w += s_scan[1][w];
                tk_blk += s_scan[1][w];
            }
            if (take) {
                const int out_pos = run_take + tk_before_w + tk_in_w;
                if (out_pos < V26_QSA_SEL) sel[out_pos] = blk;
            }
            run_eq += eq_blk;
            run_take += tk_blk;
        }
        if (tid == 0) num_selected[qi] = min(run_take, V26_QSA_SEL);
    }

    pdl_launch_dependents();
}

// 1b. Split-K QSA decode scorer (all 188 SMs score B <= 8 single-stream queries in one pass over
//     `pooled_k_cache`, cutting DRAM reads 8x and saturating all SMs instead of 8 CTAs).
// Grid: (min(max(1, (nb_max + 255) / 256), sm_count * 2), 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void qsa_decode_score_splitk_v35_sm120(
    const __nv_bfloat16* __restrict__ idx_q,          // [B, 4, 128] bf16 (B <= 8)
    const __nv_bfloat16* __restrict__ pooled_k_cache, // [max_blocks, 128] bf16 (slot 0)
    const int32_t* __restrict__ positions,            // [B]
    uint16_t* __restrict__ score_scratch_u16,         // [B, max_blocks] u16
    int max_blocks,
    int local_window_blocks,
    int B
) {
    __shared__ __align__(16) float s_q[8][4][128];
    __shared__ int32_t s_nb[8];
    __shared__ int32_t s_pinned[8];
    __shared__ int32_t s_nb_max;

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int b_clamped = max(0, min(B, 8));
    const int win_blks = max(1, min(local_window_blocks, V26_QSA_SEL));

    if (tid < b_clamped) {
        const int p = positions[tid];
        const int seq_len = max(1, min(p + 1, max_blocks * 4));
        const int nb = (seq_len > V26_QSA_DENSE_LEN) ? ((seq_len + 3) >> 2) : 0;
        s_nb[tid] = nb;
        s_pinned[tid] = max(0, nb - win_blks);
    }
    __syncthreads();
    if (tid == 0) {
        int m = 0;
        for (int qi = 0; qi < b_clamped; ++qi) {
            if (s_nb[qi] > m) m = s_nb[qi];
        }
        s_nb_max = m;
    }
    __syncthreads();

    const int nb_max = s_nb_max;
    if (nb_max > 0) {
        const int total_q = b_clamped * 512;
        for (int i = tid; i < total_q; i += 256) {
            const int qi = i >> 9;
            const int rem = i & 511;
            s_q[qi][rem >> 7][rem & 127] = __bfloat162float(idx_q[(size_t)i]);
        }
        __syncthreads();

        const int stride_blks = gridDim.x * 8;
        #pragma unroll 1
        for (int blk = blockIdx.x * 8 + warp; blk < nb_max; blk += stride_blks) {
            const uint2 raw_kv = __ldg(reinterpret_cast<const uint2*>(pooled_k_cache + (size_t)blk * 128u) + lane);
            const __nv_bfloat162* kv_b2 = reinterpret_cast<const __nv_bfloat162*>(&raw_kv);
            const float2 kv0 = __bfloat1622float2(kv_b2[0]);
            const float2 kv1 = __bfloat1622float2(kv_b2[1]);
            const float4 kv = make_float4(kv0.x, kv0.y, kv1.x, kv1.y);

            #pragma unroll 1
            for (int qi = 0; qi < b_clamped; ++qi) {
                const int nb_q = s_nb[qi];
                if (blk >= nb_q) continue;
                if (blk >= s_pinned[qi]) {
                    if (lane == 0) {
                        score_scratch_u16[(size_t)qi * (size_t)max_blocks + (size_t)blk] = 0x7f80u;
                    }
                    continue;
                }
                const float4 q0 = *reinterpret_cast<const float4*>(&s_q[qi][0][lane << 2]);
                const float4 q1 = *reinterpret_cast<const float4*>(&s_q[qi][1][lane << 2]);
                const float4 q2 = *reinterpret_cast<const float4*>(&s_q[qi][2][lane << 2]);
                const float4 q3 = *reinterpret_cast<const float4*>(&s_q[qi][3][lane << 2]);
                float d0 = q0.x * kv.x + q0.y * kv.y + q0.z * kv.z + q0.w * kv.w;
                float d1 = q1.x * kv.x + q1.y * kv.y + q1.z * kv.z + q1.w * kv.w;
                float d2 = q2.x * kv.x + q2.y * kv.y + q2.z * kv.z + q2.w * kv.w;
                float d3 = q3.x * kv.x + q3.y * kv.y + q3.z * kv.z + q3.w * kv.w;
                d0 = warp_reduce_sum_all_sm120(d0);
                d1 = warp_reduce_sum_all_sm120(d1);
                d2 = warp_reduce_sum_all_sm120(d2);
                d3 = warp_reduce_sum_all_sm120(d3);
                if (lane == 0) {
                    const float raw = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
                    const float score = isfinite(raw) ? raw : 0.0f;
                    score_scratch_u16[(size_t)qi * (size_t)max_blocks + (size_t)blk] =
                        (uint16_t)(__float_as_uint(score) >> 16);
                }
            }
        }
    }

    pdl_launch_dependents();
}

// 1c. Split-K QSA decode top-512 radix selector (reads L2-hot `[B, max_blocks] u16` keys emitted
//     by `qsa_decode_score_splitk_v35_sm120` with warp-aggregated histograms).
// Grid: (B, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void qsa_decode_topk_from_keys_v35_sm120(
    const int32_t* __restrict__ positions,            // [B]
    const uint16_t* __restrict__ score_scratch_u16,   // [B, max_blocks] u16
    int32_t* __restrict__ selected_blocks,            // [B, 512]
    int32_t* __restrict__ num_selected,               // [B]
    int max_blocks,
    int B
) {
    __shared__ uint32_t s_hist[256];
    __shared__ int32_t s_scan[2][8];
    __shared__ int32_t s_pick[2];

    pdl_wait_primary();

    const int qi = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (qi < B) {
        const int p = positions[qi];
        const int seq_len = max(1, min(p + 1, max_blocks * 4));
        const int nb = (seq_len + 3) >> 2;
        int32_t* sel = selected_blocks + (size_t)qi * V26_QSA_SEL;

        if (seq_len <= V26_QSA_DENSE_LEN) {
            for (int j = tid; j < V26_QSA_SEL; j += 256) sel[j] = (j < nb) ? j : -1;
            if (tid == 0) num_selected[qi] = nb;
        } else {
            const uint16_t* keys = score_scratch_u16 + (size_t)qi * (size_t)max_blocks;
            int remaining = V26_QSA_SEL;

            // Pass 1: high byte (bits 8..15)
            s_hist[tid] = 0u;
            __syncthreads();
            for (int base = 0; base < nb; base += 256) {
                const int blk = base + tid;
                const bool valid = (blk < nb);
                const uint32_t active = __ballot_sync(0xffffffffu, valid);
                if (valid) {
                    const uint32_t digit = (uint32_t)(keys[blk] >> 8);
                    const uint32_t peers = __match_any_sync(active, digit);
                    if (lane == (__ffs(peers) - 1)) {
                        atomicAdd(&s_hist[digit], (uint32_t)__popc(peers));
                    }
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
            const uint32_t hi_digit = (uint32_t)s_pick[0];
            remaining = s_pick[1];

            // Pass 2: low byte (bits 0..7) among keys matching hi_digit
            s_hist[tid] = 0u;
            __syncthreads();
            for (int base = 0; base < nb; base += 256) {
                const int blk = base + tid;
                const uint32_t k16 = (blk < nb) ? (uint32_t)keys[blk] : 0u;
                const bool match = (blk < nb) && ((k16 >> 8) == hi_digit);
                const uint32_t active = __ballot_sync(0xffffffffu, match);
                if (match) {
                    const uint32_t digit = k16 & 255u;
                    const uint32_t peers = __match_any_sync(active, digit);
                    if (lane == (__ffs(peers) - 1)) {
                        atomicAdd(&s_hist[digit], (uint32_t)__popc(peers));
                    }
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
            const uint32_t prefix = (hi_digit << 8) | (uint32_t)s_pick[0];
            remaining = s_pick[1];

            int run_eq = 0;
            int run_take = 0;
            #pragma unroll 1
            for (int base = 0; base < nb; base += 256) {
                const int blk = base + tid;
                const uint32_t key = (blk < nb) ? (uint32_t)keys[blk] : 0u;
                const bool gt = (blk < nb) && key > prefix;
                const bool eq = (blk < nb) && key == prefix;
                const uint32_t eq_m = __ballot_sync(0xffffffffu, eq);
                const uint32_t lane_lo = (1u << lane) - 1u;
                const int eq_in_w = __popc(eq_m & lane_lo);
                if (lane == 0) s_scan[0][warp] = __popc(eq_m);
                __syncthreads();
                int eq_before_w = 0;
                int eq_blk = 0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (w < warp) eq_before_w += s_scan[0][w];
                    eq_blk += s_scan[0][w];
                }
                const bool take = gt || (eq && (run_eq + eq_before_w + eq_in_w) < remaining);
                const uint32_t tk_m = __ballot_sync(0xffffffffu, take);
                const int tk_in_w = __popc(tk_m & lane_lo);
                if (lane == 0) s_scan[1][warp] = __popc(tk_m);
                __syncthreads();
                int tk_before_w = 0;
                int tk_blk = 0;
                #pragma unroll
                for (int w = 0; w < 8; ++w) {
                    if (w < warp) tk_before_w += s_scan[1][w];
                    tk_blk += s_scan[1][w];
                }
                if (take) {
                    const int out_pos = run_take + tk_before_w + tk_in_w;
                    if (out_pos < V26_QSA_SEL) sel[out_pos] = blk;
                }
                run_eq += eq_blk;
                run_take += tk_blk;
            }
            if (tid == 0) num_selected[qi] = min(run_take, V26_QSA_SEL);
        }
    }

    pdl_launch_dependents();
}

// 2. Fusion 1: GPU-VRAM (or GB10 ATS) FP8 Engram gather + dual F32/FP16 dequantization.
//    Emits both `dst_f32 [B, 2048]` and optional `dst_fp16 [B, 2048]` in one single launch,
//    eliminating standalone `f32_to_fp16_vec` before Layer-1 PLE key_proj / value_proj.
// Grid: (batch_size, 16, 1), Block: (32, 1, 1).
extern "C" __global__ void engram_gather_dequant_dual_f32_fp16_v35_sm120(
    const int32_t* __restrict__ token_ngrams,   // [batch_size, 3] normalized (tok_t, prev1, prev2)
    const uint64_t* __restrict__ shard_ptrs,    // [num_shards] GPU VRAM (or host ATS) base addresses
    const int64_t* __restrict__ layer_mults,    // [3]
    const int64_t* __restrict__ head_offsets,   // [16]
    const int64_t* __restrict__ head_vocabs,    // [16]
    float* __restrict__ dst_f32,                // [batch_size, 2048]
    __half* __restrict__ dst_fp16,              // [batch_size, 2048] (nullable)
    uint64_t rows_per_shard,
    uint64_t total_rows,
    float weight_scale,
    int batch_size
) {
    pdl_wait_primary();

    const int b = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    if (b < batch_size && h < 16 && lane < 32) {
        const int64_t tok_t = (int64_t)token_ngrams[(size_t)b * 3u + 0u];
        const int64_t prev1 = (int64_t)token_ngrams[(size_t)b * 3u + 1u];
        const int64_t prev2 = (int64_t)token_ngrams[(size_t)b * 3u + 2u];

        const int64_t bigram_mix = (tok_t * layer_mults[0]) ^ (prev1 * layer_mults[1]);
        const int64_t mix = (h < 8) ? bigram_mix : (bigram_mix ^ (prev2 * layer_mults[2]));

        const int64_t vocab = head_vocabs[h];
        int64_t rem = mix % vocab;
        if (rem < 0) rem += vocab;

        uint64_t global_row = (uint64_t)head_offsets[h] + (uint64_t)rem;
        if (global_row >= total_rows) {
            global_row = total_rows - 1;
        }

        const uint64_t shard_idx = global_row / rows_per_shard;
        const uint64_t row_in_shard = global_row % rows_per_shard;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(
            shard_ptrs[shard_idx] + row_in_shard * 128ull
        ) + lane * 4;

        uint32_t raw4;
        if ((((uintptr_t)src) & 3u) == 0u) {
            raw4 = *reinterpret_cast<const uint32_t*>(src);
        } else {
            raw4 = (uint32_t)src[0]
                 | ((uint32_t)src[1] << 8)
                 | ((uint32_t)src[2] << 16)
                 | ((uint32_t)src[3] << 24);
        }
        const float2 f0 = fp8x2_to_f2((uint16_t)(raw4 & 0xffffu));
        const float2 f1 = fp8x2_to_f2((uint16_t)(raw4 >> 16));
        const float v0 = f0.x * weight_scale;
        const float v1 = f0.y * weight_scale;
        const float v2 = f1.x * weight_scale;
        const float v3 = f1.y * weight_scale;

        const size_t base = ((size_t)b * 2048u) + ((size_t)h * 128u);
        float4* dst_v = reinterpret_cast<float4*>(dst_f32 + base);
        dst_v[lane] = make_float4(v0, v1, v2, v3);

        if (dst_fp16 != nullptr) {
            const __half2 h01 = __floats2half2_rn(v0, v1);
            const __half2 h23 = __floats2half2_rn(v2, v3);
            __half2* dst_h = reinterpret_cast<__half2*>(dst_fp16 + base);
            dst_h[lane * 2 + 0] = h01;
            dst_h[lane * 2 + 1] = h23;
        }
    }

    pdl_launch_dependents();
}


// 3. Fusion 2: GPU Catmull-Rom bicubic resize + `(px/255 - 0.5)/0.5` normalize + `tp=2` duplicate
//    + exact `(bh, bw, mh, mw)` merge-block patchify directly from VRAM RGB (e.g. `libnvjpeg`).
// Grid: (num_patches, 1, 1), Block: (256, 1, 1) (1 thread per spatial pixel in 16x16 patch).
__device__ __forceinline__ float catmull_rom_w_v35(float x) {
    const float a = fabsf(x);
    if (a < 1.0f) {
        return (1.5f * a - 2.5f) * a * a + 1.0f;
    } else if (a < 2.0f) {
        return ((-0.5f * a + 2.5f) * a - 4.0f) * a + 2.0f;
    }
    return 0.0f;
}

extern "C" __global__ __launch_bounds__(256, 4) void vit_resize_norm_patchify_rgb_v35_sm120(
    const uint8_t* __restrict__ src_rgb, // [src_h, src_w, 3] interleaved RGB in VRAM
    float* __restrict__ dst_patches,     // [num_patches, 1536] f32 in (bh, bw, mh, mw) order
    int src_h,
    int src_w,
    int dst_h,
    int dst_w
) {
    pdl_wait_primary();

    const int grid_h = dst_h >> 4;
    const int grid_w = dst_w >> 4;
    const int blocks_w = grid_w >> 1;
    const int num_patches = grid_h * grid_w;
    const int patch_idx = blockIdx.x;
    const int tid = threadIdx.x; // 0..255 -> (ph, pw) in 16x16 patch

    if (patch_idx < num_patches && src_h > 0 && src_w > 0 && dst_h > 0 && dst_w > 0) {
        const int block_id = patch_idx >> 2;
        const int local_m = patch_idx & 3;
        const int bh = block_id / blocks_w;
        const int bw = block_id - bh * blocks_w;
        const int mh = local_m >> 1;
        const int mw = local_m & 1;

        const int ph = tid >> 4;
        const int pw = tid & 15;
        const int dy = ((bh << 1) + mh) * 16 + ph;
        const int dx = ((bw << 1) + mw) * 16 + pw;

        float rgb[3] = {0.0f, 0.0f, 0.0f};
        if (src_h == dst_h && src_w == dst_w) {
            const size_t off = ((size_t)dy * (size_t)src_w + (size_t)dx) * 3u;
            rgb[0] = (float)src_rgb[off + 0u];
            rgb[1] = (float)src_rgb[off + 1u];
            rgb[2] = (float)src_rgb[off + 2u];
        } else {
            const float fy = ((float)dy + 0.5f) * ((float)src_h / (float)dst_h) - 0.5f;
            const float fx = ((float)dx + 0.5f) * ((float)src_w / (float)dst_w) - 0.5f;
            const int iy = (int)floorf(fy);
            const int ix = (int)floorf(fx);
            const float ty = fy - (float)iy;
            const float tx = fx - (float)ix;

            float wy[4];
            float wx[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                wy[k] = catmull_rom_w_v35(ty - (float)(k - 1));
                wx[k] = catmull_rom_w_v35(tx - (float)(k - 1));
            }
            float w_sum = 0.0f;
            #pragma unroll
            for (int ky = 0; ky < 4; ++ky) {
                const int sy = max(0, min(src_h - 1, iy + ky - 1));
                #pragma unroll
                for (int kx = 0; kx < 4; ++kx) {
                    const int sx = max(0, min(src_w - 1, ix + kx - 1));
                    const float w = wy[ky] * wx[kx];
                    const size_t off = ((size_t)sy * (size_t)src_w + (size_t)sx) * 3u;
                    rgb[0] = fmaf(w, (float)src_rgb[off + 0u], rgb[0]);
                    rgb[1] = fmaf(w, (float)src_rgb[off + 1u], rgb[1]);
                    rgb[2] = fmaf(w, (float)src_rgb[off + 2u], rgb[2]);
                    w_sum += w;
                }
            }
            const float inv_w = (fabsf(w_sum) > 1e-6f) ? (1.0f / w_sum) : 0.0f;
            #pragma unroll
            for (int c = 0; c < 3; ++c) {
                rgb[c] = fminf(255.0f, fmaxf(0.0f, rgb[c] * inv_w));
            }
        }

        const size_t patch_base = (size_t)patch_idx * 1536u;
        #pragma unroll
        for (int c = 0; c < 3; ++c) {
            const float norm = (rgb[c] * (1.0f / 255.0f) - 0.5f) * 2.0f;
            const size_t off0 = patch_base + (size_t)(c * 2) * 256u + (size_t)tid;
            const size_t off1 = off0 + 256u;
            dst_patches[off0] = norm;
            dst_patches[off1] = norm;
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// Wave V12 (Pass 2): FP8 E4M3 Compressed QSA Indexer + Tensor Core MMA Split-K
// Decode Scorer + 188-SM Parallel Split-K Top-512 + CUDA-Graph-Captured _devpos
// QSA Sparse Decode Attention (0 eager fallback at 16K..1M!).
// ============================================================================

__device__ __forceinline__ uint32_t fp8x2_to_bf16x2_u32_v35(uint16_t pair) {
    const float2 f = fp8x2_to_f2(pair);
    const __nv_bfloat162 b2 = __float22bfloat162_rn(f);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

// 4. FP8 E4M3 QSA Indexer 3D mRoPE Prep + Pool:
//    Writes `pooled_k_fp8 [num_slots, max_blocks, 128]` (u8, 2x less DRAM than BF16!) +
//    per-block F32 scale `pooled_k_scales [num_slots, max_blocks]`.
//    Grid: (B, 1, 1), Block: (128, 1, 1). CUDA-Graph compatible (reads device pos_t/pos_h/pos_w).
extern "C" __global__ __launch_bounds__(128, 8) void qsa_indexer_prep_pool_mrope3d_fp8_v35_sm120(
    const float* __restrict__ index_qk,          // [B, 640] f32
    const __nv_bfloat16* __restrict__ q_norm_w,  // [128] bf16
    const __nv_bfloat16* __restrict__ k_norm_w,  // [128] bf16
    const int32_t* __restrict__ pos_t,           // [B]
    const int32_t* __restrict__ pos_h,           // [B] (nullable)
    const int32_t* __restrict__ pos_w,           // [B] (nullable)
    const int32_t* __restrict__ row_slot,        // [B] (nullable)
    __nv_bfloat16* __restrict__ idx_q_out,       // [B, 4, 128] bf16
    __nv_bfloat16* __restrict__ raw_k_buf,       // [num_slots, max_tokens, 128] bf16
    uint8_t* __restrict__ pooled_k_fp8,          // [num_slots, ceil(max_tokens / 4), 128] fp8 e4m3
    float* __restrict__ pooled_k_scales,         // [num_slots, ceil(max_tokens / 4)] f32
    int max_tokens,
    float eps,
    int B
) {
    __shared__ float s_k[4][128];
    __shared__ int32_t s_src[4];
    __shared__ float s_amax[4];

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
            index_qk + (size_t)b * 640u + warp * 128u, q_norm_w, pt, ph, pw, eps, lane, x0, x1, x2, x3
        );
        __nv_bfloat16* q_dst = idx_q_out + ((size_t)b * 4u + warp) * 128u;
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
                index_qk + (size_t)bd * 640u + 512u, k_norm_w, pt_d, ph_d, pw_d, eps, lane, x0, x1, x2, x3
            );
            s_k[d][lane]      = x0;
            s_k[d][lane + 32] = x1;
            s_k[d][lane + 64] = x2;
            s_k[d][lane + 96] = x3;
        }
        if (lane == 0) s_src[d] = in_batch ? 1 : (in_block ? 0 : -1);
        __syncthreads();

        if (pt >= 0 && pt < max_tokens) {
            __nv_bfloat16* k_slot = raw_k_buf + (size_t)slot * (size_t)max_tokens * 128u;
            k_slot[(size_t)pt * 128u + tid] = __float2bfloat16_rn(s_k[0][tid]);
            const bool next_in_batch = (b + 1 < B) && pos_t[b + 1] == pt + 1 &&
                ((row_slot != nullptr) ? row_slot[b + 1] : 0) == slot;
            if ((pt & 3) == 3 || !next_in_batch) {
                float sum = 0.0f;
                #pragma unroll
                for (int dd = 3; dd >= 0; --dd) {
                    const int src = s_src[dd];
                    const float v = (src == 1) ? s_k[dd][tid]
                        : ((src == 0) ? __bfloat162float(k_slot[(size_t)(pt - dd) * 128u + tid]) : 0.0f);
                    sum += v;
                }
                const float mean_v = __fdiv_rn(sum, (float)((pt & 3) + 1));
                float wmax = fabsf(mean_v);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
                }
                if (lane == 0) s_amax[warp] = wmax;
                __syncthreads();
                const float bmax = fmaxf(fmaxf(s_amax[0], s_amax[1]), fmaxf(s_amax[2], s_amax[3]));
                const float scale = (bmax > 1e-6f) ? (bmax * (1.0f / 448.0f)) : 1.0f;
                const float inv_scale = (bmax > 1e-6f) ? (448.0f / bmax) : 1.0f;
                const size_t max_blocks = (size_t)((max_tokens + 3) >> 2);
                const size_t blk_idx = (size_t)slot * max_blocks + (size_t)(pt >> 2);
                pooled_k_fp8[blk_idx * 128u + tid] = f32_to_fp8_e4m3_sm120(mean_v * inv_scale);
                if (tid == 0) {
                    pooled_k_scales[blk_idx] = scale;
                }
            }
        }
    }

    pdl_launch_dependents();
}

// 5. Native Blackwell FP8 E4M3 x FP8 E4M3 `mma.m16n8k32` QSA Prefill Scorer + Warp-Aggregated
//    2-Pass Top-512 Radix Select:
//    - Quantizes the 16 query rows (4 heads x 128 dim) into FP8 E4M3 ONCE per tile and caches
//      each warp's entire head slice in 16 registers (`q_reg[4][4]`) — zero SMEM reads of Q inside
//      the block loop and zero software FP8->BF16 bit-unpacking!
//    - Streams 64 FP8 key blocks/tile (`uint4` register-overlapped prefetch, 0 bank conflicts)
//      through native Blackwell `mma_m16n8k32_e4m3_f32_v34` (2x TC rate, 2x fewer barriers).
//    Grid: (tc_grid, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 2) void qsa_indexer_score_topk_tc_fp8_v35_sm120(
    const __nv_bfloat16* __restrict__ idx_q,       // [B, 4, 128] bf16
    const uint8_t* __restrict__ pooled_k_fp8,      // [num_slots, max_blocks, 128] fp8 e4m3
    const float* __restrict__ pooled_k_scales,     // [num_slots, max_blocks] f32
    const int32_t* __restrict__ positions,         // [B]
    const int32_t* __restrict__ row_slot,          // [B] (nullable -> slot 0)
    uint16_t* __restrict__ score_scratch_u16,      // [gridDim.x, 16, score_stride] u16
    int32_t* __restrict__ selected_blocks,         // [B, 512]
    int32_t* __restrict__ num_selected,            // [B]
    int max_blocks,
    int score_stride,
    int B
) {
    // Phase A (scoring) uses qk (8 KB) + hscore (17.4 KB) = 25.4 KB; Phase B (top-512 select)
    // reuses that exact union for lo_hist + SMEM candidate buffer + 512-element bitonic sort!
    __shared__ __align__(16) union {
        struct {
            union {
                uint32_t q[4][16][32];
                uint32_t k[64][32];
            } qk;
            float hscore[4][16][68]; // +4 pad eliminates 8-way SMEM bank conflicts
        } score;
        struct {
            uint32_t lo_hist[256];
            int32_t sel[V26_QSA_SEL];
            int32_t eq_hi_blk[2048];
            uint8_t eq_hi_lo[2048];
        } select;
    } s_phase;
    __shared__ __align__(16) uint32_t s_hi_hist[16][256]; // 16 KB fused Pass-1 histogram (0 DRAM!)
    __shared__ __align__(16) float s_qsc[4][16];
    __shared__ __align__(16) float s_ksc[64];
    __shared__ int32_t s_nb[16];
    __shared__ int32_t s_slot[16];
    __shared__ int32_t s_is_sparse[16];
    __shared__ int32_t s_wcnt[2][4];
    __shared__ int32_t s_pick[2];
    __shared__ int32_t s_tile_meta[2];
    __shared__ int32_t s_gt_cnt;
    __shared__ int32_t s_eq_hi_cnt;
    __shared__ int32_t s_rem_eq;

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    uint16_t* cta_keys = score_scratch_u16 + (size_t)blockIdx.x * 16u * (size_t)score_stride;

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

        // Zero fused Pass-1 high-byte histograms for all 16 rows (4096 u32 / 128 threads = 32 stores).
        #pragma unroll
        for (int pass = 0; pass < 32; ++pass) {
            const int idx = pass * 128 + tid;
            s_hi_hist[idx >> 8][idx & 255] = 0u;
        }
        __syncthreads();

        if (tile_slot >= 0) {
            // Quantize idx_q[16, 4, 128] BF16 -> FP8 E4M3 ONCE per query tile (warp `h` owns head `h`).
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                uint32_t pk4 = 0u;
                float qsc = 0.0f;
                if (r < q_cnt && s_is_sparse[r]) {
                    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
                        idx_q + ((size_t)(q_base + r) * 4u + (size_t)warp) * 128u + (size_t)(lane << 2)
                    ));
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 f0 = __bfloat1622float2(b2[0]);
                    const float2 f1 = __bfloat1622float2(b2[1]);
                    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    qsc = (amax > 1e-6f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                    const float inv_qsc = (amax > 1e-6f) ? (448.0f / amax) : 1.0f;
                    pk4 = (uint32_t)f32_to_fp8_e4m3_sm120(f0.x * inv_qsc)
                        | ((uint32_t)f32_to_fp8_e4m3_sm120(f0.y * inv_qsc) << 8)
                        | ((uint32_t)f32_to_fp8_e4m3_sm120(f1.x * inv_qsc) << 16)
                        | ((uint32_t)f32_to_fp8_e4m3_sm120(f1.y * inv_qsc) << 24);
                }
                s_phase.score.qk.q[warp][r][lane] = pk4;
                if (lane == 0) {
                    s_qsc[warp][r] = qsc;
                }
            }
            __syncthreads();

            // Pin the entire head-slice Q[16, 128] FP8 into 16 registers per thread (zero SMEM Q reads).
            uint32_t q_reg[4][4];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int doff = (ks << 3) + t;
                q_reg[ks][0] = s_phase.score.qk.q[warp][g][doff];
                q_reg[ks][1] = s_phase.score.qk.q[warp][g + 8][doff];
                q_reg[ks][2] = s_phase.score.qk.q[warp][g][doff + 4];
                q_reg[ks][3] = s_phase.score.qk.q[warp][g + 8][doff + 4];
            }
            const float qsc_g0 = s_qsc[warp][g];
            const float qsc_g1 = s_qsc[warp][g + 8];
            __syncthreads();

            const uint8_t* pk = pooled_k_fp8 + (size_t)tile_slot * (size_t)max_blocks * 128u;
            const float* pksc = pooled_k_scales + (size_t)tile_slot * (size_t)max_blocks;
            const int sw_g = (g & 7) << 2;

            // Register-overlapped prefetch of the first 64-block FP8 tile (4 x uint4 / thread).
            uint4 p_k[4];
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int u = pass * 128 + tid;
                const int kr = u >> 3;
                const int c4 = u & 7;
                p_k[pass] = (kr < nb_max)
                    ? __ldg(reinterpret_cast<const uint4*>(pk + (size_t)kr * 128u) + c4)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            float p_ksc = (tid < 64 && tid < nb_max) ? __ldg(pksc + tid) : 0.0f;

            #pragma unroll 1
            for (int blk0 = 0; blk0 < nb_max; blk0 += 64) {
                #pragma unroll
                for (int pass = 0; pass < 4; ++pass) {
                    const int u = pass * 128 + tid;
                    const int kr = u >> 3;
                    const int c4 = u & 7;
                    const int sw_u32 = (c4 ^ (kr & 7)) << 2;
                    *reinterpret_cast<uint4*>(&s_phase.score.qk.k[kr][sw_u32]) = p_k[pass];
                }
                if (tid < 64) {
                    s_ksc[tid] = p_ksc;
                }
                __syncthreads();

                // Issue global prefetch for blk0 + 64 while Tensor Cores execute 32 FP8 m16n8k32 MMAs.
                const int next_blk0 = blk0 + 64;
                if (next_blk0 < nb_max) {
                    #pragma unroll
                    for (int pass = 0; pass < 4; ++pass) {
                        const int u = pass * 128 + tid;
                        const int kr = u >> 3;
                        const int c4 = u & 7;
                        const int blk = next_blk0 + kr;
                        p_k[pass] = (blk < nb_max)
                            ? __ldg(reinterpret_cast<const uint4*>(pk + (size_t)blk * 128u) + c4)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                    if (tid < 64) {
                        const int blk = next_blk0 + tid;
                        p_ksc = (blk < nb_max) ? __ldg(pksc + blk) : 0.0f;
                    }
                }

                float acc[8][4];
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
                    acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
                }
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int doff = (ks << 3) + t;
                    const int p0s = doff ^ sw_g;
                    const int p1s = (doff + 4) ^ sw_g;
                    const uint32_t a0 = q_reg[ks][0];
                    const uint32_t a1 = q_reg[ks][1];
                    const uint32_t a2 = q_reg[ks][2];
                    const uint32_t a3 = q_reg[ks][3];
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const int kr = (nt << 3) + g;
                        const uint32_t b0 = s_phase.score.qk.k[kr][p0s];
                        const uint32_t b1 = s_phase.score.qk.k[kr][p1s];
                        mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, b0, b1, acc[nt]);
                    }
                }
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int c = (nt << 3) + (t << 1);
                    s_phase.score.hscore[warp][g][c]         = fmaxf(acc[nt][0], 0.0f) * qsc_g0;
                    s_phase.score.hscore[warp][g][c + 1]     = fmaxf(acc[nt][1], 0.0f) * qsc_g0;
                    s_phase.score.hscore[warp][g + 8][c]     = fmaxf(acc[nt][2], 0.0f) * qsc_g1;
                    s_phase.score.hscore[warp][g + 8][c + 1] = fmaxf(acc[nt][3], 0.0f) * qsc_g1;
                }
                __syncthreads();

                #pragma unroll
                for (int pass = 0; pass < 8; ++pass) {
                    const int idx = pass * 128 + tid;
                    const int r = idx >> 6;
                    const int c = idx & 63;
                    if (r < q_cnt && s_is_sparse[r]) {
                        const int nb_r = s_nb[r];
                        const int blk = blk0 + c;
                        if (blk < nb_r) {
                            uint16_t key;
                            if (blk == nb_r - 1) {
                                key = 0x7f80u;
                            } else {
                                const float raw = (s_phase.score.hscore[0][r][c]
                                                 + s_phase.score.hscore[1][r][c]
                                                 + s_phase.score.hscore[2][r][c]
                                                 + s_phase.score.hscore[3][r][c])
                                                 * s_ksc[c];
                                const float sc = isfinite(raw) ? raw : 0.0f;
                                key = (uint16_t)(__float_as_uint(sc) >> 16);
                            }
                            cta_keys[(size_t)r * (size_t)score_stride + blk] = key;
                            atomicAdd(&s_hi_hist[r][key >> 8], 1u);
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            for (int r = 0; r < q_cnt; ++r) {
                if (!s_is_sparse[r]) continue;
                const int nb_r = s_nb[r];
                const uint8_t* pk = pooled_k_fp8 + (size_t)s_slot[r] * (size_t)max_blocks * 128u;
                const float* pksc = pooled_k_scales + (size_t)s_slot[r] * (size_t)max_blocks;
                const __nv_bfloat16* qrow = idx_q + (size_t)(q_base + r) * 512u;
                auto load_bf16x4 = [](const __nv_bfloat16* ptr) -> float4 {
                    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 f0 = __bfloat1622float2(b2[0]);
                    const float2 f1 = __bfloat1622float2(b2[1]);
                    return make_float4(f0.x, f0.y, f1.x, f1.y);
                };
                const float4 q0 = load_bf16x4(qrow + 0u   + (lane << 2));
                const float4 q1 = load_bf16x4(qrow + 128u + (lane << 2));
                const float4 q2 = load_bf16x4(qrow + 256u + (lane << 2));
                const float4 q3 = load_bf16x4(qrow + 384u + (lane << 2));
                for (int blk = warp; blk < nb_r; blk += 4) {
                    const uint32_t raw4 = __ldg(reinterpret_cast<const uint32_t*>(pk + (size_t)blk * 128u) + lane);
                    const float2 k0 = fp8x2_to_f2((uint16_t)(raw4 & 0xffffu));
                    const float2 k1 = fp8x2_to_f2((uint16_t)(raw4 >> 16));
                    float d0 = warp_reduce_sum_all_sm120(q0.x * k0.x + q0.y * k0.y + q0.z * k1.x + q0.w * k1.y);
                    float d1 = warp_reduce_sum_all_sm120(q1.x * k0.x + q1.y * k0.y + q1.z * k1.x + q1.w * k1.y);
                    float d2 = warp_reduce_sum_all_sm120(q2.x * k0.x + q2.y * k0.y + q2.z * k1.x + q2.w * k1.y);
                    float d3 = warp_reduce_sum_all_sm120(q3.x * k0.x + q3.y * k0.y + q3.z * k1.x + q3.w * k1.y);
                    if (lane == 0) {
                        uint16_t key;
                        if (blk == nb_r - 1) {
                            key = 0x7f80u;
                        } else {
                            const float raw = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f)
                                             + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * __ldg(pksc + blk);
                            const float sc = isfinite(raw) ? raw : 0.0f;
                            key = (uint16_t)(__float_as_uint(sc) >> 16);
                        }
                        cta_keys[(size_t)r * (size_t)score_stride + blk] = key;
                        atomicAdd(&s_hi_hist[r][key >> 8], 1u);
                    }
                }
                __syncthreads();
            }
        }

        // Single-Pass uint4 (8-key) Top-512 Select:
        // - Pass 1 was ALREADY fused into `s_hi_hist[r]` during scoring (0 DRAM reads!).
        // - One coalesced `uint4` scan reads `cta_keys` ONCE, collects all `hi > hi_digit` blocks
        //   plus `lo_hist` and up to 2048 `hi == hi_digit` candidates in SMEM, then bitonic-sorts
        //   the exact 512 winners in SMEM strictly ascending (halving total 1M QSA DRAM traffic!).
        #pragma unroll 1
        for (int r = 0; r < q_cnt; ++r) {
            if (!s_is_sparse[r]) continue;
            const int nb = s_nb[r];
            const uint16_t* keys = cta_keys + (size_t)r * (size_t)score_stride;
            int32_t* sel = selected_blocks + (size_t)(q_base + r) * V26_QSA_SEL;

            s_phase.select.lo_hist[tid] = 0u;
            s_phase.select.lo_hist[tid + 128] = 0u;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                s_phase.select.sel[p * 128 + tid] = 0x7fffffff;
            }
            if (tid == 0) {
                int cum = 0;
                int digit = 255;
                for (; digit > 0; --digit) {
                    const int c = (int)s_hi_hist[r][digit];
                    if (cum + c >= V26_QSA_SEL) break;
                    cum += c;
                }
                s_pick[0] = digit;
                s_pick[1] = V26_QSA_SEL - cum;
                s_gt_cnt = 0;
                s_eq_hi_cnt = 0;
            }
            __syncthreads();
            const uint32_t hi_digit = (uint32_t)s_pick[0];
            int remaining = s_pick[1];

            auto process_key = [&](int blk, uint32_t k16) {
                const uint32_t hi = k16 >> 8;
                if (hi > hi_digit) {
                    const int pos = atomicAdd(&s_gt_cnt, 1);
                    if (pos < V26_QSA_SEL) {
                        s_phase.select.sel[pos] = blk;
                    }
                } else if (hi == hi_digit) {
                    const uint32_t lo = k16 & 255u;
                    atomicAdd(&s_phase.select.lo_hist[lo], 1u);
                    const int epos = atomicAdd(&s_eq_hi_cnt, 1);
                    if (epos < 2048) {
                        s_phase.select.eq_hi_blk[epos] = blk;
                        s_phase.select.eq_hi_lo[epos] = (uint8_t)lo;
                    }
                }
            };

            const int vec_nb = nb >> 3;
            const uint4* keys_v4 = reinterpret_cast<const uint4*>(keys);
            #pragma unroll 1
            for (int v = tid; v < vec_nb; v += 128) {
                const uint4 w = __ldg(keys_v4 + v);
                const int b0 = v << 3;
                process_key(b0 + 0, w.x & 0xffffu);
                process_key(b0 + 1, w.x >> 16);
                process_key(b0 + 2, w.y & 0xffffu);
                process_key(b0 + 3, w.y >> 16);
                process_key(b0 + 4, w.z & 0xffffu);
                process_key(b0 + 5, w.z >> 16);
                process_key(b0 + 6, w.w & 0xffffu);
                process_key(b0 + 7, w.w >> 16);
            }
            const int tail_blk = (vec_nb << 3) + tid;
            if (tail_blk < nb) {
                process_key(tail_blk, (uint32_t)__ldg(keys + tail_blk));
            }
            __syncthreads();

            if (tid == 0) {
                int cum = 0;
                int digit = 255;
                for (; digit > 0; --digit) {
                    const int c = (int)s_phase.select.lo_hist[digit];
                    if (cum + c >= remaining) break;
                    cum += c;
                }
                s_pick[0] = digit;
                s_pick[1] = remaining - cum;
                s_rem_eq = remaining - cum;
            }
            __syncthreads();
            const uint32_t lo_digit = (uint32_t)s_pick[0];
            const uint32_t prefix = (hi_digit << 8) | lo_digit;
            remaining = s_pick[1];
            const int eq_hi_cnt = s_eq_hi_cnt;

            if (eq_hi_cnt <= 2048) {
                // Fast SMEM-only Pass 3 (0 DRAM reads!) + 512-element bitonic sort -> strictly ascending.
                for (int i = tid; i < eq_hi_cnt; i += 128) {
                    const uint32_t lo = (uint32_t)s_phase.select.eq_hi_lo[i];
                    if (lo > lo_digit) {
                        const int pos = atomicAdd(&s_gt_cnt, 1);
                        if (pos < V26_QSA_SEL) {
                            s_phase.select.sel[pos] = s_phase.select.eq_hi_blk[i];
                        }
                    } else if (lo == lo_digit) {
                        if (atomicSub(&s_rem_eq, 1) > 0) {
                            const int pos = atomicAdd(&s_gt_cnt, 1);
                            if (pos < V26_QSA_SEL) {
                                s_phase.select.sel[pos] = s_phase.select.eq_hi_blk[i];
                            }
                        }
                    }
                }
                __syncthreads();

                // 9-stage in-SMEM Bitonic Sort over V26_QSA_SEL (512) block indices -> ascending.
                #pragma unroll
                for (int size = 2; size <= V26_QSA_SEL; size <<= 1) {
                    #pragma unroll
                    for (int stride = size >> 1; stride > 0; stride >>= 1) {
                        #pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            const int idx = p * 128 + tid; // 0..255 pairs
                            const int low = idx & (stride - 1);
                            const int pos = ((idx - low) << 1) | low;
                            const int partner = pos + stride;
                            const bool asc = ((pos & size) == 0);
                            const int32_t a = s_phase.select.sel[pos];
                            const int32_t b = s_phase.select.sel[partner];
                            if ((a > b) == asc) {
                                s_phase.select.sel[pos] = b;
                                s_phase.select.sel[partner] = a;
                            }
                        }
                        __syncthreads();
                    }
                }
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int i = p * 128 + tid;
                    sel[i] = s_phase.select.sel[i];
                }
                if (tid == 0) {
                    num_selected[q_base + r] = V26_QSA_SEL;
                }
                __syncthreads();
                continue;
            }

            // Rare overflow fallback (> 2048 blocks share exact hi_digit): ascending DRAM Pass 3.
            int run_eq = 0;
            int run_take = 0;
            const uint32_t lane_lo = (1u << lane) - 1u;
            #pragma unroll 1
            for (int base = 0; base < nb; base += 128) {
                const int blk = base + tid;
                const uint32_t k16 = (blk < nb) ? (uint32_t)__ldg(keys + blk) : 0u;
                const bool gt = (blk < nb) && (k16 > prefix);
                const bool eq = (blk < nb) && (k16 == prefix);
                const uint32_t gt_m = __ballot_sync(0xffffffffu, gt);
                const uint32_t eq_m = __ballot_sync(0xffffffffu, eq);
                if (lane == 0) {
                    s_wcnt[0][warp] = __popc(eq_m);
                    s_wcnt[1][warp] = __popc(gt_m);
                }
                __syncthreads();
                int eq_before_w = 0, eq_tot = 0;
                int gt_before_w = 0, gt_tot = 0;
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    if (w < warp) {
                        eq_before_w += s_wcnt[0][w];
                        gt_before_w += s_wcnt[1][w];
                    }
                    eq_tot += s_wcnt[0][w];
                    gt_tot += s_wcnt[1][w];
                }
                const int eq_in_w = __popc(eq_m & lane_lo);
                const int gt_in_w = __popc(gt_m & lane_lo);
                const int eq_rank = run_eq + eq_before_w + eq_in_w;
                const bool take_eq = eq && (eq_rank < remaining);
                const bool take = gt || take_eq;
                if (take) {
                    const int eq_rem_here = max(0, remaining - run_eq);
                    const int eq_taken_before = min(eq_before_w + eq_in_w, eq_rem_here);
                    const int out_pos = run_take + gt_before_w + gt_in_w + eq_taken_before;
                    if (out_pos < V26_QSA_SEL) sel[out_pos] = blk;
                }
                const int eq_taken_blk = max(0, min(eq_tot, remaining - run_eq));
                run_eq += eq_tot;
                run_take += gt_tot + eq_taken_blk;
                __syncthreads();
            }
            if (tid == 0) num_selected[q_base + r] = V26_QSA_SEL;
            __syncthreads();
        }
    }

    pdl_launch_dependents();
}

// 6a. 188-SM Fixed-Grid Native Blackwell FP8 Tensor Core (`mma_m16n8k32_e4m3_f32_v34`) Split-K
//     Decode Scorer + Fused Pass-1 High-Byte Histogram:
//     - Quantizes `idx_q[B, 4, 128]` BF16 -> FP8 E4M3 ONCE per CTA into `s_q[2][16][32]` (4 KiB).
//     - Streams 64 FP8 `pooled_k_fp8` blocks per tile directly via `uint4` into `s_k[64][32]` (8 KiB)
//       with register-overlapped prefetch and ZERO software FP8->BF16 bit-unpacking!
//     - Executes native Blackwell FP8 `mma_m16n8k32_e4m3_f32_v34` (2x TC throughput, 2x fewer barriers),
//       scales per head, reduces 4 heads in registers (`__shfl_xor_sync` 4/8), writes u16 keys,
//       and fuses Pass-1 high-byte histogram directly into pre-zeroed `global_hi_hist[B, 256]`.
//     Grid: (sm_count * 2, 1, 1) fixed (100% CUDA-Graph compatible!), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void qsa_decode_score_splitk_tc_fp8_v35_sm120(
    const __nv_bfloat16* __restrict__ idx_q,   // [B, 4, 128] bf16 (B <= 8)
    const uint8_t* __restrict__ pooled_k_fp8,  // [max_blocks, 128] fp8 e4m3 (slot 0)
    const float* __restrict__ pooled_k_scales, // [max_blocks] f32 (slot 0)
    const int32_t* __restrict__ positions,     // [B] device positions
    uint16_t* __restrict__ score_scratch_u16,  // [B, max_blocks] u16
    uint32_t* __restrict__ global_hi_hist,     // [B, 256] u32 (zeroed by select_sort_v36)
    int max_blocks,
    int local_window_blocks,
    int B
) {
    // SMEM: s_q[2][16][32] (4 KiB) + s_k[64][32] (8 KiB) + s_hi_hist[8][256] (8 KiB) = ~20.5 KiB!
    __shared__ __align__(16) uint32_t s_q[2][16][32];
    __shared__ __align__(16) float s_qsc[2][16];
    __shared__ __align__(16) uint32_t s_k[64][32];
    __shared__ __align__(16) float s_ksc[64];
    __shared__ __align__(16) uint32_t s_hi_hist[8][256];
    __shared__ int32_t s_nb[8];
    __shared__ int32_t s_pinned[8];
    __shared__ int32_t s_nb_max;

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5; // 0..3 (each warp handles 16 K blocks = 2 x n=8 tiles!)
    const int lane = tid & 31;
    const int g = lane >> 2;   // 0..7
    const int t = lane & 3;    // 0..3
    const int b_clamped = max(0, min(B, 8));
    const int win_blks = max(1, min(local_window_blocks, V26_QSA_SEL));

    if (tid < b_clamped) {
        const int p = positions[tid];
        const int seq_len = max(1, min(p + 1, max_blocks * 4));
        const int nb = (seq_len > V26_QSA_DENSE_LEN) ? ((seq_len + 3) >> 2) : 0;
        s_nb[tid] = nb;
        s_pinned[tid] = max(0, nb - win_blks);
    }
    __syncthreads();
    if (tid == 0) {
        int m = 0;
        for (int qi = 0; qi < b_clamped; ++qi) {
            if (s_nb[qi] > m) m = s_nb[qi];
        }
        s_nb_max = m;
    }
    __syncthreads();

    const int nb_max = s_nb_max;
    if (nb_max > 0) {
        // Zero per-CTA high-byte histogram for active rows 0..b_clamped.
        for (int qi = 0; qi < b_clamped; ++qi) {
            s_hi_hist[qi][tid] = 0u;
            s_hi_hist[qi][tid + 128] = 0u;
        }
        // Quantize idx_q[qi, h, 128] BF16 -> FP8 E4M3 ONCE per CTA into XOR-swizzled s_q[mt][r][32].
        const int m_tiles = (b_clamped + 3) >> 2; // 1 or 2
        for (int mt = 0; mt < m_tiles; ++mt) {
            #pragma unroll
            for (int rp = 0; rp < 4; ++rp) {
                const int r = (rp << 2) + warp; // 0..15 = (qi_local * 4 + h)
                const int qi = (mt << 2) + (r >> 2);
                const int h = r & 3;
                uint32_t pk4 = 0u;
                float qsc = 0.0f;
                if (qi < b_clamped && s_nb[qi] > 0) {
                    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
                        idx_q + ((size_t)qi * 4u + (size_t)h) * 128u + (size_t)(lane << 2)
                    ));
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 f0 = __bfloat1622float2(b2[0]);
                    const float2 f1 = __bfloat1622float2(b2[1]);
                    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    qsc = (amax > 1e-6f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                    const float inv_qsc = (amax > 1e-6f) ? (448.0f / amax) : 1.0f;
                    pk4 = (uint32_t)f32_to_fp8_e4m3_sm120(f0.x * inv_qsc)
                        | ((uint32_t)f32_to_fp8_e4m3_sm120(f0.y * inv_qsc) << 8)
                        | ((uint32_t)f32_to_fp8_e4m3_sm120(f1.x * inv_qsc) << 16)
                        | ((uint32_t)f32_to_fp8_e4m3_sm120(f1.y * inv_qsc) << 24);
                }
                s_q[mt][r][lane ^ ((r & 7) << 2)] = pk4;
                if (lane == 0) {
                    s_qsc[mt][r] = qsc;
                }
            }
        }
        __syncthreads();

        const int sw_g = (g & 7) << 2;
        const int qi_lo_local = (g >> 2);      // 0 or 1
        const int qi_hi_local = 2 + (g >> 2);  // 2 or 3
        const bool is_head_leader = ((g & 3) == 0);
        const float qsc0_lo = s_qsc[0][g];
        const float qsc0_hi = s_qsc[0][g + 8];
        const float qsc1_lo = (m_tiles > 1) ? s_qsc[1][g] : 0.0f;
        const float qsc1_hi = (m_tiles > 1) ? s_qsc[1][g + 8] : 0.0f;

        const int first_blk0 = blockIdx.x * 64;
        if (first_blk0 < nb_max) {
            uint4 p_k[4];
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int u = pass * 128 + tid;
                const int kr = u >> 3;
                const int c4 = u & 7;
                const int blk = first_blk0 + kr;
                p_k[pass] = (blk < nb_max)
                    ? __ldg(reinterpret_cast<const uint4*>(pooled_k_fp8 + (size_t)blk * 128u) + c4)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            float p_ksc = (tid < 64 && first_blk0 + tid < nb_max)
                ? __ldg(pooled_k_scales + first_blk0 + tid)
                : 0.0f;

            #pragma unroll 1
            for (int blk0 = first_blk0; blk0 < nb_max; blk0 += gridDim.x * 64) {
                #pragma unroll
                for (int pass = 0; pass < 4; ++pass) {
                    const int u = pass * 128 + tid;
                    const int kr = u >> 3;
                    const int c4 = u & 7;
                    const int sw_u32 = (c4 ^ (kr & 7)) << 2;
                    *reinterpret_cast<uint4*>(&s_k[kr][sw_u32]) = p_k[pass];
                }
                if (tid < 64) {
                    s_ksc[tid] = p_ksc;
                }
                __syncthreads();

                const int next_blk0 = blk0 + gridDim.x * 64;
                if (next_blk0 < nb_max) {
                    #pragma unroll
                    for (int pass = 0; pass < 4; ++pass) {
                        const int u = pass * 128 + tid;
                        const int kr = u >> 3;
                        const int c4 = u & 7;
                        const int blk = next_blk0 + kr;
                        p_k[pass] = (blk < nb_max)
                            ? __ldg(reinterpret_cast<const uint4*>(pooled_k_fp8 + (size_t)blk * 128u) + c4)
                            : make_uint4(0u, 0u, 0u, 0u);
                    }
                    if (tid < 64) {
                        const int blk = next_blk0 + tid;
                        p_ksc = (blk < nb_max) ? __ldg(pooled_k_scales + blk) : 0.0f;
                    }
                }

                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int kr_base = (warp << 4) + (nt << 3);
                    const int blk_off0 = kr_base + (t << 1);
                    const int blk_off1 = blk_off0 + 1;
                    const int blk_c0 = blk0 + blk_off0;
                    const int blk_c1 = blk0 + blk_off1;
                    const float sc_c0 = s_ksc[blk_off0];
                    const float sc_c1 = s_ksc[blk_off1];

                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        if (mt >= m_tiles) break;
                        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        #pragma unroll
                        for (int ks = 0; ks < 4; ++ks) {
                            const int doff = (ks << 3) + t;
                            const int p0s = doff ^ sw_g;
                            const int p1s = (doff + 4) ^ sw_g;
                            const uint32_t a0 = s_q[mt][g][p0s];
                            const uint32_t a1 = s_q[mt][g + 8][p0s];
                            const uint32_t a2 = s_q[mt][g][p1s];
                            const uint32_t a3 = s_q[mt][g + 8][p1s];
                            const int kr = kr_base + g;
                            const uint32_t b0 = s_k[kr][p0s];
                            const uint32_t b1 = s_k[kr][p1s];
                            mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, b0, b1, acc);
                        }

                        const float q_lo = (mt == 0) ? qsc0_lo : qsc1_lo;
                        const float q_hi = (mt == 0) ? qsc0_hi : qsc1_hi;
                        float r0 = fmaxf(acc[0], 0.0f) * q_lo;
                        float r1 = fmaxf(acc[1], 0.0f) * q_lo;
                        float r2 = fmaxf(acc[2], 0.0f) * q_hi;
                        float r3 = fmaxf(acc[3], 0.0f) * q_hi;
                        r0 += __shfl_xor_sync(0xffffffffu, r0, 4);
                        r0 += __shfl_xor_sync(0xffffffffu, r0, 8);
                        r1 += __shfl_xor_sync(0xffffffffu, r1, 4);
                        r1 += __shfl_xor_sync(0xffffffffu, r1, 8);
                        r2 += __shfl_xor_sync(0xffffffffu, r2, 4);
                        r2 += __shfl_xor_sync(0xffffffffu, r2, 8);
                        r3 += __shfl_xor_sync(0xffffffffu, r3, 4);
                        r3 += __shfl_xor_sync(0xffffffffu, r3, 8);

                        if (is_head_leader) {
                            auto hist_add = [&](int qi, uint32_t hi_b, bool valid) __attribute__((always_inline)) {
                                const uint32_t m = __ballot_sync(0x000f000fu, valid);
                                if (valid) {
                                    const uint32_t tag = ((uint32_t)qi << 8) | hi_b;
                                    const uint32_t peers = __match_any_sync(m, tag);
                                    if (lane == (__ffs(peers) - 1)) {
                                        atomicAdd(&s_hi_hist[qi][hi_b], (uint32_t)__popc(peers));
                                    }
                                }
                            };
                            const int qi_lo = (mt << 2) + qi_lo_local;
                            const bool v_lo = (qi_lo < b_clamped);
                            const int nb_lo = v_lo ? s_nb[qi_lo] : 0;
                            const int pin_lo = v_lo ? s_pinned[qi_lo] : 0;
                            const bool v_lo0 = v_lo && (blk_c0 < nb_lo);
                            const bool v_lo1 = v_lo && (blk_c1 < nb_lo);
                            uint16_t key0 = 0u, key1 = 0u;
                            if (v_lo0) {
                                if (blk_c0 >= pin_lo) {
                                    key0 = 0x7f80u;
                                } else {
                                    const float v = r0 * sc_c0;
                                    const float sc = isfinite(v) ? v : 0.0f;
                                    key0 = (uint16_t)(__float_as_uint(sc) >> 16);
                                }
                                score_scratch_u16[(size_t)qi_lo * (size_t)max_blocks + blk_c0] = key0;
                            }
                            hist_add(qi_lo, key0 >> 8, v_lo0);
                            if (v_lo1) {
                                if (blk_c1 >= pin_lo) {
                                    key1 = 0x7f80u;
                                } else {
                                    const float v = r1 * sc_c1;
                                    const float sc = isfinite(v) ? v : 0.0f;
                                    key1 = (uint16_t)(__float_as_uint(sc) >> 16);
                                }
                                score_scratch_u16[(size_t)qi_lo * (size_t)max_blocks + blk_c1] = key1;
                            }
                            hist_add(qi_lo, key1 >> 8, v_lo1);

                            const int qi_hi = (mt << 2) + qi_hi_local;
                            const bool v_hi = (qi_hi < b_clamped);
                            const int nb_hi = v_hi ? s_nb[qi_hi] : 0;
                            const int pin_hi = v_hi ? s_pinned[qi_hi] : 0;
                            const bool v_hi0 = v_hi && (blk_c0 < nb_hi);
                            const bool v_hi1 = v_hi && (blk_c1 < nb_hi);
                            uint16_t key2 = 0u, key3 = 0u;
                            if (v_hi0) {
                                if (blk_c0 >= pin_hi) {
                                    key2 = 0x7f80u;
                                } else {
                                    const float v = r2 * sc_c0;
                                    const float sc = isfinite(v) ? v : 0.0f;
                                    key2 = (uint16_t)(__float_as_uint(sc) >> 16);
                                }
                                score_scratch_u16[(size_t)qi_hi * (size_t)max_blocks + blk_c0] = key2;
                            }
                            hist_add(qi_hi, key2 >> 8, v_hi0);
                            if (v_hi1) {
                                if (blk_c1 >= pin_hi) {
                                    key3 = 0x7f80u;
                                } else {
                                    const float v = r3 * sc_c1;
                                    const float sc = isfinite(v) ? v : 0.0f;
                                    key3 = (uint16_t)(__float_as_uint(sc) >> 16);
                                }
                                score_scratch_u16[(size_t)qi_hi * (size_t)max_blocks + blk_c1] = key3;
                            }
                            hist_add(qi_hi, key3 >> 8, v_hi1);
                        }
                    }
                }
                __syncthreads();
            }
        }

        // Flush per-CTA high-byte histograms into L2-hot global_hi_hist[qi][0..256].
        for (int qi = 0; qi < b_clamped; ++qi) {
            const uint32_t c0 = s_hi_hist[qi][tid];
            if (c0 > 0u) atomicAdd(&global_hi_hist[(size_t)qi * 256u + tid], c0);
            const uint32_t c1 = s_hi_hist[qi][tid + 128];
            if (c1 > 0u) atomicAdd(&global_hi_hist[(size_t)qi * 256u + tid + 128], c1);
        }
    }

    pdl_launch_dependents();
}

// 6b. Fused 1-Launch 188-SM Parallel QSA Decode Top-512 Radix Select + Ascending Bitonic Sort +
//     Self-Reset: replaces 5 serial launches (`reset`, `pick_hi`, `lo`, `pick_lo`, `scatter`) with
//     ONE 188-SM launch (`grid = (B, splits, 1)`):
//     - Every CTA scans its stripe of `score_scratch_u16[qi]` with vectorized `uint4` loads (8 keys/thread),
//       writes `hi > hi_digit` directly to `selected_blocks`, builds warp-aggregated `lo_hist`, and
//       caches `hi == hi_digit` candidates in L2-resident `eq_buf[qi][0..4096]`.
//     - The last arriving CTA per row (`atomicAdd(&meta[2], 1) == gridDim.y - 1`) finishes `lo` selection,
//       runs 9-stage in-SMEM ascending bitonic sort on all 512 block IDs (monotonic GDDR7 KV reads!),
//       writes sorted `selected_blocks`, and resets `global_hi_hist`, `global_lo_hist`, and `meta` to 0!
//     Grid: (B, splits, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void qsa_decode_topk_select_sort_v36_sm120(
    const int32_t* __restrict__ positions,          // [B]
    const uint16_t* __restrict__ score_scratch_u16, // [B, max_blocks] u16
    uint32_t* __restrict__ global_hi_hist,          // [B, 256] u32 (read & reset to 0!)
    uint32_t* __restrict__ global_lo_hist,          // [B, 256] u32 (accum & reset to 0!)
    int32_t* __restrict__ global_meta,              // [B, 4] i32: [0]=out_cnt,[1]=eq_cnt,[2]=done,[3]=tie
    uint32_t* __restrict__ eq_buf,                  // [B, 4096] u32: (blk << 8) | lo (128 KiB L2-hot)
    int32_t* __restrict__ selected_blocks,          // [B, 512] strictly sorted ascending
    int32_t* __restrict__ num_selected,             // [B]
    int max_blocks,
    int B
) {
    __shared__ uint32_t s_hi[256];
    __shared__ uint32_t s_lo_hist[256];
    __shared__ int32_t s_sel[V26_QSA_SEL];
    __shared__ int32_t s_hi_digit;
    __shared__ int32_t s_hi_rem;
    __shared__ int32_t s_lo_digit;
    __shared__ int32_t s_lo_rem;
    __shared__ int32_t s_out_cnt;
    __shared__ int32_t s_eq_tie_cnt;
    __shared__ int32_t s_is_last;

    pdl_wait_primary();

    const int qi = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    if (qi < B) {
        const int p = positions[qi];
        const int seq_len = max(1, min(p + 1, max_blocks * 4));
        const int nb = (seq_len + 3) >> 2;
        uint32_t* hi_row = global_hi_hist + (size_t)qi * 256u;
        uint32_t* lo_row = global_lo_hist + (size_t)qi * 256u;
        int32_t* meta = global_meta + (size_t)qi * 4u;
        uint32_t* eq_row = eq_buf + (size_t)qi * 4096u;
        int32_t* sel_out = selected_blocks + (size_t)qi * V26_QSA_SEL;

        if (seq_len <= V26_QSA_DENSE_LEN) {
            __threadfence();
            if (tid == 0) {
                s_is_last = (atomicAdd(&meta[2], 1) == (int)gridDim.y - 1) ? 1 : 0;
            }
            __syncthreads();
            if (s_is_last) {
                hi_row[tid] = 0u;
                lo_row[tid] = 0u;
                if (tid < 4) meta[tid] = 0;
                for (int j = tid; j < V26_QSA_SEL; j += 256) {
                    sel_out[j] = (j < nb) ? j : -1;
                }
                if (tid == 0) num_selected[qi] = nb;
            }
            pdl_launch_dependents();
            return;
        }

        s_hi[tid] = __ldg(hi_row + tid);
        s_lo_hist[tid] = 0u;
        __syncthreads();

        if (tid == 0) {
            int cum = 0;
            int digit = 255;
            for (; digit > 0; --digit) {
                const int c = (int)s_hi[digit];
                if (cum + c >= V26_QSA_SEL) break;
                cum += c;
            }
            s_hi_digit = digit;
            s_hi_rem = V26_QSA_SEL - cum;
        }
        __syncthreads();

        const int hi_digit = s_hi_digit;
        const bool use_eq_buf = (s_hi[hi_digit] <= 4096u);
        const uint16_t* keys = score_scratch_u16 + (size_t)qi * (size_t)max_blocks;
        const int nb_vec = nb >> 3;
        const bool aligned_u4 = ((reinterpret_cast<uintptr_t>(keys) & 15u) == 0u);

        auto process_key = [&](int blk, uint32_t k16, bool valid) __attribute__((always_inline)) {
            const int hi = (int)(k16 >> 8);
            const bool gt = valid && (hi > hi_digit);
            const uint32_t gt_mask = __ballot_sync(0xffffffffu, gt);
            if (gt) {
                const int leader = __ffs(gt_mask) - 1;
                int base = 0;
                if (lane == leader) {
                    base = atomicAdd(&meta[0], (int)__popc(gt_mask));
                }
                base = __shfl_sync(gt_mask, base, leader);
                const int pos = base + __popc(gt_mask & ((1u << lane) - 1u));
                if (pos < V26_QSA_SEL) sel_out[pos] = blk;
            }
            const bool match = valid && (hi == hi_digit);
            const uint32_t active = __ballot_sync(0xffffffffu, match);
            if (match) {
                const uint32_t lo = k16 & 255u;
                const uint32_t peers = __match_any_sync(active, lo);
                if (lane == (__ffs(peers) - 1)) {
                    atomicAdd(&s_lo_hist[lo], (uint32_t)__popc(peers));
                }
                if (use_eq_buf) {
                    const int leader = __ffs(active) - 1;
                    int eq_base = 0;
                    if (lane == leader) {
                        eq_base = atomicAdd(&meta[1], (int)__popc(active));
                    }
                    eq_base = __shfl_sync(active, eq_base, leader);
                    const int eq_idx = eq_base + __popc(active & ((1u << lane) - 1u));
                    if (eq_idx < 4096) {
                        eq_row[eq_idx] = ((uint32_t)blk << 8) | lo;
                    }
                }
            }
        };

        if (aligned_u4) {
            const uint4* keys_u4 = reinterpret_cast<const uint4*>(keys);
            const int vec_stride = (int)gridDim.y * 256;
            for (int base = blockIdx.y * 256; base < nb_vec; base += vec_stride) {
                const int v = base + tid;
                const bool ok = (v < nb_vec);
                const uint4 pack = ok ? __ldg(keys_u4 + v) : make_uint4(0u, 0u, 0u, 0u);
                const int b0 = v << 3;
                process_key(b0 + 0, pack.x & 0xffffu, ok);
                process_key(b0 + 1, pack.x >> 16, ok);
                process_key(b0 + 2, pack.y & 0xffffu, ok);
                process_key(b0 + 3, pack.y >> 16, ok);
                process_key(b0 + 4, pack.z & 0xffffu, ok);
                process_key(b0 + 5, pack.z >> 16, ok);
                process_key(b0 + 6, pack.w & 0xffffu, ok);
                process_key(b0 + 7, pack.w >> 16, ok);
            }
            if (blockIdx.y == 0) {
                const int tail0 = nb_vec << 3;
                if (tail0 < nb) {
                    const int blk = tail0 + tid;
                    const bool ok = (blk < nb);
                    process_key(blk, ok ? (uint32_t)__ldg(keys + blk) : 0u, ok);
                }
            }
        } else {
            const int stride = (int)gridDim.y * 256;
            for (int base = blockIdx.y * 256; base < nb; base += stride) {
                const int blk = base + tid;
                const bool ok = (blk < nb);
                process_key(blk, ok ? (uint32_t)__ldg(keys + blk) : 0u, ok);
            }
        }
        __syncthreads();

        const uint32_t c_lo = s_lo_hist[tid];
        if (c_lo > 0u) {
            atomicAdd(&lo_row[tid], c_lo);
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            s_is_last = (atomicAdd(&meta[2], 1) == (int)gridDim.y - 1) ? 1 : 0;
        }
        __syncthreads();

        if (s_is_last) {
            // Final CTA for row qi: read global lo_hist, reset all global state for next step,
            // complete Top-512 selection, bitonic-sort ascending in SMEM, and write sorted output!
            s_lo_hist[tid] = __ldcg(&lo_row[tid]);
            hi_row[tid] = 0u;
            lo_row[tid] = 0u;

            const int cur_out = min(__ldcg(&meta[0]), V26_QSA_SEL);
            const int eq_cnt = __ldcg(&meta[1]);
            s_sel[tid] = (tid < cur_out) ? __ldcg(&sel_out[tid]) : 0x7fffffff;
            s_sel[tid + 256] = (tid + 256 < cur_out) ? __ldcg(&sel_out[tid + 256]) : 0x7fffffff;
            __syncthreads();

            if (tid == 0) {
                const int hi_rem = s_hi_rem;
                int cum = 0;
                int digit = 255;
                for (; digit > 0; --digit) {
                    const int c = (int)s_lo_hist[digit];
                    if (cum + c >= hi_rem) break;
                    cum += c;
                }
                s_lo_digit = digit;
                s_lo_rem = hi_rem - cum;
                s_out_cnt = cur_out;
                s_eq_tie_cnt = 0;
                meta[0] = 0;
                meta[1] = 0;
                meta[2] = 0;
                meta[3] = 0;
            }
            __syncthreads();

            const uint32_t lo_digit = (uint32_t)s_lo_digit;
            const int lo_rem = s_lo_rem;
            if (use_eq_buf && eq_cnt <= 4096) {
                for (int i = tid; i < eq_cnt; i += 256) {
                    const uint32_t packed = __ldcg(&eq_row[i]);
                    const uint32_t lo = packed & 255u;
                    const int32_t blk = (int32_t)(packed >> 8);
                    if (lo > lo_digit) {
                        const int pos = atomicAdd(&s_out_cnt, 1);
                        if (pos < V26_QSA_SEL) s_sel[pos] = blk;
                    } else if (lo == lo_digit) {
                        if (atomicAdd(&s_eq_tie_cnt, 1) < lo_rem) {
                            const int pos = atomicAdd(&s_out_cnt, 1);
                            if (pos < V26_QSA_SEL) s_sel[pos] = blk;
                        }
                    }
                }
            } else {
                const uint32_t prefix = ((uint32_t)hi_digit << 8) | lo_digit;
                auto check_fb = [&](int blk, uint32_t k16) __attribute__((always_inline)) {
                    if ((int)(k16 >> 8) == hi_digit) {
                        if (k16 > prefix) {
                            const int pos = atomicAdd(&s_out_cnt, 1);
                            if (pos < V26_QSA_SEL) s_sel[pos] = blk;
                        } else if (k16 == prefix && *(volatile int32_t*)&s_eq_tie_cnt < lo_rem) {
                            if (atomicAdd(&s_eq_tie_cnt, 1) < lo_rem) {
                                const int pos = atomicAdd(&s_out_cnt, 1);
                                if (pos < V26_QSA_SEL) s_sel[pos] = blk;
                            }
                        }
                    }
                };
                if (aligned_u4) {
                    const uint4* keys_u4 = reinterpret_cast<const uint4*>(keys);
                    for (int v = tid; v < nb_vec; v += 256) {
                        if (*(volatile int32_t*)&s_out_cnt >= V26_QSA_SEL) break;
                        const uint4 pack = __ldg(keys_u4 + v);
                        const int b0 = v << 3;
                        check_fb(b0 + 0, pack.x & 0xffffu);
                        check_fb(b0 + 1, pack.x >> 16);
                        check_fb(b0 + 2, pack.y & 0xffffu);
                        check_fb(b0 + 3, pack.y >> 16);
                        check_fb(b0 + 4, pack.z & 0xffffu);
                        check_fb(b0 + 5, pack.z >> 16);
                        check_fb(b0 + 6, pack.w & 0xffffu);
                        check_fb(b0 + 7, pack.w >> 16);
                    }
                    const int tail0 = nb_vec << 3;
                    if (tail0 + tid < nb && *(volatile int32_t*)&s_out_cnt < V26_QSA_SEL) {
                        check_fb(tail0 + tid, (uint32_t)__ldg(keys + tail0 + tid));
                    }
                } else {
                    for (int blk = tid; blk < nb; blk += 256) {
                        if (*(volatile int32_t*)&s_out_cnt >= V26_QSA_SEL) break;
                        check_fb(blk, (uint32_t)__ldg(keys + blk));
                    }
                }
            }
            __syncthreads();

            const int filled = min(s_out_cnt, V26_QSA_SEL);
            for (int i = filled + tid; i < V26_QSA_SEL; i += 256) {
                s_sel[i] = 0x7fffffff;
            }
            __syncthreads();

            // 9-stage in-SMEM ascending bitonic sort of 512 selected block IDs.
            for (int size = 2; size <= V26_QSA_SEL; size <<= 1) {
                for (int stride = size >> 1; stride > 0; stride >>= 1) {
                    const int blk_idx = tid / stride;
                    const int off = tid - blk_idx * stride;
                    const int i = blk_idx * (stride << 1) + off;
                    const int j = i + stride;
                    const bool asc = ((i & size) == 0);
                    const int32_t vi = s_sel[i];
                    const int32_t vj = s_sel[j];
                    if ((vi > vj) == asc) {
                        s_sel[i] = vj;
                        s_sel[j] = vi;
                    }
                    __syncthreads();
                }
            }

            sel_out[tid] = s_sel[tid];
            sel_out[tid + 256] = s_sel[tid + 256];
            if (tid == 0) {
                num_selected[qi] = filled;
            }
        }
    }

    pdl_launch_dependents();
}

// 7. CUDA-Graph-Compatible `_devpos` Split-KV QSA Sparse Decode Attention (reads device
//    `d_seq_pos[0] + b`, splits 512 selected blocks across `num_splits` = 32 partitions so
//    `grid = (2, B, 32)` launches 64..512 CTAs across all 188 SMs, feeding directly into
//    `full_attn_splitkv_reduce_fp16_d256` with ZERO eager fallback!).
//    Grid: (2, B, num_splits), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void full_attn_qsa_sparse_decode_devpos_v35_sm120(
    const float* __restrict__ q_rot,             // [B, 16, 256] f32
    const float* __restrict__ gate_in,           // [B, 16, 256] f32
    const uint8_t* __restrict__ k_cache_fp8,     // [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,          // [max_seq, 2] f32
    const uint8_t* __restrict__ v_cache_fp8,     // [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,          // [max_seq, 2] f32
    const int32_t* __restrict__ selected_blocks, // [B, 512]
    const int32_t* __restrict__ num_selected,    // [B]
    float* __restrict__ out,                     // [B, 16, 256] f32 (used when num_splits == 1)
    __half* __restrict__ out_fp16,               // [B, 16, 256] fp16 (nullable, used when num_splits == 1)
    float* __restrict__ partial_out,             // [B, 16, num_splits, 256] f32
    float* __restrict__ partial_m,               // [B, 16, num_splits] f32
    float* __restrict__ partial_l,               // [B, 16, num_splits] f32
    const int32_t* __restrict__ d_seq_pos,       // [1] device start_pos
    int num_splits,
    int B
) {
    pdl_wait_primary();

    const int kvh = blockIdx.x;
    const int b = blockIdx.y;
    const int split = blockIdx.z;
    if (kvh < 2 && b < B && split < num_splits) {
        const int start_pos = d_seq_pos[0];
        const int ns = min(num_selected[b], V26_QSA_SEL);
        qsa_sparse_attn_core_v26(
            q_rot, gate_in, k_cache_fp8, k_scales, v_cache_fp8, v_scales,
            nullptr, 0, selected_blocks + (size_t)b * V26_QSA_SEL, ns, start_pos + b,
            (size_t)b, kvh, out, out_fp16, split, num_splits, partial_out, partial_m, partial_l
        );
    }

    pdl_launch_dependents();
}

// 8. 188-SM Small-N Blackwell Native NVFP4 W4A4 GEMM (`hc.down [256, 8192]`, `k_proj/v_proj [512, 2048]`):
//    Replaces 2-CTA / 4-CTA `cuBLASLt` launches at `B = 16..512` with `grid = (N / 8, ceil(B / 16), 1)`
//    (128..1024 CTAs across all 188 SMs!). Each CTA uses 4 independent warps splitting K in 128-elem
//    tiles with ZERO `__syncthreads()` inside the K-loop and reads `x_scales_128x4` directly.
//    Grid: (N / 8, ceil(B / 16), 1), Block: (128, 1, 1). Requires N % 8 == 0, K % 128 == 0.
// 8. 188-SM Small-N / Small-M Native NVFP4 W4A4 GEMM (`nvfp4_w4a4_small_n_v36_sm120`):
//    Eliminates 16..32-CTA `cuBLASLt 128x128` + `splitKreduce` under-fill at `B = 9..64`
//    (`N <= 4096`) and narrow `N <= 512` (`B = 9..512`, e.g., `hc.down`, `k_proj`, `v_proj`).
//    Uses 8 warps (256 threads) splitting `K` 8 ways (`kt += 8`) to halve serial K-iterations on
//    `hc.down` (`K = 8192`: 8 iters vs 16!). When `gridDim.y == 1` (`N > 512, B <= 64`), each CTA
//    processes all `m_tiles = ceil(B / 16)` (`<= 4`, `BM <= 64`) reusing each `W` tile in registers.
//    Grid: (N / 8, grid_y, 1), Block: (256, 1, 1). Requires N % 8 == 0, K % 128 == 0.
extern "C" __global__ __launch_bounds__(256, 3) void nvfp4_w4a4_small_n_v36_sm120(
    const uint8_t* __restrict__ w_u8,            // [N, K/2] packed E2M1
    const uint8_t* __restrict__ w_sc,            // [N, K/16] row-major UE4M3
    const uint8_t* __restrict__ x_packed,        // [B_pad, K/2] packed E2M1
    const uint8_t* __restrict__ x_scales_128x4,  // cuBLASLt 128x4 swizzled UE4M3
    float* __restrict__ y_f32,                   // [B, N] FP32
    float alpha,                                 // w_ts * act_ts
    int N,
    int K,
    int B
) {
    __shared__ __align__(128) uint8_t s_a[8][16][64];
    __shared__ __align__(128) uint8_t s_w[8][8][64];
    __shared__ __align__(16) uint8_t s_asc[8][16][8];
    __shared__ __align__(16) uint8_t s_wsc[8][8][8];
    __shared__ __align__(16) float s_red[8][32][4];

    pdl_wait_primary();

    const int n0 = (int)blockIdx.x << 3;
    const int m0 = (int)blockIdx.y << 4;
    if (n0 >= N || m0 >= B) {
        pdl_launch_dependents();
        return;
    }

    const int m_tiles = (gridDim.y == 1u) ? min(4, (B + 15) >> 4) : 1;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c = t << 4;

    const int k_bytes = K >> 1;
    const int k_sc = K >> 4;
    const int k_tiles_64 = K >> 6;
    const int num_k128 = K >> 7;
    const int gn_w = n0 + g;
    const int gn_sc = n0 + lane;

    float acc[4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    #pragma unroll 1
    for (int kt = warp; kt < num_k128; kt += 8) {
        const size_t kb = (size_t)(kt << 6);
        const size_t ks_off = (size_t)(kt << 3);
        const size_t tk0 = (size_t)(kt << 1);

        {
            const uint4* wp = reinterpret_cast<const uint4*>(w_u8 + (size_t)gn_w * (size_t)k_bytes + kb + (size_t)c);
#ifdef QWEN4_WIDE_L2_SM120A
            const uint4 wv = (gn_w < N) ? ld_l2_256b_u4_sm120(wp) : make_uint4(0u, 0u, 0u, 0u);
#else
            const uint4 wv = (gn_w < N) ? __ldg(wp) : make_uint4(0u, 0u, 0u, 0u);
#endif
            *reinterpret_cast<uint4*>(&s_w[warp][g][v26_swz64(g, c)]) = wv;
        }
        if (lane < 8) {
            *reinterpret_cast<uint2*>(&s_wsc[warp][lane][0]) = (gn_sc < N)
                ? *reinterpret_cast<const uint2*>(w_sc + (size_t)gn_sc * (size_t)k_sc + ks_off)
                : make_uint2(0u, 0u);
        }
        __syncwarp();

        uint32_t b0_reg[2], b1_reg[2], sfb_reg[2];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int bo = (ks << 5) + (t << 2);
            const int so = ks << 2;
            b0_reg[ks] = lds_b32_v26(&s_w[warp][g][v26_swz64(g, bo)]);
            b1_reg[ks] = lds_b32_v26(&s_w[warp][g][v26_swz64(g, bo + 16)]);
            sfb_reg[ks] = *reinterpret_cast<const uint32_t*>(&s_wsc[warp][g][so]);
        }

        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt >= m_tiles) break;
            const int m_base = m0 + (mt << 4);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int r = (p << 3) + g;
                const int gr = m_base + r;
                *reinterpret_cast<uint4*>(&s_a[warp][r][v26_swz64(r, c)]) = (gr < B)
                    ? *reinterpret_cast<const uint4*>(x_packed + (size_t)gr * (size_t)k_bytes + kb + (size_t)c)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            if (lane < 16) {
                const int gr_sc = m_base + lane;
                uint32_t sc0 = 0u, sc1 = 0u;
                if (gr_sc < B) {
                    const size_t xsc_row_base = ((size_t)(gr_sc >> 7) * (size_t)k_tiles_64) * 512u
                        + (size_t)(gr_sc & 31) * 16u
                        + (size_t)((gr_sc & 127) >> 5) * 4u;
                    sc0 = *reinterpret_cast<const uint32_t*>(x_scales_128x4 + xsc_row_base + tk0 * 512u);
                    sc1 = *reinterpret_cast<const uint32_t*>(x_scales_128x4 + xsc_row_base + (tk0 + 1u) * 512u);
                }
                *reinterpret_cast<uint32_t*>(&s_asc[warp][lane][0]) = sc0;
                *reinterpret_cast<uint32_t*>(&s_asc[warp][lane][4]) = sc1;
            }
            __syncwarp();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int bo = (ks << 5) + (t << 2);
                const int so = ks << 2;
                const uint32_t af0 = lds_b32_v26(&s_a[warp][g][v26_swz64(g, bo)]);
                const uint32_t af1 = lds_b32_v26(&s_a[warp][g + 8][v26_swz64(g + 8, bo)]);
                const uint32_t af2 = lds_b32_v26(&s_a[warp][g][v26_swz64(g, bo + 16)]);
                const uint32_t af3 = lds_b32_v26(&s_a[warp][g + 8][v26_swz64(g + 8, bo + 16)]);
                const uint32_t sfa = *reinterpret_cast<const uint32_t*>(&s_asc[warp][g + ((t & 1) << 3)][so]);
                mma_nvfp4_m16n8k64_v26(af0, af1, af2, af3, b0_reg[ks], b1_reg[ks], sfa, sfb_reg[ks], acc[mt]);
            }
            __syncwarp();
        }
    }

    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (mt >= m_tiles) break;
        s_red[warp][lane][0] = acc[mt][0];
        s_red[warp][lane][1] = acc[mt][1];
        s_red[warp][lane][2] = acc[mt][2];
        s_red[warp][lane][3] = acc[mt][3];
        __syncthreads();

        if (warp == 0) {
            const float d0 = ((s_red[0][lane][0] + s_red[1][lane][0]) + (s_red[2][lane][0] + s_red[3][lane][0])
                            + (s_red[4][lane][0] + s_red[5][lane][0]) + (s_red[6][lane][0] + s_red[7][lane][0])) * alpha;
            const float d1 = ((s_red[0][lane][1] + s_red[1][lane][1]) + (s_red[2][lane][1] + s_red[3][lane][1])
                            + (s_red[4][lane][1] + s_red[5][lane][1]) + (s_red[6][lane][1] + s_red[7][lane][1])) * alpha;
            const float d2 = ((s_red[0][lane][2] + s_red[1][lane][2]) + (s_red[2][lane][2] + s_red[3][lane][2])
                            + (s_red[4][lane][2] + s_red[5][lane][2]) + (s_red[6][lane][2] + s_red[7][lane][2])) * alpha;
            const float d3 = ((s_red[0][lane][3] + s_red[1][lane][3]) + (s_red[2][lane][3] + s_red[3][lane][3])
                            + (s_red[4][lane][3] + s_red[5][lane][3]) + (s_red[6][lane][3] + s_red[7][lane][3])) * alpha;
            const int r_lo = m0 + (mt << 4) + g;
            const int r_hi = r_lo + 8;
            const int c0 = n0 + (t << 1);
            if (r_lo < B) {
                if (c0 < N) y_f32[(size_t)r_lo * (size_t)N + c0] = d0;
                if (c0 + 1 < N) y_f32[(size_t)r_lo * (size_t)N + c0 + 1] = d1;
            }
            if (r_hi < B) {
                if (c0 < N) y_f32[(size_t)r_hi * (size_t)N + c0] = d2;
                if (c0 + 1 < N) y_f32[(size_t)r_hi * (size_t)N + c0 + 1] = d3;
            }
        }
        if (mt + 1 < m_tiles) {
            __syncthreads();
        }
    }

    pdl_launch_dependents();
}

// 9. 188-SM Fused Shared Expert `gate_proj + up_proj + SwiGLU` Blackwell Native NVFP4 W4A4:
//    Replaces 2x 4-CTA `cuBLASLt` launches + `swiglu_vec` (120 launches/step -> 40 launches/step)
//    across all 40 MoE layers at `B = 16..512`, reading `x_packed` & `x_scales_128x4` ONCE.
//    Grid: (N / 8 = 64, ceil(B / 16), 1), Block: (128, 1, 1). Requires N % 8 == 0, K % 128 == 0.
extern "C" __global__ __launch_bounds__(128, 4) void fused_shared_gu_swiglu_w4a4_v36_sm120(
    const uint8_t* __restrict__ wg_u8,           // [N, K/2] packed E2M1
    const uint8_t* __restrict__ wg_sc,           // [N, K/16] row-major UE4M3
    float gate_alpha,                            // gate_ts * act_ts
    const uint8_t* __restrict__ wu_u8,           // [N, K/2] packed E2M1
    const uint8_t* __restrict__ wu_sc,           // [N, K/16] row-major UE4M3
    float up_alpha,                              // up_ts * act_ts
    const uint8_t* __restrict__ x_packed,        // [B_pad, K/2] packed E2M1
    const uint8_t* __restrict__ x_scales_128x4,  // cuBLASLt 128x4 swizzled UE4M3
    float* __restrict__ y_f32,                   // [B, N] FP32 (silu(gate) * up)
    int N,
    int K,
    int B
) {
    __shared__ __align__(128) uint8_t s_a[4][16][64];
    __shared__ __align__(128) uint8_t s_wg[4][8][64];
    __shared__ __align__(128) uint8_t s_wu[4][8][64];
    __shared__ __align__(16) uint8_t s_asc[4][16][8];
    __shared__ __align__(16) uint8_t s_wsg[4][8][8];
    __shared__ __align__(16) uint8_t s_wsu[4][8][8];
    __shared__ __align__(16) float s_red[2][4][32][4];

    pdl_wait_primary();

    const int n0 = (int)blockIdx.x << 3;
    const int m0 = (int)blockIdx.y << 4;
    if (n0 >= N || m0 >= B) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c = t << 4;

    const int k_bytes = K >> 1;
    const int k_sc = K >> 4;
    const int k_tiles_64 = K >> 6;
    const int num_k128 = K >> 7;
    const int gn_w = n0 + g;
    const int gn_sc = n0 + lane;
    const int gr_sc = m0 + lane;
    const size_t xsc_row_base = (lane < 16 && gr_sc < B)
        ? (((size_t)(gr_sc >> 7) * (size_t)k_tiles_64) * 512
            + (size_t)(gr_sc & 31) * 16
            + (size_t)((gr_sc & 127) >> 5) * 4)
        : 0u;

    float acc_g[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float acc_u[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    #pragma unroll 1
    for (int kt = warp; kt < num_k128; kt += 4) {
        const size_t kb = (size_t)(kt << 6);
        const size_t ks_off = (size_t)(kt << 3);
        const size_t tk0 = (size_t)(kt << 1);

        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r = (p << 3) + g;
            const int gr = m0 + r;
            *reinterpret_cast<uint4*>(&s_a[warp][r][v26_swz64(r, c)]) = (gr < B)
                ? *reinterpret_cast<const uint4*>(x_packed + (size_t)gr * (size_t)k_bytes + kb + (size_t)c)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (lane < 16) {
            uint32_t sc0 = 0u, sc1 = 0u;
            if (gr_sc < B) {
                sc0 = *reinterpret_cast<const uint32_t*>(x_scales_128x4 + xsc_row_base + tk0 * 512u);
                sc1 = *reinterpret_cast<const uint32_t*>(x_scales_128x4 + xsc_row_base + (tk0 + 1u) * 512u);
            }
            *reinterpret_cast<uint32_t*>(&s_asc[warp][lane][0]) = sc0;
            *reinterpret_cast<uint32_t*>(&s_asc[warp][lane][4]) = sc1;
        }
        {
            const size_t w_off = (size_t)gn_w * (size_t)k_bytes + kb + (size_t)c;
            const uint4* wgp = reinterpret_cast<const uint4*>(wg_u8 + w_off);
            const uint4* wup = reinterpret_cast<const uint4*>(wu_u8 + w_off);
#ifdef QWEN4_WIDE_L2_SM120A
            const uint4 wgv = (gn_w < N) ? ld_l2_256b_u4_sm120(wgp) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 wuv = (gn_w < N) ? ld_l2_256b_u4_sm120(wup) : make_uint4(0u, 0u, 0u, 0u);
#else
            const uint4 wgv = (gn_w < N) ? __ldg(wgp) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 wuv = (gn_w < N) ? __ldg(wup) : make_uint4(0u, 0u, 0u, 0u);
#endif
            const int sw = v26_swz64(g, c);
            *reinterpret_cast<uint4*>(&s_wg[warp][g][sw]) = wgv;
            *reinterpret_cast<uint4*>(&s_wu[warp][g][sw]) = wuv;
        }
        if (lane < 8) {
            const size_t ws_off = (size_t)gn_sc * (size_t)k_sc + ks_off;
            *reinterpret_cast<uint2*>(&s_wsg[warp][lane][0]) = (gn_sc < N)
                ? *reinterpret_cast<const uint2*>(wg_sc + ws_off)
                : make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&s_wsu[warp][lane][0]) = (gn_sc < N)
                ? *reinterpret_cast<const uint2*>(wu_sc + ws_off)
                : make_uint2(0u, 0u);
        }
        __syncwarp();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int bo = (ks << 5) + (t << 2);
            const int so = ks << 2;
            const uint32_t af0 = lds_b32_v26(&s_a[warp][g][v26_swz64(g, bo)]);
            const uint32_t af1 = lds_b32_v26(&s_a[warp][g + 8][v26_swz64(g + 8, bo)]);
            const uint32_t af2 = lds_b32_v26(&s_a[warp][g][v26_swz64(g, bo + 16)]);
            const uint32_t af3 = lds_b32_v26(&s_a[warp][g + 8][v26_swz64(g + 8, bo + 16)]);
            const uint32_t sfa = *reinterpret_cast<const uint32_t*>(&s_asc[warp][g + ((t & 1) << 3)][so]);
            const int sw0 = v26_swz64(g, bo);
            const int sw1 = v26_swz64(g, bo + 16);
            const uint32_t bg0 = lds_b32_v26(&s_wg[warp][g][sw0]);
            const uint32_t bg1 = lds_b32_v26(&s_wg[warp][g][sw1]);
            const uint32_t sfg = *reinterpret_cast<const uint32_t*>(&s_wsg[warp][g][so]);
            const uint32_t bu0 = lds_b32_v26(&s_wu[warp][g][sw0]);
            const uint32_t bu1 = lds_b32_v26(&s_wu[warp][g][sw1]);
            const uint32_t sfu = *reinterpret_cast<const uint32_t*>(&s_wsu[warp][g][so]);
            mma_nvfp4_m16n8k64_v26(af0, af1, af2, af3, bg0, bg1, sfa, sfg, acc_g);
            mma_nvfp4_m16n8k64_v26(af0, af1, af2, af3, bu0, bu1, sfa, sfu, acc_u);
        }
        __syncwarp();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_red[0][warp][lane][i] = acc_g[i];
        s_red[1][warp][lane][i] = acc_u[i];
    }
    __syncthreads();

    if (warp == 0) {
        float yv[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float gv = (s_red[0][0][lane][i] + s_red[0][1][lane][i] + s_red[0][2][lane][i] + s_red[0][3][lane][i]) * gate_alpha;
            const float uv = (s_red[1][0][lane][i] + s_red[1][1][lane][i] + s_red[1][2][lane][i] + s_red[1][3][lane][i]) * up_alpha;
            yv[i] = silu_f(gv) * uv;
        }
        const int r_lo = m0 + g;
        const int r_hi = r_lo + 8;
        const int c0 = n0 + (t << 1);
        if (r_lo < B) {
            if (c0 < N) y_f32[(size_t)r_lo * (size_t)N + c0] = yv[0];
            if (c0 + 1 < N) y_f32[(size_t)r_lo * (size_t)N + c0 + 1] = yv[1];
        }
        if (r_hi < B) {
            if (c0 < N) y_f32[(size_t)r_hi * (size_t)N + c0] = yv[2];
            if (c0 + 1 < N) y_f32[(size_t)r_hi * (size_t)N + c0 + 1] = yv[3];
        }
    }

    pdl_launch_dependents();
}

// 9b. 188-SM Hardware W4A4 Gated Shared Expert `down_proj` (`shared_down_w4a4_gated_v36_sm120`):
//     Exact 9-arg drop-in replacement for `shared_down_bf16_tc_gated_v34_sm120` at `M = 9..512`.
//     Quantizes FP32 SwiGLU activations on-the-fly in SMEM with per-row dynamic scale `g_row`
//     (zero clipping on SwiGLU spikes, zero extra DRAM passes!) and executes native Blackwell
//     `mma_nvfp4_m16n8k64_v26` across 256+ CTAs (100% of 188 SMs vs 32-64 CTAs in v34 BF16,
//     cutting 36.2 us -> ~5.5 us x 40 layers = -1.2 ms/round on JSON/Tool C=8 & C=16..64!).
//     Grid: (N / 8, (M <= 64 ? 1 : ceil(M / 16)), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void shared_down_w4a4_gated_v36_sm120(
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
    __shared__ __align__(128) uint8_t s_a[4][16][64];
    __shared__ __align__(128) uint8_t s_w[4][8][64];
    __shared__ __align__(16) uint8_t s_asc[4][16][8];
    __shared__ __align__(16) uint8_t s_wsc[4][8][8];
    __shared__ __align__(16) float s_rgs[4][16];
    __shared__ __align__(16) float s_red[4][32][4];

    pdl_wait_primary();

    const int n0 = (int)blockIdx.x << 3;
    const int m0 = (int)blockIdx.y << 4;
    if (n0 >= N || m0 >= M || K <= 0 || (K & 127) != 0 || (N & 7) != 0) {
        pdl_launch_dependents();
        return;
    }

    const int m_tiles = (gridDim.y == 1u) ? min(4, (M + 15) >> 4) : 1;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c = t << 4;
    const int q_r0 = lane >> 3;   // 0..3 (4 rows at a time per warp)
    const int q_blk = lane & 7;   // 0..7 (8 blocks of 16 floats = 128 floats/row)

    const int k_bytes = K >> 1;
    const int k_sc = K >> 4;
    const int num_k128 = K >> 7;
    const int gn_w = n0 + g;
    const int gn_sc = n0 + lane;

    float acc[4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    #pragma unroll 1
    for (int kt = warp; kt < num_k128; kt += 4) {
        const size_t kb = (size_t)(kt << 6);
        const size_t ks_off = (size_t)(kt << 3);

        {
            const uint4* wp = reinterpret_cast<const uint4*>(w_packed + (size_t)gn_w * (size_t)k_bytes + kb + (size_t)c);
#ifdef QWEN4_WIDE_L2_SM120A
            const uint4 wv = (gn_w < N) ? ld_l2_256b_u4_sm120(wp) : make_uint4(0u, 0u, 0u, 0u);
#else
            const uint4 wv = (gn_w < N) ? __ldg(wp) : make_uint4(0u, 0u, 0u, 0u);
#endif
            *reinterpret_cast<uint4*>(&s_w[warp][g][v26_swz64(g, c)]) = wv;
        }
        if (lane < 8) {
            *reinterpret_cast<uint2*>(&s_wsc[warp][lane][0]) = (gn_sc < N)
                ? *reinterpret_cast<const uint2*>(w_scales + (size_t)gn_sc * (size_t)k_sc + ks_off)
                : make_uint2(0u, 0u);
        }
        __syncwarp();

        uint32_t b0_reg[2], b1_reg[2], sfb_reg[2];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int bo = (ks << 5) + (t << 2);
            const int so = ks << 2;
            b0_reg[ks] = lds_b32_v26(&s_w[warp][g][v26_swz64(g, bo)]);
            b1_reg[ks] = lds_b32_v26(&s_w[warp][g][v26_swz64(g, bo + 16)]);
            sfb_reg[ks] = *reinterpret_cast<const uint32_t*>(&s_wsc[warp][g][so]);
        }

        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt >= m_tiles) break;
            const int m_base = m0 + (mt << 4);
            #pragma unroll
            for (int rp = 0; rp < 4; ++rp) {
                const int r = (rp << 2) + q_r0;
                const int gr = m_base + r;
                float4 f0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 f1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 f2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 f3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float bmax = 0.0f;
                if (gr < M) {
                    const float4* xp = reinterpret_cast<const float4*>(
                        X + (size_t)gr * (size_t)K + (size_t)(kt << 7) + (size_t)(q_blk << 4)
                    );
                    f0 = xp[0];
                    f1 = xp[1];
                    f2 = xp[2];
                    f3 = xp[3];
                    bmax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
                    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
                    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))));
                    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w))));
                }
                // All 32 lanes execute __shfl_xor_sync unconditionally (avoid warp deadlock when M % 4 != 0).
                float rmax = bmax;
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                if (gr < M) {
                    const float g_row = (rmax > 2688.0f) ? __fmul_rn(rmax, V26_NVFP4_INV_GS) : 1.0f;
                    const float inv_g = (g_row > 1.0f) ? __frcp_rn(g_row) : 1.0f;
                    const uint8_t sc = f32_to_fp8_e4m3_sm120(__fmul_rn(__fmul_rn(bmax, V26_INV_6), inv_g));
                    const float eff = __fmul_rn(fp8x2_to_f2((uint16_t)sc).x, g_row);
                    const float inv_eff = (eff > 1e-30f) ? __frcp_rn(eff) : 0.0f;
                    const uint32_t lo =
                        (uint32_t)encode_e2m1x2_hw_sm120(__fmul_rn(f0.x, inv_eff), __fmul_rn(f0.y, inv_eff))
                        | ((uint32_t)encode_e2m1x2_hw_sm120(__fmul_rn(f0.z, inv_eff), __fmul_rn(f0.w, inv_eff)) << 8)
                        | ((uint32_t)encode_e2m1x2_hw_sm120(__fmul_rn(f1.x, inv_eff), __fmul_rn(f1.y, inv_eff)) << 16)
                        | ((uint32_t)encode_e2m1x2_hw_sm120(__fmul_rn(f1.z, inv_eff), __fmul_rn(f1.w, inv_eff)) << 24);
                    const uint32_t hi =
                        (uint32_t)encode_e2m1x2_hw_sm120(__fmul_rn(f2.x, inv_eff), __fmul_rn(f2.y, inv_eff))
                        | ((uint32_t)encode_e2m1x2_hw_sm120(__fmul_rn(f2.z, inv_eff), __fmul_rn(f2.w, inv_eff)) << 8)
                        | ((uint32_t)encode_e2m1x2_hw_sm120(__fmul_rn(f3.x, inv_eff), __fmul_rn(f3.y, inv_eff)) << 16)
                        | ((uint32_t)encode_e2m1x2_hw_sm120(__fmul_rn(f3.z, inv_eff), __fmul_rn(f3.w, inv_eff)) << 24);
                    *reinterpret_cast<uint2*>(&s_a[warp][r][v26_swz64(r, q_blk << 3)]) = make_uint2(lo, hi);
                    s_asc[warp][r][q_blk] = sc;
                    if (q_blk == 0) s_rgs[warp][r] = g_row;
                } else {
                    *reinterpret_cast<uint2*>(&s_a[warp][r][v26_swz64(r, q_blk << 3)]) = make_uint2(0u, 0u);
                    s_asc[warp][r][q_blk] = 0u;
                    if (q_blk == 0) s_rgs[warp][r] = 0.0f;
                }
            }
            __syncwarp();

            float m_acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int bo = (ks << 5) + (t << 2);
                const int so = ks << 2;
                const uint32_t af0 = lds_b32_v26(&s_a[warp][g][v26_swz64(g, bo)]);
                const uint32_t af1 = lds_b32_v26(&s_a[warp][g + 8][v26_swz64(g + 8, bo)]);
                const uint32_t af2 = lds_b32_v26(&s_a[warp][g][v26_swz64(g, bo + 16)]);
                const uint32_t af3 = lds_b32_v26(&s_a[warp][g + 8][v26_swz64(g + 8, bo + 16)]);
                const uint32_t sfa = *reinterpret_cast<const uint32_t*>(&s_asc[warp][g + ((t & 1) << 3)][so]);
                mma_nvfp4_m16n8k64_v26(af0, af1, af2, af3, b0_reg[ks], b1_reg[ks], sfa, sfb_reg[ks], m_acc);
            }
            const float gs_lo = s_rgs[warp][g];
            const float gs_hi = s_rgs[warp][g + 8];
            acc[mt][0] += m_acc[0] * gs_lo;
            acc[mt][1] += m_acc[1] * gs_lo;
            acc[mt][2] += m_acc[2] * gs_hi;
            acc[mt][3] += m_acc[3] * gs_hi;
            __syncwarp();
        }
    }

    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        if (mt >= m_tiles) break;
        s_red[warp][lane][0] = acc[mt][0];
        s_red[warp][lane][1] = acc[mt][1];
        s_red[warp][lane][2] = acc[mt][2];
        s_red[warp][lane][3] = acc[mt][3];
        __syncthreads();

        if (warp == 0) {
            const int r_lo = m0 + (mt << 4) + g;
            const int r_hi = r_lo + 8;
            const int c0 = n0 + (t << 1);
            const float sc_lo = (r_lo < M)
                ? (tensor_scale * ((sh_gate_scalar != nullptr) ? sigmoid_f(sh_gate_scalar[r_lo]) : 1.0f))
                : 0.0f;
            const float sc_hi = (r_hi < M)
                ? (tensor_scale * ((sh_gate_scalar != nullptr) ? sigmoid_f(sh_gate_scalar[r_hi]) : 1.0f))
                : 0.0f;
            if (r_lo < M && c0 < N) {
                const float d0 = (s_red[0][lane][0] + s_red[1][lane][0] + s_red[2][lane][0] + s_red[3][lane][0]) * sc_lo;
                const float d1 = (s_red[0][lane][1] + s_red[1][lane][1] + s_red[2][lane][1] + s_red[3][lane][1]) * sc_lo;
                *reinterpret_cast<float2*>(Y + (size_t)r_lo * (size_t)N + c0) = make_float2(d0, d1);
            }
            if (r_hi < M && c0 < N) {
                const float d2 = (s_red[0][lane][2] + s_red[1][lane][2] + s_red[2][lane][2] + s_red[3][lane][2]) * sc_hi;
                const float d3 = (s_red[0][lane][3] + s_red[1][lane][3] + s_red[2][lane][3] + s_red[3][lane][3]) * sc_hi;
                *reinterpret_cast<float2*>(Y + (size_t)r_hi * (size_t)N + c0) = make_float2(d2, d3);
            }
        }
        if (mt + 1 < m_tiles) {
            __syncthreads();
        }
    }

    pdl_launch_dependents();
}

// 10. 188-SM Wide BM=16, BN=64 Fused HC SiLU/4 + NVFP4 hc.up + Mix + Quant + SharedGate + InjectDot:
//     Exact 21-arg drop-in replacement for `fused_hc_up_mix_bf16_v34_sm120` at `B = 16..=512`.
//     Uses `BM = 16` (128 threads = 4 warps, 7,168 B SMEM -> 4x MORE CTAs across all 188 SMs:
//     128 active CTAs at B=64 vs 32 previously, 256 at B=128, 512 at B=256, 96 at B=48!).
//     Grid: (32, pad128(max(B, M_padded)) / 16, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void fused_hc_up_mix_bf16_wide_v36_sm120(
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
    __shared__ __align__(128) uint8_t s_a[2][16][64];      // 2,048 B
    __shared__ __align__(16) uint8_t s_asc[2][16][8];      //   256 B
    __shared__ __align__(128) uint8_t s_w[64][64];         // 4,096 B
    __shared__ __align__(16) uint8_t s_wsc[64][8];         //   512 B
    __shared__ __align__(16) __nv_bfloat16 s_norm[16][72]; // 2,304 B (coalesced uint4 staging!)
    __shared__ __align__(16) float s_inj[16][4];           //   256 B

    pdl_wait_primary();

    const int nb = blockIdx.x;                             // 0..31 (64 cols each = 2048)
    const int m_base = blockIdx.y << 4;                    // 16 rows per CTA
    const bool do_quant = (dst_packed != nullptr && dst_swz != nullptr);
    const int rows_padded = do_quant ? (((M_padded > B ? M_padded : B) + 127) & ~127) : ((B + 15) & ~15);
    if (nb >= 32 || m_base >= rows_padded) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;                           // 0..127
    const int warp = tid >> 5;                             // 0..3 (16 cols per warp = 64 cols)
    const int lane = tid & 31;
    const int g = lane >> 2;                               // 0..7
    const int t = lane & 3;                                // 0..3
    const int n_base = nb << 6;
    const int kb_out = (nb << 2) + warp;                   // 0..127 (block-16 index in 2048)

    // Padded rows >= B: zero cuBLASLt 128x4 swizzled scales (and packed bytes < M_padded).
    if (m_base >= B) {
        if (do_quant) {
            const size_t tile_k = (size_t)(kb_out >> 2);
            const size_t k_inner = (size_t)(kb_out & 3);
            const int col0 = n_base + (warp << 4) + (t << 1);
            const int col1 = col0 + 8;
            const int r_lo = m_base + g;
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
        pdl_launch_dependents();
        return;
    }

    const bool do_inj = (inject_w_bf16 != nullptr && out_inject_dot != nullptr);
    if (do_inj && tid < 64) {
        s_inj[tid >> 2][tid & 3] = 0.0f;
    }
    if (shared_gate_w_bf16 == nullptr && out_sh_gate_scalar != nullptr && nb == 0 && tid < 16) {
        const int r_clr = m_base + tid;
        if (r_clr < B) {
            out_sh_gate_scalar[r_clr] = 0.0f;
        }
    }

    // Step 1: Load hc_low[m_base..+15, 0..255], apply silu(x)*0.25, quantize to pre-swizzled NVFP4.
    {
        const int kb_a = lane >> 1;
        const int kt_a = kb_a >> 3;
        const int kb_in = kb_a & 7;
        const int col_b = (lane & 15) << 2;
        const int k_elem = lane << 3;
        #pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const int r = (warp << 2) + ri;
            const int m = m_base + r;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
            if (m < B) {
                const float4 f0 = *reinterpret_cast<const float4*>(hc_low + (size_t)m * 256 + k_elem);
                const float4 f1 = *reinterpret_cast<const float4*>(hc_low + (size_t)m * 256 + k_elem + 4);
                v0 = silu_f(f0.x * 0.25f); v1 = silu_f(f0.y * 0.25f);
                v2 = silu_f(f0.z * 0.25f); v3 = silu_f(f0.w * 0.25f);
                v4 = silu_f(f1.x * 0.25f); v5 = silu_f(f1.y * 0.25f);
                v6 = silu_f(f1.z * 0.25f); v7 = silu_f(f1.w * 0.25f);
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

    float mix[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float inj_lo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float inj_hi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int ar0 = tid >> 2;                              // 0..31
    const int ac = (tid & 3) << 4;                         // 0, 16, 32, 48
    const int sw_ac0 = v26_swz64(ar0, ac);
    const int sw_ac1 = v26_swz64(ar0 + 32, ac);
    const int norm_r = tid >> 3;                           // 0..15
    const int norm_c = (tid & 7) << 3;                     // 0, 8, ..., 56

    // Step 2: Stream all 4 HC streams s=0..3 through W4A4 MMA + coalesced uint4 s_norm + register inj_dot.
    #pragma unroll 1
    for (int s = 0; s < 4; ++s) {
        float u[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        const size_t w0_base = ((size_t)(s * 2048 + n_base + ar0)) * 128 + ac;
        const size_t w1_base = ((size_t)(s * 2048 + n_base + ar0 + 32)) * 128 + ac;
        const size_t wsc_base = (tid < 64) ? (((size_t)(s * 2048 + n_base + tid)) * 16) : 0u;
        // Stage normed_bf16[m_base..+16, s*2048+n_base..+64] with 1 coalesced 16B uint4 load/thread
        // (shares the kt==0 __syncthreads() barrier -> zero extra barriers!).
        {
            const int gm = m_base + norm_r;
            *reinterpret_cast<uint4*>(&s_norm[norm_r][norm_c]) = (gm < B)
                ? *reinterpret_cast<const uint4*>(normed_bf16 + (size_t)gm * 8192 + (size_t)s * 2048 + n_base + norm_c)
                : make_uint4(0u, 0u, 0u, 0u);
        }

        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            const uint4* wp0 = reinterpret_cast<const uint4*>(up_u8 + w0_base + (size_t)kt * 64);
            const uint4* wp1 = reinterpret_cast<const uint4*>(up_u8 + w1_base + (size_t)kt * 64);
#ifdef QWEN4_WIDE_L2_SM120A
            *reinterpret_cast<uint4*>(&s_w[ar0][sw_ac0]) = ld_l2_256b_u4_sm120(wp0);
            *reinterpret_cast<uint4*>(&s_w[ar0 + 32][sw_ac1]) = ld_l2_256b_u4_sm120(wp1);
#else
            *reinterpret_cast<uint4*>(&s_w[ar0][sw_ac0]) = __ldg(wp0);
            *reinterpret_cast<uint4*>(&s_w[ar0 + 32][sw_ac1]) = __ldg(wp1);
#endif
            if (tid < 64) {
                *reinterpret_cast<uint2*>(&s_wsc[tid][0]) =
                    *reinterpret_cast<const uint2*>(up_sc + wsc_base + (size_t)kt * 8);
            }
            __syncthreads();

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int bo = (ks << 5) + (t << 2);
                const int so = ks << 2;
                const uint32_t af0 = lds_b32_v26(&s_a[kt][g][v26_swz64(g, bo)]);
                const uint32_t af1 = lds_b32_v26(&s_a[kt][g + 8][v26_swz64(g + 8, bo)]);
                const uint32_t af2 = lds_b32_v26(&s_a[kt][g][v26_swz64(g, bo + 16)]);
                const uint32_t af3 = lds_b32_v26(&s_a[kt][g + 8][v26_swz64(g + 8, bo + 16)]);
                const uint32_t sfa = *reinterpret_cast<const uint32_t*>(&s_asc[kt][g + ((t & 1) << 3)][so]);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int n = (warp << 4) + (nt << 3) + g;
                    const uint32_t b0 = lds_b32_v26(&s_w[n][v26_swz64(n, bo)]);
                    const uint32_t b1 = lds_b32_v26(&s_w[n][v26_swz64(n, bo + 16)]);
                    const uint32_t sfb = *reinterpret_cast<const uint32_t*>(&s_wsc[n][so]);
                    mma_nvfp4_m16n8k64_v26(af0, af1, af2, af3, b0, b1, sfa, sfb, u[nt]);
                }
            }
            __syncthreads();
        }

        const int rl = g;
        const int rh = g + 8;
        const int m_lo = m_base + rl;
        const int m_hi = m_base + rh;
        const int lc0 = (warp << 4) + (t << 1);
        const int lc1 = lc0 + 8;
        const int c0 = n_base + lc0;
        const int c1 = c0 + 8;
        const size_t sc0 = (size_t)s * 2048 + (size_t)c0;
        const size_t sc1 = (size_t)s * 2048 + (size_t)c1;

        float2 nlo0 = make_float2(0.0f, 0.0f), nlo1 = nlo0;
        if (m_lo < B) {
            nlo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_norm[rl][lc0]));
            nlo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_norm[rl][lc1]));
            mix[0][0] = fmaf(sigmoid_f(u[0][0] * up_combined_alpha), nlo0.x, mix[0][0]);
            mix[0][1] = fmaf(sigmoid_f(u[0][1] * up_combined_alpha), nlo0.y, mix[0][1]);
            mix[1][0] = fmaf(sigmoid_f(u[1][0] * up_combined_alpha), nlo1.x, mix[1][0]);
            mix[1][1] = fmaf(sigmoid_f(u[1][1] * up_combined_alpha), nlo1.y, mix[1][1]);
        }
        float2 nhi0 = make_float2(0.0f, 0.0f), nhi1 = nhi0;
        if (m_hi < B) {
            nhi0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_norm[rh][lc0]));
            nhi1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_norm[rh][lc1]));
            mix[0][2] = fmaf(sigmoid_f(u[0][2] * up_combined_alpha), nhi0.x, mix[0][2]);
            mix[0][3] = fmaf(sigmoid_f(u[0][3] * up_combined_alpha), nhi0.y, mix[0][3]);
            mix[1][2] = fmaf(sigmoid_f(u[1][2] * up_combined_alpha), nhi1.x, mix[1][2]);
            mix[1][3] = fmaf(sigmoid_f(u[1][3] * up_combined_alpha), nhi1.y, mix[1][3]);
        }
        if (do_inj) {
            #pragma unroll
            for (int ts = 0; ts < 4; ++ts) {
                const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(inject_w_bf16 + (size_t)ts * 8192 + sc0));
                const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(inject_w_bf16 + (size_t)ts * 8192 + sc1));
                inj_lo[ts] = fmaf(w0.x, nlo0.x, fmaf(w0.y, nlo0.y, fmaf(w1.x, nlo1.x, fmaf(w1.y, nlo1.y, inj_lo[ts]))));
                inj_hi[ts] = fmaf(w0.x, nhi0.x, fmaf(w0.y, nhi0.y, fmaf(w1.x, nhi1.x, fmaf(w1.y, nhi1.y, inj_hi[ts]))));
            }
        }
        if (s + 1 < 4) {
            __syncthreads();
        }
    }

    if (do_inj) {
        const int rl = g;
        const int rh = g + 8;
        const int m_lo = m_base + rl;
        const int m_hi = m_base + rh;
        #pragma unroll
        for (int ts = 0; ts < 4; ++ts) {
            float d_lo = inj_lo[ts];
            float d_hi = inj_hi[ts];
            d_lo += __shfl_xor_sync(0xffffffffu, d_lo, 1);
            d_lo += __shfl_xor_sync(0xffffffffu, d_lo, 2);
            d_hi += __shfl_xor_sync(0xffffffffu, d_hi, 1);
            d_hi += __shfl_xor_sync(0xffffffffu, d_hi, 2);
            if (t == 0) {
                if (m_lo < B) atomicAdd(&s_inj[rl][ts], d_lo);
                if (m_hi < B) atomicAdd(&s_inj[rh][ts], d_hi);
            }
        }
        __syncthreads();
        if (tid < 64) {
            const int r = tid >> 2;
            const int ts = tid & 3;
            if (m_base + r < B) {
                atomicAdd(&out_inject_dot[(size_t)(m_base + r) * 4 + (size_t)ts], s_inj[r][ts]);
            }
        }
    }

    // Step 3: Scale by 0.25 and emit all requested outputs directly from registers.
    const int col0 = n_base + (warp << 4) + (t << 1);
    const int col1 = col0 + 8;
    const size_t tile_k = (size_t)(kb_out >> 2);
    const size_t k_inner = (size_t)(kb_out & 3);
    const bool do_shg = (shared_gate_w_bf16 != nullptr && out_sh_gate_scalar != nullptr);
    float2 shw0 = make_float2(0.0f, 0.0f), shw1 = shw0;
    if (do_shg) {
        shw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(shared_gate_w_bf16 + col0));
        shw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(shared_gate_w_bf16 + col1));
    }

    const int m_lo = m_base + g;
    const int m_hi = m_lo + 8;
    // Row m_lo
    {
        const bool live = (m_lo < B);
        const float x0 = live ? (mix[0][0] * 0.25f) : 0.0f;
        const float x1 = live ? (mix[0][1] * 0.25f) : 0.0f;
        const float x2 = live ? (mix[1][0] * 0.25f) : 0.0f;
        const float x3 = live ? (mix[1][1] * 0.25f) : 0.0f;
        if (live && out_f32 != nullptr) {
            *reinterpret_cast<float2*>(out_f32 + (size_t)m_lo * 2048 + col0) = make_float2(x0, x1);
            *reinterpret_cast<float2*>(out_f32 + (size_t)m_lo * 2048 + col1) = make_float2(x2, x3);
        }
        if (out_bf16 != nullptr || (out_tap_bf16 != nullptr && tap_idx >= 0) || do_shg) {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(x0, x1);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(x2, x3);
            if (live && out_bf16 != nullptr) {
                *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)m_lo * 2048 + col0) = b0;
                *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)m_lo * 2048 + col1) = b1;
            }
            if (live && out_tap_bf16 != nullptr && tap_idx >= 0) {
                const size_t tb = ((size_t)m_lo * 5 + (size_t)tap_idx) * 2048;
                *reinterpret_cast<__nv_bfloat162*>(out_tap_bf16 + tb + col0) = b0;
                *reinterpret_cast<__nv_bfloat162*>(out_tap_bf16 + tb + col1) = b1;
            }
            if (do_shg) {
                const float2 q0 = __bfloat1622float2(b0);
                const float2 q1 = __bfloat1622float2(b1);
                float d = live ? fmaf(q0.x, shw0.x, fmaf(q0.y, shw0.y, fmaf(q1.x, shw1.x, q1.y * shw1.y))) : 0.0f;
                d += __shfl_xor_sync(0xffffffffu, d, 1);
                d += __shfl_xor_sync(0xffffffffu, d, 2);
                if (t == 0 && live) atomicAdd(&out_sh_gate_scalar[m_lo], d);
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
                if (live && nb == 0 && warp == 0 && dst_lin_gs != nullptr) {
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
        const float x0 = live ? (mix[0][2] * 0.25f) : 0.0f;
        const float x1 = live ? (mix[0][3] * 0.25f) : 0.0f;
        const float x2 = live ? (mix[1][2] * 0.25f) : 0.0f;
        const float x3 = live ? (mix[1][3] * 0.25f) : 0.0f;
        if (live && out_f32 != nullptr) {
            *reinterpret_cast<float2*>(out_f32 + (size_t)m_hi * 2048 + col0) = make_float2(x0, x1);
            *reinterpret_cast<float2*>(out_f32 + (size_t)m_hi * 2048 + col1) = make_float2(x2, x3);
        }
        if (out_bf16 != nullptr || (out_tap_bf16 != nullptr && tap_idx >= 0) || do_shg) {
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(x0, x1);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(x2, x3);
            if (live && out_bf16 != nullptr) {
                *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)m_hi * 2048 + col0) = b0;
                *reinterpret_cast<__nv_bfloat162*>(out_bf16 + (size_t)m_hi * 2048 + col1) = b1;
            }
            if (live && out_tap_bf16 != nullptr && tap_idx >= 0) {
                const size_t tb = ((size_t)m_hi * 5 + (size_t)tap_idx) * 2048;
                *reinterpret_cast<__nv_bfloat162*>(out_tap_bf16 + tb + col0) = b0;
                *reinterpret_cast<__nv_bfloat162*>(out_tap_bf16 + tb + col1) = b1;
            }
            if (do_shg) {
                const float2 q0 = __bfloat1622float2(b0);
                const float2 q1 = __bfloat1622float2(b1);
                float d = live ? fmaf(q0.x, shw0.x, fmaf(q0.y, shw0.y, fmaf(q1.x, shw1.x, q1.y * shw1.y))) : 0.0f;
                d += __shfl_xor_sync(0xffffffffu, d, 1);
                d += __shfl_xor_sync(0xffffffffu, d, 2);
                if (t == 0 && live) atomicAdd(&out_sh_gate_scalar[m_hi], d);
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
                if (live && nb == 0 && warp == 0 && dst_lin_gs != nullptr) {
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

    // Wave 4.7D: Zero-pad cuBLASLt 128x4 swizzled scales (and packed tail < M_padded) inside the
    // active wave so B=64 runs in 128 CTAs (1 wave on 188 SMs) instead of 256 CTAs (2 waves!).
    if (do_quant) {
        const int pad_start = (B + 15) & ~15;
        const int pad_stride = (int)gridDim.y * 16;
        if (pad_start < rows_padded && pad_stride > 0) {
            for (int zr = pad_start + m_base + g; zr < rows_padded; zr += pad_stride) {
                if (t == 0) {
                    const size_t sw = ((size_t)(zr >> 7) * 32 + tile_k) * 512
                        + (size_t)(zr & 31) * 16 + (size_t)((zr & 127) >> 5) * 4 + k_inner;
                    dst_swz[sw] = 0u;
                }
                if (zr < M_padded) {
                    dst_packed[(size_t)zr * 1024 + (col0 >> 1)] = 0u;
                    dst_packed[(size_t)zr * 1024 + (col1 >> 1)] = 0u;
                }
            }
            for (int zr = pad_start + m_base + g + 8; zr < rows_padded; zr += pad_stride) {
                if (t == 0) {
                    const size_t sw = ((size_t)(zr >> 7) * 32 + tile_k) * 512
                        + (size_t)(zr & 31) * 16 + (size_t)((zr & 127) >> 5) * 4 + k_inner;
                    dst_swz[sw] = 0u;
                }
                if (zr < M_padded) {
                    dst_packed[(size_t)zr * 1024 + (col0 >> 1)] = 0u;
                    dst_packed[(size_t)zr * 1024 + (col1 >> 1)] = 0u;
                }
            }
        }
    }

    pdl_launch_dependents();
}


// ============================================================================
// Wave 4A: Token-1 QSA Sparse FP8 Flash Attention + Double-Buffered KV Prefetch
// - 1 token = exact N=8 GQA heads in Blackwell native FP8 `m16n8k32`:
//   K[32, 64] @ Q[8, 64]^T (2 M-tiles) and V^T[64, 32] @ P^T[32, 8] (4 M-tiles)!
// - ZERO union bloat: ALWAYS <= 512 blocks (<= 64 KV tiles vs ~95 in pair2, ~140 in pair4!),
//   ZERO union loop, ZERO s_ublk/s_umask SMEM, ZERO mask checks!
// - ONLY 4 Q-regs (`q_reg[2][2]`) + 16 O-regs (`o_acc[4][4]`) + double-buffered `s_kv[2]`
//   (21.2 KB total SMEM -> 4 CTAs/SM = 512 threads/SM!). Adjacent token CTAs share overlapping
//   KV blocks naturally in 128 MiB L2 without forcing wasted attention on disjoint blocks.
// Grid: (rows_padded, 2, 1), Block: (128, 1, 1). Exact 16-arg drop-in with pair2!
// ============================================================================
__device__ __forceinline__ void cp_async_ca_16b_zero_v36(void* smem_ptr, const void* gmem_ptr, bool ok) {
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = ok ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 : : "r"(saddr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
}

__device__ __forceinline__ uint32_t transpose_4x4_bytes_v36(uint32_t w, int sub) {
    const uint32_t p = __shfl_xor_sync(0xffffffffu, w, 8);
    const uint32_t t = (sub < 2) ? __byte_perm(w, p, 0x5140u) : __byte_perm(p, w, 0x7362u);
    const uint32_t q = __shfl_xor_sync(0xffffffffu, t, 4);
    return ((sub & 1) == 0) ? __byte_perm(t, q, 0x5140u) : __byte_perm(q, t, 0x7362u);
}

extern "C" __global__ __launch_bounds__(128, 6) void full_attn_flash_fp8_qsa_sparse_tok1_bf16g_quant_v36_sm120(
    const uint8_t* __restrict__ q_rot_fp8,       // [B, 16, 256] fp8 e4m3
    const float* __restrict__ q_scales,          // [B, 16] f32
    const __nv_bfloat16* __restrict__ q_and_gate,// [B, 16, 512] bf16 (gate at +256)
    const uint8_t* __restrict__ k_cache_fp8,     // [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ k_scales,          // [max_seq, 2] f32
    const uint8_t* __restrict__ v_cache_fp8,     // [max_seq, 2, 256] fp8 e4m3
    const float* __restrict__ v_scales,          // [max_seq, 2] f32
    const int32_t* __restrict__ selected_blocks, // [B, 512] sorted ascending
    const int32_t* __restrict__ num_selected,    // [B]
    uint8_t* __restrict__ dst_packed,            // [M_padded, 2048] e2m1 (K=4096)
    uint8_t* __restrict__ dst_swz,               // [pad128(M_padded), 256] fp8
    float act_ts,
    int start_pos,
    int B,
    int M_padded,
    int dst_row_offset
) {
    // 16 KB (s_kv[2], with s_out[4][8][64] overlaying s_kv[0] in epilogue!)
    // + 4 KB (s_sc[4][8][32]) + 256 B (s_p) + 700 B scalars = 21.2 KB -> 4 CTAs/SM!
    __shared__ __align__(128) union {
        uint8_t kv[2][32][256];
        float out_ep[4][8][64];
    } s_mem;
    __shared__ __align__(16) float s_sc[4][8][32];
    __shared__ __align__(16) uint8_t s_p[8][32];
    __shared__ float s_qsc[8];
    __shared__ float s_mcur[8];
    __shared__ float s_lsum[8];
    __shared__ float s_alpha[8];
    __shared__ float s_psc[8];
    __shared__ float s_ksc[2][32];
    __shared__ float s_vsc[2][32];
    __shared__ int32_t s_kpos[2][32];

    pdl_wait_primary();

    const int b = blockIdx.x;
    const int kvh = blockIdx.y;
    const int total_end = dst_row_offset + B;
    const int rows_padded = ((M_padded > total_end ? M_padded : total_end) + 127) & ~127;
    const int ob = b + dst_row_offset;
    if (kvh >= 2 || ob >= rows_padded) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..3 (64 D-dims per warp)
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int t = lane & 3;      // 0..3

    // Padding row b >= B: zero cuBLASLt 128x4 swizzled scales & packed row cleanly.
    if (b >= B) {
        const int qh = kvh * 8 + g;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int k_block = (qh << 4) + (warp << 2) + pair;
            const int d0 = (warp << 6) + (pair << 4) + (t << 1);
            const int d1 = d0 + 8;
            if (t == 0) {
                const size_t tile_k = (size_t)(k_block >> 2);
                const size_t k_inner = (size_t)(k_block & 3);
                const size_t sw = ((size_t)(ob >> 7) * 64 + tile_k) * 512
                    + (size_t)(ob & 31) * 16 + (size_t)((ob & 127) >> 5) * 4 + k_inner;
                dst_swz[sw] = 0u;
            }
            if (ob < M_padded) {
                const size_t base = (size_t)ob * 2048 + (size_t)qh * 128;
                dst_packed[base + (d0 >> 1)] = 0u;
                dst_packed[base + (d1 >> 1)] = 0u;
            }
        }
        pdl_launch_dependents();
        return;
    }

    const int qpos = start_pos + b;
    const int ns = min(max(num_selected[b], 0), V26_QSA_SEL);
    const int kv_tiles = (ns + 7) >> 3;
    const int32_t* sel = selected_blocks + (size_t)b * V26_QSA_SEL;

    // Pin Q[8, 64] FP8 in ONLY 4 uint32 registers per thread (exact N=8 B-fragment for m16n8k32!).
    const int qh_g = kvh * 8 + g;
    uint32_t q_reg[2][2];
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        const size_t qoff = ((size_t)b * 16 + qh_g) * 256 + (warp << 6) + (ks << 5) + (t << 2);
        q_reg[ks][0] = *reinterpret_cast<const uint32_t*>(q_rot_fp8 + qoff);
        q_reg[ks][1] = *reinterpret_cast<const uint32_t*>(q_rot_fp8 + qoff + 16);
    }

    if (tid < 8) {
        s_qsc[tid] = q_scales[(size_t)b * 16 + kvh * 8 + tid];
        s_mcur[tid] = -1e30f;
        s_lsum[tid] = 0.0f;
    }

    // Preload tile 0 metadata + K into s_mem.kv[0].
    if (kv_tiles > 0 && tid < 32) {
        const int u = tid >> 2;
        const int blk = (u < ns) ? sel[u] : -1;
        const int kp = (blk >= 0) ? ((blk << 2) + (tid & 3)) : -1;
        const bool ok = (kp >= 0) && (kp <= qpos);
        s_kpos[0][tid] = ok ? kp : 0x7fffffff;
        s_ksc[0][tid] = ok ? k_scales[(size_t)kp * 2 + kvh] : 0.0f;
        s_vsc[0][tid] = ok ? v_scales[(size_t)kp * 2 + kvh] : 0.0f;
    }
    __syncthreads();

    if (kv_tiles > 0) {
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;
            const int col = (idx & 15) << 4;
            const int kp = s_kpos[0][r];
            const bool ok = (kp <= qpos);
            const size_t kv_off = ok ? ((((size_t)kp * 2 + kvh) * 256) + col) : 0;
            cp_async_ca_16b_zero_v36(&s_mem.kv[0][r][col ^ ((r & 7) << 4)], k_cache_fp8 + kv_off, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();
    }

    // O^T[64 D-channels, 8 Q-heads] -> ONLY 4 M-tiles = 16 floats/thread!
    float o_acc[4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        o_acc[mt][0] = 0.0f; o_acc[mt][1] = 0.0f;
        o_acc[mt][2] = 0.0f; o_acc[mt][3] = 0.0f;
    }

    const int sw_g = (g & 7) << 4;
    const int sm_qh = tid >> 4;         // 0..7 (16 threads per Q-head x 2 KV cols!)
    const int sm_c0 = (tid & 15) << 1;  // 0, 2, ..., 30
    const int sub = g & 3;
    const int vr0 = (t << 2) + sub;
    const int vr1 = 16 + vr0;
    const int sw0 = (vr0 & 7) << 4;
    const int sw1 = (vr1 & 7) << 4;

    #pragma unroll 1
    for (int kt = 0; kt < kv_tiles; ++kt) {
        // Issue V[kt] cp.async directly into s_mem.kv[1] BEFORE K@Q^T MMA (zero v_reg registers!).
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = pass * 128 + tid;
            const int r = idx >> 4;
            const int col = (idx & 15) << 4;
            const int kp = s_kpos[0][r];
            const bool ok = (kp <= qpos);
            const size_t kv_off = ok ? ((((size_t)kp * 2 + kvh) * 256) + col) : 0;
            cp_async_ca_16b_zero_v36(&s_mem.kv[1][r][col ^ ((r & 7) << 4)], v_cache_fp8 + kv_off, ok);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        // K[32, 64] @ Q[8, 64]^T via 4 native FP8 m16n8k32 MMAs (2 M-tiles x 2 K-steps)!
        float s_tile[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int doff = (warp << 6) + (ks << 5) + (t << 2);
            const int d0s = doff ^ sw_g;
            const int d1s = (doff + 16) ^ sw_g;
            const uint32_t qb0 = q_reg[ks][0];
            const uint32_t qb1 = q_reg[ks][1];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int kr0 = (mt << 4) + g;
                const int kr1 = kr0 + 8;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_mem.kv[0][kr0][d0s]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_mem.kv[0][kr1][d0s]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_mem.kv[0][kr0][d1s]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_mem.kv[0][kr1][d1s]);
                mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, qb0, qb1, s_tile[mt]);
            }
        }
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int kv0 = (mt << 4) + g;
            s_sc[warp][t << 1][kv0]           = s_tile[mt][0];
            s_sc[warp][(t << 1) + 1][kv0]     = s_tile[mt][1];
            s_sc[warp][t << 1][kv0 + 8]       = s_tile[mt][2];
            s_sc[warp][(t << 1) + 1][kv0 + 8] = s_tile[mt][3];
        }

        if (kt + 1 < kv_tiles && tid < 32) {
            const int u = ((kt + 1) << 3) + (tid >> 2);
            const int blk = (u < ns) ? sel[u] : -1;
            const int kp = (blk >= 0) ? ((blk << 2) + (tid & 3)) : -1;
            const bool ok = (kp >= 0) && (kp <= qpos);
            s_kpos[1][tid] = ok ? kp : 0x7fffffff;
            s_ksc[1][tid] = ok ? k_scales[(size_t)kp * 2 + kvh] : 0.0f;
            s_vsc[1][tid] = ok ? v_scales[(size_t)kp * 2 + kvh] : 0.0f;
        }
        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // Issue next tile K[kt+1] cp.async directly into now-free s_mem.kv[0] BEFORE softmax & PV!
        if (kt + 1 < kv_tiles) {
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int idx = pass * 128 + tid;
                const int r = idx >> 4;
                const int col = (idx & 15) << 4;
                const int kp = s_kpos[1][r];
                const bool ok = (kp <= qpos);
                const size_t kv_off = ok ? ((((size_t)kp * 2 + kvh) * 256) + col) : 0;
                cp_async_ca_16b_zero_v36(&s_mem.kv[0][r][col ^ ((r & 7) << 4)], k_cache_fp8 + kv_off, ok);
            }
            asm volatile("cp.async.commit_group;\n" ::: "memory");
        }

        // Online softmax across 8 Q-heads (16 threads/head x 2 cols -> 4-shuffle reduce!).
        int tile_zero = 0;
        {
            const float qsc_r = s_qsc[sm_qh];
            const bool ok0 = (s_kpos[0][sm_c0] <= qpos);
            const bool ok1 = (s_kpos[0][sm_c0 + 1] <= qpos);
            const float sv0 = ok0
                ? (s_sc[0][sm_qh][sm_c0] + s_sc[1][sm_qh][sm_c0] + s_sc[2][sm_qh][sm_c0] + s_sc[3][sm_qh][sm_c0]) * qsc_r * s_ksc[0][sm_c0]
                : -1e30f;
            const float sv1 = ok1
                ? (s_sc[0][sm_qh][sm_c0 + 1] + s_sc[1][sm_qh][sm_c0 + 1] + s_sc[2][sm_qh][sm_c0 + 1] + s_sc[3][sm_qh][sm_c0 + 1]) * qsc_r * s_ksc[0][sm_c0 + 1]
                : -1e30f;
            float rmax = fmaxf(sv0, sv1);
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 4));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 8));
            const float m_old = s_mcur[sm_qh];
            tile_zero = (kt > 0 && m_old > -1e29f && (rmax - m_old) < -15.0f) ? 1 : 0;
            const float m_new = fmaxf(m_old, rmax);
            const float alpha = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            const float p0 = ok0 ? __expf(sv0 - m_new) : 0.0f;
            const float p1 = ok1 ? __expf(sv1 - m_new) : 0.0f;
            float psum = p0 + p1;
            const float pv0 = p0 * s_vsc[0][sm_c0];
            const float pv1 = p1 * s_vsc[0][sm_c0 + 1];
            float pvmax = fmaxf(pv0, pv1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            psum += __shfl_xor_sync(0xffffffffu, psum, 4);
            psum += __shfl_xor_sync(0xffffffffu, psum, 8);
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 1));
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 2));
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 4));
            pvmax = fmaxf(pvmax, __shfl_xor_sync(0xffffffffu, pvmax, 8));
            const float psc = (pvmax > 1e-30f) ? (pvmax * (1.0f / 448.0f)) : 1.0f;
            const float pinv = (pvmax > 1e-30f) ? (448.0f / pvmax) : 0.0f;
            s_p[sm_qh][sm_c0]     = f32_to_fp8_e4m3_sm120(pv0 * pinv);
            s_p[sm_qh][sm_c0 + 1] = f32_to_fp8_e4m3_sm120(pv1 * pinv);
            if ((tid & 15) == 0) {
                s_alpha[sm_qh] = alpha;
                s_psc[sm_qh] = psc;
                s_mcur[sm_qh] = m_new;
                s_lsum[sm_qh] = s_lsum[sm_qh] * alpha + psum;
            }
        }
        const bool skip_pv = (__syncthreads_and(tile_zero) != 0);

        // V^T[64, 32] @ P^T[32, 8] -> 4 M-tiles with 2-stage __byte_perm butterfly transpose!
        if (!skip_pv) {
            const float a0_q = s_alpha[t << 1];
            const float a1_q = s_alpha[(t << 1) + 1];
            const float psc0_q = s_psc[t << 1];
            const float psc1_q = s_psc[(t << 1) + 1];
            const uint32_t pb0 = *reinterpret_cast<const uint32_t*>(&s_p[g][t << 2]);
            const uint32_t pb1 = *reinterpret_cast<const uint32_t*>(&s_p[g][16 + (t << 2)]);
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                o_acc[mt][0] *= a0_q;
                o_acc[mt][1] *= a1_q;
                o_acc[mt][2] *= a0_q;
                o_acc[mt][3] *= a1_q;
                const int d_lo = (warp << 6) + (mt << 4) + (g & ~3);
                const int d_hi = d_lo + 8;
                const uint32_t w0_lo = *reinterpret_cast<const uint32_t*>(&s_mem.kv[1][vr0][d_lo ^ sw0]);
                const uint32_t w1_lo = *reinterpret_cast<const uint32_t*>(&s_mem.kv[1][vr1][d_lo ^ sw1]);
                const uint32_t w0_hi = *reinterpret_cast<const uint32_t*>(&s_mem.kv[1][vr0][d_hi ^ sw0]);
                const uint32_t w1_hi = *reinterpret_cast<const uint32_t*>(&s_mem.kv[1][vr1][d_hi ^ sw1]);

                const uint32_t a0 = transpose_4x4_bytes_v36(w0_lo, sub);
                const uint32_t a1 = transpose_4x4_bytes_v36(w0_hi, sub);
                const uint32_t a2 = transpose_4x4_bytes_v36(w1_lo, sub);
                const uint32_t a3 = transpose_4x4_bytes_v36(w1_hi, sub);

                float d[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, pb0, pb1, d);
                o_acc[mt][0] = fmaf(d[0], psc0_q, o_acc[mt][0]);
                o_acc[mt][1] = fmaf(d[1], psc1_q, o_acc[mt][1]);
                o_acc[mt][2] = fmaf(d[2], psc0_q, o_acc[mt][2]);
                o_acc[mt][3] = fmaf(d[3], psc1_q, o_acc[mt][3]);
            }
        }

        if (kt + 1 < kv_tiles) {
            if (tid < 32) {
                s_kpos[0][tid] = s_kpos[1][tid];
                s_ksc[0][tid] = s_ksc[1][tid];
                s_vsc[0][tid] = s_vsc[1][tid];
            }
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
            __syncthreads();
        }
    }

    // Epilogue: transpose O^T -> [8, 64] inside s_mem.out_ep[warp] (overlays s_mem.kv[0], 0 extra SMEM!),
    // apply BF16 sigmoid gate, and emit NVFP4 block-16 swizzled scales + packed bytes.
    const float inv_l0 = 1.0f / fmaxf(s_lsum[t << 1], 1e-6f);
    const float inv_l1 = 1.0f / fmaxf(s_lsum[(t << 1) + 1], 1e-6f);
    const int qh0 = kvh * 8 + (t << 1);
    const int qh1 = qh0 + 1;
    const __nv_bfloat16* gate0 = q_and_gate + ((size_t)b * 16 + qh0) * 512 + 256;
    const __nv_bfloat16* gate1 = q_and_gate + ((size_t)b * 16 + qh1) * 512 + 256;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int d_lo = (warp << 6) + (mt << 4) + g;
        const int d_hi = d_lo + 8;
        s_mem.out_ep[warp][t << 1][(mt << 4) + g]          = (o_acc[mt][0] * inv_l0) * sigmoid_f(__bfloat162float(gate0[d_lo]));
        s_mem.out_ep[warp][(t << 1) + 1][(mt << 4) + g]    = (o_acc[mt][1] * inv_l1) * sigmoid_f(__bfloat162float(gate1[d_lo]));
        s_mem.out_ep[warp][t << 1][(mt << 4) + g + 8]      = (o_acc[mt][2] * inv_l0) * sigmoid_f(__bfloat162float(gate0[d_hi]));
        s_mem.out_ep[warp][(t << 1) + 1][(mt << 4) + g + 8]= (o_acc[mt][3] * inv_l1) * sigmoid_f(__bfloat162float(gate1[d_hi]));
    }
    __syncwarp();

    const size_t pk_base = (size_t)ob * 2048 + (size_t)qh_g * 128;
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const int lc0 = (pair << 4) + (t << 1);
        const int lc1 = lc0 + 8;
        const int d0 = (warp << 6) + lc0;
        const int d1 = d0 + 8;
        const int k_block = (qh_g << 4) + (warp << 2) + pair;
        const size_t tile_k = (size_t)(k_block >> 2);
        const size_t k_inner = (size_t)(k_block & 3);

        const float r0 = s_mem.out_ep[warp][g][lc0];
        const float r1 = s_mem.out_ep[warp][g][lc0 + 1];
        const float r2 = s_mem.out_ep[warp][g][lc1];
        const float r3 = s_mem.out_ep[warp][g][lc1 + 1];
        float amax = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        const uint8_t sc = f32_to_fp8_e4m3_sm120((act_ts > 0.0f) ? ((amax * (1.0f / 6.0f)) / act_ts) : 0.0f);
        if (t == 0 && ob < rows_padded) {
            const size_t sw = ((size_t)(ob >> 7) * 64 + tile_k) * 512
                + (size_t)(ob & 31) * 16 + (size_t)((ob & 127) >> 5) * 4 + k_inner;
            dst_swz[sw] = sc;
        }
        if (ob < M_padded) {
            const float eff = fp8x2_to_f2((uint16_t)sc).x * act_ts;
            const float inv = (eff > 1e-30f) ? (1.0f / eff) : 0.0f;
            dst_packed[pk_base + (d0 >> 1)] = encode_e2m1x2_hw_sm120(r0 * inv, r1 * inv);
            dst_packed[pk_base + (d1 >> 1)] = encode_e2m1x2_hw_sm120(r2 * inv, r3 * inv);
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// Wave 4B: Chunk-32 TC GDN Prep + 1-Warp (512-CTA) Chunk-32 GDN Recurrence
// - Doubles GDN recurrence chunk size (16 -> 32): 2x fewer sequential state updates,
//   2x fewer movmatrix conversions, 2x fewer S rescales, fits byte-for-byte in v27_ws_*!
// - 1-warp (32-thread) recurrence at Grid (16, 32, 1) = 512 CTAs: cuts 188-SM peak
//   load from 32 -> 24 V-cols/SM (kills 68-SM wave quantization tail!) and eliminates
//   all __syncthreads() barriers!
// - Uses hardware `ldmatrix.sync.aligned.m8n8.x4.trans` directly on `s_kh[32][136]`:
//   zero `s_kth` SMEM, zero scalar byte transpose!
// ============================================================================
static constexpr int V36_GDN_CK = 32;
static constexpr int V36_GDN_LD = 136;

__device__ __forceinline__ void ldmatrix_m8n8_x4_bf16_v36(
    const void* smem_ptr, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_m8n8_x4_trans_bf16_v36(
    const void* smem_ptr, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(addr)
    );
}

// Grid: (num_chunks32, 16, 1), Block: (128, 1, 1). Exact 12-arg signature match with chunk16_prep!
extern "C" __global__ __launch_bounds__(128, 3) void gdn_prefill_tc_chunk32_prep_bf16ws_v36_sm120(
    const __nv_bfloat16* __restrict__ qkv,       // [B, 8192] bf16
    const float* __restrict__ a_proj,            // [B, 32] f32
    const float* __restrict__ b_proj,            // [B, 32] f32
    const __nv_bfloat16* __restrict__ A_log,     // [32] bf16
    const __nv_bfloat16* __restrict__ dt_bias,   // [32] bf16
    __nv_bfloat16* __restrict__ ws_q,            // [num_chunks32, 16, 32, 128] bf16
    __nv_bfloat16* __restrict__ ws_k,            // [num_chunks32, 16, 32, 128] bf16
    float* __restrict__ ws_g,                    // [num_chunks32, 32, 32] f32
    __nv_bfloat16* __restrict__ ws_solve,        // [num_chunks32, 32, 32, 32] bf16
    __nv_bfloat16* __restrict__ ws_mqk,          // [num_chunks32, 32, 32, 32] bf16
    int B,
    int num_chunks
) {
    // s_qk_or_t: 17,408 B (s_q + s_k during TC KK^T/QK^T, then s_T[2][32][33] during solve = 0 spills!)
    // + s_L[2][32][33] (8,448 B) + s_G/s_beta (512 B) = 26,368 B (< 33 KB -> 3 CTAs/SM!).
    __shared__ __align__(16) union {
        struct {
            __nv_bfloat16 q[V36_GDN_CK][V36_GDN_LD];
            __nv_bfloat16 k[V36_GDN_CK][V36_GDN_LD];
        } qk;
        float tmat[2][V36_GDN_CK][V36_GDN_CK + 1];
    } s_buf;
    __shared__ __align__(16) float s_L[2][V36_GDN_CK][V36_GDN_CK + 1];
    __shared__ float s_G[2][V36_GDN_CK];
    __shared__ float s_beta[2][V36_GDN_CK];

    pdl_wait_primary();

    const int chunk = blockIdx.x;
    const int kh = blockIdx.y;
    const int t0 = chunk * V36_GDN_CK;
    const int c_len = min(V36_GDN_CK, B - t0);
    if (chunk >= num_chunks || kh >= 16 || c_len <= 0) {
        pdl_launch_dependents();
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int vh0 = kh << 1;
    const size_t hb0 = (size_t)chunk * 32 + vh0;

    // Warps 0 and 1 compute 32-element cumulative G and beta for vh0 and vh1 in parallel.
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
        s_G[warp][lane] = gv;
        s_beta[warp][lane] = bv;
        ws_g[(hb0 + warp) * V36_GDN_CK + lane] = gv;
    }

    // Load & L2-normalize Q and K (32 rows / 4 warps = 8 rows/warp), store BF16 to SMEM + ws_q/ws_k.
    #pragma unroll 1
    for (int i = warp; i < V36_GDN_CK; i += 4) {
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
        const __nv_bfloat162 q01_b = __floats2bfloat162_rn(qn.x, qn.y);
        const __nv_bfloat162 q23_b = __floats2bfloat162_rn(qn.z, qn.w);
        const __nv_bfloat162 k01_b = __floats2bfloat162_rn(kn.x, kn.y);
        const __nv_bfloat162 k23_b = __floats2bfloat162_rn(kn.z, kn.w);
        const uint2 qv = make_uint2(*reinterpret_cast<const uint32_t*>(&q01_b), *reinterpret_cast<const uint32_t*>(&q23_b));
        const uint2 kv = make_uint2(*reinterpret_cast<const uint32_t*>(&k01_b), *reinterpret_cast<const uint32_t*>(&k23_b));
        *reinterpret_cast<uint2*>(&s_buf.qk.q[i][lane << 2]) = qv;
        *reinterpret_cast<uint2*>(&s_buf.qk.k[i][lane << 2]) = kv;
        const size_t off = (((size_t)chunk * 16 + kh) * V36_GDN_CK + i) * 128 + (lane << 2);
        *reinterpret_cast<uint2*>(ws_q + off) = qv;
        *reinterpret_cast<uint2*>(ws_k + off) = kv;
    }
    __syncthreads();

    // Compute 32x32 KK^T and QK^T using native BF16 Tensor Cores (4 warps = 2 row tiles x 2 col-pair tiles).
    {
        const int wm = warp >> 1; // 0..1 (rows 0..15 or 16..31)
        const int wn = warp & 1;  // 0..1 (cols 0..15 or 16..31)
        const int r_base = wm << 4;
        const int c_base = wn << 4;
        float kk[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float qk[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        const int m_idx = lane >> 3;
        const int lr = lane & 7;
        const int a_row = r_base + ((m_idx & 1) << 3) + lr;
        const int a_col_off = (m_idx >> 1) << 3;

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d0 = ks << 4;
            uint32_t ak0, ak1, ak2, ak3, aq0, aq1, aq2, aq3;
            ldmatrix_m8n8_x4_bf16_v36(&s_buf.qk.k[a_row][d0 + a_col_off], ak0, ak1, ak2, ak3);
            ldmatrix_m8n8_x4_bf16_v36(&s_buf.qk.q[a_row][d0 + a_col_off], aq0, aq1, aq2, aq3);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int col_r = c_base + (nt << 3) + g;
                const uint32_t bk0 = ld_bf16x2_v27(&s_buf.qk.k[col_r][d0 + (tq << 1)]);
                const uint32_t bk1 = ld_bf16x2_v27(&s_buf.qk.k[col_r][d0 + 8 + (tq << 1)]);
                mma_m16n8k16_bf16_f32_sm120(ak0, ak1, ak2, ak3, bk0, bk1, kk[nt]);
                mma_m16n8k16_bf16_f32_sm120(aq0, aq1, aq2, aq3, bk0, bk1, qk[nt]);
            }
        }

        const int i_lo = r_base + g;
        const int i_hi = i_lo + 8;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const float gi_lo = s_G[h][i_lo];
            const float gi_hi = s_G[h][i_hi];
            const float bi_lo = s_beta[h][i_lo];
            const float bi_hi = s_beta[h][i_hi];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int j0 = c_base + (nt << 3) + (tq << 1);
                const int j1 = j0 + 1;
                const float gj0 = s_G[h][j0];
                const float gj1 = s_G[h][j1];
                const float e_lo0 = __expf(gi_lo - gj0);
                const float e_lo1 = __expf(gi_lo - gj1);
                const float e_hi0 = __expf(gi_hi - gj0);
                const float e_hi1 = __expf(gi_hi - gj1);
                s_L[h][i_lo][j0] = (j0 < i_lo && i_lo < c_len) ? (bi_lo * e_lo0 * kk[nt][0]) : 0.0f;
                s_L[h][i_lo][j1] = (j1 < i_lo && i_lo < c_len) ? (bi_lo * e_lo1 * kk[nt][1]) : 0.0f;
                s_L[h][i_hi][j0] = (j0 < i_hi && i_hi < c_len) ? (bi_hi * e_hi0 * kk[nt][2]) : 0.0f;
                s_L[h][i_hi][j1] = (j1 < i_hi && i_hi < c_len) ? (bi_hi * e_hi1 * kk[nt][3]) : 0.0f;

                __nv_bfloat16* mqk_lo = ws_mqk + ((hb0 + h) * V36_GDN_CK + i_lo) * V36_GDN_CK;
                __nv_bfloat16* mqk_hi = ws_mqk + ((hb0 + h) * V36_GDN_CK + i_hi) * V36_GDN_CK;
                *reinterpret_cast<__nv_bfloat162*>(mqk_lo + j0) = __floats2bfloat162_rn(
                    (j0 <= i_lo && i_lo < c_len) ? (e_lo0 * qk[nt][0]) : 0.0f,
                    (j1 <= i_lo && i_lo < c_len) ? (e_lo1 * qk[nt][1]) : 0.0f
                );
                *reinterpret_cast<__nv_bfloat162*>(mqk_hi + j0) = __floats2bfloat162_rn(
                    (j0 <= i_hi && i_hi < c_len) ? (e_hi0 * qk[nt][2]) : 0.0f,
                    (j1 <= i_hi && i_hi < c_len) ? (e_hi1 * qk[nt][3]) : 0.0f
                );
            }
        }
    }
    __syncthreads();

    // Warps 0 and 1 solve (I + L) T = I for 32x32 lower-triangular L in SMEM (0 local-mem spills!).
    if (warp < 2) {
        const int j = lane; // 0..31 (all 32 columns in parallel!)
        const float bj = (j < c_len) ? s_beta[warp][j] : 0.0f;
        #pragma unroll 1
        for (int i = 0; i < V36_GDN_CK; ++i) {
            float val = 0.0f;
            if (i == j) {
                val = 1.0f;
            } else if (i > j) {
                float sum = 0.0f;
                for (int m = j; m < i; ++m) {
                    sum = fmaf(s_L[warp][i][m], s_buf.tmat[warp][m][j], sum);
                }
                val = -sum;
            }
            s_buf.tmat[warp][i][j] = val;
            ws_solve[((hb0 + warp) * V36_GDN_CK + i) * V36_GDN_CK + j] =
                (i < c_len && j < c_len) ? __float2bfloat16_rn(val * bj) : __float2bfloat16_rn(0.0f);
        }
    }

    pdl_launch_dependents();
}

// Grid: (16, 32, 1) = 512 CTAs, Block: (64, 1, 1) = 2 warps Split-K across K=128
// (512 * 2 / 188 = 5.45 warps/SM -> 100% saturates all 4 SM warp schedulers, halves registers
// 150 -> ~76 regs, 2x faster cooperative L2 loads + 2x shorter P/QS/S MMA loops!).
// Exact 12-arg signature match with gdn_recur_2warp_bf16ws_v34_sm120!
extern "C" __global__ __launch_bounds__(64, 3) void gdn_recur_2warp_splitk_chunk32_bf16ws_v36_sm120(
    const __nv_bfloat16* __restrict__ ws_q,        // [num_chunks32, 16, 32, 128] bf16
    const __nv_bfloat16* __restrict__ ws_k,        // [num_chunks32, 16, 32, 128] bf16
    const float* __restrict__ ws_g,                // [num_chunks32, 32, 32] f32
    const __nv_bfloat16* __restrict__ ws_solve,    // [num_chunks32, 32, 32, 32] bf16
    const __nv_bfloat16* __restrict__ ws_mqk,      // [num_chunks32, 32, 32, 32] bf16
    const __nv_bfloat16* __restrict__ qkv,         // [B, 8192] bf16 (V at 4096 + vh * 128)
    const float* __restrict__ z,                   // [B, 32, 128] (unused: raw y out)
    const __nv_bfloat16* __restrict__ norm_w,      // must be nullptr
    __nv_bfloat16* __restrict__ ssm_state,         // [32, 128, 128] bf16 [k][v] (in/out)
    __nv_bfloat16* __restrict__ out,               // [B, 32, 128] bf16 raw y
    int B,
    int num_chunks
) {
    // 25,728 B static SMEM -> 3 CTAs/SM = 6 warps/SM!
    __shared__ __align__(16) __nv_bfloat16 s_kh[V36_GDN_CK][V36_GDN_LD];
    __shared__ __align__(16) __nv_bfloat16 s_qh[V36_GDN_CK][V36_GDN_LD];
    __shared__ __align__(16) __nv_bfloat16 s_solh[V36_GDN_CK][V36_GDN_CK];
    __shared__ __align__(16) __nv_bfloat16 s_mqkh[V36_GDN_CK][V36_GDN_CK];
    __shared__ __align__(16) float s_pq[2][32][16]; // 4,096 B Split-K reduction of (p0,p1,q0,q1)
    __shared__ float s_G[V36_GDN_CK];

    pdl_wait_primary();

    const int v_tile = blockIdx.x;
    const int vh = blockIdx.y;
    if (B <= 0 || num_chunks <= 0 || gridDim.x != 16u || gridDim.y != 32u ||
        blockDim.x != 64u || gridDim.z != 1u || norm_w != nullptr) {
        pdl_launch_dependents();
        return;
    }

    const int kh = vh >> 1;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0 -> K=0..63, 1 -> K=64..127
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int m_idx = lane >> 3;
    const int lr = lane & 7;
    const int k_warp_off = warp << 6; // 0 or 64
    const int v_col = v_tile * 8 + (tq << 1);
    const float q_scale = rsqrtf(128.0f);
    __nv_bfloat16* head_state = ssm_state + (size_t)vh * (128 * 128);
    const __nv_bfloat16* v_head = qkv + 4096 + vh * 128 + v_col;
    __nv_bfloat16* out_head = out + (size_t)vh * 128 + v_col;

    // Each warp holds HALF of S (4 K-tiles = ONLY 16 floats/thread!).
    float s_acc[4][4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int k0 = k_warp_off + mt * 16 + g;
        const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(head_state + (size_t)k0 * 128 + v_col));
        const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(head_state + (size_t)(k0 + 8) * 128 + v_col));
        s_acc[mt][0] = lo.x; s_acc[mt][1] = lo.y;
        s_acc[mt][2] = hi.x; s_acc[mt][3] = hi.y;
    }

    const int norm_r = ((m_idx & 1) << 3) + lr;
    const int norm_c = (m_idx >> 1) << 3;
    const int trans_r = ((m_idx >> 1) << 3) + lr;
    const int trans_c = (m_idx & 1) << 3;

    #pragma unroll 1
    for (int c = 0; c < num_chunks; ++c) {
        const int t0 = c * V36_GDN_CK;
        const int c_len = min(V36_GDN_CK, B - t0);
        if (c_len <= 0) break;
        const size_t kq_base = ((size_t)c * 16 + kh) * (V36_GDN_CK * 128);
        const size_t hb = (size_t)c * 32 + vh;

        float2 v0_lo = make_float2(0.0f, 0.0f), v0_hi = v0_lo;
        float2 v1_lo = make_float2(0.0f, 0.0f), v1_hi = v1_lo;
        if (g < c_len)      v0_lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v_head + (size_t)(t0 + g) * 8192));
        if (g + 8 < c_len)  v0_hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v_head + (size_t)(t0 + g + 8) * 8192));
        if (g + 16 < c_len) v1_lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v_head + (size_t)(t0 + g + 16) * 8192));
        if (g + 24 < c_len) v1_hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(v_head + (size_t)(t0 + g + 24) * 8192));

        // 2 warps cooperatively load ws_k & ws_q (8 uint4 passes/thread -> 2x faster!).
        #pragma unroll 4
        for (int pass = 0; pass < 8; ++pass) {
            const int u = pass * 64 + tid; // 0..511
            const int t = u >> 4;          // 0..31
            const int d = (u & 15) << 3;   // 0, 8, ..., 120
            *reinterpret_cast<uint4*>(&s_kh[t][d]) =
                *reinterpret_cast<const uint4*>(ws_k + kq_base + (size_t)t * 128 + d);
            *reinterpret_cast<uint4*>(&s_qh[t][d]) =
                *reinterpret_cast<const uint4*>(ws_q + kq_base + (size_t)t * 128 + d);
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int u = pass * 64 + tid; // 0..127
            const int i = u >> 2;          // 0..31
            const int j8 = (u & 3) << 3;
            *reinterpret_cast<uint4*>(&s_solh[i][j8]) =
                *reinterpret_cast<const uint4*>(ws_solve + (hb * V36_GDN_CK + i) * V36_GDN_CK + j8);
            *reinterpret_cast<uint4*>(&s_mqkh[i][j8]) =
                *reinterpret_cast<const uint4*>(ws_mqk + (hb * V36_GDN_CK + i) * V36_GDN_CK + j8);
        }
        if (tid < V36_GDN_CK) s_G[tid] = ws_g[hb * V36_GDN_CK + tid];
        __syncthreads();

        // Each warp computes HALF of K=128 in parallel (4 K-steps -> 2x faster!).
        float p0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float p1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float q0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float q1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t bh0, bh1, a0, a1, a2, a3;
            const int d0 = k_warp_off + (ks << 4);
            acc_to_bfrag_bf16_v34(s_acc[ks], bh0, bh1);
            ldmatrix_m8n8_x4_bf16_v36(&s_kh[norm_r][d0 + norm_c], a0, a1, a2, a3);
            mma_m16n8k16_bf16_f32_sm120(a0, a1, a2, a3, bh0, bh1, p0);
            ldmatrix_m8n8_x4_bf16_v36(&s_kh[16 + norm_r][d0 + norm_c], a0, a1, a2, a3);
            mma_m16n8k16_bf16_f32_sm120(a0, a1, a2, a3, bh0, bh1, p1);
            ldmatrix_m8n8_x4_bf16_v36(&s_qh[norm_r][d0 + norm_c], a0, a1, a2, a3);
            mma_m16n8k16_bf16_f32_sm120(a0, a1, a2, a3, bh0, bh1, q0);
            ldmatrix_m8n8_x4_bf16_v36(&s_qh[16 + norm_r][d0 + norm_c], a0, a1, a2, a3);
            mma_m16n8k16_bf16_f32_sm120(a0, a1, a2, a3, bh0, bh1, q1);
        }

        // Exchange & sum Split-K halves across warp 0 & warp 1 via 4 KB SMEM.
        *reinterpret_cast<float4*>(&s_pq[warp][lane][0])  = make_float4(p0[0], p0[1], p0[2], p0[3]);
        *reinterpret_cast<float4*>(&s_pq[warp][lane][4])  = make_float4(p1[0], p1[1], p1[2], p1[3]);
        *reinterpret_cast<float4*>(&s_pq[warp][lane][8])  = make_float4(q0[0], q0[1], q0[2], q0[3]);
        *reinterpret_cast<float4*>(&s_pq[warp][lane][12]) = make_float4(q1[0], q1[1], q1[2], q1[3]);
        __syncthreads();

        const int peer = warp ^ 1;
        const float4 op0 = *reinterpret_cast<const float4*>(&s_pq[peer][lane][0]);
        const float4 op1 = *reinterpret_cast<const float4*>(&s_pq[peer][lane][4]);
        const float4 oq0 = *reinterpret_cast<const float4*>(&s_pq[peer][lane][8]);
        const float4 oq1 = *reinterpret_cast<const float4*>(&s_pq[peer][lane][12]);
        p0[0] += op0.x; p0[1] += op0.y; p0[2] += op0.z; p0[3] += op0.w;
        p1[0] += op1.x; p1[1] += op1.y; p1[2] += op1.z; p1[3] += op1.w;
        q0[0] += oq0.x; q0[1] += oq0.y; q0[2] += oq0.z; q0[3] += oq0.w;
        q1[0] += oq1.x; q1[1] += oq1.y; q1[2] += oq1.z; q1[3] += oq1.w;

        const float g_last = s_G[c_len - 1];
        const float g0_lo = s_G[g],      g0_hi = s_G[g + 8];
        const float g1_lo = s_G[g + 16], g1_hi = s_G[g + 24];
        const float pre0_lo = __expf(g0_lo), pre0_hi = __expf(g0_hi);
        const float pre1_lo = __expf(g1_lo), pre1_hi = __expf(g1_hi);
        const float suf0_lo = __expf(g_last - g0_lo), suf0_hi = __expf(g_last - g0_hi);
        const float suf1_lo = __expf(g_last - g1_lo), suf1_hi = __expf(g_last - g1_hi);

        p0[0] = v0_lo.x - pre0_lo * p0[0]; p0[1] = v0_lo.y - pre0_lo * p0[1];
        p0[2] = v0_hi.x - pre0_hi * p0[2]; p0[3] = v0_hi.y - pre0_hi * p0[3];
        p1[0] = v1_lo.x - pre1_lo * p1[0]; p1[1] = v1_lo.y - pre1_lo * p1[1];
        p1[2] = v1_hi.x - pre1_hi * p1[2]; p1[3] = v1_hi.y - pre1_hi * p1[3];

        uint32_t r0_b0, r0_b1, r1_b0, r1_b1, a0, a1, a2, a3;
        acc_to_bfrag_bf16_v34(p0, r0_b0, r0_b1);
        acc_to_bfrag_bf16_v34(p1, r1_b0, r1_b1);

        float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        ldmatrix_m8n8_x4_bf16_v36(&s_solh[norm_r][norm_c], a0, a1, a2, a3);
        mma_m16n8k16_bf16_f32_sm120(a0, a1, a2, a3, r0_b0, r0_b1, d0);
        ldmatrix_m8n8_x4_bf16_v36(&s_solh[16 + norm_r][norm_c], a0, a1, a2, a3);
        mma_m16n8k16_bf16_f32_sm120(a0, a1, a2, a3, r0_b0, r0_b1, d1);
        ldmatrix_m8n8_x4_bf16_v36(&s_solh[16 + norm_r][16 + norm_c], a0, a1, a2, a3);
        mma_m16n8k16_bf16_f32_sm120(a0, a1, a2, a3, r1_b0, r1_b1, d1);

        uint32_t d0_b0, d0_b1, d1_b0, d1_b1;
        acc_to_bfrag_bf16_v34(d0, d0_b0, d0_b1);
        acc_to_bfrag_bf16_v34(d1, d1_b0, d1_b1);

        // Warp 0 computes & stores Y0 (rows 0..15) while Warp 1 computes & stores Y1 (rows 16..31) in parallel!
        if (warp == 0) {
            q0[0] *= pre0_lo; q0[1] *= pre0_lo; q0[2] *= pre0_hi; q0[3] *= pre0_hi;
            ldmatrix_m8n8_x4_bf16_v36(&s_mqkh[norm_r][norm_c], a0, a1, a2, a3);
            mma_m16n8k16_bf16_f32_sm120(a0, a1, a2, a3, d0_b0, d0_b1, q0);
            if (g < c_len)
                *reinterpret_cast<__nv_bfloat162*>(out_head + (size_t)(t0 + g) * 4096) =
                    __floats2bfloat162_rn(q0[0] * q_scale, q0[1] * q_scale);
            if (g + 8 < c_len)
                *reinterpret_cast<__nv_bfloat162*>(out_head + (size_t)(t0 + g + 8) * 4096) =
                    __floats2bfloat162_rn(q0[2] * q_scale, q0[3] * q_scale);
        } else {
            q1[0] *= pre1_lo; q1[1] *= pre1_lo; q1[2] *= pre1_hi; q1[3] *= pre1_hi;
            ldmatrix_m8n8_x4_bf16_v36(&s_mqkh[16 + norm_r][norm_c], a0, a1, a2, a3);
            mma_m16n8k16_bf16_f32_sm120(a0, a1, a2, a3, d0_b0, d0_b1, q1);
            ldmatrix_m8n8_x4_bf16_v36(&s_mqkh[16 + norm_r][16 + norm_c], a0, a1, a2, a3);
            mma_m16n8k16_bf16_f32_sm120(a0, a1, a2, a3, d1_b0, d1_b1, q1);
            if (g + 16 < c_len)
                *reinterpret_cast<__nv_bfloat162*>(out_head + (size_t)(t0 + g + 16) * 4096) =
                    __floats2bfloat162_rn(q1[0] * q_scale, q1[1] * q_scale);
            if (g + 24 < c_len)
                *reinterpret_cast<__nv_bfloat162*>(out_head + (size_t)(t0 + g + 24) * 4096) =
                    __floats2bfloat162_rn(q1[2] * q_scale, q1[3] * q_scale);
        }

        // Each warp updates its OWN 4 K-tiles of S in parallel via hardware ldmatrix.x4.trans!
        d0[0] *= suf0_lo; d0[1] *= suf0_lo; d0[2] *= suf0_hi; d0[3] *= suf0_hi;
        d1[0] *= suf1_lo; d1[1] *= suf1_lo; d1[2] *= suf1_hi; d1[3] *= suf1_hi;
        acc_to_bfrag_bf16_v34(d0, d0_b0, d0_b1);
        acc_to_bfrag_bf16_v34(d1, d1_b0, d1_b1);
        const float decay = __expf(g_last);
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            s_acc[mt][0] *= decay; s_acc[mt][1] *= decay;
            s_acc[mt][2] *= decay; s_acc[mt][3] *= decay;
            const int d_base = k_warp_off + (mt << 4);
            ldmatrix_m8n8_x4_trans_bf16_v36(&s_kh[trans_r][d_base + trans_c], a0, a1, a2, a3);
            mma_m16n8k16_bf16_f32_sm120(a0, a1, a2, a3, d0_b0, d0_b1, s_acc[mt]);
            ldmatrix_m8n8_x4_trans_bf16_v36(&s_kh[16 + trans_r][d_base + trans_c], a0, a1, a2, a3);
            mma_m16n8k16_bf16_f32_sm120(a0, a1, a2, a3, d1_b0, d1_b1, s_acc[mt]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        const int k0 = k_warp_off + mt * 16 + g;
        *reinterpret_cast<__nv_bfloat162*>(head_state + (size_t)k0 * 128 + v_col) =
            __floats2bfloat162_rn(s_acc[mt][0], s_acc[mt][1]);
        *reinterpret_cast<__nv_bfloat162*>(head_state + (size_t)(k0 + 8) * 128 + v_col) =
            __floats2bfloat162_rn(s_acc[mt][2], s_acc[mt][3]);
    }

    pdl_launch_dependents();
}

// ============================================================================
// Wave 4D: 1-Pass BM=32 FP8 QSA Indexer (256 threads = 2 query-halves x 4 heads)
// - Reads pooled_k_fp8 ONCE (NEVER 2-3 passes even on repeated-line 1M needle prompts!)
//   with register-overlapped uint4 prefetch (`p_k` = 4 regs!) of 32 blocks/tile.
// - 2x fewer pooled_k_fp8 reads vs BM=16 v35 (8.2 GB vs 16.4 GB/layer at 1M!).
// - Half the registers (~96 vs 212 regs -> 2 CTAs/SM = 512 threads/SM!).
// - Positive-float 128-bin `s_hi_hist[32][128]` (16 KB) with ZERO SMEM atomics in Pass 1:
//   all 32 lanes of each warp own a unique row -> `__match_any_sync` warp aggregation!
// - 256 threads scan `cta_keys` 2x faster in Phase B + SMEM bitonic sort ascending.
// Grid: (bm32_grid, 1, 1), Block: (256, 1, 1). Exact 11-arg signature match with v35!
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 2) void qsa_indexer_score_topk_tc_fp8_bm32_1pass_v36_sm120(
    const __nv_bfloat16* __restrict__ idx_q,       // [B, 4, 128] bf16
    const uint8_t* __restrict__ pooled_k_fp8,      // [num_slots, max_blocks, 128] fp8 e4m3
    const float* __restrict__ pooled_k_scales,     // [num_slots, max_blocks] f32
    const int32_t* __restrict__ positions,         // [B]
    const int32_t* __restrict__ row_slot,          // [B] (nullable -> slot 0)
    uint16_t* __restrict__ score_scratch_u16,      // [gridDim.x, 32, score_stride] u16
    int32_t* __restrict__ selected_blocks,         // [B, 512]
    int32_t* __restrict__ num_selected,            // [B]
    int max_blocks,
    int score_stride,
    int B
) {
    // Static SMEM: 21,504 (s_phase) + 16,384 (s_hi_hist[32][128]) + 1,100 (meta) = 39.0 KB (< 48 KB -> 2 CTAs/SM!).
    __shared__ __align__(16) union {
        struct {
            uint32_t k[32][32];                    // 4,096 B
            float hscore[2][4][16][34];            // 17,408 B (+2 pad = 0 bank conflicts)
        } score;
        uint32_t q_stage[2][4][16][32];            // 16,384 B (overlays score during Q quant!)
        struct {
            uint32_t lo_hist[256];
            int32_t sel[V26_QSA_SEL];
            int32_t eq_hi_blk[3072];
            uint8_t eq_hi_lo[3072];
        } select;
    } s_phase;
    __shared__ __align__(16) uint32_t s_hi_hist[32][128]; // 16 KB (positive float hi = 0..127!)
    __shared__ __align__(16) float s_qsc[2][4][16];
    __shared__ __align__(16) float s_ksc[32];
    __shared__ int32_t s_nb[32];
    __shared__ int32_t s_slot[32];
    __shared__ uint8_t s_is_sparse[32];
    __shared__ int32_t s_pick[2];
    __shared__ int32_t s_tile_meta[2];
    __shared__ int32_t s_gt_cnt;
    __shared__ int32_t s_eq_hi_cnt;
    __shared__ int32_t s_rem_eq;

    pdl_wait_primary();

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int hq = warp >> 2;    // 0..1 (16 queries per half -> 32 queries/CTA)
    const int head = warp & 3;   // 0..3 (QSA head)
    const int g = lane >> 2;
    const int t = lane & 3;
    uint16_t* cta_keys = score_scratch_u16 + (size_t)blockIdx.x * 32u * (size_t)score_stride;

    #pragma unroll 1
    for (int q_base = blockIdx.x * 32; q_base < B; q_base += gridDim.x * 32) {
        const int q_cnt = min(32, B - q_base);
        if (tid < 32) {
            if (tid < q_cnt) {
                const int p = positions[q_base + tid];
                const int sl = (row_slot != nullptr) ? row_slot[q_base + tid] : 0;
                const int seq_len = max(1, min(p + 1, max_blocks * 4));
                s_nb[tid] = (seq_len + 3) >> 2;
                s_slot[tid] = sl;
                s_is_sparse[tid] = (seq_len > V26_QSA_DENSE_LEN) ? 1u : 0u;
            } else {
                s_nb[tid] = 0;
                s_slot[tid] = 0;
                s_is_sparse[tid] = 0u;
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

        for (int r = 0; r < q_cnt; ++r) {
            if (!s_is_sparse[r]) {
                const int nb = s_nb[r];
                int32_t* sel = selected_blocks + (size_t)(q_base + r) * V26_QSA_SEL;
                for (int j = tid; j < V26_QSA_SEL; j += 256) {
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

        // Zero s_hi_hist[32][128] (4096 u32 / 256 threads = 16 stores/thread).
        #pragma unroll
        for (int p = 0; p < 16; ++p) {
            const int idx = p * 256 + tid;
            s_hi_hist[idx >> 7][idx & 127] = 0u;
        }
        __syncthreads();

        if (tile_slot >= 0) {
            // Quantize idx_q[32, 4, 128] BF16 -> FP8 ONCE and pin Q[16, 128] in 16 regs/warp!
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                const int row = (hq << 4) + r;
                uint32_t pk4 = 0u;
                float qsc = 0.0f;
                if (row < q_cnt && s_is_sparse[row]) {
                    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
                        idx_q + ((size_t)(q_base + row) * 4u + (size_t)head) * 128u + (size_t)(lane << 2)
                    ));
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 f0 = __bfloat1622float2(b2[0]);
                    const float2 f1 = __bfloat1622float2(b2[1]);
                    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    qsc = (amax > 1e-6f) ? (amax * (1.0f / 448.0f)) : 1.0f;
                    const float inv_qsc = (amax > 1e-6f) ? (448.0f / amax) : 1.0f;
                    pk4 = (uint32_t)f32_to_fp8_e4m3_sm120(f0.x * inv_qsc)
                        | ((uint32_t)f32_to_fp8_e4m3_sm120(f0.y * inv_qsc) << 8)
                        | ((uint32_t)f32_to_fp8_e4m3_sm120(f1.x * inv_qsc) << 16)
                        | ((uint32_t)f32_to_fp8_e4m3_sm120(f1.y * inv_qsc) << 24);
                }
                s_phase.q_stage[hq][head][r][lane] = pk4;
                if (lane == 0) s_qsc[hq][head][r] = qsc;
            }
            __syncthreads();

            uint32_t q_reg[4][4];
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int doff = (ks << 3) + t;
                q_reg[ks][0] = s_phase.q_stage[hq][head][g][doff];
                q_reg[ks][1] = s_phase.q_stage[hq][head][g + 8][doff];
                q_reg[ks][2] = s_phase.q_stage[hq][head][g][doff + 4];
                q_reg[ks][3] = s_phase.q_stage[hq][head][g + 8][doff + 4];
            }
            const float qsc_g0 = s_qsc[hq][head][g];
            const float qsc_g1 = s_qsc[hq][head][g + 8];
            __syncthreads();

            const uint8_t* pk = pooled_k_fp8 + (size_t)tile_slot * (size_t)max_blocks * 128u;
            const float* pksc = pooled_k_scales + (size_t)tile_slot * (size_t)max_blocks;
            const int sw_g = (g & 7) << 2;
            const int kr_ld = tid >> 3;           // 0..31
            const int c4_ld = tid & 7;            // 0..7
            const int sw_u32_ld = (c4_ld ^ (kr_ld & 7)) << 2;

            // Register-overlapped prefetch of first 32-block FP8 tile (ONLY 1 uint4/thread = 4 regs!).
            uint4 p_k = (kr_ld < nb_max)
                ? __ldg(reinterpret_cast<const uint4*>(pk + (size_t)kr_ld * 128u) + c4_ld)
                : make_uint4(0u, 0u, 0u, 0u);
            float p_ksc = (tid < 32 && tid < nb_max) ? __ldg(pksc + tid) : 0.0f;

            #pragma unroll 1
            for (int blk0 = 0; blk0 < nb_max; blk0 += 32) {
                *reinterpret_cast<uint4*>(&s_phase.score.k[kr_ld][sw_u32_ld]) = p_k;
                if (tid < 32) s_ksc[tid] = p_ksc;
                __syncthreads();

                // Issue next 32-block global prefetch BEFORE Tensor Core MMAs!
                const int next_blk0 = blk0 + 32;
                if (next_blk0 < nb_max) {
                    const int blk_n = next_blk0 + kr_ld;
                    p_k = (blk_n < nb_max)
                        ? __ldg(reinterpret_cast<const uint4*>(pk + (size_t)blk_n * 128u) + c4_ld)
                        : make_uint4(0u, 0u, 0u, 0u);
                    if (tid < 32) {
                        const int blk_s = next_blk0 + tid;
                        p_ksc = (blk_s < nb_max) ? __ldg(pksc + blk_s) : 0.0f;
                    }
                }

                float acc[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    acc[nt][0] = 0.0f; acc[nt][1] = 0.0f;
                    acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
                }
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int doff = (ks << 3) + t;
                    const int p0s = doff ^ sw_g;
                    const int p1s = (doff + 4) ^ sw_g;
                    const uint32_t a0 = q_reg[ks][0];
                    const uint32_t a1 = q_reg[ks][1];
                    const uint32_t a2 = q_reg[ks][2];
                    const uint32_t a3 = q_reg[ks][3];
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int kr = (nt << 3) + g;
                        const uint32_t b0 = s_phase.score.k[kr][p0s];
                        const uint32_t b1 = s_phase.score.k[kr][p1s];
                        mma_m16n8k32_e4m3_f32_v34(a0, a1, a2, a3, b0, b1, acc[nt]);
                    }
                }
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c = (nt << 3) + (t << 1);
                    s_phase.score.hscore[hq][head][g][c]         = fmaxf(acc[nt][0], 0.0f) * qsc_g0;
                    s_phase.score.hscore[hq][head][g][c + 1]     = fmaxf(acc[nt][1], 0.0f) * qsc_g0;
                    s_phase.score.hscore[hq][head][g + 8][c]     = fmaxf(acc[nt][2], 0.0f) * qsc_g1;
                    s_phase.score.hscore[hq][head][g + 8][c + 1] = fmaxf(acc[nt][3], 0.0f) * qsc_g1;
                }
                __syncthreads();

                // All 32 lanes of each warp own a UNIQUE row -> ZERO SMEM atomics via __match_any_sync!
                const float ksc_lane = s_ksc[lane];
                const int blk = blk0 + lane;
                #pragma unroll
                for (int pass = 0; pass < 4; ++pass) {
                    const int row = (pass << 3) + warp; // 0..31 (unique per warp!)
                    const int rhq = row >> 4;
                    const int rr = row & 15;
                    const bool active = (row < q_cnt) && (s_is_sparse[row] != 0u) && (blk < s_nb[row]);
                    uint32_t hi = 128u;
                    if (active) {
                        uint16_t key;
                        if (blk == s_nb[row] - 1) {
                            key = 0x7f80u;
                        } else {
                            const float raw = (s_phase.score.hscore[rhq][0][rr][lane]
                                             + s_phase.score.hscore[rhq][1][rr][lane]
                                             + s_phase.score.hscore[rhq][2][rr][lane]
                                             + s_phase.score.hscore[rhq][3][rr][lane])
                                             * ksc_lane;
                            const float sc = isfinite(raw) ? raw : 0.0f;
                            key = (uint16_t)(__float_as_uint(sc) >> 16);
                        }
                        cta_keys[(size_t)row * (size_t)score_stride + blk] = key;
                        hi = (uint32_t)(key >> 8) & 127u;
                    }
                    const uint32_t amask = __ballot_sync(0xffffffffu, active);
                    if (active) {
                        const uint32_t peers = __match_any_sync(amask, hi);
                        if (__ffs(peers) - 1 == lane) {
                            s_hi_hist[row][hi] += (uint32_t)__popc(peers);
                        }
                    }
                }
                __syncthreads();
            }
        } else {
            for (int r = 0; r < q_cnt; ++r) {
                if (!s_is_sparse[r]) continue;
                const int nb_r = s_nb[r];
                const uint8_t* pk = pooled_k_fp8 + (size_t)s_slot[r] * (size_t)max_blocks * 128u;
                const float* pksc = pooled_k_scales + (size_t)s_slot[r] * (size_t)max_blocks;
                const __nv_bfloat16* qrow = idx_q + (size_t)(q_base + r) * 512u;
                auto load_bf16x4 = [](const __nv_bfloat16* ptr) -> float4 {
                    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
                    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                    const float2 f0 = __bfloat1622float2(b2[0]);
                    const float2 f1 = __bfloat1622float2(b2[1]);
                    return make_float4(f0.x, f0.y, f1.x, f1.y);
                };
                const float4 q0 = load_bf16x4(qrow + 0u   + (lane << 2));
                const float4 q1 = load_bf16x4(qrow + 128u + (lane << 2));
                const float4 q2 = load_bf16x4(qrow + 256u + (lane << 2));
                const float4 q3 = load_bf16x4(qrow + 384u + (lane << 2));
                for (int blk = warp; blk < nb_r; blk += 8) {
                    const uint32_t raw4 = __ldg(reinterpret_cast<const uint32_t*>(pk + (size_t)blk * 128u) + lane);
                    const float2 k0 = fp8x2_to_f2((uint16_t)(raw4 & 0xffffu));
                    const float2 k1 = fp8x2_to_f2((uint16_t)(raw4 >> 16));
                    float d0 = warp_reduce_sum_all_sm120(q0.x * k0.x + q0.y * k0.y + q0.z * k1.x + q0.w * k1.y);
                    float d1 = warp_reduce_sum_all_sm120(q1.x * k0.x + q1.y * k0.y + q1.z * k1.x + q1.w * k1.y);
                    float d2 = warp_reduce_sum_all_sm120(q2.x * k0.x + q2.y * k0.y + q2.z * k1.x + q2.w * k1.y);
                    float d3 = warp_reduce_sum_all_sm120(q3.x * k0.x + q3.y * k0.y + q3.z * k1.x + q3.w * k1.y);
                    if (lane == 0) {
                        uint16_t key;
                        if (blk == nb_r - 1) {
                            key = 0x7f80u;
                        } else {
                            const float raw = (fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f)
                                             + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f)) * __ldg(pksc + blk);
                            const float sc = isfinite(raw) ? raw : 0.0f;
                            key = (uint16_t)(__float_as_uint(sc) >> 16);
                        }
                        cta_keys[(size_t)r * (size_t)score_stride + blk] = key;
                        atomicAdd(&s_hi_hist[r][(key >> 8) & 127u], 1u);
                    }
                }
                __syncthreads();
            }
        }

        // Phase B: 256-thread coalesced uint4 scan of cta_keys + SMEM bitonic sort ascending.
        #pragma unroll 1
        for (int r = 0; r < q_cnt; ++r) {
            if (!s_is_sparse[r]) continue;
            const int nb = s_nb[r];
            const uint16_t* keys = cta_keys + (size_t)r * (size_t)score_stride;
            int32_t* sel = selected_blocks + (size_t)(q_base + r) * V26_QSA_SEL;

            s_phase.select.lo_hist[tid] = 0u;
            s_phase.select.sel[tid] = 0x7fffffff;
            s_phase.select.sel[tid + 256] = 0x7fffffff;
            if (tid == 0) {
                int cum = 0;
                int digit = 127;
                for (; digit > 0; --digit) {
                    const int c = (int)s_hi_hist[r][digit];
                    if (cum + c >= V26_QSA_SEL) break;
                    cum += c;
                }
                s_pick[0] = digit;
                s_pick[1] = V26_QSA_SEL - cum;
                s_gt_cnt = 0;
                s_eq_hi_cnt = 0;
            }
            __syncthreads();
            const uint32_t hi_digit = (uint32_t)s_pick[0];
            int remaining = s_pick[1];

            auto process_key = [&](int blk, uint32_t k16) {
                const uint32_t hi = (k16 >> 8) & 127u;
                if (hi > hi_digit) {
                    const int pos = atomicAdd(&s_gt_cnt, 1);
                    if (pos < V26_QSA_SEL) s_phase.select.sel[pos] = blk;
                } else if (hi == hi_digit) {
                    const uint32_t lo = k16 & 255u;
                    atomicAdd(&s_phase.select.lo_hist[lo], 1u);
                    const int epos = atomicAdd(&s_eq_hi_cnt, 1);
                    if (epos < 3072) {
                        s_phase.select.eq_hi_blk[epos] = blk;
                        s_phase.select.eq_hi_lo[epos] = (uint8_t)lo;
                    }
                }
            };

            const int vec_nb = nb >> 3;
            const uint4* keys_v4 = reinterpret_cast<const uint4*>(keys);
            #pragma unroll 1
            for (int v = tid; v < vec_nb; v += 256) {
                const uint4 w = __ldg(keys_v4 + v);
                const int b0 = v << 3;
                process_key(b0 + 0, w.x & 0xffffu);
                process_key(b0 + 1, w.x >> 16);
                process_key(b0 + 2, w.y & 0xffffu);
                process_key(b0 + 3, w.y >> 16);
                process_key(b0 + 4, w.z & 0xffffu);
                process_key(b0 + 5, w.z >> 16);
                process_key(b0 + 6, w.w & 0xffffu);
                process_key(b0 + 7, w.w >> 16);
            }
            const int tail_blk = (vec_nb << 3) + tid;
            if (tail_blk < nb) {
                process_key(tail_blk, (uint32_t)__ldg(keys + tail_blk));
            }
            __syncthreads();

            if (tid == 0) {
                int cum = 0;
                int digit = 255;
                for (; digit > 0; --digit) {
                    const int c = (int)s_phase.select.lo_hist[digit];
                    if (cum + c >= remaining) break;
                    cum += c;
                }
                s_pick[0] = digit;
                s_pick[1] = remaining - cum;
                s_rem_eq = remaining - cum;
            }
            __syncthreads();
            const uint32_t lo_digit = (uint32_t)s_pick[0];
            const int eq_hi_cnt = s_eq_hi_cnt;

            if (eq_hi_cnt <= 3072) {
                for (int i = tid; i < eq_hi_cnt; i += 256) {
                    const uint32_t lo = (uint32_t)s_phase.select.eq_hi_lo[i];
                    if (lo > lo_digit) {
                        const int pos = atomicAdd(&s_gt_cnt, 1);
                        if (pos < V26_QSA_SEL) s_phase.select.sel[pos] = s_phase.select.eq_hi_blk[i];
                    } else if (lo == lo_digit) {
                        if (atomicSub(&s_rem_eq, 1) > 0) {
                            const int pos = atomicAdd(&s_gt_cnt, 1);
                            if (pos < V26_QSA_SEL) s_phase.select.sel[pos] = s_phase.select.eq_hi_blk[i];
                        }
                    }
                }
                __syncthreads();
            } else {
                // Exact DRAM tie-break fallback (1 single coalesced uint4 pass, ZERO pooled_k re-reads!).
                const uint32_t prefix = (hi_digit << 8) | lo_digit;
                auto finish_key = [&](int blk, uint32_t k16) {
                    if (((k16 >> 8) & 127u) == hi_digit) {
                        if ((k16 & 0x7fffu) > prefix) {
                            const int pos = atomicAdd(&s_gt_cnt, 1);
                            if (pos < V26_QSA_SEL) s_phase.select.sel[pos] = blk;
                        } else if ((k16 & 0x7fffu) == prefix) {
                            if (atomicSub(&s_rem_eq, 1) > 0) {
                                const int pos = atomicAdd(&s_gt_cnt, 1);
                                if (pos < V26_QSA_SEL) s_phase.select.sel[pos] = blk;
                            }
                        }
                    }
                };
                #pragma unroll 1
                for (int v = tid; v < vec_nb; v += 256) {
                    const uint4 w = __ldg(keys_v4 + v);
                    const int b0 = v << 3;
                    finish_key(b0 + 0, w.x & 0xffffu);
                    finish_key(b0 + 1, w.x >> 16);
                    finish_key(b0 + 2, w.y & 0xffffu);
                    finish_key(b0 + 3, w.y >> 16);
                    finish_key(b0 + 4, w.z & 0xffffu);
                    finish_key(b0 + 5, w.z >> 16);
                    finish_key(b0 + 6, w.w & 0xffffu);
                    finish_key(b0 + 7, w.w >> 16);
                }
                if (tail_blk < nb) {
                    finish_key(tail_blk, (uint32_t)__ldg(keys + tail_blk));
                }
                __syncthreads();
            }

            // 9-stage SMEM bitonic sort over 512 elements (256 threads = 1 pair/thread!).
            #pragma unroll
            for (int size = 2; size <= V26_QSA_SEL; size <<= 1) {
                #pragma unroll
                for (int stride = size >> 1; stride > 0; stride >>= 1) {
                    const int low = tid & (stride - 1);
                    const int pos = ((tid - low) << 1) | low;
                    const int partner = pos + stride;
                    const bool asc = ((pos & size) == 0);
                    const int32_t a = s_phase.select.sel[pos];
                    const int32_t b = s_phase.select.sel[partner];
                    if ((a > b) == asc) {
                        s_phase.select.sel[pos] = b;
                        s_phase.select.sel[partner] = a;
                    }
                    __syncthreads();
                }
            }

            sel[tid] = s_phase.select.sel[tid];
            sel[tid + 256] = s_phase.select.sel[tid + 256];
            if (tid == 0) num_selected[q_base + r] = V26_QSA_SEL;
            __syncthreads();
        }
        __syncthreads();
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
