// V30 (Blackwell sm_120a): decode / verify kernels with zero register spills.
//
//   1. ple_conv_record_history_v30_sm120 / 2. ple_conv_commit_history_v30_sm120: copy the 9-tap PLE
//      conv state plus the B new rows into a [9 + B, C] history, then copy rows adv .. adv + 8 back,
//      which is exactly the conv state after the first adv accepted rows (adv = 1..=16).
//   3. full_attn_decode_fp8_batched4_v30_sm120: full_attn_decode_fp8_tc_b8_v20_sm120 with 4 query
//      tokens (32 MMA rows) per CTA, so every FP8 K / V tile serves 4 tokens instead of 2.
//   4. fused_hc_down_up_mix_b16_v30_sm120, 5. gdn_in_proj_4way_conv_b16_v30_sm120,
//   6. fused_router_and_shared_gate_up_b16_v30_sm120, 7. fused_top8_and_shared_down_b16_v30_sm120,
//   8. lmhead_nvfp4_topk_b16_v30_sm120: the V21 / V19 / V18 kernels for B = 1..=16. Tokens 0..7
//      form slab 0 and tokens 8..15 slab 1; each decoded weight fragment (the m16n8k16 A operand)
//      feeds one MMA per slab, so B = 9..=16 reads every weight byte once. Slab 0 runs the exact
//      V17 instruction sequence, so B <= 8 results are bit-identical to the kernels they widen.
//   9. gdn_recur_2warp_v30_sm120: gdn_prefill_tc_chunk16_recur_v28_sm120 with 2 warps (16 value
//      columns) per CTA: 256 CTAs instead of 128, identical per-warp math.
//  10. moe_gate_up_w4a4_m16_v30_sm120 / 11. moe_down_w4a4_m16_v30_sm120: the V26 W4A4 block-scaled
//      FP4 MoE GEMMs on 16-row tiles from moe_plan_tiles_m16_v28_sm120 (no per-CTA binary search,
//      no 32-row padding).
//  12. lmhead_nvfp4_w4a4_topk32_v30_sm120: four 16-row slabs reuse each weight tile
//      and write the V29 per-row Top-32 partials.
//
// Included at the bottom of `qwen4_sm120.cu` after `qwen4_sm120_v29.cuh`, so it reuses that
// translation unit's helpers and includes no headers of its own.
//
// CPU references: `crates/qwen4-kernels/tests/v30_tdd.rs`.

#define V30_MAX_B 16
#define V30_PLE_TAPS 9
#define V30_GDN_DV_TILE 16
#define V30_MOE_BM 16
#define V30_LM_BM 64

// ============================================================================
// V30 helpers
// ============================================================================

// nvfp4_tc_accum_v17_sm120 for two 8-token slabs: acc0 = tokens 0..7 (the V17 accumulation, bit for
// bit), acc1 = tokens 8..15 (zero when B <= 8). The A fragments (decoded weights) are built once
// per block-16 group and issued against both slabs' B fragments.
__device__ __forceinline__ void nvfp4_tc_accum_b16_v30_sm120(
    Nvfp4TcStreamV17Sm120& s, const __half* __restrict__ X, int x_stride, int K, int B,
    int warp_id, int lane, float (&acc0)[4], float (&acc1)[4]
) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const int o2 = ((t & 1) << 3) | ((t & 2) << 1);
    const uint32_t sel = (t & 2) ? 0x3276u : 0x5410u;
    const bool two = B > 8;
    const bool tok0 = g < B;
    const bool tok1 = g + 8 < B;
    const __half* xg0 = X + (size_t)(tok0 ? g : 0) * (size_t)x_stride + o2;
    const __half* xg1 = X + (size_t)(tok1 ? g + 8 : 0) * (size_t)x_stride + o2;
    const int n_chunks = K >> 6;
    acc0[0] = acc0[1] = acc0[2] = acc0[3] = 0.0f;
    acc1[0] = acc1[1] = acc1[2] = acc1[3] = 0.0f;

    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint32_t lo0 = s.lo0, lo1 = s.lo1, hi0 = s.hi0, hi1 = s.hi1, slo = s.slo, shi = s.shi;
        if (c + 4 < n_chunks) nvfp4_tc_load_chunk_v17_sm120(s, c + 4);

        uint2 xv0[4];
        uint2 xv1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            xv0[j] = tok0 ? *reinterpret_cast<const uint2*>(xg0 + (c << 6) + (j << 4)) : make_uint2(0u, 0u);
            xv1[j] = tok1 ? *reinterpret_cast<const uint2*>(xg1 + (c << 6) + (j << 4)) : make_uint2(0u, 0u);
        }

        const uint32_t plo0 = __shfl_xor_sync(0xffffffffu, lo0, 2);
        const uint32_t plo1 = __shfl_xor_sync(0xffffffffu, lo1, 2);
        const uint32_t phi0 = __shfl_xor_sync(0xffffffffu, hi0, 2);
        const uint32_t phi1 = __shfl_xor_sync(0xffffffffu, hi1, 2);
        const uint32_t wl0 = __byte_perm(lo0, plo0, sel);
        const uint32_t wl1 = __byte_perm(lo1, plo1, sel);
        const uint32_t wh0 = __byte_perm(hi0, phi0, sel);
        const uint32_t wh1 = __byte_perm(hi1, phi1, sel);
        const float2 sl01 = fp8x2_to_f2(static_cast<uint16_t>(slo & 0xFFFFu));
        const float2 sl23 = fp8x2_to_f2(static_cast<uint16_t>(slo >> 16));
        const float2 sh01 = fp8x2_to_f2(static_cast<uint16_t>(shi & 0xFFFFu));
        const float2 sh23 = fp8x2_to_f2(static_cast<uint16_t>(shi >> 16));

        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t wl = ((j & 2) ? wl1 : wl0) >> ((j & 1) << 4);
            const uint32_t wh = ((j & 2) ? wh1 : wh0) >> ((j & 1) << 4);
            const uint32_t a0 = fp4x2_to_h2_bits_v17_sm120(wl);
            const uint32_t a1 = fp4x2_to_h2_bits_v17_sm120(wh);
            const uint32_t a2 = fp4x2_to_h2_bits_v17_sm120(wl >> 8);
            const uint32_t a3 = fp4x2_to_h2_bits_v17_sm120(wh >> 8);
            const float sc_lo = (j == 0) ? sl01.x : (j == 1) ? sl01.y : (j == 2) ? sl23.x : sl23.y;
            const float sc_hi = (j == 0) ? sh01.x : (j == 1) ? sh01.y : (j == 2) ? sh23.x : sh23.y;
            float d0, d1, d2, d3;
            mma_m16n8k16_f16_v17_sm120(a0, a1, a2, a3, xv0[j].x, xv0[j].y, d0, d1, d2, d3);
            acc0[0] = fmaf(d0, sc_lo, acc0[0]);
            acc0[1] = fmaf(d1, sc_lo, acc0[1]);
            acc0[2] = fmaf(d2, sc_hi, acc0[2]);
            acc0[3] = fmaf(d3, sc_hi, acc0[3]);
            if (two) {
                mma_m16n8k16_f16_v17_sm120(a0, a1, a2, a3, xv1[j].x, xv1[j].y, d0, d1, d2, d3);
                acc1[0] = fmaf(d0, sc_lo, acc1[0]);
                acc1[1] = fmaf(d1, sc_lo, acc1[1]);
                acc1[2] = fmaf(d2, sc_hi, acc1[2]);
                acc1[3] = fmaf(d3, sc_hi, acc1[3]);
            }
        }
    }
}

// Stashes both slabs ([slab][warp][lane][4], 4 KiB) through tc_tile_stash layout.
__device__ __forceinline__ void tc_tile_stash2_v30_sm120(
    float (&s_red)[2][4][32][4], const float (&acc0)[4], const float (&acc1)[4], int tid
) {
    *reinterpret_cast<float4*>(&s_red[0][tid >> 5][tid & 31][0]) = make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
    *reinterpret_cast<float4*>(&s_red[1][tid >> 5][tid & 31][0]) = make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
}

// tc_tile_store_f32_v17_sm120 for both slabs: Y[tok * N + row] = tile sum * scale, tok = col + 8 slab.
__device__ __forceinline__ void tc_tile_store2_f32_v30_sm120(
    float (&s_red)[2][4][32][4], const float (&acc0)[4], const float (&acc1)[4], float* __restrict__ Y,
    float scale, int N, int B, int row_base, int tid
) {
    tc_tile_stash2_v30_sm120(s_red, acc0, acc1, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int r = (l >> 2) + ((j >> 1) << 3);
    const int col = ((l & 3) << 1) | (j & 1);
    const int row = row_base + r;
    if (row < N) {
        if (col < B) Y[(size_t)col * N + row] = tc_tile_sum_v17_sm120(s_red[0], l, j) * scale;
        if (col + 8 < B) Y[(size_t)(col + 8) * N + row] = tc_tile_sum_v17_sm120(s_red[1], l, j) * scale;
    }
}

// bf16_tc_hilo_rows_v19_sm120's accumulation for two slabs: each 16-byte weight load feeds 4 MMAs
// (hi and lo of tokens g and g + 8). acc0 is the V19 accumulation, bit for bit. No cross-chunk
// weight prefetch, as in V19 (only the a / b blocks run this path).
__device__ __forceinline__ void bf16_tc_hilo_accum_b16_v30_sm120(
    const __nv_bfloat16* __restrict__ w_lo, const __nv_bfloat16* __restrict__ w_hi,
    const float* __restrict__ X_f32, int K, int B, int warp_id, int lane,
    float (&acc0)[4], float (&acc1)[4]
) {
    const int g = lane >> 2;
    const int t = lane & 3;
    const bool two = B > 8;
    const bool tok0 = g < B;
    const bool tok1 = g + 8 < B;
    const float* xg0 = X_f32 + (size_t)(tok0 ? g : 0) * K + (t << 4);
    const float* xg1 = X_f32 + (size_t)(tok1 ? g + 8 : 0) * K + (t << 4);
    const int n_chunks = K >> 6;
    acc0[0] = acc0[1] = acc0[2] = acc0[3] = 0.0f;
    acc1[0] = acc1[1] = acc1[2] = acc1[3] = 0.0f;

    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint4 wl0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (c << 6)));
        const uint4 wl1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (c << 6)) + 1);
        const uint4 wh0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (c << 6)));
        const uint4 wh1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (c << 6)) + 1);
        const uint32_t lq[8] = {wl0.x, wl0.y, wl0.z, wl0.w, wl1.x, wl1.y, wl1.z, wl1.w};
        const uint32_t hq[8] = {wh0.x, wh0.y, wh0.z, wh0.w, wh1.x, wh1.y, wh1.z, wh1.w};
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const float4 xv = tok0 ? reinterpret_cast<const float4*>(xg0 + (c << 6))[jj] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t b0_hi, b0_lo, b1_hi, b1_lo;
            bf16_hi_lo_bits_v18_sm120(xv.x, xv.y, b0_hi, b0_lo);
            bf16_hi_lo_bits_v18_sm120(xv.z, xv.w, b1_hi, b1_lo);
            mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_hi, b1_hi, acc0);
            mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_lo, b1_lo, acc0);
            if (two) {
                const float4 xw = tok1 ? reinterpret_cast<const float4*>(xg1 + (c << 6))[jj] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                bf16_hi_lo_bits_v18_sm120(xw.x, xw.y, b0_hi, b0_lo);
                bf16_hi_lo_bits_v18_sm120(xw.z, xw.w, b1_hi, b1_lo);
                mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_hi, b1_hi, acc1);
                mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_lo, b1_lo, acc1);
            }
        }
    }
}

// ============================================================================
// V30-1 / V30-2: PLE 9-tap conv history record and commit.
// ============================================================================
// history_out[r, c] = conv_state_in[r, c] for r < 9 and x_in[r - 9, c] for 9 <= r < 9 + B, so
// history rows adv .. adv + 8 are the conv state after the first adv of the B rows. Threads
// grid-stride over channels, so any grid with gridDim.x * 256 >= 1 covers every channel
// ((32, 1, 1) covers C = 8192 with one channel per thread).
// Static SMEM: 0 B.
// Grid: ((total_channels + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 6) void ple_conv_record_history_v30_sm120(
    const float* __restrict__ conv_state_in, // [9, total_channels] f32
    const float* __restrict__ x_in,          // [B, total_channels] f32
    float* __restrict__ history_out,         // [9 + B, total_channels] f32
    int B,
    int total_channels
) {
    pdl_wait_primary();

    if (B >= 1 && B <= V30_MAX_B && total_channels > 0) {
        const size_t C = (size_t)total_channels;
        for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < total_channels; c += gridDim.x * blockDim.x) {
            #pragma unroll
            for (int r = 0; r < V30_PLE_TAPS; ++r) {
                history_out[(size_t)r * C + c] = conv_state_in[(size_t)r * C + c];
            }
            #pragma unroll 4
            for (int r = 0; r < B; ++r) {
                history_out[(size_t)(V30_PLE_TAPS + r) * C + c] = x_in[(size_t)r * C + c];
            }
        }
    }

    pdl_launch_dependents();
}

// conv_state_out[r, c] = history_in[adv + r, c] for r < 9: the conv state after adv accepted rows
// (adv <= the B of the matching record launch). history_in and conv_state_out must be disjoint.
// Static SMEM: 0 B.
// Grid: ((total_channels + 255) / 256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 6) void ple_conv_commit_history_v30_sm120(
    const float* __restrict__ history_in, // [9 + B, total_channels] f32
    float* __restrict__ conv_state_out,   // [9, total_channels] f32
    int adv,                              // 1..=16
    int total_channels
) {
    pdl_wait_primary();

    if (!(adv < 1 || adv > V30_MAX_B) && total_channels > 0) {
        const size_t C = (size_t)total_channels;
        for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < total_channels; c += gridDim.x * blockDim.x) {
            #pragma unroll
            for (int r = 0; r < V30_PLE_TAPS; ++r) {
                conv_state_out[(size_t)r * C + c] = history_in[(size_t)(adv + r) * C + c];
            }
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// V30-3: GQA 8:1 FP8 FlashDecoding, 4 query tokens (32 MMA rows) per CTA.
// ============================================================================
// ABI, numerics and output layouts of full_attn_decode_fp8_tc_b8_v20_sm120 for B = 1..=16. CTA
// (kvh, split, z) owns rows R = 0..31 -> tok = 4 z + R / 8, qh = 8 kvh + R % 8 as two m16 tiles
// (mt = R / 16). Each dequantized 16-position K / V tile feeds both m-tiles (B fragments loaded
// once per k-step / n-tile), halving K / V traffic against V20's 2-token CTAs. Per row the score,
// online softmax (8 lanes per row, two rows R and R + 16 per thread, same shuffle order), P . V
// scaling and epilogue are V20's. Split ranges are cut from the CTA's union length
// seq_pos + 1 + min(4 z + 3, B - 1) (V20 cuts from its 2-token pair).
// Partials keep V20's layout: partial_out [B, 16, num_splits, 256], partial_m / partial_l
// [B, 16, num_splits] (the existing split-KV reduction kernel's input).
// Static SMEM: 18,944 B. Registers: 255 (Q fragments of both m-tiles + 64 O accumulators), 0 spills.
// Grid: (2, num_splits, (B + 3) / 4), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 2) void full_attn_decode_fp8_batched4_v30_sm120(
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
    int B                                   // 1 <= B <= 16
) {
    const int kvh = blockIdx.x;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;
    const int q_base = blockIdx.z * 4;
    if (kvh >= 2 || B < 1 || B > V30_MAX_B || q_base >= B) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ __align__(16) __half s_kv[16 * V20_KV_STRIDE];  // Q staging (2 halves), then K / V tiles
    __shared__ __align__(16) __half s_p[32 * V20_P_STRIDE];
    __shared__ __align__(16) float s_sc[4][32][16];
    __shared__ float s_qsc[32];
    __shared__ float s_ksc[16];
    __shared__ float s_vsc[16];
    __shared__ float s_alpha[32];
    __shared__ float s_pvs[32];
    __shared__ float s_lsum[32];
    __shared__ float s_mmax[32];

    pdl_wait_primary();

    const int seq_pos = *d_seq_pos;
    const int max_kv_len = seq_pos + 1 + min(q_base + 3, B - 1);
    const int kp_start = (int)(((int64_t)max_kv_len * split_id) / num_splits);
    const int kp_end = (int)(((int64_t)max_kv_len * (split_id + 1)) / num_splits);

    // Q A-fragments of both m-tiles, constant over the KV loop. Each 16-row half is staged through
    // s_kv exactly like V20 (warp w rows 4w .. 4w+3, lane columns 8 lane .. +7).
    uint32_t qf[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            const int m = (warp_id << 2) + r;
            const int tok = q_base + mt * 2 + (m >> 3);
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
            if (lane == 0) s_qsc[mt * 16 + m] = (qmax > 16384.0f) ? (qmax / 16384.0f) : 1.0f;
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
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kb = (warp_id << 6) + (ks << 4);
            qf[mt][ks][0] = lds_u32_v20_sm120(&s_kv[g * V20_KV_STRIDE + kb + 2 * t]);
            qf[mt][ks][1] = lds_u32_v20_sm120(&s_kv[(g + 8) * V20_KV_STRIDE + kb + 2 * t]);
            qf[mt][ks][2] = lds_u32_v20_sm120(&s_kv[g * V20_KV_STRIDE + kb + 2 * t + 8]);
            qf[mt][ks][3] = lds_u32_v20_sm120(&s_kv[(g + 8) * V20_KV_STRIDE + kb + 2 * t + 8]);
        }
        __syncthreads();  // every warp holds this half's fragments before s_kv is overwritten
    }

    // Softmax ownership: rows sm_row and sm_row + 16, columns j0 and j0 + 1 (8 lanes per row).
    const int sm_row = (warp_id << 2) + (lane >> 3);
    const int j0 = (lane & 7) << 1;
    float m_max[2];
    float l_sum[2];
    int row_len[2];
    float row_qsc[2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int sm_tok = q_base + h * 2 + (sm_row >> 3);
        row_len[h] = (sm_tok < B) ? (seq_pos + 1 + sm_tok) : 0;
        row_qsc[h] = s_qsc[h * 16 + sm_row];
        m_max[h] = -3.402823466e+38f;
        l_sum[h] = 0.0f;
    }

    float o_acc[2][8][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            o_acc[mt][nt][0] = 0.0f;
            o_acc[mt][nt][1] = 0.0f;
            o_acc[mt][nt][2] = 0.0f;
            o_acc[mt][nt][3] = 0.0f;
        }
    }

    const int ld_j = tid >> 3;
    uint4 kr0, kr1, vr0, vr1;
    kv_tile_ld_v20_sm120(k_cache_fp8, kp_start + ld_j, kp_end, kvh, tid, kr0, kr1);
    kv_tile_ld_v20_sm120(v_cache_fp8, kp_start + ld_j, kp_end, kvh, tid, vr0, vr1);
    float sc_pref = kv_tile_scale_ld_v20_sm120(k_scales, v_scales, kp_start, kp_end, kvh, tid);

    #pragma unroll 1
    for (int kp_base = kp_start; kp_base < kp_end; kp_base += 16) {
        kv_tile_st_v20_sm120(s_kv, tid, kr0, kr1);
        if (tid < 16) s_ksc[tid] = sc_pref;
        else if (tid < 32) s_vsc[tid - 16] = sc_pref;
        __syncthreads();

        // QK^T: this warp's 64 head dims for all 32 rows x 16 positions (K fragments shared by both m-tiles).
        {
            float sc[2][2][4];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    sc[mt][nt][0] = 0.0f;
                    sc[mt][nt][1] = 0.0f;
                    sc[mt][nt][2] = 0.0f;
                    sc[mt][nt][3] = 0.0f;
                }
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int kb = (warp_id << 6) + (ks << 4);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint32_t b0 = lds_u32_v20_sm120(&s_kv[(nt * 8 + g) * V20_KV_STRIDE + kb + 2 * t]);
                    const uint32_t b1 = lds_u32_v20_sm120(&s_kv[(nt * 8 + g) * V20_KV_STRIDE + kb + 2 * t + 8]);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        mma_m16n8k16_f16_acc_v20_sm120(qf[mt][ks][0], qf[mt][ks][1], qf[mt][ks][2], qf[mt][ks][3], b0, b1, sc[mt][nt]);
                    }
                }
            }
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    *reinterpret_cast<float2*>(&s_sc[warp_id][mt * 16 + g][nt * 8 + 2 * t]) = make_float2(sc[mt][nt][0], sc[mt][nt][1]);
                    *reinterpret_cast<float2*>(&s_sc[warp_id][mt * 16 + g + 8][nt * 8 + 2 * t]) = make_float2(sc[mt][nt][2], sc[mt][nt][3]);
                }
            }
        }
        __syncthreads();

        // V tile into s_kv (K is no longer read), next tile prefetch, then the online softmax.
        kv_tile_st_v20_sm120(s_kv, tid, vr0, vr1);
        const int next_base = kp_base + 16;
        kv_tile_ld_v20_sm120(k_cache_fp8, next_base + ld_j, kp_end, kvh, tid, kr0, kr1);
        kv_tile_ld_v20_sm120(v_cache_fp8, next_base + ld_j, kp_end, kvh, tid, vr0, vr1);
        sc_pref = kv_tile_scale_ld_v20_sm120(k_scales, v_scales, next_base, kp_end, kvh, tid);

        const float ks0 = s_ksc[j0];
        const float ks1 = s_ksc[j0 + 1];
        const float vs0 = s_vsc[j0];
        const float vs1 = s_vsc[j0 + 1];
        const int kp0 = kp_base + j0;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = h * 16 + sm_row;
            const float2 w0 = *reinterpret_cast<const float2*>(&s_sc[0][row][j0]);
            const float2 w1 = *reinterpret_cast<const float2*>(&s_sc[1][row][j0]);
            const float2 w2 = *reinterpret_cast<const float2*>(&s_sc[2][row][j0]);
            const float2 w3 = *reinterpret_cast<const float2*>(&s_sc[3][row][j0]);
            const float s0 = (((w0.x + w1.x) + w2.x) + w3.x) * row_qsc[h] * ks0;
            const float s1 = (((w0.y + w1.y) + w2.y) + w3.y) * row_qsc[h] * ks1;
            const bool ok0 = (kp0 < row_len[h]) && (kp0 < kp_end);
            const bool ok1 = (kp0 + 1 < row_len[h]) && (kp0 + 1 < kp_end);
            int any = (ok0 || ok1) ? 1 : 0;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) any |= __shfl_xor_sync(0xffffffffu, any, off);
            const float row_max = shfl_xor8_max_v20_sm120(fmaxf(ok0 ? s0 : -3.402823466e+38f, ok1 ? s1 : -3.402823466e+38f));
            const float new_m = (l_sum[h] > 0.0f) ? fmaxf(m_max[h], row_max) : row_max;
            const float alpha_raw = (l_sum[h] > 0.0f) ? __expf(m_max[h] - new_m) : 0.0f;
            const float p0 = ok0 ? __expf(s0 - new_m) : 0.0f;
            const float p1 = ok1 ? __expf(s1 - new_m) : 0.0f;
            float tile_l = p0 + p1;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) tile_l += __shfl_xor_sync(0xffffffffu, tile_l, off);
            const float pv0 = p0 * vs0;
            const float pv1 = p1 * vs1;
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
                l_sum[h] = l_sum[h] * alpha_raw + tile_l;
                m_max[h] = new_m;
                ph = __floats2half2_rn(pv0 * inv_pv, pv1 * inv_pv);
            }
            *reinterpret_cast<uint32_t*>(&s_p[row * V20_P_STRIDE + j0]) =
                static_cast<uint32_t>(ph.x) | (static_cast<uint32_t>(ph.y) << 16);
            if ((lane & 7) == 0) {
                s_alpha[row] = alpha;
                s_pvs[row] = pvs;
            }
        }
        __syncthreads();

        // O = O * alpha + (P . V) * pv_max over this warp's 8 n8 column tiles, both m-tiles
        // (each V B-fragment is gathered once and feeds both m-tiles).
        uint32_t pa[2][4];
        float al[2][2];
        float pv[2][2];
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int rl = mt * 16 + g;
            pa[mt][0] = lds_u32_v20_sm120(&s_p[rl * V20_P_STRIDE + 2 * t]);
            pa[mt][1] = lds_u32_v20_sm120(&s_p[(rl + 8) * V20_P_STRIDE + 2 * t]);
            pa[mt][2] = lds_u32_v20_sm120(&s_p[rl * V20_P_STRIDE + 2 * t + 8]);
            pa[mt][3] = lds_u32_v20_sm120(&s_p[(rl + 8) * V20_P_STRIDE + 2 * t + 8]);
            al[mt][0] = s_alpha[rl];
            al[mt][1] = s_alpha[rl + 8];
            pv[mt][0] = s_pvs[rl];
            pv[mt][1] = s_pvs[rl + 8];
        }
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int n = (warp_id << 6) + (nt << 3) + g;
            const uint32_t b0 = pack_h2_v20_sm120(s_kv[(2 * t) * V20_KV_STRIDE + n], s_kv[(2 * t + 1) * V20_KV_STRIDE + n]);
            const uint32_t b1 = pack_h2_v20_sm120(s_kv[(2 * t + 8) * V20_KV_STRIDE + n], s_kv[(2 * t + 9) * V20_KV_STRIDE + n]);
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                float d0, d1, d2, d3;
                mma_m16n8k16_f16_v17_sm120(pa[mt][0], pa[mt][1], pa[mt][2], pa[mt][3], b0, b1, d0, d1, d2, d3);
                o_acc[mt][nt][0] = fmaf(d0, pv[mt][0], o_acc[mt][nt][0] * al[mt][0]);
                o_acc[mt][nt][1] = fmaf(d1, pv[mt][0], o_acc[mt][nt][1] * al[mt][0]);
                o_acc[mt][nt][2] = fmaf(d2, pv[mt][1], o_acc[mt][nt][2] * al[mt][1]);
                o_acc[mt][nt][3] = fmaf(d3, pv[mt][1], o_acc[mt][nt][3] * al[mt][1]);
            }
        }
        __syncthreads();
    }

    if ((lane & 7) == 0) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            s_lsum[h * 16 + sm_row] = l_sum[h];
            s_mmax[h * 16 + sm_row] = m_max[h];
        }
    }
    __syncthreads();

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
            const int row = mt * 16 + g + (hr << 3);
            const int tok = q_base + mt * 2 + hr;
            if (tok < B) {
                const int qh = kvh * 8 + g;
                const float l = s_lsum[row];
                if (num_splits == 1) {
                    const float l_den = fmaxf(l, 1e-6f);
                    #pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        const int d = (warp_id << 6) + (nt << 3) + 2 * t;
                        const size_t out_idx = ((size_t)tok * 16 + qh) * 256 + d;
                        const float v0 = (o_acc[mt][nt][hr * 2] / l_den) * sigmoid_f(gate_in[out_idx]);
                        const float v1 = (o_acc[mt][nt][hr * 2 + 1] / l_den) * sigmoid_f(gate_in[out_idx + 1]);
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
                            ? make_float2(o_acc[mt][nt][hr * 2], o_acc[mt][nt][hr * 2 + 1])
                            : make_float2(0.0f, 0.0f);
                    }
                    if (warp_id == 0 && t == 0) {
                        partial_m[head_slot] = live ? s_mmax[row] : -3.402823466e+38f;
                        partial_l[head_slot] = l;
                    }
                }
            }
        }
    }
    pdl_launch_dependents();
}

// ============================================================================
// V30-4: hc.down split-K + grid barrier + hc.up 4-stream mix in one launch, B = 1..=16.
// ============================================================================
// fused_hc_down_up_mix_tc_b8_v21_sm120 (same ABI, same done_u32[18] arrival / barrier / exit
// protocol, re-armed to all-zero after every launch) with two token slabs per weight fragment:
//   - partials_f32 is [8 splits, 16 tokens, 256] and x_low_fp16 is [16, 256];
//   - phase 2 stages s_low[16][272] and stashes each stream's two slabs in s_red[slab][stream].
// Co-residency: 128 blocks of 128 threads, 25,092 B static SMEM and <= 168 registers keep 3 blocks
// per SM (144 slots on 48-SM GB10, 510 on 170-SM RTX 5090), so all 128 blocks are resident.
// Static SMEM: 25,092 B.
// Grid: (128, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 3) void fused_hc_down_up_mix_b16_v30_sm120(
    const uint8_t* __restrict__ W_down_u8,    // [256, 4096] packed NVFP4 (K = 8192)
    const uint8_t* __restrict__ W_down_scale, // [256, 512] FP8 E4M3
    float down_tensor_scale,
    const __half* X_fp16,                     // [B, 8192] (aliases out_fp16: no __restrict__)
    const uint8_t* __restrict__ W_up_u8,      // [8192, 128] packed NVFP4 (K = 256)
    const uint8_t* __restrict__ W_up_scale,   // [8192, 16] FP8 E4M3
    float up_tensor_scale,
    const float* __restrict__ normed,         // [B, 8192] f32
    float* __restrict__ out,                  // [B, 2048] f32
    __half* out_fp16,                         // [B, 2048] fp16 (nullable, aliases X_fp16)
    float* __restrict__ partials_f32,         // [8, 16, 256] f32 split-K scratch
    __half* __restrict__ x_low_fp16,          // [16, 256] fp16 silu(0.25 * x_low) hand-off
    uint32_t* __restrict__ done_u32,          // [18] u32: [0, 16) split counts, [16] tiles closed, [17] exits
    int B,                                    // 1 <= B <= 16
    int _reserved_n                           // must be 256
) {
    __shared__ __align__(16) __half s_low[V30_MAX_B][272];
    __shared__ __align__(16) float s_red[2][4][4][32][4];
    __shared__ int is_last_split;
    // Grid-uniform guards: every block returns together, so none is left waiting at the barrier.
    if (_reserved_n != 256 || gridDim.x != 128 || B < 1 || B > V30_MAX_B) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // ---- Phase 1: hc.down split-K tile ----
    const int row_tile = blockIdx.x & 15;
    const int split = blockIdx.x >> 4;
    const int row_base = row_tile * 16;
    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(
        W_down_u8 + (size_t)split * 512, W_down_scale + (size_t)split * 64, 256, 8192, row_base, warp_id, lane
    );
    pdl_wait_primary();
    {
        float acc0[4];
        float acc1[4];
        nvfp4_tc_accum_b16_v30_sm120(st, X_fp16 + (size_t)split * 1024, 8192, 1024, B, warp_id, lane, acc0, acc1);
        *reinterpret_cast<float4*>(&s_red[0][0][warp_id][lane][0]) = make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
        *reinterpret_cast<float4*>(&s_red[1][0][warp_id][lane][0]) = make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
    }
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    const int row = row_base + (l >> 2) + ((j >> 1) << 3);
    #pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
        if (col + 8 * sl < B) {
            partials_f32[((size_t)split * V30_MAX_B + col + 8 * sl) * 256 + row] = tc_tile_sum_v17_sm120(s_red[sl][0], l, j);
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        is_last_split = (atomicAdd(&done_u32[row_tile], 1u) == 7u) ? 1 : 0;
    }
    __syncthreads();
    if (is_last_split) {
        __threadfence();
        #pragma unroll
        for (int sl = 0; sl < 2; ++sl) {
            const int tk = col + 8 * sl;
            if (tk < B) {
                float sum = 0.0f;
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    sum += __ldcg(&partials_f32[((size_t)s * V30_MAX_B + tk) * 256 + row]);
                }
                const float val = sum * down_tensor_scale;
                x_low_fp16[(size_t)tk * 256 + row] = __float2half_rn(silu_f(val * 0.25f));
            }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            done_u32[row_tile] = 0u;
            __threadfence();
            atomicAdd(&done_u32[16], 1u);
        }
    }

    // hc.up streams (static weights) issue their first chunk while the barrier drains.
    const int col_base = blockIdx.x * 16;
    Nvfp4TcStreamV17Sm120 up[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        up[s] = nvfp4_tc_begin_v17_sm120(W_up_u8, W_up_scale, 8192, 256, s * 2048 + col_base, warp_id, lane);
    }

    // ---- Grid barrier: all 16 row tiles of x_low written ----
    if (tid == 0) {
        while (atomicAdd(&done_u32[16], 0u) < 16u) {
            __nanosleep(32);
        }
    }
    __syncthreads();
    __threadfence();

    // ---- Phase 2: hc.up 4-stream mix ----
    for (int i = tid; i < B * 256; i += 128) {
        s_low[i >> 8][i & 255] = __ldcg(&x_low_fp16[i]);
    }
    __syncthreads();
    if (tid == 0) {
        if (atomicAdd(&done_u32[17], 1u) == 127u) {
            done_u32[16] = 0u;
            done_u32[17] = 0u;
            __threadfence();
        }
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float a0[4];
        float a1[4];
        nvfp4_tc_accum_b16_v30_sm120(up[s], &s_low[0][0], 272, 256, B, warp_id, lane, a0, a1);
        *reinterpret_cast<float4*>(&s_red[0][s][warp_id][lane][0]) = make_float4(a0[0], a0[1], a0[2], a0[3]);
        *reinterpret_cast<float4*>(&s_red[1][s][warp_id][lane][0]) = make_float4(a1[0], a1[1], a1[2], a1[3]);
    }
    __syncthreads();
    pdl_launch_dependents();

    const int ocol = col_base + (l >> 2) + ((j >> 1) << 3);
    #pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
        const int tok = col + 8 * sl;
        if (tok < B) {
            float contrib = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float gate = sigmoid_f(tc_tile_sum_v17_sm120(s_red[sl][s], l, j) * up_tensor_scale);
                contrib = fmaf(gate, normed[(size_t)tok * 8192 + s * 2048 + ocol], contrib);
            }
            const float val = contrib * 0.25f;
            const size_t idx = (size_t)tok * 2048 + ocol;
            out[idx] = val;
            if (out_fp16 != nullptr) {
                out_fp16[idx] = __float2half_rn(val);
            }
        }
    }
}

// ============================================================================
// V30-5: GDN 4-way input projection + 4-tap causal conv1d + SiLU, B = 1..=16.
// ============================================================================
// ABI and semantics of fused_gdn_in_proj_4way_conv_tc_b8_v19_sm120 (= the V17 ABI): qkv / z NVFP4
// rows and a / b BF16 hi / lo rows on 16-row Tensor Core tiles, two token slabs per weight
// fragment. qkv tile: threads 0..15 each run one channel's conv over tokens 0..B-1 in order,
// rolling conv_state and writing conv_ckpt slot t (state after token t) for every t < B - 1.
// Static SMEM: 4,096 B.
// Grid: ((N_qkv + 15) / 16 + (N_z + 15) / 16 + (N_a + 15) / 16 + (N_b + 15) / 16, 1, 1),
// Block: (128, 1, 1). K % 64 == 0, 1 <= B <= 16.
extern "C" __global__ __launch_bounds__(128, 4) void gdn_in_proj_4way_conv_b16_v30_sm120(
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
    if (blk >= b_start + ((N_b + 15) >> 4) || B < 1 || B > V30_MAX_B) return;

    __shared__ __align__(16) float s_red[2][4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    float acc0[4];
    float acc1[4];

    if (blk >= a_start) {
        const bool is_a = blk < b_start;
        const __nv_bfloat16* W = is_a ? W_a_bf16 : W_b_bf16;
        const int N = is_a ? N_a : N_b;
        const int row_base = (is_a ? blk - a_start : blk - b_start) * 16;
        const int g = lane >> 2;
        const int t = lane & 3;
        const __nv_bfloat16* w_lo = W + (size_t)min(row_base + g, N - 1) * K + (t << 4);
        const __nv_bfloat16* w_hi = W + (size_t)min(row_base + g + 8, N - 1) * K + (t << 4);
        pdl_wait_primary();
        bf16_tc_hilo_accum_b16_v30_sm120(w_lo, w_hi, X_f32, K, B, warp_id, lane, acc0, acc1);
        pdl_launch_dependents();
        tc_tile_store2_f32_v30_sm120(s_red, acc0, acc1, is_a ? Y_a : Y_b, 1.0f, N, B, row_base, tid);
        return;
    }

    const bool is_qkv = blk < qkv_blocks;
    const int n_rows = is_qkv ? N_qkv : N_z;
    const int row_base = (is_qkv ? blk : blk - qkv_blocks) * 16;
    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(
        is_qkv ? W_qkv_u8 : W_z_u8, is_qkv ? W_qkv_scale : W_z_scale, n_rows, K, row_base, warp_id, lane
    );
    pdl_wait_primary();
    nvfp4_tc_accum_b16_v30_sm120(st, X_fp16, K, K, B, warp_id, lane, acc0, acc1);
    pdl_launch_dependents();

    if (!is_qkv) {
        tc_tile_store2_f32_v30_sm120(s_red, acc0, acc1, Y_z, z_tensor_scale, N_z, B, row_base, tid);
        return;
    }

    tc_tile_stash2_v30_sm120(s_red, acc0, acc1, tid);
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

    #pragma unroll
    for (int t = 0; t < V30_MAX_B; ++t) {
        if (t < B) {
            const int tt = t & 7;
            const float cur = tc_tile_sum_v17_sm120(s_red[t >> 3], l_row | (tt >> 1), j_row | (tt & 1)) * qkv_tensor_scale;
            const float y = fmaf(s0, w01.x, fmaf(s1, w01.y, fmaf(s2, w23.x, cur * w23.y)));
            s0 = s1;
            s1 = s2;
            s2 = cur;
            if (conv_ckpt_base != nullptr && t < B - 1) {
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
}

// ============================================================================
// V30-6: router [256, K] BF16 + shared expert gate / up NVFP4 + shared scalar gate, B = 1..=16.
// ============================================================================
// fused_router_and_shared_gate_up_tc_b8_v18_sm120 (same ABI and block roles) with two token slabs
// per weight fragment in the router and shared blocks, and the scalar gate block looping B <= 16.
// Static SMEM: 8,448 B.
// Grid: (16 + (N_sh + 15) / 16 + 1, 1, 1), Block: (128, 1, 1). N_sh % 16 == 0, K % 64 == 0.
extern "C" __global__ __launch_bounds__(128, 4) void fused_router_and_shared_gate_up_b16_v30_sm120(
    const __nv_bfloat16* __restrict__ W_router_bf16, // [256, K] bf16
    const uint8_t* __restrict__ W_sh_gate_u8,        // [N_sh, K/2] packed NVFP4
    const uint8_t* __restrict__ W_sh_gate_sc,        // [N_sh, K/16] FP8 E4M3
    float sh_gate_ts,
    const uint8_t* __restrict__ W_sh_up_u8,          // [N_sh, K/2] packed NVFP4
    const uint8_t* __restrict__ W_sh_up_sc,          // [N_sh, K/16] FP8 E4M3
    float sh_up_ts,
    const __nv_bfloat16* __restrict__ sh_gate_w,     // [K] bf16
    const float* __restrict__ x_f32,                 // [B, K] f32
    const __half* __restrict__ x_fp16,               // [B, K] f16
    float* __restrict__ router_logits,               // [B, 256] f32
    float* __restrict__ sh_mid,                      // [B, N_sh] f32
    float* __restrict__ sh_gate_scalar,              // [B] f32
    int N_sh,
    int K,
    int B
) {
    const int blk = blockIdx.x;
    const int sh_blocks = (N_sh + 15) >> 4;
    if (blk > 16 + sh_blocks || B < 1 || B > V30_MAX_B) return;

    __shared__ __align__(16) float s_red[2][2][4][32][4];
    __shared__ float s_g[V30_MAX_B][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    if (blk == 16 + sh_blocks) {
        pdl_wait_primary();
        for (int b = 0; b < B; ++b) {
            float gdot = 0.0f;
            for (int i = tid; i < (K >> 4); i += 128) {
                const uint4 graw0 = reinterpret_cast<const uint4*>(sh_gate_w)[i * 2];
                const uint4 graw1 = reinterpret_cast<const uint4*>(sh_gate_w)[i * 2 + 1];
                const float4* xp = reinterpret_cast<const float4*>(x_f32 + (size_t)b * K + (i << 4));
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint4 gr = (h == 0) ? graw0 : graw1;
                    const float4 xa = xp[2 * h];
                    const float4 xc = xp[2 * h + 1];
                    const float2 g0 = bf16x2_bits_to_f2_v15_sm120(gr.x);
                    const float2 g1 = bf16x2_bits_to_f2_v15_sm120(gr.y);
                    const float2 g2 = bf16x2_bits_to_f2_v15_sm120(gr.z);
                    const float2 g3 = bf16x2_bits_to_f2_v15_sm120(gr.w);
                    gdot = fmaf(g0.x, xa.x, fmaf(g0.y, xa.y, fmaf(g1.x, xa.z, fmaf(g1.y, xa.w, gdot))));
                    gdot = fmaf(g2.x, xc.x, fmaf(g2.y, xc.y, fmaf(g3.x, xc.z, fmaf(g3.y, xc.w, gdot))));
                }
            }
            const float wg = warp_reduce_sum(gdot);
            if (lane == 0) s_g[b][warp_id] = wg;
        }
        __syncthreads();
        if (tid < B) {
            sh_gate_scalar[tid] = sigmoid_f(((s_g[tid][0] + s_g[tid][1]) + s_g[tid][2]) + s_g[tid][3]);
        }
        pdl_launch_dependents();
        return;
    }

    float acc0[4];
    float acc1[4];
    if (blk >= 16) {
        const int row_base = (blk - 16) * 16;
        Nvfp4TcStreamV17Sm120 sg = nvfp4_tc_begin_v17_sm120(W_sh_gate_u8, W_sh_gate_sc, N_sh, K, row_base, warp_id, lane);
        Nvfp4TcStreamV17Sm120 su = nvfp4_tc_begin_v17_sm120(W_sh_up_u8, W_sh_up_sc, N_sh, K, row_base, warp_id, lane);
        pdl_wait_primary();
        nvfp4_tc_accum_b16_v30_sm120(sg, x_fp16, K, K, B, warp_id, lane, acc0, acc1);
        tc_tile_stash2_v30_sm120(s_red[0], acc0, acc1, tid);
        nvfp4_tc_accum_b16_v30_sm120(su, x_fp16, K, K, B, warp_id, lane, acc0, acc1);
        tc_tile_stash2_v30_sm120(s_red[1], acc0, acc1, tid);
        __syncthreads();
        pdl_launch_dependents();
        const int l = tid >> 2;
        const int j = tid & 3;
        const int col = ((l & 3) << 1) | (j & 1);
        const int row = row_base + (l >> 2) + ((j >> 1) << 3);
        if (row < N_sh) {
            #pragma unroll
            for (int sl = 0; sl < 2; ++sl) {
                if (col + 8 * sl < B) {
                    const float g = tc_tile_sum_v17_sm120(s_red[0][sl], l, j) * sh_gate_ts;
                    const float u = tc_tile_sum_v17_sm120(s_red[1][sl], l, j) * sh_up_ts;
                    sh_mid[(size_t)(col + 8 * sl) * N_sh + row] = silu_f(g) * u;
                }
            }
        }
        return;
    }

    const int g = lane >> 2;
    const int t = lane & 3;
    const int row_base = blk * 16;
    const __nv_bfloat16* w_lo = W_router_bf16 + (size_t)(row_base + g) * K + (t << 4);
    const __nv_bfloat16* w_hi = W_router_bf16 + (size_t)(row_base + g + 8) * K + (t << 4);
    const int n_chunks = K >> 6;
    uint4 wl0 = make_uint4(0u, 0u, 0u, 0u), wl1 = wl0, wh0 = wl0, wh1 = wl0;
    if (warp_id < n_chunks) {
        wl0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (warp_id << 6)));
        wl1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + (warp_id << 6)) + 1);
        wh0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (warp_id << 6)));
        wh1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + (warp_id << 6)) + 1);
    }
    pdl_wait_primary();

    // Router tile: the V18 loop, each 16-byte weight load feeding the hi / lo MMAs of both slabs.
    const bool two = B > 8;
    const bool tok0 = g < B;
    const bool tok1 = g + 8 < B;
    const float* xg0 = x_f32 + (size_t)(tok0 ? g : 0) * K + (t << 4);
    const float* xg1 = x_f32 + (size_t)(tok1 ? g + 8 : 0) * K + (t << 4);
    acc0[0] = acc0[1] = acc0[2] = acc0[3] = 0.0f;
    acc1[0] = acc1[1] = acc1[2] = acc1[3] = 0.0f;
    #pragma unroll 1
    for (int c = warp_id; c < n_chunks; c += 4) {
        const uint32_t lq[8] = {wl0.x, wl0.y, wl0.z, wl0.w, wl1.x, wl1.y, wl1.z, wl1.w};
        const uint32_t hq[8] = {wh0.x, wh0.y, wh0.z, wh0.w, wh1.x, wh1.y, wh1.z, wh1.w};
        if (c + 4 < n_chunks) {
            wl0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + ((c + 4) << 6)));
            wl1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_lo + ((c + 4) << 6)) + 1);
            wh0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + ((c + 4) << 6)));
            wh1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(w_hi + ((c + 4) << 6)) + 1);
        }
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const float4 xv = tok0 ? reinterpret_cast<const float4*>(xg0 + (c << 6))[jj] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t b0_hi, b0_lo, b1_hi, b1_lo;
            bf16_hi_lo_bits_v18_sm120(xv.x, xv.y, b0_hi, b0_lo);
            bf16_hi_lo_bits_v18_sm120(xv.z, xv.w, b1_hi, b1_lo);
            mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_hi, b1_hi, acc0);
            mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_lo, b1_lo, acc0);
            if (two) {
                const float4 xw = tok1 ? reinterpret_cast<const float4*>(xg1 + (c << 6))[jj] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                bf16_hi_lo_bits_v18_sm120(xw.x, xw.y, b0_hi, b0_lo);
                bf16_hi_lo_bits_v18_sm120(xw.z, xw.w, b1_hi, b1_lo);
                mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_hi, b1_hi, acc1);
                mma_m16n8k16_bf16_v17_sm120(lq[2 * jj], hq[2 * jj], lq[2 * jj + 1], hq[2 * jj + 1], b0_lo, b1_lo, acc1);
            }
        }
    }
    pdl_launch_dependents();
    tc_tile_store2_f32_v30_sm120(s_red[0], acc0, acc1, router_logits, 1.0f, 256, B, row_base, tid);
}

// ============================================================================
// V30-7: top-8 router + gated shared-expert down_proj, B = 1..=16.
// ============================================================================
// fused_top8_and_shared_down_v18_sm120 (same ABI): blocks [0, B) run the unchanged per-token
// softmax + top-8 (lowest id wins ties, weights renormalized over the 8); blocks [B, B + 128) run
// one 16-row shared-down tile with s_mid[16][528] and two token slabs per weight fragment.
// Static SMEM: 21,500 B.
// Grid: (B + 128, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void fused_top8_and_shared_down_b16_v30_sm120(
    const float* __restrict__ router_logits,  // [B, 256]
    int32_t* __restrict__ topk_ids,           // [B, 8]
    float* __restrict__ topk_weights,         // [B, 8]
    const uint8_t* __restrict__ down_u8,      // [2048, 256] packed NVFP4 (K = 512)
    const uint8_t* __restrict__ down_sc,      // [2048, 32] FP8 E4M3
    float down_ts,
    const float* __restrict__ sh_gate_scalar, // [B]
    const float* __restrict__ sh_mid,         // [B, 512]
    float* __restrict__ shared_out,           // [B, 2048]
    int B
) {
    if (B < 1 || B > V30_MAX_B) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __half s_mid[V30_MAX_B][528];
    __shared__ __align__(16) float s_red[2][4][32][4];
    __shared__ float s_wred[4];
    __shared__ float s_wmax[V30_MAX_B][4];
    __shared__ float s_eff[V30_MAX_B];
    __shared__ float s_inv[V30_MAX_B];
    __shared__ float s_wv[4];
    __shared__ int32_t s_wi[4];
    __shared__ float s_sel_v[8];
    __shared__ int32_t s_sel_i[8];
    __shared__ int32_t s_win_i;
    __shared__ float s_max;
    __shared__ float s_inv_sum;

    if (static_cast<int>(blockIdx.x) < B) {
        pdl_wait_primary();
        const int tok = blockIdx.x;
        const float v0 = router_logits[(size_t)tok * 256 + tid];
        const float v1 = router_logits[(size_t)tok * 256 + tid + 128];
        const float wmax = warp_reduce_max_sm120(fmaxf(v0, v1));
        if (lane == 0) s_wred[warp_id] = wmax;
        __syncthreads();
        if (tid == 0) s_max = fmaxf(fmaxf(s_wred[0], s_wred[1]), fmaxf(s_wred[2], s_wred[3]));
        __syncthreads();

        const float p0 = __expf(v0 - s_max);
        const float p1 = __expf(v1 - s_max);
        const float wsum = warp_reduce_sum(p0 + p1);
        if (lane == 0) s_wred[warp_id] = wsum;
        __syncthreads();
        if (tid == 0) {
            s_inv_sum = 1.0f / fmaxf(((s_wred[0] + s_wred[1]) + s_wred[2]) + s_wred[3], 1e-12f);
        }
        __syncthreads();

        float prob0 = p0 * s_inv_sum;
        float prob1 = p1 * s_inv_sum;
        #pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            float bv = prob0;
            int32_t bi = tid;
            argmax_update_sm120(bv, bi, prob1, tid + 128);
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
            if (tid == 0) {
                float wv = s_wv[0];
                int32_t wi = s_wi[0];
                #pragma unroll
                for (int w = 1; w < 4; ++w) argmax_update_sm120(wv, wi, s_wv[w], s_wi[w]);
                s_sel_v[k] = wv;
                s_sel_i[k] = wi;
                s_win_i = wi;
            }
            __syncthreads();
            if (s_win_i == tid) prob0 = -2.0f;
            if (s_win_i == tid + 128) prob1 = -2.0f;
        }

        if (tid < 32) {
            const float my_v = (tid < 8) ? s_sel_v[tid] : 0.0f;
            float norm_sum = my_v;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                norm_sum += __shfl_xor_sync(0xffffffffu, norm_sum, off);
            }
            if (tid < 8) {
                const float inv = 1.0f / fmaxf(norm_sum, 1e-12f);
                topk_ids[(size_t)tok * 8 + tid] = s_sel_i[tid];
                topk_weights[(size_t)tok * 8 + tid] = my_v * inv;
            }
        }
        pdl_launch_dependents();
        return;
    }

    const int row_base = (static_cast<int>(blockIdx.x) - B) * 16;
    if (row_base >= 2048) return;
    Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(down_u8, down_sc, 2048, 512, row_base, warp_id, lane);

    pdl_wait_primary();

    // Per token: max|sh_mid| (4 per thread), warp-reduced.
    for (int b = 0; b < B; ++b) {
        const float4 m = reinterpret_cast<const float4*>(sh_mid + (size_t)b * 512)[tid];
        const float wm = warp_reduce_max_sm120(fmaxf(fmaxf(fabsf(m.x), fabsf(m.y)), fmaxf(fabsf(m.z), fabsf(m.w))));
        if (lane == 0) s_wmax[b][warp_id] = wm;
    }
    __syncthreads();

    if (tid < B) {
        const float max_m = fmaxf(fmaxf(s_wmax[tid][0], s_wmax[tid][1]), fmaxf(s_wmax[tid][2], s_wmax[tid][3]));
        const float mid_sc = (max_m > 16384.0f) ? (max_m * (1.0f / 16384.0f)) : 1.0f;
        s_inv[tid] = (max_m > 16384.0f) ? (16384.0f / max_m) : 1.0f;
        s_eff[tid] = sh_gate_scalar[tid] * down_ts * mid_sc;
    }
    __syncthreads();

    for (int b = 0; b < B; ++b) {
        const float inv = s_inv[b];
        const float4 m = reinterpret_cast<const float4*>(sh_mid + (size_t)b * 512)[tid];
        const __half2_raw h01 = __floats2half2_rn(m.x * inv, m.y * inv);
        const __half2_raw h23 = __floats2half2_rn(m.z * inv, m.w * inv);
        *reinterpret_cast<uint2*>(&s_mid[b][tid << 2]) = make_uint2(
            static_cast<uint32_t>(h01.x) | (static_cast<uint32_t>(h01.y) << 16),
            static_cast<uint32_t>(h23.x) | (static_cast<uint32_t>(h23.y) << 16)
        );
    }
    __syncthreads();

    float acc0[4];
    float acc1[4];
    nvfp4_tc_accum_b16_v30_sm120(st, &s_mid[0][0], 528, 512, B, warp_id, lane, acc0, acc1);
    pdl_launch_dependents();

    tc_tile_stash2_v30_sm120(s_red, acc0, acc1, tid);
    __syncthreads();
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    const int row = row_base + (l >> 2) + ((j >> 1) << 3);
    #pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
        const int tk = col + 8 * sl;
        if (tk < B) {
            shared_out[(size_t)tk * 2048 + row] = tc_tile_sum_v17_sm120(s_red[sl], l, j) * s_eff[tk];
        }
    }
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

// ============================================================================
// V30-9: chunk-16 GDN prefill recurrence, 2 warps (16 value columns) per CTA.
// ============================================================================
// Launch contract (the 12-argument ABI of gdn_prefill_tc_chunk16_recur_v28_sm120):
//   Grid: (32, 8, 1) = 256 CTAs, Block: (64, 1, 1), norm_w = nullptr (z is not read).
//   CTA (vh, by) owns value columns by * 16 .. +15 of head vh; warp w owns the 8 columns
//   by * 16 + 8w .. +7 and runs the V28 per-warp chunk algebra unchanged (same split-BF16 MMAs in
//   the same order), so every output and state element is bit-identical to V28. Only the K / Q /
//   solve / mqk staging is spread over 64 threads. Any other launch shape, or
//   norm_w != nullptr, returns without writing. Follow with `gdn_rmsnorm_silu_gate_d128`.
// Static SMEM: 32,832 B (3 CTAs per SM).
// Grid: (32, 8, 1), Block: (64, 1, 1).
extern "C" __global__ __launch_bounds__(64, 3) void gdn_recur_2warp_v30_sm120(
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
            split_bf16_v27(kv.x, s_kth[d][t], s_ktl[d][t]);
            split_bf16_v27(kv.y, s_kth[d + 1][t], s_ktl[d + 1][t]);
            split_bf16_v27(kv.z, s_kth[d + 2][t], s_ktl[d + 2][t]);
            split_bf16_v27(kv.w, s_kth[d + 3][t], s_ktl[d + 3][t]);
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
// V30-10: W4A4 grouped MoE gate_proj + up_proj + SwiGLU, 16-row tiles (m16n8k64 NVFP4 MMA).
// ============================================================================
// moe_nvfp4_w4a4_gate_up_swiglu_tc_v26_sm120 on the 16-row tile table of
// moe_plan_tiles_m16_v28_sm120. Each block takes rows tile_start[t] .. + tile_len[t] of
// sorted_tok_slot. The planner groups row tiles by expert, so making t the fastest-varying
// logical index places blocks using the same expert and output columns next to each other.
// Weight copies use normal L2 retention so those blocks can share cached weights.
// Each warp keeps the V26 two-stage pipeline, MMA order and epilogue for one m16 tile.
// Permuting 16-byte weight segments within each shared row lets the warp read distinct
// banks without 16 bytes of padding per row. This saves 4 KiB across two matrices and
// two stages so four blocks fit in shared memory per multiprocessor.
// Grid: (8, max_tiles, 1), Block: (128, 1, 1). max_tiles = (8 B + 15 min(256, 8 B) + 15) / 16.
extern "C" __global__ __launch_bounds__(128, 4) void moe_gate_up_w4a4_m16_v30_sm120(
    const uint8_t* __restrict__ gate_u8,         // [256, 512, 1024] e2m1
    const uint8_t* __restrict__ gate_sc,         // [256, 512, 128] ue4m3
    const float* __restrict__ gate_ts,           // [256]
    const uint8_t* __restrict__ up_u8,           // [256, 512, 1024] e2m1
    const uint8_t* __restrict__ up_sc,           // [256, 512, 128] ue4m3
    const float* __restrict__ up_ts,             // [256]
    const int32_t* __restrict__ tile_expert,     // [max_tiles] (moe_plan_tiles_m16_v28_sm120)
    const int32_t* __restrict__ tile_start,      // [max_tiles]
    const int32_t* __restrict__ tile_len,        // [max_tiles]
    const int32_t* __restrict__ num_tiles,       // [1]
    const int32_t* __restrict__ sorted_tok_slot, // [B * 8] tok * 8 + slot
    const uint8_t* __restrict__ act_packed,      // [B, 1024] e2m1
    const uint8_t* __restrict__ act_scales,      // [B, 128] ue4m3
    const float* __restrict__ act_gs,            // [B]
    __nv_bfloat16* __restrict__ mid_out_bf       // [B * 8, 512] bf16
) {
    __shared__ __align__(16) uint8_t s_a[2][V30_MOE_BM][V26_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_wg[2][64][64];
    __shared__ __align__(16) uint8_t s_wu[2][64][64];
    __shared__ __align__(16) uint8_t s_sa[2][V30_MOE_BM][8];
    __shared__ __align__(16) uint8_t s_sg[2][64][8];
    __shared__ __align__(16) uint8_t s_su[2][64][8];
    __shared__ int32_t s_ts[V30_MOE_BM];
    __shared__ float s_gs[V30_MOE_BM];

    pdl_wait_primary();

    const unsigned int tiles = num_tiles[0];
    const unsigned int block = blockIdx.y * gridDim.x + blockIdx.x;
    if (block >= tiles * gridDim.x) return;
    const unsigned int weight_block = block / tiles;
    const int t_glob = block - weight_block * tiles;
    const int e = tile_expert[t_glob];
    const int start = tile_start[t_glob];
    const int tile_m = tile_len[t_glob];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int n_blk = weight_block * 64;
    const int w_swizzle = (g & 6) << 3;

    if (tid < V30_MOE_BM) {
        const bool valid = tid < tile_m;
        const int id = valid ? sorted_tok_slot[start + tid] : 0;
        s_ts[tid] = valid ? id : -1;
        s_gs[tid] = valid ? act_gs[id >> 3] : 0.0f;
    }
    __syncthreads();

    const size_t w_base = ((size_t)e * 512 + n_blk) * 1024;
    const size_t ws_base = ((size_t)e * 512 + n_blk) * 128;
    // Split activation data (warps 0 and 1) and scale copies (warp 2) across warps.
    const int a_r = (tid >> 2) & (V30_MOE_BM - 1);
    const int a_c = (tid & 3) << 4;
    const int a_row = max(s_ts[a_r], 0) >> 3;

    auto issue_stage = [&](int stage, int kt) {
        if (tid < 4 * V30_MOE_BM) {
            v9p_cp_async_ca_16(
                &s_a[stage][a_r][a_c], act_packed + (size_t)a_row * 1024 + kt * 64 + a_c,
                (a_r < tile_m) ? 16u : 0u
            );
        }
        if (tid >= 64 && tid < 64 + V30_MOE_BM) {
            const int r = tid - 64;
            const int row = max(s_ts[r], 0) >> 3;
            cp_async_8_zfill_v26(
                &s_sa[stage][r][0], act_scales + (size_t)row * 128 + kt * 8, (r < tile_m) ? 8u : 0u
            );
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 128;
            const int r = idx >> 2;
            const int c = (idx & 3) << 4;
            // Row parity selects a bank half and the next two row bits permute
            // the four 16-byte segments within it.
            const int dst_col = c ^ ((r & 6) << 3);
            const size_t off = w_base + (size_t)r * 1024 + kt * 64 + c;
            v9p_cp_async_ca_16(&s_wg[stage][r][dst_col], gate_u8 + off, 16u);
            v9p_cp_async_ca_16(&s_wu[stage][r][dst_col], up_u8 + off, 16u);
        }
        if (tid < 64) {
            cp_async_8_zfill_v26(&s_sg[stage][tid][0], gate_sc + ws_base + (size_t)tid * 128 + kt * 8, 8u);
        } else {
            cp_async_8_zfill_v26(&s_su[stage][tid - 64][0], up_sc + ws_base + (size_t)(tid - 64) * 128 + kt * 8, 8u);
        }
    };

    float acc_g[2][4];
    float acc_u[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc_g[nt][i] = 0.0f;
            acc_u[nt][i] = 0.0f;
        }
    }

    constexpr int NUM_K_TILES = 2048 / 128;
    issue_stage(0, 0);
    v9p_cp_async_commit();

    #pragma unroll 1
    for (int kt = 0; kt < NUM_K_TILES; ++kt) {
        const int cur = kt & 1;
        if (kt + 1 < NUM_K_TILES) {
            issue_stage(cur ^ 1, kt + 1);
            v9p_cp_async_commit();
            v9p_cp_async_wait<1>();
        } else {
            v9p_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int bo = (kk << 5) + (tq << 2);
            const uint32_t a0 = lds_b32_v26(&s_a[cur][g][bo]);
            const uint32_t a1 = lds_b32_v26(&s_a[cur][g + 8][bo]);
            const uint32_t a2 = lds_b32_v26(&s_a[cur][g][bo + 16]);
            const uint32_t a3 = lds_b32_v26(&s_a[cur][g + 8][bo + 16]);
            const uint32_t sfa = lds_b32_v26(&s_sa[cur][g + ((tq & 1) << 3)][kk << 2]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int n = warp * 16 + nt * 8 + g;
                const uint32_t g0 = lds_b32_v26(&s_wg[cur][n][bo ^ w_swizzle]);
                const uint32_t g1 = lds_b32_v26(&s_wg[cur][n][(bo + 16) ^ w_swizzle]);
                const uint32_t sg = lds_b32_v26(&s_sg[cur][n][kk << 2]);
                const uint32_t u0 = lds_b32_v26(&s_wu[cur][n][bo ^ w_swizzle]);
                const uint32_t u1 = lds_b32_v26(&s_wu[cur][n][(bo + 16) ^ w_swizzle]);
                const uint32_t su = lds_b32_v26(&s_su[cur][n][kk << 2]);
                mma_nvfp4_m16n8k64_v26(a0, a1, a2, a3, g0, g1, sfa, sg, acc_g[nt]);
                mma_nvfp4_m16n8k64_v26(a0, a1, a2, a3, u0, u1, sfa, su, acc_u[nt]);
            }
        }
        // Stage `cur` is overwritten by the prefetch issued in iteration kt + 1.
        __syncthreads();
    }

    const float gts = gate_ts[e];
    const float uts = up_ts[e];
    const int ts_lo = s_ts[g];
    const int ts_hi = s_ts[g + 8];
    const float gg_lo = s_gs[g] * gts;
    const float gu_lo = s_gs[g] * uts;
    const float gg_hi = s_gs[g + 8] * gts;
    const float gu_hi = s_gs[g + 8] * uts;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col = n_blk + warp * 16 + nt * 8 + tq * 2;
        if (ts_lo >= 0) {
            const float y0 = silu_f(acc_g[nt][0] * gg_lo) * (acc_u[nt][0] * gu_lo);
            const float y1 = silu_f(acc_g[nt][1] * gg_lo) * (acc_u[nt][1] * gu_lo);
            *reinterpret_cast<__nv_bfloat162*>(mid_out_bf + (size_t)ts_lo * 512 + col) =
                __floats2bfloat162_rn(y0, y1);
        }
        if (ts_hi >= 0) {
            const float y2 = silu_f(acc_g[nt][2] * gg_hi) * (acc_u[nt][2] * gu_hi);
            const float y3 = silu_f(acc_g[nt][3] * gg_hi) * (acc_u[nt][3] * gu_hi);
            *reinterpret_cast<__nv_bfloat162*>(mid_out_bf + (size_t)ts_hi * 512 + col) =
                __floats2bfloat162_rn(y2, y3);
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// V30-11: W4A4 grouped MoE down_proj (K = 512, N = 2048), 16-row tiles (m16n8k64 NVFP4 MMA).
// ============================================================================
// moe_nvfp4_w4a4_down_tc_v26_sm120 on the moe_plan_tiles_m16_v28_sm120 tile table (see V30-10).
// Epilogue: acc * topk_weights[ts] * mid_gs[ts] * down_ts[e] -> BF16 slot_out_bf[ts * 2048 + col],
// the exact input of `moe_reduce_8slots_shared_sm120`.
// Adjacent blocks reuse weights in L2 in the same order as V30-10.
// Grid: (32, max_tiles, 1), Block: (128, 1, 1). max_tiles = (8 B + 15 min(256, 8 B) + 15) / 16.
extern "C" __global__ __launch_bounds__(128, 4) void moe_down_w4a4_m16_v30_sm120(
    const uint8_t* __restrict__ down_u8,         // [256, 2048, 256] e2m1
    const uint8_t* __restrict__ down_sc,         // [256, 2048, 32] ue4m3
    const float* __restrict__ down_ts,           // [256]
    const int32_t* __restrict__ tile_expert,     // [max_tiles] (moe_plan_tiles_m16_v28_sm120)
    const int32_t* __restrict__ tile_start,      // [max_tiles]
    const int32_t* __restrict__ tile_len,        // [max_tiles]
    const int32_t* __restrict__ num_tiles,       // [1]
    const int32_t* __restrict__ sorted_tok_slot, // [B * 8] tok * 8 + slot
    const float* __restrict__ topk_weights,      // [B * 8]
    const uint8_t* __restrict__ mid_packed,      // [B * 8, 256] e2m1
    const uint8_t* __restrict__ mid_scales,      // [B * 8, 32] ue4m3
    const float* __restrict__ mid_gs,            // [B * 8]
    __nv_bfloat16* __restrict__ slot_out_bf      // [B * 8, 2048] bf16
) {
    __shared__ __align__(16) uint8_t s_a[2][V30_MOE_BM][V26_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_w[2][64][V26_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_sa[2][V30_MOE_BM][8];
    __shared__ __align__(16) uint8_t s_sw[2][64][8];
    __shared__ int32_t s_ts[V30_MOE_BM];
    __shared__ float s_rw[V30_MOE_BM];

    pdl_wait_primary();

    const unsigned int tiles = num_tiles[0];
    const unsigned int block = blockIdx.y * gridDim.x + blockIdx.x;
    if (block >= tiles * gridDim.x) return;
    const unsigned int weight_block = block / tiles;
    const int t_glob = block - weight_block * tiles;
    const int e = tile_expert[t_glob];
    const int start = tile_start[t_glob];
    const int tile_m = tile_len[t_glob];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tq = lane & 3;
    const int n_blk = weight_block * 64;
    const float dts = down_ts[e];

    if (tid < V30_MOE_BM) {
        const bool valid = tid < tile_m;
        const int id = valid ? sorted_tok_slot[start + tid] : 0;
        s_ts[tid] = valid ? id : -1;
        s_rw[tid] = valid ? (topk_weights[id] * mid_gs[id] * dts) : 0.0f;
    }
    __syncthreads();

    const size_t w_base = ((size_t)e * 2048 + n_blk) * 256;
    const size_t ws_base = ((size_t)e * 2048 + n_blk) * 32;
    // Use warps 2 and 3 for activation data while warps 0 and 1 copy weight scales.
    const int a_r = (tid >> 2) & (V30_MOE_BM - 1);
    const int a_c = (tid & 3) << 4;
    const int a_row = (s_ts[a_r] >= 0) ? s_ts[a_r] : 0;
    const int sa_row = (tid < V30_MOE_BM && s_ts[tid] >= 0) ? s_ts[tid] : 0;

    auto issue_stage = [&](int stage, int kt) {
        if (tid >= 64) {
            v9p_cp_async_ca_16(
                &s_a[stage][a_r][a_c], mid_packed + (size_t)a_row * 256 + kt * 64 + a_c, (a_r < tile_m) ? 16u : 0u
            );
        }
        if (tid < V30_MOE_BM) {
            cp_async_8_zfill_v26(
                &s_sa[stage][tid][0], mid_scales + (size_t)sa_row * 32 + kt * 8, (tid < tile_m) ? 8u : 0u
            );
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int idx = tid + pass * 128;
            const int r = idx >> 2;
            const int c = (idx & 3) << 4;
            v9p_cp_async_ca_16(&s_w[stage][r][c], down_u8 + w_base + (size_t)r * 256 + kt * 64 + c, 16u);
        }
        if (tid < 64) {
            cp_async_8_zfill_v26(&s_sw[stage][tid][0], down_sc + ws_base + (size_t)tid * 32 + kt * 8, 8u);
        }
    };

    float acc[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.0f;
    }

    constexpr int NUM_K_TILES = 512 / 128;
    issue_stage(0, 0);
    v9p_cp_async_commit();

    #pragma unroll 1
    for (int kt = 0; kt < NUM_K_TILES; ++kt) {
        const int cur = kt & 1;
        if (kt + 1 < NUM_K_TILES) {
            issue_stage(cur ^ 1, kt + 1);
            v9p_cp_async_commit();
            v9p_cp_async_wait<1>();
        } else {
            v9p_cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            const int bo = (kk << 5) + (tq << 2);
            const uint32_t a0 = lds_b32_v26(&s_a[cur][g][bo]);
            const uint32_t a1 = lds_b32_v26(&s_a[cur][g + 8][bo]);
            const uint32_t a2 = lds_b32_v26(&s_a[cur][g][bo + 16]);
            const uint32_t a3 = lds_b32_v26(&s_a[cur][g + 8][bo + 16]);
            const uint32_t sfa = lds_b32_v26(&s_sa[cur][g + ((tq & 1) << 3)][kk << 2]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int n = warp * 16 + nt * 8 + g;
                const uint32_t b0 = lds_b32_v26(&s_w[cur][n][bo]);
                const uint32_t b1 = lds_b32_v26(&s_w[cur][n][bo + 16]);
                const uint32_t sb = lds_b32_v26(&s_sw[cur][n][kk << 2]);
                mma_nvfp4_m16n8k64_v26(a0, a1, a2, a3, b0, b1, sfa, sb, acc[nt]);
            }
        }
        __syncthreads();
    }

    const int ts_lo = s_ts[g];
    const int ts_hi = s_ts[g + 8];
    const float rw_lo = s_rw[g];
    const float rw_hi = s_rw[g + 8];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int col = n_blk + warp * 16 + nt * 8 + tq * 2;
        if (ts_lo >= 0) {
            *reinterpret_cast<__nv_bfloat162*>(slot_out_bf + (size_t)ts_lo * 2048 + col) =
                __floats2bfloat162_rn(acc[nt][0] * rw_lo, acc[nt][1] * rw_lo);
        }
        if (ts_hi >= 0) {
            *reinterpret_cast<__nv_bfloat162*>(slot_out_bf + (size_t)ts_hi * 2048 + col) =
                __floats2bfloat162_rn(acc[nt][2] * rw_hi, acc[nt][3] * rw_hi);
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// V30-12: W4A4 NVFP4 output head, four 16-row slabs per vocabulary tile.
// ============================================================================
// Batches above 32 rows otherwise stream the same vocabulary weights once per 32 rows.
// Each block stages a 128-column vocabulary tile once per K step and feeds the same
// weight fragments to four 16-row slabs. For B = 256 this halves the number of row groups
// that read each weight tile, from eight to four. One 16-row score buffer serves all slabs
// in turn to keep enough shared memory for two blocks per multiprocessor.
#define V30_LM_MAX_SPLITS 96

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
    __shared__ __align__(16) uint8_t s_a[2][V30_LM_BM][V26_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_w[2][V27_LM_BN][V26_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_sa[2][V30_LM_BM][8];
    __shared__ __align__(16) uint8_t s_sw[2][V27_LM_BN][8];
    __shared__ __align__(16) float s_tile[16][V27_LM_TILE_LD];
    __shared__ float s_rs[V30_LM_BM];

    pdl_wait_primary();

    const int nvb = (num_v_blocks > 0) ? num_v_blocks : V29_LM_VBLOCKS;
    const int vb = blockIdx.x;
    const int row0 = blockIdx.y * V30_LM_BM;
    if (nvb > V30_LM_MAX_SPLITS || vb >= nvb || row0 >= B || V <= 0) return;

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

    auto issue_stage = [&](int stage, int it) {
        const int kt = it % K_STAGES;
        const int vt = v_beg + (it / K_STAGES) * V27_LM_BN;
        const int col = (tid & 3) << 4;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = (tid >> 2) + pass * 32;
            const int row = row0 + r;
            v9p_cp_async_ca_16(
                &s_a[stage][r][col],
                act_packed + (size_t)min(row, B - 1) * 1024 + kt * 64 + col,
                row < B ? 16u : 0u
            );
        }
        if (tid < V30_LM_BM) {
            const int row = row0 + tid;
            cp_async_8_zfill_v26(
                &s_sa[stage][tid][0], act_scales + (size_t)min(row, B - 1) * 128 + kt * 8,
                row < B ? 8u : 0u
            );
        }
        const uint64_t w_policy = v9p_make_evict_first_policy();
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int r = (tid >> 2) + pass * 32;
            const bool valid = vt + r < v_end;
            v9p_cp_async_cg_16_zfill_evict_first(
                &s_w[stage][r][col],
                w_packed + (size_t)(valid ? vt + r : v_beg) * 1024 + kt * 64 + col,
                valid ? 16u : 0u,
                w_policy
            );
        }
        const bool valid = vt + tid < v_end;
        cp_async_8_zfill_v26(
            &s_sw[stage][tid][0], w_scales + (size_t)(valid ? vt + tid : v_beg) * 128 + kt * 8,
            valid ? 8u : 0u
        );
    };

    float tk_v[M_TILES][WARP_ROWS];
    int32_t tk_i[M_TILES][WARP_ROWS];
    float cur_min[M_TILES][WARP_ROWS];
    int fill_cnt[M_TILES][WARP_ROWS] = {};
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int r = 0; r < WARP_ROWS; ++r) {
            tk_v[mt][r] = neg_inf;
            tk_i[mt][r] = 0x7fffffff;
            cur_min[mt][r] = neg_inf;
        }
    }

    float acc[M_TILES][4][4] = {};
    const int total = n_tiles * K_STAGES;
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
            uint32_t af[M_TILES][4];
            uint32_t sfa[M_TILES];
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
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
                for (int mt = 0; mt < M_TILES; ++mt) {
                    if (row0 + mt * 16 < B) {
                        mma_nvfp4_m16n8k64_v26(
                            af[mt][0], af[mt][1], af[mt][2], af[mt][3], b0, b1, sfa[mt], sb, acc[mt][nt]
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

                #pragma unroll
                for (int r = 0; r < WARP_ROWS; ++r) {
                    const int lr = warp * WARP_ROWS + r;
                    if (slab_row + lr < B) {
                        #pragma unroll 1
                        for (int j = 0; j < 4; ++j) {
                            const int col = j * 32 + lane;
                            const int32_t vid = vt0 + col;
                            const float val = s_tile[lr][col];
                            // IDs arrive in ascending order, so equal scores can keep the earlier ID.
                            const bool cand = vid < v_end && val == val &&
                                (fill_cnt[mt][r] < V27_TOPK || val > cur_min[mt][r]);
                            unsigned mask = __ballot_sync(0xffffffffu, cand);
                            while (mask != 0u) {
                                const int src = __ffs(mask) - 1;
                                mask &= mask - 1u;
                                const float cv = __shfl_sync(0xffffffffu, val, src);
                                const int32_t ci = __shfl_sync(0xffffffffu, vid, src);
                                warp_topk_insert_sm120(
                                    cv, ci, V27_TOPK, lane, tk_v[mt][r], tk_i[mt][r],
                                    cur_min[mt][r], fill_cnt[mt][r]
                                );
                            }
                        }
                    }
                }
                // The next slab reuses the score buffer only after every warp consumes it.
                __syncthreads();
            }
        }
    }

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        #pragma unroll
        for (int r = 0; r < WARP_ROWS; ++r) {
            const int row = row0 + mt * 16 + warp * WARP_ROWS + r;
            if (row < B) {
                float val = (lane < fill_cnt[mt][r]) ? tk_v[mt][r] : neg_inf;
                int32_t id = (lane < fill_cnt[mt][r]) ? tk_i[mt][r] : 0x7fffffff;
                warp_sort32_desc_v27(val, id, lane);
                const size_t o = ((size_t)row * nvb + vb) * V27_TOPK + lane;
                out_vals[o] = val;
                out_ids[o] = (id == 0x7fffffff) ? -1 : id;
            }
        }
    }

    pdl_launch_dependents();
}
