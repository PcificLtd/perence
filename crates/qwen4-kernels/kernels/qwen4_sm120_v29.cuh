// V29 (Track K, Blackwell sm_120a / sm_121a): wide verify, Graph A and K = 16 kernels.
//
//   1. shared_gate_bf16_dot_v29_sm120: the MoE shared-expert gate sigmoid input
//      y[b] = dot(bf16(x[b]), w) in FP32 (one warp per token, zero SMEM), replacing the cuBLAS
//      N = 1 BF16 GEMM plus the f32_to_bf16_vec activation cast that fed it.
//   2. fused_hc_inject_rmsnorm_wide_v29_sm120: the exact math and ABI of
//      fused_hc_inject_rmsnorm_fp16_bf16_sm120 at 6 CTAs per SM, for B = 1..=65535.
//   3. fused_hc_up_mix_nvfp4_wide_v29_sm120: the exact math and ABI of
//      fused_hc_up_mix_nvfp4_v7_sm120 with 16-token tiles spread over blockIdx.y, so B > 8 runs
//      ceil(B / 16) x 256 CTAs instead of one serial 8-token loop per CTA.
//   4. lmhead_nvfp4_w4a4_topk32_v29_sm120: lmhead_nvfp4_w4a4_topk32_v27_sm120 with num_v_blocks
//      defaulting to 32 (when <= 0) and capped at 32 partial lists per row.
//   5. lmhead_topk_stoch_reduce_verify_multi_slot_v29_sm120: lmhead_stoch_verify_multi_slot_v25_sm120
//      raised from K <= 12 to K <= 16 plus per-slot draft counts (slot_draft_lens).
//   6. dflash2_shortlist_lmhead_dynlen_v29_sm120: gemv_nvfp4_shortlist_lmhead_topk_batched_v25_sm120
//      with the shortlist length read from device memory, so a captured CUDA graph replays it
//      unchanged while the shortlist grows.
//
// Included at the bottom of `qwen4_sm120.cu` after `qwen4_sm120_v28_prefill.cuh`, so it reuses
// that translation unit's helpers and includes no headers of its own.
//
// CPU references: `crates/qwen4-kernels/tests/v29_tdd.rs`.

#define V29_MAX_K 16
#define V29_MAX_SPLITS 32
#define V29_LM_VBLOCKS 32
#define V29_HC_BM 16

// BF16 round-to-nearest-even of an FP32 activation, kept in FP32 (the cuBLAS BF16 GEMM input).
__device__ __forceinline__ float bf16_round_v29(float v) {
    return __bfloat162float(__float2bfloat16_rn(v));
}

// ============================================================================
// V29-1: shared expert gate logit, BF16 weight [K] x FP32 activations [B, K] -> FP32 [B].
// ============================================================================
// Warp w of block bx owns token row 4 * bx + w. Lane l reads 4 consecutive elements at
// k = 4 l + 128 i (float4 of x, uint2 of 4 BF16 weights), rounds x to BF16 exactly like the
// f32_to_bf16_vec + cuBLAS path, accumulates with FP32 fma in k order, and the warp
// butterfly-sums the 32 partials. Requires K % 4 == 0.
// Static SMEM: 0 B.
// Grid: ((B + 3) / 4, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void shared_gate_bf16_dot_v29_sm120(
    const __nv_bfloat16* __restrict__ w_bf16, // [K] (N = 1)
    const float* __restrict__ x_f32,          // [B, K]
    float* __restrict__ y_f32,                // [B]
    int B,
    int K
) {
    pdl_wait_primary();

    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row < B && K > 0 && (K & 3) == 0) {
        const float* x_row = x_f32 + (size_t)row * K;
        float acc = 0.0f;
        #pragma unroll 2
        for (int k = lane * 4; k < K; k += 128) {
            const float4 xv = *reinterpret_cast<const float4*>(x_row + k);
            const uint2 wr = *reinterpret_cast<const uint2*>(w_bf16 + k);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wr);
            const float2 w01 = __bfloat1622float2(w2[0]);
            const float2 w23 = __bfloat1622float2(w2[1]);
            acc = fmaf(bf16_round_v29(xv.x), w01.x, acc);
            acc = fmaf(bf16_round_v29(xv.y), w01.y, acc);
            acc = fmaf(bf16_round_v29(xv.z), w23.x, acc);
            acc = fmaf(bf16_round_v29(xv.w), w23.y, acc);
        }
        acc = warp_reduce_sum_all_sm120(acc);
        if (lane == 0) y_f32[row] = acc;
    }

    pdl_launch_dependents();
}

// ============================================================================
// V29-2: HC inject + in-place stream combine + per-stream Gemma RMSNorm, any B.
// ============================================================================
// Block (s, b): alpha = 2 sigmoid(0.25 dot(inject_w_bf16[s, 0..8191], prev_hc_normed[b])),
// hc_streams[b, s] += alpha * block_out[b] (in place), then
// next_hc_normed[b, s] = v * rsqrt(mean(v^2) + eps) * (1 + next_norm_w_bf16[s]) in F32 and / or FP16.
// Each block touches only (b, s), so blocks never race; prev_hc_normed and next_hc_normed must be
// disjoint. Two __syncthreads() per block, register-resident 8 floats per thread.
// Static SMEM: 64 B.
// Grid: (4, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 6) void fused_hc_inject_rmsnorm_wide_v29_sm120(
    const __nv_bfloat16* __restrict__ inject_w_bf16,    // [4, 8192] bf16
    const float* __restrict__ prev_hc_normed,           // [B, 8192] f32 (disjoint from next_hc_normed)
    const float* __restrict__ block_out,                // [B, 2048] f32
    float* __restrict__ hc_streams,                     // [B, 4, 2048] f32 (updated IN-PLACE)
    const __nv_bfloat16* __restrict__ next_norm_w_bf16, // [4, 2048] bf16 (Gemma 1 + w)
    float* __restrict__ next_hc_normed,                 // [B, 8192] f32 (nullable, disjoint from prev)
    __half* __restrict__ next_hc_normed_fp16,           // [B, 8192] fp16 (nullable)
    float eps,
    int B
) {
    const int s = blockIdx.x;
    const int b = blockIdx.y;
    if (s >= 4 || b >= B || B <= 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[8];
    __shared__ float s_red2[8];

    const uint4* w_row = reinterpret_cast<const uint4*>(inject_w_bf16 + (size_t)s * 8192);
    const uint4 w_first = w_row[tid];

    pdl_wait_primary();

    const float* prev_tok = prev_hc_normed + (size_t)b * 8192;
    float dot = 0.0f;
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int vec_idx = tid + pass * 256;
        const uint4 raw = (pass == 0) ? w_first : w_row[vec_idx];
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 w0 = __bfloat1622float2(bf2[0]);
        const float2 w1 = __bfloat1622float2(bf2[1]);
        const float2 w2 = __bfloat1622float2(bf2[2]);
        const float2 w3 = __bfloat1622float2(bf2[3]);
        const float* xb = prev_tok + (vec_idx << 3);
        const float4 x0 = *reinterpret_cast<const float4*>(xb);
        const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
        dot = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, dot))));
        dot = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, dot))));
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
    float4 v0 = *reinterpret_cast<const float4*>(hc_streams + stream_off);
    float4 v1 = *reinterpret_cast<const float4*>(hc_streams + stream_off + 4);

    v0.x = fmaf(bo0.x, alpha, v0.x);
    v0.y = fmaf(bo0.y, alpha, v0.y);
    v0.z = fmaf(bo0.z, alpha, v0.z);
    v0.w = fmaf(bo0.w, alpha, v0.w);
    v1.x = fmaf(bo1.x, alpha, v1.x);
    v1.y = fmaf(bo1.y, alpha, v1.y);
    v1.z = fmaf(bo1.z, alpha, v1.z);
    v1.w = fmaf(bo1.w, alpha, v1.w);

    *reinterpret_cast<float4*>(hc_streams + stream_off) = v0;
    *reinterpret_cast<float4*>(hc_streams + stream_off + 4) = v1;

    float lsq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
    lsq = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, lsq))));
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

    float4 n0, n1;
    n0.x = v0.x * inv * (g0.x + 1.0f);
    n0.y = v0.y * inv * (g0.y + 1.0f);
    n0.z = v0.z * inv * (g1.x + 1.0f);
    n0.w = v0.w * inv * (g1.y + 1.0f);
    n1.x = v1.x * inv * (g2.x + 1.0f);
    n1.y = v1.y * inv * (g2.y + 1.0f);
    n1.z = v1.z * inv * (g3.x + 1.0f);
    n1.w = v1.w * inv * (g3.y + 1.0f);

    if (next_hc_normed != nullptr) {
        *reinterpret_cast<float4*>(next_hc_normed + stream_off) = n0;
        *reinterpret_cast<float4*>(next_hc_normed + stream_off + 4) = n1;
    }
    if (next_hc_normed_fp16 != nullptr) {
        __half2 h[4];
        h[0] = __floats2half2_rn(n0.x, n0.y);
        h[1] = __floats2half2_rn(n0.z, n0.w);
        h[2] = __floats2half2_rn(n1.x, n1.y);
        h[3] = __floats2half2_rn(n1.z, n1.w);
        *reinterpret_cast<uint4*>(next_hc_normed_fp16 + stream_off) = *reinterpret_cast<const uint4*>(h);
    }

    pdl_launch_dependents();
}

// ============================================================================
// V29-3: HC up (NVFP4 [8192, 256]) + sigmoid mix over 4 streams, 16-token tiles.
// ============================================================================
// Block (bx, by) owns hidden columns 8 bx + 0..7 (warp w -> column 8 bx + w) for tokens
// 16 by + 0..15. Lane l covers stream s = l / 8 and K slice 32 (l % 8) .. +31 of row
// s * 2048 + col: its 16 weight bytes + 2 UE4M3 scales are loaded once (above the PDL wait) and
// decoded once into 16 __half2 registers, then reused for all 16 tokens of the tile. Per token,
// identical to fused_hc_up_mix_nvfp4_v7_sm120:
//   a = sum_k fp4(w) * fp16(silu(0.25 x_low[t, k]))   (two packed __hfma2 chains, scales sc.x / sc.y)
//   out[t, col] = 0.25 * sum_s sigmoid(a_s * tensor_scale) * normed[t, s * 2048 + col].
// Static SMEM: 10,240 B.
// Grid: (256, (B + 15) / 16, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_hc_up_mix_nvfp4_wide_v29_sm120(
    const uint8_t* __restrict__ W_up_u8,    // [8192, 128] e2m1
    const uint8_t* __restrict__ W_up_scale, // [8192, 16] ue4m3
    float tensor_scale,
    const float* __restrict__ x_low,  // [B, 256] f32
    const float* __restrict__ normed, // [B, 8192] f32
    float* __restrict__ out,          // [B, 2048] f32
    __half* __restrict__ out_fp16,    // [B, 2048] fp16 (nullable)
    int B
) {
    __shared__ __align__(16) __half s_low_h[V29_HC_BM][8][40];

    const int m0 = blockIdx.y * V29_HC_BM;
    if (blockIdx.x >= 256 || B <= 0 || m0 >= B) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int s = lane >> 3;
    const int qlane = lane & 7;
    const int col = blockIdx.x * 8 + warp_id;
    const int row = s * 2048 + col;

    const uint4 raw = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(W_up_u8 + (size_t)row * 128) + qlane);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(
        reinterpret_cast<const uint16_t*>(W_up_scale + (size_t)row * 16) + qlane
    ));

    pdl_wait_primary();

    const int tile = min(V29_HC_BM, B - m0);
    for (int bi = 0; bi < tile; ++bi) {
        s_low_h[bi][warp_id][lane] = __float2half_rn(silu_f(x_low[(size_t)(m0 + bi) * 256 + tid] * 0.25f));
    }

    __half2 wl[8];
    __half2 wh[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        wl[i] = decode_fp4x2_to_h2_sm120(bytes[i]);
        wh[i] = decode_fp4x2_to_h2_sm120(bytes[i + 8]);
    }
    __syncthreads();

    #pragma unroll 1
    for (int bi = 0; bi < tile; ++bi) {
        const __half* xl = s_low_h[bi][qlane];
        const uint4 xr0 = *reinterpret_cast<const uint4*>(xl);
        const uint4 xr1 = *reinterpret_cast<const uint4*>(xl + 8);
        const uint4 xr2 = *reinterpret_cast<const uint4*>(xl + 16);
        const uint4 xr3 = *reinterpret_cast<const uint4*>(xl + 24);
        const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
        const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
        const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
        const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);

        __half2 a0 = __hmul2(wl[0], x0[0]);
        a0 = __hfma2(wl[1], x0[1], a0);
        a0 = __hfma2(wl[2], x0[2], a0);
        a0 = __hfma2(wl[3], x0[3], a0);
        a0 = __hfma2(wl[4], x1[0], a0);
        a0 = __hfma2(wl[5], x1[1], a0);
        a0 = __hfma2(wl[6], x1[2], a0);
        a0 = __hfma2(wl[7], x1[3], a0);
        __half2 a1 = __hmul2(wh[0], x2[0]);
        a1 = __hfma2(wh[1], x2[1], a1);
        a1 = __hfma2(wh[2], x2[2], a1);
        a1 = __hfma2(wh[3], x2[3], a1);
        a1 = __hfma2(wh[4], x3[0], a1);
        a1 = __hfma2(wh[5], x3[1], a1);
        a1 = __hfma2(wh[6], x3[2], a1);
        a1 = __hfma2(wh[7], x3[3], a1);
        const float2 f0 = __half22float2(a0);
        const float2 f1 = __half22float2(a1);
        float a = (f0.x + f0.y) * sc.x;
        a = fmaf(f1.x + f1.y, sc.y, a);

        a += __shfl_down_sync(0xffffffffu, a, 4);
        a += __shfl_down_sync(0xffffffffu, a, 2);
        a += __shfl_down_sync(0xffffffffu, a, 1);

        const int tok = m0 + bi;
        float contrib = (qlane == 0)
            ? (sigmoid_f(a * tensor_scale) * normed[(size_t)tok * 8192 + row])
            : 0.0f;
        contrib += __shfl_down_sync(0xffffffffu, contrib, 16);
        contrib += __shfl_down_sync(0xffffffffu, contrib, 8);
        if (lane == 0) {
            const float val = contrib * 0.25f;
            const size_t idx = (size_t)tok * 2048 + col;
            out[idx] = val;
            if (out_fp16 != nullptr) {
                out_fp16[idx] = __float2half_rn(val);
            }
        }
    }

    pdl_launch_dependents();
}

// ============================================================================
// V29-4: W4A4 NVFP4 lm_head + per-row Top-32, default 32 V-blocks.
// ============================================================================
// Identical to lmhead_nvfp4_w4a4_topk32_v27_sm120 with nvb = num_v_blocks (or 32 when
// num_v_blocks <= 0) and nvb <= 32: grid (32, ceil(B / 32)) is 256 CTAs at B = 256 and 384 at
// B = 384, more than the 170 SMs x 2 CTAs of an RTX 5090 once B >= 352. Output
// [B, nvb, 32] sorted (val desc, id asc), missing entries -inf / -1: the partial_vals /
// partial_ids input of lmhead_topk_stoch_reduce_verify_multi_slot_v29_sm120 with num_partials = nvb.
// Static SMEM: 45,696 B (2 CTAs per SM).
// Grid: (nvb, ceil(B / 32), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 2) void lmhead_nvfp4_w4a4_topk32_v29_sm120(
    const uint8_t* __restrict__ act_packed, // [B, 1024] e2m1 (nvfp4_quantize_rows_v26_sm120, K = 2048)
    const uint8_t* __restrict__ act_scales, // [B, 128] ue4m3
    const float* __restrict__ act_gs,       // [B]
    const uint8_t* __restrict__ w_packed,   // [V, 1024] e2m1
    const uint8_t* __restrict__ w_scales,   // [V, 128] ue4m3
    const float* __restrict__ w_ts,         // [1] lm_head tensor scale
    float* __restrict__ out_vals,           // [B, nvb, 32]
    int32_t* __restrict__ out_ids,          // [B, nvb, 32]
    int B,
    int V,
    int num_v_blocks                        // <= 0 -> 32
) {
    __shared__ __align__(16) uint8_t s_a[2][V27_LM_BM][V26_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_w[2][V27_LM_BN][V26_SMEM_ROW];
    __shared__ __align__(16) uint8_t s_sa[2][V27_LM_BM][8];
    __shared__ __align__(16) uint8_t s_sw[2][V27_LM_BN][8];
    __shared__ __align__(16) float s_tile[V27_LM_BM][V27_LM_TILE_LD];
    __shared__ float s_rs[V27_LM_BM];

    pdl_wait_primary();

    const int nvb = (num_v_blocks > 0) ? num_v_blocks : V29_LM_VBLOCKS;
    const int vb = blockIdx.x;
    const int row0 = blockIdx.y * V27_LM_BM;
    if (nvb > V29_MAX_SPLITS || vb >= nvb || row0 >= B || V <= 0) return;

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

    if (tid < V27_LM_BM) {
        const int r = row0 + tid;
        s_rs[tid] = (r < B) ? act_gs[r] * w_ts[0] : 0.0f;
    }

    const int a_r = tid >> 2;
    const int a_c = (tid & 3) << 4;
    const int a_row = min(row0 + a_r, B - 1);
    const uint32_t a_bytes = (row0 + a_r < B) ? 16u : 0u;
    const int sa_row = min(row0 + (tid & 31), B - 1);
    const uint32_t sa_bytes = (row0 + (tid & 31) < B) ? 8u : 0u;

    auto issue_stage = [&](int stage, int it) {
        const int kt = it & 15;
        const int vt = v_beg + (it >> 4) * V27_LM_BN;
        v9p_cp_async_ca_16(&s_a[stage][a_r][a_c], act_packed + (size_t)a_row * 1024 + kt * 64 + a_c, a_bytes);
        if (tid < V27_LM_BM) {
            cp_async_8_zfill_v26(&s_sa[stage][tid][0], act_scales + (size_t)sa_row * 128 + kt * 8, sa_bytes);
        }
        // Keep 286 MiB vocab shared in L2 across sibling M-slabs whenever gridDim.y > 1.
        const uint64_t w_policy = (gridDim.y > 1u)
            ? createpolicy_l2_evict_normal_sm120()
            : v9p_make_evict_first_policy();
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = tid + pass * 128;
            const int r = idx >> 2;
            const int c = (idx & 3) << 4;
            const bool ok = vt + r < v_end;
            v9p_cp_async_cg_16_zfill_evict_first(
                &s_w[stage][r][c], w_packed + (size_t)(ok ? vt + r : v_beg) * 1024 + kt * 64 + c, ok ? 16u : 0u, w_policy
            );
        }
        const bool ok_s = vt + tid < v_end;
        cp_async_8_zfill_v26(
            &s_sw[stage][tid][0], w_scales + (size_t)(ok_s ? vt + tid : v_beg) * 128 + kt * 8, ok_s ? 8u : 0u
        );
    };

    float tk_v[8];
    int32_t tk_i[8];
    float cur_min[8];
    int fill_cnt[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        tk_v[r] = neg_inf;
        tk_i[r] = 0x7fffffff;
        cur_min[r] = neg_inf;
        fill_cnt[r] = 0;
    }

    float acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;
        }
    }

    const int total = n_tiles * 16;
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
            uint32_t af[2][4];
            uint32_t sfa[2];
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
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
                for (int mt = 0; mt < 2; ++mt) {
                    mma_nvfp4_m16n8k64_v26(af[mt][0], af[mt][1], af[mt][2], af[mt][3], b0, b1, sfa[mt], sb, acc[mt][nt]);
                }
            }
        }
        // Stage `cur` is overwritten by the prefetch issued in iteration it + 1.
        __syncthreads();

        if ((it & 15) == 15) {
            const int vt0 = v_beg + (it >> 4) * V27_LM_BN;
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int r_lo = mt * 16 + g;
                const int r_hi = r_lo + 8;
                const float rs_lo = s_rs[r_lo];
                const float rs_hi = s_rs[r_hi];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int col = warp * 32 + nt * 8 + (tq << 1);
                    const bool ok0 = vt0 + col < v_end;
                    const bool ok1 = vt0 + col + 1 < v_end;
                    *reinterpret_cast<float2*>(&s_tile[r_lo][col]) = make_float2(
                        ok0 ? acc[mt][nt][0] * rs_lo : neg_inf, ok1 ? acc[mt][nt][1] * rs_lo : neg_inf
                    );
                    *reinterpret_cast<float2*>(&s_tile[r_hi][col]) = make_float2(
                        ok0 ? acc[mt][nt][2] * rs_hi : neg_inf, ok1 ? acc[mt][nt][3] * rs_hi : neg_inf
                    );
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) acc[mt][nt][i] = 0.0f;
                }
            }
            __syncthreads();

            // s_tile is rewritten only after the 16 barriers of the next tile.
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int lr = warp * 8 + r;
                if (row0 + lr < B) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int col = j * 32 + lane;
                        const int32_t vid = vt0 + col;
                        const float val = s_tile[lr][col];
                        const bool cand = (vid < v_end) && (val == val) &&
                                          (fill_cnt[r] < V27_TOPK || val > cur_min[r]);
                        unsigned mask = __ballot_sync(0xffffffffu, cand);
                        while (mask != 0u) {
                            const int src = __ffs(mask) - 1;
                            mask &= mask - 1u;
                            const float cv = __shfl_sync(0xffffffffu, val, src);
                            const int32_t ci = __shfl_sync(0xffffffffu, vid, src);
                            warp_topk_insert_sm120(cv, ci, V27_TOPK, lane, tk_v[r], tk_i[r], cur_min[r], fill_cnt[r]);
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int row = row0 + warp * 8 + r;
        if (row < B) {
            float v = (lane < fill_cnt[r]) ? tk_v[r] : neg_inf;
            int32_t id = (lane < fill_cnt[r]) ? tk_i[r] : 0x7fffffff;
            warp_sort32_desc_v27(v, id, lane);
            const size_t o = ((size_t)row * nvb + vb) * V27_TOPK + lane;
            out_vals[o] = v;
            out_ids[o] = (id == 0x7fffffff) ? -1 : id;
        }
    }

    pdl_launch_dependents();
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
