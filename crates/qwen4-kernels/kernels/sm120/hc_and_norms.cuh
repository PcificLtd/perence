// Token/multimodal embeddings, GemmaRMSNorm, and Hyper-Connection (HC) norm/down/up/mix/inject kernels.
#pragma once

// ============================================================================
// 4. HYPER-CONNECTIONS (Exact Qwen4 GroupedGemmaRMSNorm + Mix + Combine)
// ============================================================================
extern "C" __global__ void grouped_gemma_rmsnorm_8192(
    const float* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out, float eps, int B
) {
    const int b = blockIdx.x;
    const int s = blockIdx.y;
    if (b >= B) return;
    const size_t base = (size_t)b * 8192 + (size_t)s * 2048;
    const size_t w_base = (size_t)s * 2048;

    float local_sq = 0.0f;
    for (int i = threadIdx.x; i < 2048; i += 256) {
        float v = x[base + i];
        local_sq = fmaf(v, v, local_sq);
    }
    __shared__ float s_sum[8];
    float ws = warp_reduce_sum(local_sq);
    if ((threadIdx.x & 31) == 0) s_sum[threadIdx.x >> 5] = ws;
    __syncthreads();
    if (threadIdx.x < 32) {
        float tot = (threadIdx.x < 8) ? s_sum[threadIdx.x] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (threadIdx.x == 0) s_sum[0] = rsqrtf(tot / 2048.0f + eps);
    }
    __syncthreads();
    float inv = s_sum[0];

    for (int i = threadIdx.x; i < 2048; i += 256) {
        float g = 1.0f + __bfloat162float(w[w_base + i]);
        out[base + i] = x[base + i] * inv * g;
    }
}

extern "C" __global__ void hc_silu_div4(float* __restrict__ x, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] = silu_f(x[i] * 0.25f);
}

extern "C" __global__ void hc_mix_reduce_4x2048(
    const float* __restrict__ normed, const float* __restrict__ up_logits,
    float* __restrict__ out, int B
) {
    const int b = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (b >= B || col >= 2048) return;
    const size_t base = (size_t)b * 8192;
    float acc = 0.0f;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t idx = base + (size_t)s * 2048 + col;
        acc = fmaf(sigmoid_f(up_logits[idx]), normed[idx], acc);
    }
    out[(size_t)b * 2048 + col] = acc * 0.25f;
}

extern "C" __global__ void hc_combine_4x2048(
    float* __restrict__ residual, const float* __restrict__ block_out,
    const float* __restrict__ inject_logits, int B
) {
    const int b = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (b >= B || col >= 2048) return;
    const float bo = block_out[(size_t)b * 2048 + col];
    const size_t base = (size_t)b * 8192;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float w = 2.0f * sigmoid_f(inject_logits[(size_t)b * 4 + s] * 0.25f);
        residual[base + (size_t)s * 2048 + col] = fmaf(bo, w, residual[base + (size_t)s * 2048 + col]);
    }
}

extern "C" __global__ void embed_tokens_to_hc4(
    const __nv_bfloat16* __restrict__ embed_table,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ hc_streams,
    int B
) {
    const int b = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (b >= B || col >= 2048) return;
    int tid = token_ids[b];
    float v = __bfloat162float(embed_table[(size_t)tid * 2048 + col]);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        hc_streams[(size_t)b * 8192 + s * 2048 + col] = v;
    }
}

// Exact GemmaRMSNorm over 2048 dims (e.g. mtp.pre_fc_norm_embedding.weight [2048]).
// Grid: (B, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void gemma_rmsnorm_2048(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out,
    float eps,
    int B
) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;
    const size_t base = (size_t)b * 2048;

    float v[8];
    float local_sq = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float val = x[base + tid + j * 256];
        v[j] = val;
        local_sq = fmaf(val, val, local_sq);
    }

    __shared__ float s_sum[8];
    float ws = warp_reduce_sum(local_sq);
    if ((tid & 31) == 0) s_sum[tid >> 5] = ws;
    __syncthreads();
    if (tid < 32) {
        float tot = (tid < 8) ? s_sum[tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) s_sum[0] = rsqrtf(tot / 2048.0f + eps);
    }
    __syncthreads();
    const float inv = s_sum[0];

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = tid + j * 256;
        const float g = 1.0f + __bfloat162float(w[col]);
        out[base + col] = v[j] * inv * g;
    }
}

// Broadcast text token embeddings OR multimodal vision embeddings into all 4 HC streams [B, 4, 2048].
// Grid: (B, 8, 1), Block: (256, 1, 1).
extern "C" __global__ void embed_tokens_with_mm_to_hc4(
    const __nv_bfloat16* __restrict__ embed_table, // [vocab_size, 2048] bf16
    const int32_t* __restrict__ token_ids,         // [B]
    const float* __restrict__ mm_embeds,           // [num_mm, 2048] f32
    const int32_t* __restrict__ mm_slot_for_tok,   // [B] (-1 for text, >= 0 index into mm_embeds)
    float* __restrict__ hc_streams,                // [B, 8192] f32
    int B
) {
    const int b = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (b >= B || col >= 2048) return;
    const int slot = mm_slot_for_tok[b];
    float v;
    if (slot >= 0) {
        v = mm_embeds[(size_t)slot * 2048 + col];
    } else {
        const int tid = token_ids[b];
        v = __bfloat162float(embed_table[(size_t)tid * 2048 + col]);
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        hc_streams[(size_t)b * 8192 + (size_t)s * 2048 + col] = v;
    }
}

// Single-launch fused Hyper-Connections Grouped Gemma RMSNorm ([B, 4, 2048] with per-stream
// hc_norm_w[s * 2048 + i] and 1.0f + w) + hc.down ([256, 8192] NVFP4):
//   - Replaces grouped_gemma_rmsnorm_8192 + cuMemsetD8Async + hc.down split-K with ONE kernel!
//   - Supports batched B = 1..=4 via `tok = blockIdx.y` (100% backwards-compatible at grid.y == 1).
//   - Stages normalized activations in 16 KiB __half SMEM (6 blocks/SM on Blackwell), ZERO
//     global reads of hc_normed during hc.down, ZERO atomics!
//   - Block (0, tok) also writes exact FP32 hc_normed_out[tok*8192..] (for fused_hc_up_mix & hc_inject).
//   - Writes raw hc_low_out[tok*256..] (fused_hc_up_mix applies silu(v * 0.25f) itself!).
// Grid: (256, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_hc_norm_down_nvfp4_b1(
    const float* __restrict__ hc_streams,       // [B, 4, 2048] f32
    const __nv_bfloat16* __restrict__ hc_norm_w,// [4, 2048] bf16 (per-stream Gemma weights)
    const uint8_t* __restrict__ down_u8,        // [256, 4096] packed NVFP4
    const uint8_t* __restrict__ down_sc,        // [256, 512] FP8 E4M3 block-16 scales
    float down_ts,
    float* __restrict__ hc_normed_out,          // [B, 4, 2048] f32 (written by blockIdx.x == 0)
    float* __restrict__ hc_low_out,             // [B, 256] f32
    float eps
) {
    const int row = blockIdx.x; // 0..255
    if (row >= 256) return;
    const int tok = blockIdx.y; // 0..B-1
    hc_streams += (size_t)tok * 8192;
    if (hc_normed_out != nullptr) {
        hc_normed_out += (size_t)tok * 8192;
    }
    hc_low_out += (size_t)tok * 256;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31

    // Bank-conflict-free 16B-aligned layout: 256 groups of 32 FP16 + 8 FP16 pad (stride 80B = 5*16B).
    __shared__ __align__(16) __half s_normed_h[256][40];
    __shared__ float s_red[4][8];
    __shared__ float s_inv[4];

    pdl_wait_primary();
    // Phase 1a: Per-stream RMS inverse over [4, 2048] (8 contiguous floats per thread per stream).
    float sq[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float* xs = hc_streams + s * 2048 + (tid << 3);
        const float4 v0 = *reinterpret_cast<const float4*>(xs);
        const float4 v1 = *reinterpret_cast<const float4*>(xs + 4);
        float lsq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        lsq = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, lsq))));
        sq[s] = warp_reduce_sum(lsq);
    }
    if (lane == 0) {
        s_red[0][warp_id] = sq[0];
        s_red[1][warp_id] = sq[1];
        s_red[2][warp_id] = sq[2];
        s_red[3][warp_id] = sq[3];
    }
    __syncthreads();

    if (tid < 32) {
        const int s = tid >> 3; // 0..3
        const int w = tid & 7;  // 0..7
        float tot = s_red[s][w];
        tot += __shfl_down_sync(0xffffffffu, tot, 4);
        tot += __shfl_down_sync(0xffffffffu, tot, 2);
        tot += __shfl_down_sync(0xffffffffu, tot, 1);
        if (w == 0) s_inv[s] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();

    // Phase 1b: Apply per-stream Gemma (1.0f + hc_norm_w[s*2048 + i]), stage FP16 in SMEM,
    // and emit exact FP32 hc_normed_out from block 0.
    const bool write_normed = (row == 0 && hc_normed_out != nullptr);
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int off = s * 2048 + (tid << 3);
        const float inv = s_inv[s];
        const float4 v0 = *reinterpret_cast<const float4*>(hc_streams + off);
        const float4 v1 = *reinterpret_cast<const float4*>(hc_streams + off + 4);
        const uint4 wr = *reinterpret_cast<const uint4*>(hc_norm_w + off);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wr);
        const float2 g0 = __bfloat1622float2(w2[0]);
        const float2 g1 = __bfloat1622float2(w2[1]);
        const float2 g2 = __bfloat1622float2(w2[2]);
        const float2 g3 = __bfloat1622float2(w2[3]);

        float4 n0, n1;
        n0.x = v0.x * inv * (1.0f + g0.x);
        n0.y = v0.y * inv * (1.0f + g0.y);
        n0.z = v0.z * inv * (1.0f + g1.x);
        n0.w = v0.w * inv * (1.0f + g1.y);
        n1.x = v1.x * inv * (1.0f + g2.x);
        n1.y = v1.y * inv * (1.0f + g2.y);
        n1.z = v1.z * inv * (1.0f + g3.x);
        n1.w = v1.w * inv * (1.0f + g3.y);

        if (write_normed) {
            *reinterpret_cast<float4*>(hc_normed_out + off) = n0;
            *reinterpret_cast<float4*>(hc_normed_out + off + 4) = n1;
        }

        __half2 h[4];
        h[0] = __floats2half2_rn(n0.x, n0.y);
        h[1] = __floats2half2_rn(n0.z, n0.w);
        h[2] = __floats2half2_rn(n1.x, n1.y);
        h[3] = __floats2half2_rn(n1.z, n1.w);
        *reinterpret_cast<uint4*>(&s_normed_h[off >> 5][off & 31]) = *reinterpret_cast<const uint4*>(h);
    }
    __syncthreads();

    // Phase 2: 256 threads x 32 weights = 8192 K in ONE single loop-free pass against SMEM!
    const uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(down_u8 + (size_t)row * 4096) + tid);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(
        reinterpret_cast<const uint16_t*>(down_sc + (size_t)row * 512) + tid
    ));
    // V13: early PDL trigger after Phase 2 weight/scale loads, before compute/reduction tail.
    pdl_launch_dependents();
    const __half* xh = &s_normed_h[tid][0];

    const float g0 = dot16_fp4_fp16x_h2_sm120(bytes, xh);
    const float g1 = dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16);
    const float acc = fmaf(g0, sc.x, g1 * sc.y);

    const float ws = warp_reduce_sum(acc);
    if (lane == 0) s_red[0][warp_id] = ws;
    __syncthreads();

    if (tid < 32) {
        float tot = (tid < 8) ? s_red[0][tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) hc_low_out[row] = tot * down_ts;
    };
}

// Single-launch fused Hyper-Connections hc.inject (BF16 [4, 8192]) + hc_combine ([B, 4, 2048]):
//   - Replaces hc_inject_splitk32_bf16 + fused_hc_combine_from_splitk32_4x2048 (ZERO partials buf!)
//   - Supports batched B = 1..=4 via `tok = blockIdx.y` (100% backwards-compatible at grid.y == 1).
//   - Exact formula: scale[s] = 2.0f * sigmoid_f(dot * 0.25f)
//                    hc_streams[tok, s, col] = fmaf(block_out[tok, col], scale[s], hc_streams[tok, s, col])
// Grid: (4, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_hc_inject_combine_bf16_b1(
    const __nv_bfloat16* __restrict__ inject_w, // [4, 8192] bf16
    const float* __restrict__ hc_normed,        // [B, 8192] f32
    const float* __restrict__ block_out,        // [B, 2048] f32
    float* __restrict__ hc_streams              // [B, 4, 2048] f32 (updated in-place)
) {
    const int s = blockIdx.x; // 0..3
    if (s >= 4) return;
    const int tok = blockIdx.y; // 0..B-1
    hc_normed += (size_t)tok * 8192;
    block_out += (size_t)tok * 2048;
    hc_streams += (size_t)tok * 8192;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ float s_red[8];

    pdl_wait_primary();

    const uint4* w_row = reinterpret_cast<const uint4*>(inject_w + (size_t)s * 8192);
    float acc = 0.0f;
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int vec_idx = tid + pass * 256; // 0..1023 (1024 * 8 = 8192)
        const uint4 raw = ld_cs_u4(w_row + vec_idx);
        const __nv_bfloat162* bf2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 w0 = __bfloat1622float2(bf2[0]);
        const float2 w1 = __bfloat1622float2(bf2[1]);
        const float2 w2 = __bfloat1622float2(bf2[2]);
        const float2 w3 = __bfloat1622float2(bf2[3]);

        const float* xb = hc_normed + (vec_idx << 3);
        const float4 x0 = *reinterpret_cast<const float4*>(xb);
        const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);

        acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc))));
        acc = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc))));
    }

    const float ws = warp_reduce_sum(acc);
    if (lane == 0) s_red[warp_id] = ws;
    __syncthreads();

    if (tid < 32) {
        float tot = (tid < 8) ? s_red[tid] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (tid == 0) s_red[0] = 2.0f * sigmoid_f(tot * 0.25f);
    }
    __syncthreads();

    const float scale = s_red[0];
    float* stream_out = hc_streams + (size_t)s * 2048;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int v4 = tid + pass * 256; // 0..511 (512 * 4 = 2048)
        const int col = v4 << 2;
        const float4 bo = *reinterpret_cast<const float4*>(block_out + col);
        float4 res = *reinterpret_cast<const float4*>(stream_out + col);
        res.x = fmaf(bo.x, scale, res.x);
        res.y = fmaf(bo.y, scale, res.y);
        res.z = fmaf(bo.z, scale, res.z);
        res.w = fmaf(bo.w, scale, res.w);
        *reinterpret_cast<float4*>(stream_out + col) = res;
    }

    pdl_launch_dependents();
}

// V7 4-block HC inject (BF16 [4, 8192]) + in-place stream combine + per-stream Gemma RMSNorm
// emitting BOTH F32 `next_hc_normed` and FP16 `next_hc_normed_fp16`!
// V8-P0: 2D-parallelized HC inject (BF16 [4, 8192]) + in-place stream combine + per-stream
// Gemma RMSNorm emitting BOTH F32 `next_hc_normed` and FP16 `next_hc_normed_fp16`!
//   - Grid = (4, B, 1), Block = (256, 1, 1): 1 block per `(stream s, token b)` pair!
//   - Eliminates serial `for (int bi ...)` loop -> B x more SMs active & ONLY 2 __syncthreads() total!
//   - Normal L2-cacheable loads keep `inject_w_bf16[s]` and `next_norm_w_bf16[s]` hot in L2 across b=0..B-1.
//   - Race-free invariant: `prev_hc_normed` and `next_hc_normed` MUST be disjoint; `hc_streams`
//     is updated 100% IN-PLACE (block (s, b) only accesses (b, s) -> zero cross-block hazard!).
// Grid: (4, B, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_hc_inject_rmsnorm_fp16_bf16_sm120(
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
    const int s = blockIdx.x; // 0..3
    const int b = blockIdx.y; // 0..B-1
    if (s >= 4 || b >= B || B <= 0) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;    // 0..31

    __shared__ float s_red[8];
    __shared__ float s_red2[8];

    // V10-P4: Hoist initial read-only inject_w_bf16 weight chunk ABOVE pdl_wait_primary()!
    const uint4* w_row = reinterpret_cast<const uint4*>(inject_w_bf16 + (size_t)s * 8192);
    const uint4 w_first = w_row[tid];

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    // Phase 1: Vectorized dot(inject_w_bf16[s, 0..8191], prev_hc_normed[b, 0..8191]) -> scalar alpha.
    const float* prev_tok = prev_hc_normed + (size_t)b * 8192;
    float dot = 0.0f;

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int vec_idx = tid + pass * 256; // 0..1023 (1024 * 8 = 8192)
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

    // Phase 2: In-place stream update + register-resident RMSNorm + dual F32/FP16 emit.
    const int col = tid << 3; // 8 contiguous floats per thread (256 * 8 = 2048)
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
        *reinterpret_cast<uint4*>(next_hc_normed_fp16 + stream_off) =
            *reinterpret_cast<const uint4*>(h);
    }
;
}

// V10-P1: Single-W-read, single-FP4-decode HC up + mix_reduce (B = 1..=8) with FP16 SMEM staging,
// PDL-hoisted weight prefetch, and packed __hfma2:
//   - Stages 5 KiB 16-byte-aligned bank-conflict-free `__half s_low_h[8][8][40]`
//   - Hoists read-only `W_up_u8`/`W_up_scale` streaming load ABOVE `pdl_wait_primary()`!
//   - Hoists `decode_fp4x2_to_h2_sm120` OUTSIDE `for (int bi = 0; bi < tile; ++bi)` (eliminates 4x-8x
//     redundant FP4 dequant across all 81 calls/round!) and removes the redundant trailing barrier!
// Grid: (256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void fused_hc_up_mix_nvfp4_v7_sm120(
    const uint8_t* __restrict__ W_up_u8,
    const uint8_t* __restrict__ W_up_scale,
    float tensor_scale,
    const float* __restrict__ x_low,  // [B, 256] f32
    const float* __restrict__ normed, // [B, 8192] f32
    float* __restrict__ out,          // [B, 2048] f32
    __half* __restrict__ out_fp16,    // [B, 2048] fp16 (nullable)
    int B
) {
    if (blockIdx.x >= 256 || B <= 0) return;

    // Stride 40 __half = 80 bytes = 5 uint4s (16-byte aligned, gcd(5, 8) = 1 -> 0 bank conflicts!).
    __shared__ __align__(16) __half s_low_h[8][8][40];

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int s = lane >> 3;      // 0..3 (stream index)
    const int qlane = lane & 7;   // 0..7 (8 * 32 = 256 K)
    const int col = blockIdx.x * 8 + warp_id;
    const int row = s * 2048 + col;

    // Hoist read-only W_up weight + scale loads ABOVE pdl_wait_primary() so Blackwell PDL overlaps
    // GDDR7 fetch with the producer kernel's epilogue!
    const uint4 raw = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(W_up_u8 + (size_t)row * 128) + qlane);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);
    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(
        reinterpret_cast<const uint16_t*>(W_up_scale + (size_t)row * 16) + qlane
    ));

    pdl_wait_primary();
    // V13: early PDL trigger: weight loads are already issued; dependents only prefetch their own
    // weights before their own pdl_wait_primary(), so firing here overlaps their prologue with our tail.
    pdl_launch_dependents();

    for (int b0 = 0; b0 < B; b0 += 8) {
        const int tile = min(8, B - b0);
        for (int bi = 0; bi < tile; ++bi) {
            s_low_h[bi][tid >> 5][tid & 31] =
                __float2half_rn(silu_f(x_low[(size_t)(b0 + bi) * 256 + tid] * 0.25f));
        }
        __syncthreads();

        float acc[8];
        // First 8 bytes (16 NVFP4 weights, scale sc.x): decode ONCE into 8 __half2 regs, reuse across tile!
        {
            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[0]);
            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[1]);
            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[2]);
            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[3]);
            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[4]);
            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[5]);
            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[6]);
            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[7]);

            for (int bi = 0; bi < tile; ++bi) {
                const __half* xl = s_low_h[bi][qlane];
                const uint4 xr0 = *reinterpret_cast<const uint4*>(xl);
                const uint4 xr1 = *reinterpret_cast<const uint4*>(xl + 8);
                const __half2* x0 = reinterpret_cast<const __half2*>(&xr0);
                const __half2* x1 = reinterpret_cast<const __half2*>(&xr1);
                __half2 a0 = __hmul2(w0, x0[0]);
                a0 = __hfma2(w1, x0[1], a0);
                a0 = __hfma2(w2, x0[2], a0);
                a0 = __hfma2(w3, x0[3], a0);
                a0 = __hfma2(w4, x1[0], a0);
                a0 = __hfma2(w5, x1[1], a0);
                a0 = __hfma2(w6, x1[2], a0);
                a0 = __hfma2(w7, x1[3], a0);
                const float2 f0 = __half22float2(a0);
                acc[bi] = (f0.x + f0.y) * sc.x;
            }
        }
        // Second 8 bytes (16 NVFP4 weights, scale sc.y): reuse same 8 __half2 regs across tile!
        {
            const __half2 w0 = decode_fp4x2_to_h2_sm120(bytes[8]);
            const __half2 w1 = decode_fp4x2_to_h2_sm120(bytes[9]);
            const __half2 w2 = decode_fp4x2_to_h2_sm120(bytes[10]);
            const __half2 w3 = decode_fp4x2_to_h2_sm120(bytes[11]);
            const __half2 w4 = decode_fp4x2_to_h2_sm120(bytes[12]);
            const __half2 w5 = decode_fp4x2_to_h2_sm120(bytes[13]);
            const __half2 w6 = decode_fp4x2_to_h2_sm120(bytes[14]);
            const __half2 w7 = decode_fp4x2_to_h2_sm120(bytes[15]);

            for (int bi = 0; bi < tile; ++bi) {
                const __half* xl = s_low_h[bi][qlane] + 16;
                const uint4 xr2 = *reinterpret_cast<const uint4*>(xl);
                const uint4 xr3 = *reinterpret_cast<const uint4*>(xl + 8);
                const __half2* x2 = reinterpret_cast<const __half2*>(&xr2);
                const __half2* x3 = reinterpret_cast<const __half2*>(&xr3);
                __half2 a1 = __hmul2(w0, x2[0]);
                a1 = __hfma2(w1, x2[1], a1);
                a1 = __hfma2(w2, x2[2], a1);
                a1 = __hfma2(w3, x2[3], a1);
                a1 = __hfma2(w4, x3[0], a1);
                a1 = __hfma2(w5, x3[1], a1);
                a1 = __hfma2(w6, x3[2], a1);
                a1 = __hfma2(w7, x3[3], a1);
                const float2 f1 = __half22float2(a1);
                acc[bi] = fmaf(f1.x + f1.y, sc.y, acc[bi]);
            }
        }

        for (int bi = 0; bi < tile; ++bi) {
            float a = acc[bi];
            a += __shfl_down_sync(0xffffffffu, a, 4);
            a += __shfl_down_sync(0xffffffffu, a, 2);
            a += __shfl_down_sync(0xffffffffu, a, 1);

            const int tok = b0 + bi;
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
        if (b0 + 8 < B) {
            __syncthreads();
        }
    }
;
}

// V13-2: Weight-resident batched Hyper-Connections Gemma RMSNorm + NVFP4 hc.down for B = 1..=16.
//   - `fused_hc_norm_down_nvfp4_b1` launches (256, B) and re-reads the 1 MiB hc.down weights B times.
//     Here each block loads its 4 KiB weight row + 512 B scales into registers ONCE (above
//     pdl_wait_primary()) and loops b = 0..B, so weight traffic is 1 MiB for any B.
//   - Per-token arithmetic is identical to `fused_hc_norm_down_nvfp4_b1` (same FP16 SMEM staging,
//     same reduction tree), so outputs match it bit-for-bit.
//   - 256 blocks need at most 2 blocks/SM on 170 SMs, so the (256, 3) bound (85-register cap) keeps
//     the resident weight row + per-token state in registers with 0 bytes spill at no occupancy cost.
// Grid: (256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 3) void fused_hc_norm_down_nvfp4_batched_v13_sm120(
    const float* __restrict__ hc_streams,       // [B, 4, 2048] f32
    const __nv_bfloat16* __restrict__ hc_norm_w,// [4, 2048] bf16
    const uint8_t* __restrict__ down_u8,        // [256, 4096] packed NVFP4
    const uint8_t* __restrict__ down_sc,        // [256, 512] FP8 E4M3 block-16 scales
    float down_ts,
    float* __restrict__ hc_normed_out,          // [B, 4, 2048] f32 (written by block 0, nullable)
    float* __restrict__ hc_low_out,             // [B, 256] f32
    float eps,
    int B
) {
    const int row = blockIdx.x; // 0..255
    if (row >= 256 || B <= 0) return;

    const int tid = threadIdx.x;  // 0..255
    const int warp_id = tid >> 5; // 0..7
    const int lane = tid & 31;

    // Bank-conflict-free 16B-aligned layout: 256 groups of 32 FP16 + 8 FP16 pad (stride 80B = 5*16B).
    __shared__ __align__(16) __half s_normed_h[256][40];
    __shared__ float s_red[4][8];
    __shared__ float s_inv[4];
    __shared__ float s_dot[8];

    // Constant weights: issue before the wait so the load overlaps the upstream kernel's tail.
    if (row == 0 && warp_id == 0 && (reinterpret_cast<uintptr_t>(hc_norm_w) & 15u) == 0u) {
        cp_async_bulk_prefetch_l2_sm120(hc_norm_w, 8192u * 2u);
    }
    const uint4 raw = ld_cs_u4(reinterpret_cast<const uint4*>(down_u8 + (size_t)row * 4096) + tid);
    const float2 sc = fp8x2_to_f2(ld_cs_u16_sm120(
        reinterpret_cast<const uint16_t*>(down_sc + (size_t)row * 512) + tid
    ));
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw);

    pdl_wait_primary();
    // V13: early PDL trigger: the weight row is resident in registers; dependents only prefetch
    // their own weights before their own pdl_wait_primary().
    pdl_launch_dependents();

    const bool write_normed = (row == 0 && hc_normed_out != nullptr);
    for (int b = 0; b < B; ++b) {
        const float* xs_tok = hc_streams + (size_t)b * 8192;

        float sq[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float* xs = xs_tok + s * 2048 + (tid << 3);
            const float4 v0 = *reinterpret_cast<const float4*>(xs);
            const float4 v1 = *reinterpret_cast<const float4*>(xs + 4);
            float lsq = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
            lsq = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, lsq))));
            sq[s] = warp_reduce_sum(lsq);
        }
        if (lane == 0) {
            s_red[0][warp_id] = sq[0];
            s_red[1][warp_id] = sq[1];
            s_red[2][warp_id] = sq[2];
            s_red[3][warp_id] = sq[3];
        }
        __syncthreads();

        if (tid < 32) {
            const int s = tid >> 3;
            const int w = tid & 7;
            float tot = s_red[s][w];
            tot += __shfl_down_sync(0xffffffffu, tot, 4);
            tot += __shfl_down_sync(0xffffffffu, tot, 2);
            tot += __shfl_down_sync(0xffffffffu, tot, 1);
            if (w == 0) s_inv[s] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
        }
        __syncthreads();

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int off = s * 2048 + (tid << 3);
            const float inv = s_inv[s];
            const float4 v0 = *reinterpret_cast<const float4*>(xs_tok + off);
            const float4 v1 = *reinterpret_cast<const float4*>(xs_tok + off + 4);
            const uint4 wr = *reinterpret_cast<const uint4*>(hc_norm_w + off);
            const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wr);
            const float2 g0 = __bfloat1622float2(w2[0]);
            const float2 g1 = __bfloat1622float2(w2[1]);
            const float2 g2 = __bfloat1622float2(w2[2]);
            const float2 g3 = __bfloat1622float2(w2[3]);

            float4 n0, n1;
            n0.x = v0.x * inv * (1.0f + g0.x);
            n0.y = v0.y * inv * (1.0f + g0.y);
            n0.z = v0.z * inv * (1.0f + g1.x);
            n0.w = v0.w * inv * (1.0f + g1.y);
            n1.x = v1.x * inv * (1.0f + g2.x);
            n1.y = v1.y * inv * (1.0f + g2.y);
            n1.z = v1.z * inv * (1.0f + g3.x);
            n1.w = v1.w * inv * (1.0f + g3.y);

            if (write_normed) {
                float* dst = hc_normed_out + (size_t)b * 8192 + off;
                *reinterpret_cast<float4*>(dst) = n0;
                *reinterpret_cast<float4*>(dst + 4) = n1;
            }

            __half2 h[4];
            h[0] = __floats2half2_rn(n0.x, n0.y);
            h[1] = __floats2half2_rn(n0.z, n0.w);
            h[2] = __floats2half2_rn(n1.x, n1.y);
            h[3] = __floats2half2_rn(n1.z, n1.w);
            *reinterpret_cast<uint4*>(&s_normed_h[off >> 5][off & 31]) = *reinterpret_cast<const uint4*>(h);
        }
        __syncthreads();

        const __half* xh = &s_normed_h[tid][0];
        const float g0 = dot16_fp4_fp16x_h2_sm120(bytes, xh);
        const float g1 = dot16_fp4_fp16x_h2_sm120(bytes + 8, xh + 16);
        const float acc = fmaf(g0, sc.x, g1 * sc.y);
        const float ws = warp_reduce_sum(acc);
        if (lane == 0) s_dot[warp_id] = ws;
        __syncthreads();

        if (tid < 32) {
            float tot = (tid < 8) ? s_dot[tid] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (tid == 0) hc_low_out[(size_t)b * 256 + row] = tot * down_ts;
        }
    }
}

// 4. hc.down [N, 8192] NVFP4 x FP16 for B = 1..8 with 2 rows per block (N = 256 -> 128 blocks,
//    one wave on 170 SMs): thread tid owns weight bytes [16 tid, 16 tid + 16) of BOTH rows
//    (prefetched before pdl_wait_primary()) and multiplies each token's X chunk, loaded once,
//    against both rows. Per row the arithmetic and reductions are exactly those of
//    `gemv_nvfp4_fp16x_small_n_k8192_b8_v14_sm120` (bit-identical results).
// Grid: ((N + 1) / 2, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void hc_down_nvfp4_k8192_b8_v17_sm120(
    const uint8_t* __restrict__ W_u8,    // [N, 4096] packed NVFP4 (K = 8192)
    const uint8_t* __restrict__ W_scale, // [N, 512] FP8 E4M3
    float tensor_scale,
    const __half* __restrict__ X_fp16,   // [B, 8192]
    float* __restrict__ Y,               // [B, N]
    int N,
    int B
) {
    const int row0 = 2 * blockIdx.x;
    if (row0 >= N || B <= 0 || B > 8) return;
    const bool has_row1 = row0 + 1 < N;
    const int row1 = has_row1 ? row0 + 1 : row0;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_red[2][8][8];

    const uint4 wr0 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(W_u8 + (size_t)row0 * 4096) + tid);
    const uint4 wr1 = ld_cs_u4_sm120(reinterpret_cast<const uint4*>(W_u8 + (size_t)row1 * 4096) + tid);
    const uint16_t sc_raw0 = ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(W_scale + (size_t)row0 * 512) + tid);
    const uint16_t sc_raw1 = ld_cs_u16_sm120(reinterpret_cast<const uint16_t*>(W_scale + (size_t)row1 * 512) + tid);

    pdl_wait_primary();

    const float2 sc0 = fp8x2_to_f2(sc_raw0);
    const float2 sc1 = fp8x2_to_f2(sc_raw1);
    const __half* xb = X_fp16 + (tid << 5);
    float acc0[8];
    float acc1[8];
    #pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        acc0[bi] = 0.0f;
        acc1[bi] = 0.0f;
    }

    #pragma unroll 1
    for (int g = 0; g < 2; ++g) {
        const uint32_t p_lo = (g == 0) ? wr0.x : wr0.z;
        const uint32_t p_hi = (g == 0) ? wr0.y : wr0.w;
        const uint32_t q_lo = (g == 0) ? wr1.x : wr1.z;
        const uint32_t q_hi = (g == 0) ? wr1.y : wr1.w;
        const float gsc0 = (g == 0) ? sc0.x : sc0.y;
        const float gsc1 = (g == 0) ? sc1.x : sc1.y;
        const __half* xg = xb + (g << 4);
        const __half2 p0 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(p_lo & 0xFFu));
        const __half2 p1 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((p_lo >> 8) & 0xFFu));
        const __half2 p2 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((p_lo >> 16) & 0xFFu));
        const __half2 p3 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(p_lo >> 24));
        const __half2 p4 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(p_hi & 0xFFu));
        const __half2 p5 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((p_hi >> 8) & 0xFFu));
        const __half2 p6 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((p_hi >> 16) & 0xFFu));
        const __half2 p7 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(p_hi >> 24));
        const __half2 q0 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(q_lo & 0xFFu));
        const __half2 q1 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((q_lo >> 8) & 0xFFu));
        const __half2 q2 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((q_lo >> 16) & 0xFFu));
        const __half2 q3 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(q_lo >> 24));
        const __half2 q4 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(q_hi & 0xFFu));
        const __half2 q5 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((q_hi >> 8) & 0xFFu));
        const __half2 q6 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>((q_hi >> 16) & 0xFFu));
        const __half2 q7 = decode_fp4x2_to_h2_sm120(static_cast<uint8_t>(q_hi >> 24));
        #pragma unroll
        for (int bi = 0; bi < 8; ++bi) {
            if (bi < B) {
                const uint4* xr = reinterpret_cast<const uint4*>(xg + (size_t)bi * 8192);
                const uint4 xa = xr[0];
                const uint4 xc = xr[1];
                const __half2* ha = reinterpret_cast<const __half2*>(&xa);
                const __half2* hc = reinterpret_cast<const __half2*>(&xc);
                __half2 a = __hfma2(p3, ha[3], __hfma2(p2, ha[2], __hfma2(p1, ha[1], __hmul2(p0, ha[0]))));
                a = __hfma2(p7, hc[3], __hfma2(p6, hc[2], __hfma2(p5, hc[1], __hfma2(p4, hc[0], a))));
                __half2 b = __hfma2(q3, ha[3], __hfma2(q2, ha[2], __hfma2(q1, ha[1], __hmul2(q0, ha[0]))));
                b = __hfma2(q7, hc[3], __hfma2(q6, hc[2], __hfma2(q5, hc[1], __hfma2(q4, hc[0], b))));
                const float2 fa = __half22float2(a);
                const float2 fb = __half22float2(b);
                acc0[bi] = fmaf(fa.x + fa.y, gsc0, acc0[bi]);
                acc1[bi] = fmaf(fb.x + fb.y, gsc1, acc1[bi]);
            }
        }
    }

    #pragma unroll
    for (int bi = 0; bi < 8; ++bi) {
        if (bi < B) {
            const float ws0 = warp_reduce_sum(acc0[bi]);
            const float ws1 = warp_reduce_sum(acc1[bi]);
            if (lane == 0) {
                s_red[0][bi][warp_id] = ws0;
                s_red[1][bi][warp_id] = ws1;
            }
        }
    }
    __syncthreads();
    pdl_launch_dependents();

    // Warp 0 finishes row0 and warp 1 row1, each with V14's second warp_reduce_sum.
    if (tid < 64) {
        const int r = tid >> 5;
        if (r == 0 || has_row1) {
            const int row = row0 + r;
            #pragma unroll
            for (int bi = 0; bi < 8; ++bi) {
                if (bi < B) {
                    const float tot = warp_reduce_sum((lane < 8) ? s_red[r][bi][lane] : 0.0f);
                    if (lane == 0) {
                        Y[(size_t)bi * N + row] = tot * tensor_scale;
                    }
                }
            }
        }
    }
}

// 2. hc.up [8192, 256] NVFP4 + 4-stream mix (same ABI and semantics as
//    `fused_hc_up_mix_nvfp4_v7_sm120`): FP16 silu(0.25 x_low) staged once in SMEM; block = 16 output
//    columns, stream s = rows s * 2048 + col_base .. +15 (K = 256: one chunk per warp), then
//    out = 0.25 * sum_s sigmoid(dot_s * tensor_scale) * normed[s * 2048 + col] (FMA chain in s order).
//    SMEM rows are 272 halves (136 words = 8 mod 32 banks), so the 8 token rows of one 8-byte
//    fragment load land on distinct banks.
// Grid: (128, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void fused_hc_up_mix_tc_b8_v18_sm120(
    const uint8_t* __restrict__ W_up_u8,    // [8192, 128] packed NVFP4 (K = 256)
    const uint8_t* __restrict__ W_up_scale, // [8192, 16] FP8 E4M3
    float tensor_scale,
    const float* __restrict__ x_low,        // [B, 256] f32
    const float* __restrict__ normed,       // [B, 8192] f32
    float* __restrict__ out,                // [B, 2048] f32
    __half* __restrict__ out_fp16,          // [B, 2048] fp16 (nullable)
    int B
) {
    __shared__ __align__(16) __half s_low[8][272];
    __shared__ __align__(16) float s_red[4][4][32][4];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int col_base = blockIdx.x * 16;
    if (col_base >= 2048 || B < 1 || B > 8) return;

    Nvfp4TcStreamV17Sm120 st[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        st[s] = nvfp4_tc_begin_v17_sm120(W_up_u8, W_up_scale, 8192, 256, s * 2048 + col_base, warp_id, lane);
    }
    pdl_wait_primary();

    for (int i = tid; i < B * 256; i += 128) {
        s_low[i >> 8][i & 255] = __float2half_rn(silu_f(x_low[i] * 0.25f));
    }
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float acc[4];
        nvfp4_tc_accum_v17_sm120(st[s], &s_low[0][0], 272, 256, B, warp_id, lane, acc);
        tc_tile_stash_v17_sm120(s_red[s], acc, tid);
    }
    __syncthreads();
    pdl_launch_dependents();

    const int l = tid >> 2;
    const int j = tid & 3;
    const int tok = ((l & 3) << 1) | (j & 1);
    const int col = col_base + (l >> 2) + ((j >> 1) << 3);
    if (tok < B) {
        float contrib = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float gate = sigmoid_f(tc_tile_sum_v17_sm120(s_red[s], l, j) * tensor_scale);
            contrib = fmaf(gate, normed[(size_t)tok * 8192 + s * 2048 + col], contrib);
        }
        const float val = contrib * 0.25f;
        const size_t idx = (size_t)tok * 2048 + col;
        out[idx] = val;
        if (out_fp16 != nullptr) {
            out_fp16[idx] = __float2half_rn(val);
        }
    }
}

// 1. Deadlock-free 4-CTA Blackwell Thread-Block Cluster DSMEM `hc.down` + SiLU (Phase 1 of the
//    2-kernel HC down -> up_mix sequence; replaces the P0-deadlock 128-CTA spinlock barrier).
//    - Grid: (48, 1, 1) = 12 clusters of 4 CTAs = 1.00 exact wave on 48-SM GB10 (never exceeds SM count).
//    - Each 4-CTA cluster persistently strides over the 16 row tiles of `W_down` [256, 8192]:
//      the 4 CTAs split K = 8192 into four 2048-col slices, sync via hardware `barrier.cluster`,
//      and cluster rank 0 reduces peers 1..3 via DSMEM `mapa.shared::cluster` into `x_low_fp16`.
//    - Phase 2 (`fused_hc_up_mix_tc_b8_v18_sm120`) follows on the same CUDA stream (hardware ordering).
// Grid: (48, 1, 1), Block: (128, 1, 1), Cluster: (4, 1, 1). 1 <= B <= 8.
extern "C" __global__ __cluster_dims__(4, 1, 1) __launch_bounds__(128, 4) void fused_hc_down_up_mix_tc_b8_v21_sm120(
    const uint8_t* __restrict__ W_down_u8,    // [256, 4096] packed NVFP4 (K = 8192)
    const uint8_t* __restrict__ W_down_scale, // [256, 512] FP8 E4M3
    float down_tensor_scale,
    const __half* X_fp16,                     // [B, 8192]
    const uint8_t* __restrict__ W_up_u8,      // [8192, 128] (kept for ABI compatibility)
    const uint8_t* __restrict__ W_up_scale,   // [8192, 16] (kept for ABI compatibility)
    float up_tensor_scale,
    const float* __restrict__ normed,         // [B, 8192] f32 (kept for ABI compatibility)
    float* __restrict__ out,                  // [B, 2048] f32 (kept for ABI compatibility)
    __half* out_fp16,                         // [B, 2048] fp16 (kept for ABI compatibility)
    float* __restrict__ partials_f32,         // unused (reduced in DSMEM)
    __half* __restrict__ x_low_fp16,          // [B, 256] fp16 silu(0.25 * x_low) hand-off
    uint32_t* __restrict__ done_u32,          // unused (zero global atomics / zero spinlock)
    int B,                                    // 1 <= B <= 8
    int _reserved_n                           // must be 256
) {
    (void)W_up_u8;
    (void)W_up_scale;
    (void)up_tensor_scale;
    (void)normed;
    (void)out;
    (void)out_fp16;
    (void)partials_f32;
    (void)done_u32;
    __shared__ __align__(16) float s_red[4][32][4];
    __shared__ __align__(16) float s_cluster_part[8][16];
    if (_reserved_n != 256 || (gridDim.x & 3u) != 0u || gridDim.x == 0u || B < 1 || B > 8) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int cluster_id = static_cast<int>(blockIdx.x) >> 2;
    const int cluster_rank = static_cast<int>(blockIdx.x) & 3;
    const int num_clusters = static_cast<int>(gridDim.x) >> 2;
    const int l = tid >> 2;
    const int j = tid & 3;
    const int col = ((l & 3) << 1) | (j & 1);
    const int local_row = (l >> 2) + ((j >> 1) << 3);

    pdl_wait_primary();

    for (int row_tile = cluster_id; row_tile < 16; row_tile += num_clusters) {
        const int row_base = row_tile * 16;
        Nvfp4TcStreamV17Sm120 st = nvfp4_tc_begin_v17_sm120(
            W_down_u8 + (size_t)cluster_rank * 1024,
            W_down_scale + (size_t)cluster_rank * 128,
            256, 8192, row_base, warp_id, lane
        );
        float acc[4];
        nvfp4_tc_accum_v17_sm120(
            st, X_fp16 + (size_t)cluster_rank * 2048, 8192, 2048, B, warp_id, lane, acc
        );
        tc_tile_stash_v17_sm120(s_red, acc, tid);
        __syncthreads();
        if (col < B) {
            s_cluster_part[col][local_row] = tc_tile_sum_v17_sm120(s_red, l, j);
        }
        cluster_sync_sm120();
        if (cluster_rank == 0 && col < B) {
            float sum = s_cluster_part[col][local_row];
            sum += ld_dsmem_f32_sm120(&s_cluster_part[col][local_row], 1u);
            sum += ld_dsmem_f32_sm120(&s_cluster_part[col][local_row], 2u);
            sum += ld_dsmem_f32_sm120(&s_cluster_part[col][local_row], 3u);
            const float val = sum * down_tensor_scale;
            if (partials_f32 != nullptr) {
                partials_f32[(size_t)col * 256 + row_base + local_row] = val;
            }
            if (x_low_fp16 != nullptr) {
                x_low_fp16[(size_t)col * 256 + row_base + local_row] = __float2half_rn(silu_f(val * 0.25f));
            }
        }
        cluster_sync_sm120();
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

extern "C" __global__ __launch_bounds__(256, 6) void fused_hc_up_mix_nvfp4_wide_v33_sm120(
    const uint8_t* __restrict__ W_up_u8,    // [8192, 128] e2m1
    const uint8_t* __restrict__ W_up_scale, // [8192, 16] ue4m3
    float tensor_scale,
    const float* __restrict__ x_low,  // [B, 256] f32
    const float* __restrict__ normed, // [B, 8192] f32
    float* __restrict__ out,          // [B, 2048] f32
    __half* __restrict__ out_fp16,    // [B, 2048] fp16 (nullable)
    int B
) {
    __shared__ __align__(16) __half s_low_h[V33_HC_BM][8][40];
    __shared__ float s_sig[V33_HC_BM][4][8];

    const int m0 = blockIdx.y * V33_HC_BM;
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

    const int tile = min(V33_HC_BM, B - m0);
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

    // Phase 1: barrier-free dot products for all `tile` tokens into `s_sig[bi][s][warp_id]`.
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

        if (qlane == 0) {
            s_sig[bi][s][warp_id] = sigmoid_f(a * tensor_scale);
        }
    }
    __syncthreads();

    // Phase 2: all 8 warps coalesce 32-byte exact sectors on `normed`, `out`, and `out_fp16`.
    const int c_col = blockIdx.x * 8 + qlane;
    #pragma unroll 1
    for (int bi = warp_id; bi < tile; bi += 8) {
        const int tok = m0 + bi;
        float contrib = s_sig[bi][s][qlane] * normed[(size_t)tok * 8192 + (size_t)s * 2048 + c_col];
        contrib += __shfl_down_sync(0xffffffffu, contrib, 16);
        contrib += __shfl_down_sync(0xffffffffu, contrib, 8);
        if (lane < 8) {
            const float val = contrib * 0.25f;
            const size_t idx = (size_t)tok * 2048 + c_col;
            out[idx] = val;
            if (out_fp16 != nullptr) {
                out_fp16[idx] = __float2half_rn(val);
            }
        }
    }

    pdl_launch_dependents();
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
    float* __restrict__ precomputed_alpha               // [B, 4] f32 (nullable, self-zeroed after read!)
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
        __syncthreads();
        if (tid == 0) {
            precomputed_alpha[(size_t)b * 4 + (size_t)s] = 0.0f;
        }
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
    __shared__ __align__(16) __nv_bfloat16 s_norm[64][72]; // 9,216 B (16B-aligned coalesced uint4 normed_bf16 / out_bf16 stage)
    __shared__ __align__(16) float s_shg[64];              //   256 B (block-level sh_gate dot accum)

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
    const bool do_shg = (shared_gate_w_bf16 != nullptr && out_sh_gate_scalar != nullptr);
    if (do_shg && tid < 64) {
        s_shg[tid] = 0.0f;
    }
    // On attn_hc (`shared_gate_w_bf16 == nullptr && out_sh_gate_scalar != nullptr`), nb==0 zeroes
    // `out_sh_gate_scalar` in place so the following mlp_hc skips cuMemsetD8Async (40 calls/step!).
    if (shared_gate_w_bf16 == nullptr && out_sh_gate_scalar != nullptr && nb == 0 && tid < 64) {
        const int r_clr = m_base + tid;
        if (r_clr < B) {
            out_sh_gate_scalar[r_clr] = 0.0f;
        }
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

        // Coalesced uint4 (128-byte cache-line aligned) load of normed_bf16[64][64] into s_norm[64][68]
        // (eliminates 4x wasted GDDR7 bandwidth from 16KB-strided scattered bf16x2 loads!).
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int u = p * 256 + tid; // 0..511 (64 rows x 8 uint4s)
            const int r = u >> 3;
            const int c8 = (u & 7) << 3;
            const int m = m_base + r;
            *reinterpret_cast<uint4*>(&s_norm[r][c8]) = (m < B)
                ? __ldg(reinterpret_cast<const uint4*>(
                    normed_bf16 + (size_t)m * 8192 + (size_t)s * 2048 + (size_t)(n_base + c8)))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // Hoist inject_w_bf16 loads once per (s, nw, t) outside mt=0..1 loop.
        const int lc0 = (nw << 4) + (t << 1);
        const int lc1 = lc0 + 8;
        const size_t sc0 = (size_t)s * 2048 + (size_t)(n_base + lc0);
        const size_t sc1 = (size_t)s * 2048 + (size_t)(n_base + lc1);
        float2 inj_w0[4], inj_w1[4];
        if (do_inj) {
            #pragma unroll
            for (int ts = 0; ts < 4; ++ts) {
                inj_w0[ts] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(inject_w_bf16 + (size_t)ts * 8192 + sc0));
                inj_w1[ts] = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(inject_w_bf16 + (size_t)ts * 8192 + sc1));
            }
        }

        // Fuse sigmoid(u * up_combined_alpha) * normed_bf16 (from SMEM!) + optional inject_w dot into s_inj.
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int rl = (mg << 5) + (mt << 4) + g;
            const int rh = rl + 8;
            const int m_lo = m_base + rl;
            const int m_hi = m_base + rh;

            float2 nlo0 = make_float2(0.0f, 0.0f), nlo1 = nlo0;
            if (m_lo < B) {
                nlo0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_norm[rl][lc0]));
                nlo1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_norm[rl][lc1]));
                mix[mt][0][0] = fmaf(sigmoid_f(u[mt][0][0] * up_combined_alpha), nlo0.x, mix[mt][0][0]);
                mix[mt][0][1] = fmaf(sigmoid_f(u[mt][0][1] * up_combined_alpha), nlo0.y, mix[mt][0][1]);
                mix[mt][1][0] = fmaf(sigmoid_f(u[mt][1][0] * up_combined_alpha), nlo1.x, mix[mt][1][0]);
                mix[mt][1][1] = fmaf(sigmoid_f(u[mt][1][1] * up_combined_alpha), nlo1.y, mix[mt][1][1]);
            }
            float2 nhi0 = make_float2(0.0f, 0.0f), nhi1 = nhi0;
            if (m_hi < B) {
                nhi0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_norm[rh][lc0]));
                nhi1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&s_norm[rh][lc1]));
                mix[mt][0][2] = fmaf(sigmoid_f(u[mt][0][2] * up_combined_alpha), nhi0.x, mix[mt][0][2]);
                mix[mt][0][3] = fmaf(sigmoid_f(u[mt][0][3] * up_combined_alpha), nhi0.y, mix[mt][0][3]);
                mix[mt][1][2] = fmaf(sigmoid_f(u[mt][1][2] * up_combined_alpha), nhi1.x, mix[mt][1][2]);
                mix[mt][1][3] = fmaf(sigmoid_f(u[mt][1][3] * up_combined_alpha), nhi1.y, mix[mt][1][3]);
            }
            if (do_inj) {
                #pragma unroll
                for (int ts = 0; ts < 4; ++ts) {
                    const float2 w0 = inj_w0[ts];
                    const float2 w1 = inj_w1[ts];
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
        __syncthreads();
    }

    if (do_inj) {
        const int r = tid >> 2;
        const int ts = tid & 3;
        if (m_base + r < B) {
            atomicAdd(&out_inject_dot[(size_t)(m_base + r) * 4 + (size_t)ts], s_inj[r][ts]);
        }
    }

    // Step 3: Scale by 0.25 and emit all requested outputs (coalesced uint4 via s_norm for BF16!).
    const int lc0 = (nw << 4) + (t << 1);
    const int lc1 = lc0 + 8;
    const int col0 = n_base + lc0;
    const int col1 = col0 + 8;
    const size_t tile_k = (size_t)(kb_out >> 2);
    const size_t k_inner = (size_t)(kb_out & 3);
    const bool want_bf16_stage = (out_bf16 != nullptr) || (out_tap_bf16 != nullptr && tap_idx >= 0);
    float2 shw0 = make_float2(0.0f, 0.0f), shw1 = shw0;
    if (do_shg) {
        shw0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(shared_gate_w_bf16 + col0));
        shw1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(shared_gate_w_bf16 + col1));
    }

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int rl = (mg << 5) + (mt << 4) + g;
        const int rh = rl + 8;
        const int m_lo = m_base + rl;
        const int m_hi = m_base + rh;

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
            }
            if (want_bf16_stage || do_shg) {
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(x0, x1);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(x2, x3);
                if (live && want_bf16_stage) {
                    *reinterpret_cast<__nv_bfloat162*>(&s_norm[rl][lc0]) = b0;
                    *reinterpret_cast<__nv_bfloat162*>(&s_norm[rl][lc1]) = b1;
                }
                if (do_shg) {
                    const float2 q0 = __bfloat1622float2(b0);
                    const float2 q1 = __bfloat1622float2(b1);
                    float d = live ? fmaf(q0.x, shw0.x, fmaf(q0.y, shw0.y, fmaf(q1.x, shw1.x, q1.y * shw1.y))) : 0.0f;
                    d += __shfl_xor_sync(0xffffffffu, d, 1);
                    d += __shfl_xor_sync(0xffffffffu, d, 2);
                    if (t == 0 && live) atomicAdd(&s_shg[rl], d);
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
            }
            if (want_bf16_stage || do_shg) {
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(x0, x1);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(x2, x3);
                if (live && want_bf16_stage) {
                    *reinterpret_cast<__nv_bfloat162*>(&s_norm[rh][lc0]) = b0;
                    *reinterpret_cast<__nv_bfloat162*>(&s_norm[rh][lc1]) = b1;
                }
                if (do_shg) {
                    const float2 q0 = __bfloat1622float2(b0);
                    const float2 q1 = __bfloat1622float2(b1);
                    float d = live ? fmaf(q0.x, shw0.x, fmaf(q0.y, shw0.y, fmaf(q1.x, shw1.x, q1.y * shw1.y))) : 0.0f;
                    d += __shfl_xor_sync(0xffffffffu, d, 1);
                    d += __shfl_xor_sync(0xffffffffu, d, 2);
                    if (t == 0 && live) atomicAdd(&s_shg[rh], d);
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

    if (want_bf16_stage || do_shg) {
        __syncthreads();
        if (want_bf16_stage) {
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int u = p * 256 + tid;
                const int r = u >> 3;
                const int c8 = (u & 7) << 3;
                const int m = m_base + r;
                if (m < B) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&s_norm[r][c8]);
                    if (out_bf16 != nullptr) {
                        *reinterpret_cast<uint4*>(out_bf16 + (size_t)m * 2048 + (size_t)(n_base + c8)) = v;
                    }
                    if (out_tap_bf16 != nullptr && tap_idx >= 0) {
                        const size_t tb = ((size_t)m * 5 + (size_t)tap_idx) * 2048;
                        *reinterpret_cast<uint4*>(out_tap_bf16 + tb + (size_t)(n_base + c8)) = v;
                    }
                }
            }
        }
        if (do_shg && tid < 64) {
            const int m = m_base + tid;
            if (m < B) {
                atomicAdd(&out_sh_gate_scalar[m], s_shg[tid]);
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
